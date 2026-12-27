"""Runs a pretrained model's Docker image under the leaderboard's limits and checks its answers."""

import contextlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from draftbench.protocol import ANSWERS, Answers, read_answers, write_input
from draftbench.rows import EarlierPick, Rows

IN, OUT, MODEL = "/in", "/out", "/model"
MODEL_MB = 50
IMAGE_MB = 2000
MEMORY = "4g"
CPUS = 2
STARTUP_SECONDS = 60
SECONDS_PER_1000 = 10
OUTPUT_MB = 2000
MAX_OUTPUT_FILES = 1000
POLL_SECONDS = 0.2
# Two runs on different rows may differ by rounding.
TOLERANCE = 1e-4


def _docker(*args: str) -> str:
    try:
        done = subprocess.run(["docker", *args], check=False, capture_output=True, text=True)
    except FileNotFoundError:
        raise ValueError("this needs Docker") from None
    if done.returncode:
        raise ValueError(f"docker {args[0]}: {done.stderr.strip()}")
    return done.stdout


def _model_size(container: str) -> float | None:
    """MB in the model folder, if there is one, after checking the image's unpacked size: Docker can report it compressed."""
    total, model = 0, None
    root = MODEL.strip("/")
    with (
        subprocess.Popen(["docker", "export", container], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as export,
        tarfile.open(fileobj=export.stdout, mode="r|") as tar,
    ):
        for f in tar:
            total += f.size
            if f.name == root or f.name.startswith(root + "/"):
                model = (model or 0) + f.size
            if total > IMAGE_MB * 1e6:
                export.kill()
                raise ValueError(f"the image is over {IMAGE_MB:,} MB unpacked")
    return model and model / 1e6


def check_image(image: str) -> float:
    """The size of the model folder in MB, after checking the platform and sizes."""
    info = json.loads(_docker("image", "inspect", image))[0]
    platform = f"{info['Os']}/{info['Architecture']}"
    if platform != "linux/amd64":
        raise ValueError(f"the image is for {platform}; build it with --platform linux/amd64")
    container = _docker("create", "--network", "none", image).strip()
    try:
        size = _model_size(container)
    finally:
        _docker("rm", container)
    if size is None:
        raise ValueError(f"the image has no {MODEL} folder; keep everything the model learned there")
    if size > MODEL_MB:
        raise ValueError(f"{MODEL} is {size:,.0f} MB; the limit is {MODEL_MB}")
    return size


def _output_problem(out: Path, log: Path) -> str | None:
    """What the run has written too much of, if anything. The container can change the folder while it is read."""
    size, files = log.stat().st_size, 0
    for parent, folders, names in os.walk(out):
        files += len(folders) + len(names)
        if files > MAX_OUTPUT_FILES:
            return f"wrote more than {MAX_OUTPUT_FILES:,} files to {OUT}"
        for name in names:
            with contextlib.suppress(OSError):
                size += os.lstat(os.path.join(parent, name)).st_size
    return f"wrote more than {OUTPUT_MB:,} MB" if size > OUTPUT_MB * 1e6 else None


def _watch(process: subprocess.Popen, limit: float, out: Path, log: Path) -> str | None:
    """Waits for the container to finish. Returns the limit it broke, if any."""
    end = time.monotonic() + limit
    while True:
        try:
            process.wait(POLL_SECONDS)
        except subprocess.TimeoutExpired:
            if time.monotonic() > end:
                return f"ran past its {limit:.0f} s limit"
        if problem := _output_problem(out, log):
            return problem
        if process.returncode is not None:
            return None


def run(
    image: str, set_code: str, rows: Rows, history: list[EarlierPick], folder: Path, runtime: str | None = None
) -> tuple[Answers, float]:
    """The image's answers to these rows, and the seconds it took. `runtime` is a sandbox Docker knows, such as runsc."""
    write_input(set_code, rows, history, folder / "in")
    (folder / "out").mkdir()
    name = f"draftbench-{uuid.uuid4().hex[:12]}"
    limit = STARTUP_SECONDS + SECONDS_PER_1000 * len(rows) / 1000
    user = f"{os.getuid()}:{os.getgid()}" if os.getuid() else "65534:65534"
    if not os.getuid():
        (folder / "out").chmod(0o777)
    command = ["docker", "run", "--rm", "--name", name, "--pull", "never", "--log-driver", "none"]
    command += ["--runtime", runtime] if runtime else []
    command += ["--network", "none", "--read-only", "--tmpfs", "/tmp", "--user", user]
    command += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "256"]
    command += ["--memory", MEMORY, "--memory-swap", MEMORY, "--cpus", str(CPUS)]
    command += ["--ulimit", f"fsize={OUTPUT_MB * 1_000_000}"]
    command += ["-v", f"{folder / 'in'}:{IN}:ro", "-v", f"{folder / 'out'}:{OUT}", image]
    log = folder / "log.txt"
    start = time.monotonic()
    with open(log, "w") as f:
        process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        try:
            problem = _watch(process, limit, folder / "out", log)
        finally:
            if process.poll() is None:
                subprocess.run(["docker", "kill", name], check=False, capture_output=True)
                process.wait()
    if problem:
        raise ValueError(f"the image {problem} on {len(rows):,} rows")
    seconds = time.monotonic() - start
    if process.returncode:
        tail = log.read_bytes()[-2000:].decode(errors="replace").strip()
        raise ValueError(f"the image exited with code {process.returncode}:\n{tail}")
    answers = folder / "out" / ANSWERS
    if answers.is_symlink() or not answers.is_file():
        raise ValueError(f"the image wrote no {OUT}/{ANSWERS}")
    return read_answers(answers, rows), seconds


def same_answers(a: Answers, b: Answers, rows: Rows, mask: np.ndarray) -> bool:
    """Whether b, the answers to rows.where(mask), agrees with a."""
    option = rows.copies[mask] > 0
    pairs = [(a.win[mask], b.win), (a.pick[mask], b.pick)]
    return a.is_rate == b.is_rate and all(
        np.allclose(x[option], y[option], rtol=TOLERANCE, atol=TOLERANCE) for x, y in pairs
    )


def check(
    image: str,
    set_code: str,
    rows: Rows,
    history: list[EarlierPick],
    keep: Path | None = None,
    log=lambda line: None,
    runtime: str | None = None,
) -> float:
    """Raises if the image breaks a rule; otherwise the seconds it took on these rows."""
    log(f"{MODEL} is {check_image(image):.1f} MB (limit {MODEL_MB})")
    half = np.arange(len(rows)) % 2 == 0
    with tempfile.TemporaryDirectory(prefix="draftbench-") as tmp:
        for part in ("all", "half"):
            (Path(tmp) / part).mkdir()
        answers, seconds = run(image, set_code, rows, history, Path(tmp) / "all", runtime)
        log(f"answered {len(rows):,} rows")
        again, _ = run(image, set_code, rows.where(half), history, Path(tmp) / "half", runtime)
        if not same_answers(answers, again, rows, half):
            raise ValueError("answers changed when half the rows were left out; each row must be answered on its own")
        log("answers don't depend on the other rows")
        if keep:
            shutil.copyfile(Path(tmp) / "all" / "out" / ANSWERS, keep)
    return seconds
