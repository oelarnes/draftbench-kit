"""Runs a pretrained model's Docker image under the leaderboard's limits and checks its answers."""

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
MAX_ANSWERS_BYTES = 2_000_000_000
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


def check_image(image: str) -> float:
    """The size of the model folder in MB, after checking the platform and sizes."""
    info = json.loads(_docker("image", "inspect", image))[0]
    platform = f"{info['Os']}/{info['Architecture']}"
    if platform != "linux/amd64":
        raise ValueError(f"the image is for {platform}; build it with --platform linux/amd64")
    if info["Size"] > IMAGE_MB * 1e6:
        raise ValueError(f"the image is {info['Size'] / 1e6:,.0f} MB; the limit is {IMAGE_MB:,}")
    container = _docker("create", "--network", "none", image).strip()
    try:
        with subprocess.Popen(
            ["docker", "cp", f"{container}:{MODEL}", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as copy:
            try:
                with tarfile.open(fileobj=copy.stdout, mode="r|") as tar:
                    size = sum(f.size for f in tar) / 1e6
            except tarfile.ReadError:
                raise ValueError(f"the image has no {MODEL} folder; keep everything the model learned there") from None
    finally:
        _docker("rm", container)
    if size > MODEL_MB:
        raise ValueError(f"{MODEL} is {size:,.0f} MB; the limit is {MODEL_MB}")
    return size


def run(image: str, set_code: str, rows: Rows, history: list[EarlierPick], folder: Path) -> tuple[Answers, float]:
    """The image's answers to these rows, and the seconds it took."""
    write_input(set_code, rows, history, folder / "in")
    (folder / "out").mkdir()
    name = f"draftbench-{uuid.uuid4().hex[:12]}"
    limit = STARTUP_SECONDS + SECONDS_PER_1000 * len(rows) / 1000
    user = f"{os.getuid()}:{os.getgid()}" if os.getuid() else "65534:65534"
    if not os.getuid():
        (folder / "out").chmod(0o777)
    command = ["docker", "run", "--rm", "--name", name, "--pull", "never"]
    command += ["--network", "none", "--read-only", "--tmpfs", "/tmp", "--user", user]
    command += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "256"]
    command += ["--memory", MEMORY, "--memory-swap", MEMORY, "--cpus", str(CPUS)]
    command += ["--ulimit", f"fsize={MAX_ANSWERS_BYTES}"]
    command += ["-v", f"{folder / 'in'}:{IN}:ro", "-v", f"{folder / 'out'}:{OUT}", image]
    log = folder / "log.txt"
    start = time.monotonic()
    with open(log, "w") as f:
        try:
            code = subprocess.run(command, check=False, stdout=f, stderr=subprocess.STDOUT, timeout=limit).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], check=False, capture_output=True)
            raise ValueError(f"the image ran past its {limit:.0f} s limit on {len(rows):,} rows") from None
    seconds = time.monotonic() - start
    if code:
        raise ValueError(f"the image exited with code {code}:\n{log.read_text()[-2000:].strip()}")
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
) -> float:
    """Raises if the image breaks a rule; otherwise the seconds it took on these rows."""
    log(f"{MODEL} is {check_image(image):.1f} MB (limit {MODEL_MB})")
    half = np.arange(len(rows)) % 2 == 0
    with tempfile.TemporaryDirectory(prefix="draftbench-") as tmp:
        for part in ("all", "half"):
            (Path(tmp) / part).mkdir()
        answers, seconds = run(image, set_code, rows, history, Path(tmp) / "all")
        log(f"answered {len(rows):,} rows")
        again, _ = run(image, set_code, rows.where(half), history, Path(tmp) / "half")
        if not same_answers(answers, again, rows, half):
            raise ValueError("answers changed when half the rows were left out; each row must be answered on its own")
        log("answers don't depend on the other rows")
        if keep:
            shutil.copyfile(Path(tmp) / "all" / "out" / ANSWERS, keep)
    return seconds
