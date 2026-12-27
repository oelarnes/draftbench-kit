import shutil
import subprocess

import numpy as np
import pytest

from draftbench import check, protocol

pytestmark = pytest.mark.skipif(not shutil.which("docker"), reason="needs Docker")

BOT = """
import json, os, socket
rows = [json.loads(line) for line in open("/in/rows.jsonl")]
{setup}
with open("/out/answers.jsonl", "w") as out:
    for r in rows:
        zero = dict.fromkeys(r["pack"], 0.0)
        out.write(json.dumps({{"draft_id": r["draft_id"], "shift": zero, "pick": {pick}}}) + "\\n")
{after}
"""


@pytest.fixture
def image(tmp_path):
    tags = []

    def build(setup="", pick="zero", after="", model="COPY bot.py /model/bot.py") -> str:
        (tmp_path / "bot.py").write_text(BOT.format(setup=setup, pick=pick, after=after))
        (tmp_path / "Dockerfile").write_text(
            f'FROM python:3.13-alpine\nCOPY bot.py /bot.py\n{model}\nCMD ["python", "/bot.py"]\n'
        )
        tags.append(f"draftbench-test-{len(tags)}")
        subprocess.run(["docker", "build", "-q", "--platform", "linux/amd64", "-t", tags[-1], tmp_path], check=True)
        return tags[-1]

    yield build
    subprocess.run(["docker", "rmi", "-f", *tags], check=True, capture_output=True)


@pytest.fixture
def rows(data, monkeypatch):
    monkeypatch.setattr(protocol, "card_table", lambda set_code, names: [{"name": n} for n in names])
    return data.rows.where(np.arange(len(data.rows)) < 40)


def test_good_image(image, rows, history, tmp_path):
    kept = tmp_path / "kept.jsonl"
    check.check(image(), "TST", rows, history, kept)
    assert len(protocol.read_answers(kept, rows).pick) == 40


@pytest.mark.parametrize(
    ("bot", "message"),
    [
        ({"pick": "dict.fromkeys(r['pack'], len(rows))"}, "half the rows"),
        ({"model": ""}, "no /model"),
        ({"model": "RUN mkdir /model && head -c 60000000 /dev/zero > /model/w"}, "limit is 50"),
        ({"setup": "socket.create_connection(('1.1.1.1', 53), 3)"}, "exited with code 1"),
        ({"model": "COPY bot.py /model/bot.py\nRUN head -c 80000000 /dev/zero > /x"}, "over 80 MB unpacked"),
        ({"setup": "[open(f'/out/{i}', 'w') for i in range(1001)]"}, "more than 1,000 files"),
        ({"setup": "import time; print('x' * 81_000_000, flush=True); time.sleep(60)"}, "more than 80 MB"),
        (
            {
                "setup": "import time; [open(f'/out/{i}', 'wb').write(bytes(30_000_000)) for i in range(3)]; time.sleep(60)"
            },
            "more than 80 MB",
        ),
        ({"setup": "open('/x', 'w')"}, "exited with code 1"),
        ({"after": "os.remove('/out/answers.jsonl'); os.symlink('/in/rows.jsonl', '/out/answers.jsonl')"}, "wrote no"),
    ],
)
def test_broken_rules(image, rows, history, monkeypatch, bot, message):
    monkeypatch.setattr(check, "OUTPUT_MB", 80)
    monkeypatch.setattr(check, "IMAGE_MB", 80 if "unpacked" in message else 2000)
    with pytest.raises(ValueError, match=message):
        check.check(image(**bot), "TST", rows, history)


def test_time_limit(image, rows, history, monkeypatch):
    monkeypatch.setattr(check, "STARTUP_SECONDS", 3)
    with pytest.raises(ValueError, match="ran past"):
        check.check(image(setup="import time; time.sleep(60)"), "TST", rows, history)
    assert "draftbench-" not in subprocess.run(["docker", "ps"], check=True, capture_output=True, text=True).stdout
