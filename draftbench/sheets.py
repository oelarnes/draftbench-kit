"""Card data: one sheet per set, with DEq's metrics, win rates, mana costs and archetype records."""

import csv
import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

DATA_URL = "https://magic-flea.com/draftbench/data"
SHEETS = Path("sheets")
LETTERS = ["F", "D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]


@dataclass
class Sheet:
    set_code: str
    date: dt.date
    cards: dict[str, dict]  # name → stats; a stat 17lands doesn't report for the card is missing or null


def load_sheet(path: Path) -> Sheet:
    d = json.loads(Path(path).read_text())
    return Sheet(d["set"], dt.date.fromisoformat(d["date"]), d["cards"])


def download_sheet(set_code: str, folder: Path = SHEETS) -> Path:
    import requests

    def get(name: str) -> bytes:
        r = requests.get(f"{DATA_URL}/{name}", headers={"User-Agent": "draftbench-kit"}, timeout=30)
        r.raise_for_status()
        return r.content

    sets = json.loads(get("index.json"))["sets"]
    if set_code not in sets:
        raise ValueError(f"no sheet for {set_code}; the model builder's sets are {', '.join(sets)}")
    body = get(f"{set_code}.json")
    if hashlib.sha256(body).hexdigest() != sets[set_code]["sha256"]:
        raise ValueError(f"the {set_code} sheet doesn't match its published checksum")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{set_code}.json"
    path.write_bytes(body)
    return path


def front_face(name: str) -> str:
    return name.split(" // ")[0]


def letter(grade: str) -> str | None:
    """A grade on the letter scale; numeric grades (A1 to D9) map by thirds and a sideboard card is an F."""
    g = grade.strip().upper()
    if g in LETTERS:
        return g
    if g == "SB":
        return "F"
    if len(g) == 2 and g[0] in "ABCD" and g[1] in "123456789":
        return g[0] + ("+" if g[1] in "123" else "" if g[1] in "456" else "-")
    return None


def read_tier_list(path: Path) -> dict[str, int]:
    """Letter steps above F by card, from a CSV with name and grade (or tier) columns, such as a 17lands export."""
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = [{(k or "").lower(): v or "" for k, v in r.items()} for r in csv.DictReader(f)]
    grades = {r["name"]: letter(r["grade"] if "grade" in r else r["tier"]) for r in rows}
    return {name: LETTERS.index(g) for name, g in grades.items() if g}
