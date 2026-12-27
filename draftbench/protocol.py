"""What a pretrained model reads and writes: one JSON object per line, one line per draft.

A row is the drafter, the scored pick's position, pool and pack, and every earlier pick with its pack. The card taken at
the scored pick is left out. An answer has two numbers for every card in the pack: what taking it does to the win rate,
and how likely it is to be taken.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logit

from draftbench.rows import PACK_SLOTS, SKILL, EarlierPick, Rows, draft_file

ROWS, CARDS, ANSWERS = "rows.jsonl", "cards.json", "answers.jsonl"
WHO = ["draft_id", "draft_time", "rank", *SKILL]
# Far past any real answer, and small enough that scores stay finite.
MAX_LOGIT = 100
CARD_COLUMNS = [
    "name",
    "set_code",
    "rarity",
    "mana_cost",
    "mana_value",
    "type_line",
    "oracle_text",
    "power",
    "toughness",
    "loyalty",
    "defense",
    "color",
    "color_identity",
    "keywords",
    "produced_mana",
    "layout",
    "faces",
]


def from_wide(picks: list[dict]) -> dict:
    """A protocol row from one draft's rows of 17lands' draft file, up to and including the pick to answer. For training
    on picks the kit doesn't score.

    Pass the win rate bucket through `skill.debiased_skill` first, as scored rows do.
    """

    def counts(row: dict, prefix: str) -> dict[str, int]:
        return {k.removeprefix(prefix): int(n) for k, n in row.items() if k.startswith(prefix) and n}

    def position(row: dict) -> dict:
        return {"pack_number": row["pack_number"], "pick_number": row["pick_number"]}

    *earlier, last = sorted(picks, key=lambda r: (r["pack_number"], r["pick_number"]))
    return {
        **{c: last[c] for c in WHO},
        "draft_time": str(last["draft_time"]),
        **position(last),
        "pool": counts(last, "pool_"),
        "pack": counts(last, "pack_card_"),
        "history": [position(r) | {"pack": counts(r, "pack_card_"), "pick": r["pick"]} for r in earlier],
    }


def protocol_rows(rows: Rows, history: list[EarlierPick]) -> Iterator[dict]:
    def position(slot: int) -> dict:
        return {"pack_number": int(slot) // PACK_SLOTS, "pick_number": int(slot) % PACK_SLOTS}

    def pack(options: np.ndarray, copies: np.ndarray) -> dict[str, int]:
        return {rows.cards[c]: int(n) for c, n in zip(options, copies) if n}

    for i, who in enumerate(rows.df.select(WHO).iter_rows(named=True)):
        earlier = [(h, h.at[who["draft_id"]]) for h in history if h.slot < rows.slot[i] and who["draft_id"] in h.at]
        yield {
            **who,
            "draft_time": str(who["draft_time"]),
            **position(rows.slot[i]),
            "pool": {rows.cards[c]: int(rows.pool[i, c]) for c in np.flatnonzero(rows.pool[i])},
            "pack": pack(rows.pack[i], rows.copies[i]),
            "history": [
                position(h.slot) | {"pack": pack(h.pack[j], h.copies[j]), "pick": rows.cards[h.taken[j]]}
                for h, j in earlier
            ],
        }


def write_lines(items: Iterable[dict], path: Path) -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in items)


def card_table(set_code: str, names: list[str]) -> list[dict]:
    """Scryfall's data for every card in the draft file, under 17lands' names."""
    from spells import cards

    printed = pl.read_parquet(draft_file(set_code).with_name(f"{set_code}_card.parquet"), columns=["name", "set_code"])
    sets = dict(printed.iter_rows())
    rows = [{"name": n, "set_code": sets.get(n, set_code)} for n in names]
    return cards.card_table(rows).select(CARD_COLUMNS).to_dicts()


def write_input(set_code: str, rows: Rows, history: list[EarlierPick], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_lines(protocol_rows(rows, history), folder / ROWS)
    (folder / CARDS).write_text(json.dumps(card_table(set_code, rows.cards), ensure_ascii=False, indent=1) + "\n")


@dataclass
class Answers:
    """A model's answers lined up with the rows, as drafts × options."""

    win: np.ndarray
    is_rate: bool  # whether `win` is a win rate or a shift over the baseline
    pick: np.ndarray

    def logit(self, rows: Rows, start: np.ndarray) -> np.ndarray:
        """The win rate logit for the card taken, before skill levels are fitted."""
        x = rows.at_taken(self.win)
        return logit(x) if self.is_rate else start + x


def _numbers(answer: dict, key: str, pack: list[str], where: str) -> list[float]:
    values = answer[key]
    if not isinstance(values, dict) or set(values) != set(pack):
        raise ValueError(f"{where}: {key!r} needs one value for each card in the pack, and no others")
    out = [values[c] for c in pack]
    if not all(type(v) in (int, float) and -MAX_LOGIT <= v <= MAX_LOGIT for v in out):
        raise ValueError(f"{where}: {key!r} has a value that isn't a number from -{MAX_LOGIT} to {MAX_LOGIT}")
    if key == "win_rate" and not all(0 < v < 1 for v in out):
        raise ValueError(f"{where}: a win rate must be between 0 and 1")
    return out


def read_answers(path: Path, rows: Rows, strict: bool = True) -> Answers:
    """The answers to these rows. Unless strict, the file may also answer others."""
    at = {d: i for i, d in enumerate(rows.df["draft_id"])}
    win, pick = np.zeros(rows.pack.shape), np.zeros(rows.pack.shape)
    seen, keys = set(), set()
    with open(path) as f:
        for n, line in enumerate(f, 1):
            where = f"{path.name} line {n}"
            try:
                answer = json.loads(line)
                draft = answer["draft_id"]
            except (json.JSONDecodeError, KeyError, TypeError):
                raise ValueError(f"{where}: not a JSON object with a draft_id") from None
            draft = str(draft)
            if draft in seen:
                raise ValueError(f"{where}: a second answer for draft {draft}")
            seen.add(draft)
            i = at.get(draft)
            if i is None:
                if strict:
                    raise ValueError(f"{where}: no row has draft_id {draft!r}")
                continue
            key = {"win_rate", "shift"} & set(answer)
            if len(key) != 1 or "pick" not in answer:
                raise ValueError(f"{where}: an answer has draft_id, pick, and either win_rate or shift")
            keys |= key
            options = np.flatnonzero(rows.copies[i])
            pack = [rows.cards[c] for c in rows.pack[i, options]]
            win[i, options] = _numbers(answer, *key, pack, where)
            pick[i, options] = _numbers(answer, "pick", pack, where)
    if missing := len(at.keys() - seen):
        raise ValueError(f"{path.name}: {missing:,} of {len(rows):,} rows have no answer")
    if len(keys) > 1:
        raise ValueError(f"{path.name}: use win_rate or shift in every answer, not both")
    return Answers(win, keys == {"win_rate"}, pick)
