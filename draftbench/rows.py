"""Scored rows from 17lands' public draft data: one pick per draft, with the pool and pack it was made from."""

import datetime as dt
import hashlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl

from draftbench.skill import calibrate, debiased_skill

BASIC_LANDS = ["Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"]
# Slots are numbered 14 to a pack in every set, so pick 1 of pack 2 is slot 14 even where packs hold 13 cards.
PACK_SLOTS = 14
# The picks scored: P1p1 to P1p8 and P2p1 to P2p4.
SCORED_SLOTS = [*range(8), *range(14, 18)]
SEED = "draftbench-kit"
SKILL = ["user_n_games_bucket", "user_game_win_rate_bucket"]
RECORD = ["event_match_wins", "event_match_losses"]


@dataclass
class Rows:
    df: pl.DataFrame  # one row per draft: draft_id, draft_time, slot, rank, SKILL, RECORD
    cards: list[str]
    pool: np.ndarray  # drafts × cards: copies in the pool before the pick
    pack: np.ndarray  # drafts × options: the distinct cards in the pack, as positions in `cards`, −1 padded
    copies: np.ndarray  # drafts × options: copies of each in the pack, 0 for padding
    taken: np.ndarray  # the option taken

    def __len__(self) -> int:
        return len(self.taken)

    def where(self, mask: np.ndarray) -> "Rows":
        df = self.df.filter(pl.Series(mask))
        return Rows(df, self.cards, self.pool[mask], self.pack[mask], self.copies[mask], self.taken[mask])

    def since(self, day: dt.date) -> "Rows":
        return self.where((self.df["draft_time"].dt.date() >= day).to_numpy())

    def at_taken(self, x: np.ndarray) -> np.ndarray:
        """The taken card's entry of a drafts × options array."""
        return np.take_along_axis(x, self.taken[:, None], axis=1)[:, 0]

    @property
    def slot(self) -> np.ndarray:
        return self.df["slot"].to_numpy()

    @cached_property
    def basic(self) -> np.ndarray:
        return np.array([c in BASIC_LANDS for c in self.cards])

    @cached_property
    def record(self) -> tuple[np.ndarray, np.ndarray]:
        w, l = (self.df[c].to_numpy().astype(float) for c in RECORD)
        return w, l


@dataclass
class DraftData:
    """A set's public draft file: the scored rows, and how often each card is taken at each slot."""

    set_code: str
    rows: Rows
    picks: np.ndarray  # slots × cards


@dataclass
class EarlierPick:
    """One slot's packs and picks, for the drafts scored at a later slot."""

    slot: int
    at: dict[str, int]  # draft_id → position in the arrays
    pack: np.ndarray  # as in Rows
    copies: np.ndarray
    taken: np.ndarray  # the card taken, as a position in `cards`


def slot_of(draft_id: str, seed: str = SEED) -> int:
    h = hashlib.sha256(f"{seed}:{draft_id}".encode()).digest()
    return SCORED_SLOTS[int.from_bytes(h[:4], "big") % len(SCORED_SLOTS)]


def draft_file(set_code: str) -> Path:
    from spells import cache

    return Path(cache.data_file_path(set_code, "draft", cache.premier_event_type(set_code)))


def _options(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows.pack and Rows.copies from drafts × cards counts."""
    width = int((counts > 0).sum(axis=1).max())
    order = np.argsort(~(counts > 0), axis=1, kind="stable")[:, :width]
    copies = np.take_along_axis(counts, order, axis=1)
    return np.where(copies > 0, order, -1), copies


def load_history(set_code: str, rows: Rows, path: Path | None = None) -> list[EarlierPick]:
    """Every pick made before the scored ones, in draft order. The draft file is missing a few."""
    lf = pl.scan_parquet(path or draft_file(set_code))
    index = {c: i for i, c in enumerate(rows.cards)}
    history = []
    for slot in range(int(rows.slot.max())):
        later = rows.df.lazy().filter(pl.col("slot") > slot).select("draft_id")
        df = (
            lf.filter(pl.col("pack_number") == slot // PACK_SLOTS, pl.col("pick_number") == slot % PACK_SLOTS)
            .select("draft_id", "pick", *[f"pack_card_{c}" for c in rows.cards])
            .join(later, on="draft_id", how="semi")
            .unique("draft_id")
            .collect()
        )
        if len(df):
            pack, copies = _options(df.drop("draft_id", "pick").to_numpy().astype(np.int16))
            at = {d: i for i, d in enumerate(df["draft_id"])}
            history.append(EarlierPick(slot, at, pack, copies, np.array([index[c] for c in df["pick"]])))
    return history


def load(set_code: str, path: Path | None = None, seed: str = SEED) -> DraftData:
    lf = pl.scan_parquet(path or draft_file(set_code)).with_columns(
        slot=pl.col("pack_number").cast(pl.Int32) * PACK_SLOTS + pl.col("pick_number")
    )
    pool_cols = [c for c in lf.collect_schema().names() if c.startswith("pool_")]
    cards = [c.removeprefix("pool_") for c in pool_cols]
    pack_cols = [f"pack_card_{c}" for c in cards]
    index = {c: i for i, c in enumerate(cards)}

    # Some sets have no P1p1 rows, so drafts are listed from all their picks.
    drafts = lf.select("draft_id", *SKILL, *RECORD).unique("draft_id").collect()
    want = drafts.select("draft_id", want=pl.Series([slot_of(d, seed) for d in drafts["draft_id"]], dtype=pl.Int32))
    df = (
        lf.join(want.lazy(), on="draft_id")
        .filter(pl.col("slot") == pl.col("want"))
        .select("draft_id", "draft_time", "slot", "rank", *SKILL, *RECORD, "pick", *pool_cols, *pack_cols)
        .collect()
        .filter(pl.sum_horizontal(RECORD) > 0)
        .sort("draft_id")
        .with_columns(pl.col("draft_time").str.to_datetime("%Y-%m-%d %H:%M:%S"))
    )
    df = debiased_skill(df, calibrate(drafts))
    pool = df.select(pool_cols).to_numpy().astype(np.int16)
    counts = df.select(pack_cols).to_numpy().astype(np.int16)
    pack, copies = _options(counts)
    taken = (pack == np.array([index[p] for p in df["pick"]])[:, None]).argmax(axis=1)

    picks = np.zeros((3 * PACK_SLOTS, len(cards)))
    for slot, card, n in lf.group_by("slot", "pick").len().collect().iter_rows():
        if slot < len(picks):
            picks[slot, index[card]] = n
    return DraftData(set_code, Rows(df.drop("pick", *pool_cols, *pack_cols), cards, pool, pack, copies, taken), picks)
