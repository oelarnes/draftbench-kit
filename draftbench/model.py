"""Recipes: up to three chips with dials, scored with a published fit."""

import json
import tomllib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from draftbench.chips import CHIPS, Cards, size, value_total
from draftbench.rows import PACK_SLOTS, SCORED_SLOTS, Rows

FITS = Path(__file__).parent / "fits"
CURRENT_FIT = "2026-12"
MAX_CHIPS = 3
FULL_DIAL = 5  # the dial at which a chip has its fitted weight
# Pick equity: a first pick is worth 2 points of DEq more than a card that makes no difference, and pick 14 nothing.
FIRST_PICK = 2.0
PICK_EQUITY = np.tile(FIRST_PICK * (1 - np.arange(PACK_SLOTS) / (PACK_SLOTS - 1)) ** 2, 3)


def expected_equity(slot: np.ndarray) -> np.ndarray:
    """Points of pick equity in an average drafter's pool plus pick."""
    return np.cumsum(PICK_EQUITY)[slot]


@dataclass
class Recipe:
    chips: list[dict]  # kind, dial, and source for a tier list
    skill: int = FULL_DIAL
    name: str = ""


def load_recipe(path: Path) -> Recipe:
    d = tomllib.loads(Path(path).read_text())
    chips, skill = d.get("chip", []), d.get("skill", FULL_DIAL)
    if not 1 <= len(chips) <= MAX_CHIPS:
        raise ValueError(f"{path}: a recipe has 1 to {MAX_CHIPS} chips, found {len(chips)}")
    for c in chips:
        kind, dial = c.get("kind"), c.get("dial")
        if kind != "tier" and kind not in CHIPS:
            raise ValueError(f"{path}: unknown chip kind {kind!r}")
        if type(dial) is not int or not -10 <= dial <= 10:
            raise ValueError(f"{path}: dial must be an integer from -10 to 10, found {dial!r}")
        if kind == "tier" and not c.get("source"):
            raise ValueError(f"{path}: a tier list chip needs a source")
    if type(skill) is not int or not 0 <= skill <= 10:
        raise ValueError(f"{path}: skill must be an integer from 0 to 10, found {skill!r}")
    return Recipe(chips, skill, d.get("name", Path(path).stem))


@cache
def load_fit(name: str = CURRENT_FIT) -> dict:
    path = Path(name) if name.endswith(".json") else FITS / f"{name}.json"
    return json.loads(path.read_text())


def equity_line(cards: Cards, value: np.ndarray) -> tuple[float, float]:
    """A tier list's grade for a card worth no pick equity, and its letter steps per point, from the average grade taken
    at each pick. The last pick of a pack is left out, since nobody chooses it."""
    counts = cards.picks * ~cards.basic
    n = counts.sum(axis=1)
    use = (n > 0) & (np.arange(len(n)) % PACK_SLOTS < PACK_SLOTS - 1)
    average = counts[use] @ value / n[use]
    zero, per_point = np.linalg.lstsq(np.column_stack([np.ones(use.sum()), PICK_EQUITY[use]]), average)[0]
    return float(zero), float(per_point)


@dataclass
class Model:
    """A recipe on one set. `lists` holds the grades behind its tier list chips, by source."""

    recipe: Recipe
    cards: Cards
    fit: dict = field(default_factory=load_fit)
    lists: dict[str, dict[str, int]] = field(default_factory=dict)

    def totals(self, rows: Rows) -> np.ndarray:
        """The recipe's shift to the win rate logit for each card in the pack, drafts × options."""
        return sum(c["dial"] / FULL_DIAL * self.chip(c, rows) for c in self.recipe.chips)

    def chip(self, c: dict, rows: Rows) -> np.ndarray:
        """One chip's shift at its fitted weight."""
        p = self.fit["chips"][c["kind"]]
        if c["kind"] == "tier":
            value = self.cards.centered(self.lists[c["source"]])
            zero, per_point = equity_line(self.cards, value)
            return p["weight"] * on_curve(rows, value_total(rows, value), zero, per_point)
        total = CHIPS[c["kind"]].total(rows, self.cards)
        if "expected" in p:
            expected = dict(zip(SCORED_SLOTS, p["expected"]))
            return p["weight"] * (total - np.array([expected[s] for s in rows.slot])[:, None])
        return p["weight"] * on_curve(rows, total, p["zero"], p["per_point"])

    def shift(self, rows: Rows, base: np.ndarray) -> np.ndarray:
        """The change to each row's baseline logit, for the card taken and the recipe's skill dial."""
        return rows.at_taken(self.totals(rows)) + (self.recipe.skill / FULL_DIAL - 1) * (base - base.mean())

    def pick_logits(self, rows: Rows) -> np.ndarray:
        return self.fit["pick_scale"] * self.totals(rows)


def on_curve(rows: Rows, total: np.ndarray, zero: float, per_point: float) -> np.ndarray:
    """A quality total less what an average drafter has by this pick."""
    return total - zero * size(rows) - per_point * expected_equity(rows.slot)[:, None]
