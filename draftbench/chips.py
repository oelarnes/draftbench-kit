"""The chips. Each one gives a total for the pool plus a card, for every card in the pack.

A chip's total at the card taken predicts the drafter's record; its totals across the pack predict the pick. To add a
chip, write a function from (rows, cards) to a drafts × options array and put it in CHIPS.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.special import logit

from draftbench.rows import BASIC_LANDS, DraftData, Rows
from draftbench.sheets import Sheet, front_face

COLORS = "WUBRG"
# Colorless pips added to every pool, so a color lean builds up over the first few picks.
COLOR_PRIOR_PIPS = 5
# Cards with the field's archetype mix added to every pool, for the same reason.
ARCH_PRIOR_CARDS = 3
# Games at a card's overall GP WR added to its record outside the archetypes with a reported win rate.
LEFTOVER_PRIOR_GAMES = 100


@dataclass
class Cards:
    """A sheet lined up with the draft file's cards. Values are relative to the average card in the scored pools and
    picks; basic lands and cards without a value sit at that average, 0."""

    names: list[str]
    basic: np.ndarray
    values: dict[str, np.ndarray]  # chip → value per card
    pips: np.ndarray  # cards × colors
    lean: np.ndarray  # cards × archetypes: the card's share of decks in each, minus the field's
    arch_wr: np.ndarray  # cards × archetypes: GP WR logit in each, minus the card's own
    held: np.ndarray  # copies of each card in the scored pools and picks
    picks: np.ndarray  # slots × cards: times taken

    def centered(self, value: dict[str, float]) -> np.ndarray:
        by_face = {front_face(n): v for n, v in value.items()}
        x = np.array([by_face.get(front_face(c), np.nan) for c in self.names], dtype=float)
        x[self.basic] = np.nan
        known = ~np.isnan(x)
        return np.where(known, x - np.average(x[known], weights=self.held[known]), 0.0)


def pips(cost: str | None) -> np.ndarray:
    """Colored mana symbols in a front-face cost; a hybrid symbol splits evenly among its colors."""
    out = np.zeros(5)
    for symbol in re.findall(r"\{([^}]+)\}", (cost or "").split("//")[0]):
        colors = [k for k in symbol.split("/") if k in COLORS]
        for k in colors:
            out[COLORS.index(k)] += 1 / len(colors)
    return out


# chip: (sheet column, whether it enters as a logit)
STATS = {
    "deq": ("deq", False),
    "gih": ("gih_wr", True),
    "gp": ("gp_wr", True),
    "oh": ("oh_wr", True),
    "npr": ("npr", False),
    "pe": ("pick_equity", False),
    "iwd": ("iwd", False),
    "deck": ("deck", False),
}


def line_up(sheet: Sheet, data: DraftData) -> Cards:
    names = data.rows.cards
    by_face = {front_face(n): c for n, c in sheet.cards.items()}
    stats = [{} if n in BASIC_LANDS else by_face.get(front_face(n), {}) for n in names]
    archetypes = sorted({a for s in stats for a in s.get("archetypes", {})})
    decks = np.zeros((len(names), len(archetypes)))
    arch_wr = np.zeros_like(decks)
    for i, s in enumerate(stats):
        records = s.get("archetypes", {})
        decks[i] = [records.get(a, [0, None])[0] for a in archetypes]
        if s.get("gp_wr") is None:
            continue
        wins = np.array([np.nan if (w := records.get(a, [0, None])[1]) is None else w for a in archetypes], dtype=float)
        reported = ~np.isnan(wins)
        games = max(s["gp"] - decks[i, reported].sum(), 0) + LEFTOVER_PRIOR_GAMES
        won = max(s["gp_wr"] * s["gp"] - wins[reported].sum(), 0) + LEFTOVER_PRIOR_GAMES * s["gp_wr"]
        wr = np.full(len(archetypes), won / games)
        wr[reported] = wins[reported] / decks[i, reported]
        arch_wr[i] = logit(wr) - logit(s["gp_wr"])
    total = decks.sum(axis=1, keepdims=True)
    lean = np.where(total > 0, decks / np.maximum(total, 1) - decks.sum(axis=0) / max(decks.sum(), 1), 0.0)

    basic = np.array([n in BASIC_LANDS for n in names])
    costs = np.array([pips(s.get("mana_cost")) for s in stats])
    held = data.rows.pool.sum(axis=0) + np.bincount(data.rows.at_taken(data.rows.pack), minlength=len(names))
    cards = Cards(names, basic, {}, costs, lean, arch_wr, held, data.picks)
    for chip, (column, is_rate) in STATS.items():
        known = {n: s[column] for n, s in zip(names, stats) if s.get(column) is not None}
        cards.values[chip] = cards.centered({n: logit(v) if is_rate else v for n, v in known.items()})
    return cards


def value_total(rows: Rows, value: np.ndarray) -> np.ndarray:
    return (rows.pool @ value)[:, None] + value[rows.pack]


def size(rows: Rows) -> np.ndarray:
    """Cards in the pool plus the pick, without basic lands."""
    return value_total(rows, (~rows.basic).astype(float))


def colors(rows: Rows, cards: Cards) -> np.ndarray:
    """How far the mana symbols concentrate in few colors: each color's pips times its share of them above a fifth."""
    m = (rows.pool @ cards.pips)[:, None, :] + cards.pips[rows.pack]
    total = m.sum(axis=2)
    return ((m**2).sum(axis=2) - total**2 / len(COLORS)) / (total + COLOR_PRIOR_PIPS)


def arch(rows: Rows, cards: Cards) -> np.ndarray:
    """How far the cards agree on archetypes: each card's lean from the field against the lean of them all."""
    lean = (rows.pool @ cards.lean)[:, None, :] + cards.lean[rows.pack]
    n = rows.pool.sum(axis=1)[:, None] + 1
    return (lean**2).sum(axis=2) / (n + ARCH_PRIOR_CARDS)


def in_arch(rows: Rows, cards: Cards) -> np.ndarray:
    """GP WR, with each card's win rate shifted toward its win rates in the archetypes the cards lean to."""
    lean = (rows.pool @ cards.lean)[:, None, :] + cards.lean[rows.pack]
    wr = (rows.pool @ cards.arch_wr)[:, None, :] + cards.arch_wr[rows.pack]
    n = rows.pool.sum(axis=1)[:, None] + 1
    return value_total(rows, cards.values["gp"]) + (lean * wr).sum(axis=2) / (n + ARCH_PRIOR_CARDS)


@dataclass(frozen=True)
class Chip:
    label: str
    total: Callable[[Rows, Cards], np.ndarray]
    # A quality chip rates cards and is fitted on its own. The others adjust a quality chip and are sized to it.
    quality: bool = field(default=False)


def _stat(chip: str) -> Callable[[Rows, Cards], np.ndarray]:
    return lambda rows, cards: value_total(rows, cards.values[chip])


CHIPS = {
    "deq": Chip("DEq", _stat("deq"), quality=True),
    "gih": Chip("GIH WR", _stat("gih"), quality=True),
    "gp": Chip("GP WR", _stat("gp"), quality=True),
    "oh": Chip("OH WR", _stat("oh"), quality=True),
    "npr": Chip("NPR", _stat("npr"), quality=True),
    "pe": Chip("Pick equity", _stat("pe"), quality=True),
    "inar": Chip("GP WR in the pool's archetypes", in_arch, quality=True),
    "iwd": Chip("IWD", _stat("iwd")),
    "deck": Chip("Strength of the decks that play the card", _stat("deck")),
    "colors": Chip("Color agreement", colors),
    "arch": Chip("Archetype agreement", arch),
}
