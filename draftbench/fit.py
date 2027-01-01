"""Fits every chip's weight on the sets you have sheets for.

1. Each quality chip is fitted alone to match records: a weight, a zero (its value for a card worth no pick equity) and
   its units per point of pick equity.
2. Each other chip is centered on its average at each scored pick, then sized so that adding it at dial 5 to a quality
   chip at dial 5 changes TARGET_CHANGE of the picks, times any EMPHASIS.
3. One pick scale turns every chip's shift into a pick logit.
4. The SUPPORT chips are turned down. Steps 2 and 3 use their fitted weights.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from draftbench.baseline import baseline, fit_records
from draftbench.chips import CHIPS, Cards, size
from draftbench.model import expected_equity, on_curve
from draftbench.rows import SCORED_SLOTS, Rows
from draftbench.score import pick_score

# What adding a second quality chip at its own fit changes, on average.
TARGET_CHANGE = 0.25
# Times that size, for chips meant to have a bigger say.
EMPHASIS = {"arch": 2.5}
# A share of the fitted weight, for quality chips that work best behind another one.
SUPPORT = {"pe": 0.6}
SIZING_CHIPS = ["deq", "gih", "gp", "oh", "npr", "pe"]
SAMPLE = 12000  # drafts per set for sizing and the pick scale
# Logit per letter step, from published tier lists for the nine training sets.
TIER_WEIGHT = 0.014


@dataclass
class TrainingSet:
    set_code: str
    sheet_date: str
    rows: Rows
    cards: Cards


def fit_quality(sets: list[TrainingSet], bases: list[np.ndarray], chip: str) -> dict:
    x = []
    for s in sets:
        total, n = CHIPS[chip].total(s.rows, s.cards), size(s.rows)
        x.append(np.column_stack([s.rows.at_taken(total), s.rows.at_taken(n), expected_equity(s.rows.slot)]))
    w, l = (np.concatenate(r) for r in zip(*(s.rows.record for s in sets)))
    weight, per_card, per_equity = fit_records(np.concatenate(x), w, l, np.concatenate(bases)).tolist()
    return {"weight": weight, "zero": -per_card / weight, "per_point": -per_equity / weight}


def expected_totals(sets: list[TrainingSet], chip: str) -> list[float]:
    """The average total at each scored slot, every set counting the same."""
    by_set = np.full((len(sets), len(SCORED_SLOTS)), np.nan)
    for i, s in enumerate(sets):
        total = s.rows.at_taken(CHIPS[chip].total(s.rows, s.cards))
        for j, slot in enumerate(SCORED_SLOTS):
            if (at := s.rows.slot == slot).any():
                by_set[i, j] = total[at].mean()
    if np.isnan(by_set).all(axis=0).any():
        raise ValueError("no training set has drafts at every scored pick")
    return np.nanmean(by_set, axis=0).tolist()


def picks_changed(rows: Rows, main: np.ndarray, second: np.ndarray) -> float:
    """The share of picks after P1p1 whose best card changes when the second chip is added."""
    option = (rows.copies > 0) & ~rows.basic[rows.pack]
    best = [np.where(option, z, -np.inf).argmax(axis=1) for z in (main, main + second)]
    return float((best[0] != best[1])[rows.slot > 0].mean())


def size_chip(samples: list[tuple[Rows, dict[str, np.ndarray]]], chip: str) -> float:
    lo, hi = 1e-4, 1e4
    for _ in range(30):
        mid = float(np.sqrt(lo * hi))
        changed = np.mean([picks_changed(rows, z[m], mid * z[chip]) for rows, z in samples for m in SIZING_CHIPS])
        lo, hi = (mid, hi) if changed < TARGET_CHANGE else (lo, mid)
        if hi / lo < 1.001:
            break
    return float(np.sqrt(lo * hi))


def fit(sets: list[TrainingSet], name: str, log=lambda line: None) -> dict:
    bases = [baseline(s.rows) for s in sets]
    chips = {}
    for k, chip in CHIPS.items():
        if chip.quality:
            chips[k] = fit_quality(sets, bases, k)
            log(f"{k}: {chips[k]}")

    samples = []
    rng = np.random.default_rng(0)
    for s in sets:
        mask = np.zeros(len(s.rows), bool)
        mask[rng.permutation(len(s.rows))[:SAMPLE]] = True
        rows = s.rows.where(mask)
        z = {k: c.total(rows, s.cards) for k, c in CHIPS.items()}
        for k, p in chips.items():
            z[k] = p["weight"] * on_curve(rows, z[k], p["zero"], p["per_point"])
        samples.append((rows, z))
    for k, chip in CHIPS.items():
        if not chip.quality:
            chips[k] = {"weight": EMPHASIS.get(k, 1) * size_chip(samples, k), "expected": expected_totals(sets, k)}
            log(f"{k}: {chips[k]['weight']:.4g}")

    def lost(scale: float) -> float:
        return -np.mean([pick_score(rows, scale * z[m]) for rows, z in samples for m in SIZING_CHIPS])

    pick_scale = float(minimize_scalar(lost, bounds=(1, 200), method="bounded").x)
    log(f"pick scale: {pick_scale:.4g}")
    for k, share in SUPPORT.items():
        chips[k]["weight"] *= share
    chips["tier"] = {"weight": TIER_WEIGHT}
    trained_on = {s.set_code: {"sheet": s.sheet_date, "drafts": len(s.rows)} for s in sets}
    return rounded({"name": name, "sets": trained_on, "pick_scale": pick_scale, "chips": chips})


def rounded(x):
    """Four significant digits, so the published numbers are the ones used."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.4g}") if isinstance(x, float) else x
