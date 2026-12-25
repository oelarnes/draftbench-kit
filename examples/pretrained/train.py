"""Trains the example bot: python train.py SOS MSH FRA"""

import json
import sys
from pathlib import Path

import numpy as np
from bot import on_color, set_features
from scipy.optimize import minimize
from scipy.special import softmax

from draftbench import rows
from draftbench.baseline import baseline, fit_records
from draftbench.protocol import card_table

PICK_SAMPLE = 10000  # drafts per set


def fit_pick(sets: list[tuple[np.ndarray, rows.Rows]]) -> np.ndarray:
    """Weights that make the cards taken most likely."""

    def loss(b):
        total, grad = 0.0, np.zeros(len(b))
        for x, r in sets:
            with np.errstate(divide="ignore"):
                p = softmax(x @ b + np.log(r.copies), axis=1)
            taken = np.take_along_axis(x, r.taken[:, None, None], axis=1)[:, 0]
            total -= np.log(r.at_taken(p)).sum()
            grad -= (taken - (p[:, :, None] * x).sum(axis=1)).sum(axis=0)
        return total, grad

    return minimize(loss, np.zeros(sets[0][0].shape[2]), jac=True, method="L-BFGS-B").x


def main(sets: list[str]) -> None:
    win_x, wins, losses, bases, slots, pick_sets = [], [], [], [], [], []
    for s in sets:
        r = rows.load(s).rows
        cards = {c["name"]: c for c in card_table(s, r.cards)}
        features = set_features(cards)
        f = np.array([features[n] for n in r.cards])
        win_x.append(r.pool @ f + f[r.at_taken(r.pack)])
        w, l = r.record
        wins.append(w), losses.append(l), bases.append(baseline(r)), slots.append(r.slot)

        r = r.where(np.random.default_rng(0).permutation(len(r)) < PICK_SAMPLE)
        color = np.zeros(r.pack.shape)
        for i in range(len(r)):
            pool = {r.cards[c]: int(r.pool[i, c]) for c in np.flatnonzero(r.pool[i])}
            for j in np.flatnonzero(r.copies[i]):
                color[i, j] = on_color(cards[r.cards[r.pack[i, j]]], pool, cards)
        pick_sets.append((np.dstack([f[r.pack], color]), r))
        print(s, "loaded")

    x, slot = np.concatenate(win_x), np.concatenate(slots)
    average = {s: x[slot == s].mean(axis=0) for s in np.unique(slot)}
    centered = x - np.array([average[s] for s in slot])
    win = fit_records(centered, np.concatenate(wins), np.concatenate(losses), np.concatenate(bases), ridge=10.0)
    model = {
        "trained_on": sets,
        "win": win.round(5).tolist(),
        "expected": {str(s): round(float(a @ win), 5) for s, a in average.items()},
        "pick": fit_pick(pick_sets).round(4).tolist(),
    }
    out = Path(__file__).parent / "model" / "model.json"
    out.write_text(json.dumps(model, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
