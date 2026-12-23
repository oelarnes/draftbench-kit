import json

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from draftbench import fit as fitting
from draftbench.baseline import baseline, fit_records
from draftbench.chips import CHIPS
from draftbench.model import load_fit
from draftbench.rows import Rows


def test_fit_records_recovers_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40000, 2)) * [1, 0.01]
    offset = rng.normal(size=40000) * 0.2
    wins = rng.binomial(6, expit(offset + x @ [0.3, -20])).astype(float)
    assert fit_records(x, wins, 6 - wins, offset) == pytest.approx([0.3, -20], rel=0.05)


def test_fit_writes_a_usable_fit(data, cards, tmp_path):
    result = fitting.fit([fitting.TrainingSet("TST", "2026-01-10", data.rows, cards)], "mine")
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(result))
    assert set(load_fit(str(path))["chips"]) == {*CHIPS, "tier"}


def test_second_chips_change_the_target_share(data, cards):
    z = {k: c.total(data.rows, cards) for k, c in CHIPS.items()}
    w = fitting.size_chip([(data.rows, z)], "colors")
    changed = np.mean([fitting.picks_changed(data.rows, z[m], w * z["colors"]) for m in fitting.SIZING_CHIPS])
    assert changed == pytest.approx(fitting.TARGET_CHANGE, abs=0.02)


def test_quality_fit_finds_a_planted_effect(data, cards):
    rng = np.random.default_rng(3)
    # Many copies of the same drafts, with records that depend on the DEq of the pool plus pick.
    i = np.repeat(np.arange(len(data.rows)), 60)
    r = data.rows
    big = Rows(r.df[i], r.cards, r.pool[i], r.pack[i], r.copies[i], r.taken[i])
    x = big.at_taken(CHIPS["deq"].total(big, cards))
    wins = rng.binomial(6, expit(baseline(big) + 5 * x))
    df = big.df.with_columns(event_match_wins=pl.Series(wins), event_match_losses=pl.Series(6 - wins))
    big = Rows(df, big.cards, big.pool, big.pack, big.copies, big.taken)
    s = fitting.TrainingSet("TST", "", big, cards)
    assert fitting.fit_quality([s], [baseline(big)], "deq")["weight"] == pytest.approx(5, rel=0.15)
