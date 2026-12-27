import json
from collections import Counter

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from draftbench import protocol
from draftbench.baseline import baseline, skill_start
from draftbench.rows import RECORD
from draftbench.score import score_answers


def answers(rows, key="shift", win=0.0, pick=0.0) -> list[dict]:
    return [
        {"draft_id": r["draft_id"], key: dict.fromkeys(r["pack"], win), "pick": dict.fromkeys(r["pack"], pick)}
        for r in protocol.protocol_rows(rows, [])
    ]


def read(tmp_path, rows, items, **kwargs):
    protocol.write_lines(items, tmp_path / "answers.jsonl")
    return protocol.read_answers(tmp_path / "answers.jsonl", rows, **kwargs)


def test_rows_leave_out_the_record_and_the_scored_pick(data, history):
    rows = list(protocol.protocol_rows(data.rows, history))
    assert len(rows) == len(data.rows)
    assert not {*RECORD, "pick", "pick_maindeck_rate"} & rows[0].keys()
    for r in rows:
        assert sum(r["pool"].values()) == 8 * r["pack_number"] + r["pick_number"]
        assert sum(r["pack"].values()) == 14 - r["pick_number"]


def test_history_is_every_earlier_pick(data, history):
    for r in protocol.protocol_rows(data.rows, history):
        at = [(h["pack_number"], h["pick_number"]) for h in r["history"]]
        packs = [(p, k) for p in range(2) for k in range(8)]
        assert at == [x for x in packs if x < (r["pack_number"], r["pick_number"])]
        assert Counter(h["pick"] for h in r["history"]) == r["pool"]
        assert all(h["pick"] in h["pack"] and sum(h["pack"].values()) == 14 - h["pick_number"] for h in r["history"])


def test_from_wide_matches_scored_rows(data, history, draft_path):
    scored = {r["draft_id"]: r for r in protocol.protocol_rows(data.rows, history)}
    wide = pl.read_parquet(draft_path).filter(pl.col("draft_id").is_in(list(scored)[:20]))
    for (draft_id,), picks in wide.group_by("draft_id"):
        r = scored[draft_id]
        upto = [
            p for p in picks.to_dicts() if (p["pack_number"], p["pick_number"]) <= (r["pack_number"], r["pick_number"])
        ]
        got = protocol.from_wide(upto)
        assert got | {"user_game_win_rate_bucket": r["user_game_win_rate_bucket"]} == r


def test_answers_line_up_with_rows(tmp_path, data):
    items = answers(data.rows)
    for n, a in enumerate(items):
        a["shift"] = {c: 0.001 * n + 0.01 * data.rows.cards.index(c) for c in a["shift"]}
    got = read(tmp_path, data.rows, items[::-1])
    names = data.rows.at_taken(data.rows.pack)
    assert np.allclose(got.logit(data.rows, np.zeros(len(names))), 0.001 * np.arange(len(names)) + 0.01 * names)


def test_saying_nothing_about_the_cards_scores_zero(tmp_path, data):
    for win in (0.0, 0.3):
        s = score_answers(read(tmp_path, data.rows, answers(data.rows, win=win)), data.rows)
        assert s["gain"] == pytest.approx(0, abs=1e-6)


def test_win_rates_score_like_shifts(tmp_path, data):
    """The overall level and any effect of rank are fitted, so a win rate needs neither."""
    start = skill_start(data.rows)
    mythic = (data.rows.df["rank"] == "mythic").to_numpy()
    items = answers(data.rows)
    rng = np.random.default_rng(0)
    for a, s, m in zip(items, start, mythic):
        a["shift"] = {c: rng.normal(0, 0.1) for c in a["shift"]}
        a["rate"] = {c: float(expit(s + x + 0.2 + 0.1 * m)) for c, x in a["shift"].items()}
    shifts = score_answers(read(tmp_path, data.rows, items), data.rows)
    for a in items:
        del a["shift"]
        a["win_rate"] = a.pop("rate")
    rates = score_answers(read(tmp_path, data.rows, items), data.rows)
    assert rates["gain"] == pytest.approx(shifts["gain"], abs=0.5)


def test_unknown_skill_and_rank_are_levels(data):
    r = data.rows
    df = r.df.with_columns(pl.lit(None, pl.String).alias("rank"), user_game_win_rate_bucket=pl.lit(None, pl.Float64))
    unknown = type(r)(df, r.cards, r.pool, r.pack, r.copies, r.taken)
    assert np.isfinite(baseline(unknown)).all()
    assert '"rank": null' in json.dumps(next(protocol.protocol_rows(unknown, [])))


def _drop_card(a):
    a["pick"].popitem()


def _set_one(a, value):
    a["pick"][next(iter(a["pick"]))] = value


@pytest.mark.parametrize(
    "spoil",
    [
        lambda items: items.pop(),
        lambda items: items.append(items[0]),
        lambda items: items[0].update(draft_id="nope"),
        lambda items: items[0].pop("draft_id"),
        lambda items: items[0].pop("pick"),
        lambda items: items[0].pop("shift"),
        lambda items: items[0].update(shift=0.1),
        lambda items: items[0].update(win_rate=items[0].pop("shift")),
        lambda items: _drop_card(items[0]),
        lambda items: _set_one(items[0], "high"),
        lambda items: _set_one(items[0], 1e300),
        lambda items: _set_one(items[0], 10**400),
    ],
)
def test_bad_answers(tmp_path, data, spoil):
    items = answers(data.rows)
    spoil(items)
    with pytest.raises(ValueError, match=r"answers\.jsonl"):
        read(tmp_path, data.rows, items)


def test_nan_is_refused(tmp_path, data):
    path = tmp_path / "answers.jsonl"
    protocol.write_lines(answers(data.rows, win=0.25), path)
    path.write_text(path.read_text().replace("0.25", "NaN"))
    with pytest.raises(ValueError, match="isn't a number"):
        protocol.read_answers(path, data.rows)


def test_answers_to_other_rows_are_ignored_unless_strict(tmp_path, data):
    some = data.rows.where(np.arange(len(data.rows)) < 100)
    assert len(read(tmp_path, some, answers(data.rows), strict=False).pick) == 100
    with pytest.raises(ValueError, match="no row"):
        read(tmp_path, some, answers(data.rows))
