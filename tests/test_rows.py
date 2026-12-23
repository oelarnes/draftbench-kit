import datetime as dt

from draftbench.rows import SCORED_SLOTS, slot_of


def test_one_row_per_draft_at_its_slot(data):
    r = data.rows
    assert r.df["draft_id"].n_unique() == len(r)
    assert list(r.slot) == [slot_of(d) for d in r.df["draft_id"]]
    assert set(r.slot) == set(SCORED_SLOTS)


def test_pool_and_pack_match_the_slot(data):
    r = data.rows
    in_pack, pick = r.slot // 14, r.slot % 14
    assert (r.pool.sum(axis=1) == 8 * in_pack + pick).all()
    assert (r.copies.sum(axis=1) == 14 - pick).all()
    assert (r.at_taken(r.copies) > 0).all()


def test_picks_count_every_pick(data):
    assert data.picks.sum() == 600 * 16


def test_since(data):
    late = data.rows.since(dt.date(2026, 1, 15))
    assert 0 < len(late) < len(data.rows)
    assert late.df["draft_time"].dt.date().min() >= dt.date(2026, 1, 15)
