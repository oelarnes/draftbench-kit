import numpy as np
import pytest

from draftbench.chips import CHIPS, line_up, pips


def test_hybrid_pips_split():
    assert pips("{1}{R}{R}").tolist() == [0, 0, 0, 2, 0]
    assert pips("{W/G}").tolist() == [0.5, 0, 0, 0, 0.5]
    assert pips(None).sum() == pips("{2}").sum() == 0


@pytest.mark.parametrize("chip", CHIPS)
def test_total_is_finite_for_every_option(data, cards, chip):
    total = CHIPS[chip].total(data.rows, cards)
    assert total.shape == data.rows.pack.shape
    assert np.isfinite(total).all()


def test_values_center_on_the_cards_held(cards):
    assert abs((cards.held * cards.values["deq"]).sum()) < 1e-6
    assert (cards.values["deq"][cards.basic] == 0).all()


def test_double_faced_names_match_on_the_front(cards):
    assert cards.values["deq"][cards.names.index("White Two")] != 0


def test_missing_stat_is_average(data, sheet):
    held = {n: dict(c) for n, c in sheet.cards.items()}
    held["Relic"]["gih_wr"] = None
    c = line_up(type(sheet)(sheet.set_code, sheet.date, held), data)
    assert c.values["gih"][c.names.index("Relic")] == 0


def test_agreement_prefers_the_pools_colors_and_archetype(data, cards):
    r = data.rows.where(data.rows.slot == 3)
    red, green = cards.names.index("Red Two"), cards.names.index("Green One")
    r.pool[:] = 0
    r.pool[:, [cards.names.index("Red One"), cards.names.index("Black One")]] = 2
    r.pack[:, :2] = [red, green]
    for chip in ("colors", "arch"):
        total = CHIPS[chip].total(r, cards)
        assert (total[:, 0] > total[:, 1]).all()
