import numpy as np
import pytest

from draftbench.baseline import baseline
from draftbench.chips import CHIPS
from draftbench.model import PICK_EQUITY, Model, Recipe, expected_equity, load_fit, load_recipe
from draftbench.score import gain, score


def recipe(**dials) -> Recipe:
    return Recipe([{"kind": k, "dial": d} for k, d in dials.items()])


def test_pick_equity_curve():
    assert PICK_EQUITY[0] == PICK_EQUITY[14] == 2
    assert PICK_EQUITY[13] == 0
    assert expected_equity(np.array([1]))[0] == pytest.approx(2 + 2 * (12 / 13) ** 2)


def test_published_fit_covers_every_chip():
    assert set(load_fit()["chips"]) == {*CHIPS, "tier"}


def test_dials_scale_and_add(data, cards):
    one, two = Model(recipe(deq=5), cards), Model(recipe(colors=5), cards)
    both = Model(recipe(deq=10, colors=-5), cards)
    assert np.allclose(both.totals(data.rows), 2 * one.totals(data.rows) - two.totals(data.rows))


def test_empty_dials_are_the_baseline(data, cards):
    m, base = Model(recipe(deq=0), cards), baseline(data.rows)
    assert gain(data.rows, base, m.shift(data.rows, base)) == 0
    s = score(m, data.rows)
    assert s["result"] == s["pick"] == 0


def test_tier_list_chip(data, cards):
    grades = {n: 3 * i % 13 for i, n in enumerate(cards.names)}
    m = Model(Recipe([{"kind": "tier", "source": "mine", "dial": 5}]), cards, lists={"mine": grades})
    assert np.isfinite(m.totals(data.rows)).all()


@pytest.mark.parametrize(
    "text",
    [
        "",
        '[[chip]]\nkind = "nope"\ndial = 5',
        '[[chip]]\nkind = "deq"\ndial = 11',
        '[[chip]]\nkind = "deq"\ndial = 2.5',
        '[[chip]]\nkind = "tier"\ndial = 5',
        'skill = 11\n[[chip]]\nkind = "deq"\ndial = 5',
        '[[chip]]\nkind = "deq"\ndial = 5\n' * 4,
    ],
)
def test_bad_recipes(tmp_path, text):
    path = tmp_path / "r.toml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_recipe(path)


def test_examples_load(request):
    for path in (request.config.rootpath / "examples").glob("*.toml"):
        assert load_recipe(path).chips
