import numpy as np
import pytest

from draftbench.baseline import pick_baseline, skill_start
from draftbench.chips import CHIPS
from draftbench.model import PICK_EQUITY, Model, Recipe, expected_equity, load_fit, load_recipe
from draftbench.protocol import Answers
from draftbench.score import par, score, score_answers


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
    s = score(Model(recipe(deq=0), cards), data.rows)
    assert s["gain"] == s["pick"] == 0


def test_a_recipe_scores_like_the_same_pretrained_model(data, cards):
    """Both get their skill levels fitted, and a win rate level of their own is worth nothing."""
    rows, m = data.rows, Model(recipe(deq=5, colors=2), cards)
    shifts = m.totals(rows)
    answers = Answers(shifts + 0.3, False, m.pick_logits(rows) + pick_baseline(rows))
    assert score_answers(answers, rows) == pytest.approx(score(m, rows))


def test_par_ignores_skill_levels(data):
    rows = data.rows
    start = skill_start(rows)
    rank = (rows.df["rank"] == "mythic").to_numpy()
    assert par(rows, start + 0.3 * rank) == pytest.approx(par(rows, start), rel=0.02)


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
