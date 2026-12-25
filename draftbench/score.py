"""Scores on the scale of the Draft Bench boards."""

import numpy as np
from scipy.special import logsumexp

from draftbench.baseline import fit_effects, level_columns, pick_baseline, record_loglik, skill_levels, skill_start
from draftbench.model import Model
from draftbench.protocol import Answers
from draftbench.rows import Rows

PAR_SCORE = 90
# Prior sd of a card's effect on the win rate logit. It only keeps rare cards stable.
CARD_SD = 0.2


def gain(rows: Rows, eta: np.ndarray, base: np.ndarray) -> float:
    """Average log likelihood per draft gained over the baseline."""
    w, l = rows.record
    return float((record_loglik(eta, w, l) - record_loglik(base, w, l)).mean())


def par(rows: Rows, start: np.ndarray) -> float:
    """The gain of the best card values fitted in hindsight on these rows, less what they gain by overfitting. Skill
    levels are fitted with them, as they are for every entry."""
    x = rows.pool.astype(float)
    x[np.arange(len(x)), rows.at_taken(rows.pack)] += 1
    for s in np.unique(rows.slot):
        at = rows.slot == s
        x[at] -= x[at].mean(axis=0)
    x = x[:, np.abs(x).sum(axis=0) > 0]
    levels, precision = level_columns(rows)
    base, base_effects = fit_effects(levels, *rows.record, start, precision)
    both = np.hstack([x, levels.toarray()])
    eta, effects = fit_effects(
        both, *rows.record, start, np.concatenate([np.full(x.shape[1], 1 / CARD_SD**2), precision])
    )
    return gain(rows, eta, base) - (effects - base_effects) / (2 * len(rows))


def pick_loglik(rows: Rows, logits: np.ndarray) -> np.ndarray:
    """Log probability of each card taken, with every distinct card weighted by its copies in the pack."""
    z = np.where(rows.copies > 0, logits + np.log(np.maximum(rows.copies, 1)), -np.inf)
    return rows.at_taken(z) - logsumexp(z, axis=1)


def pick_share(rows: Rows, logits: np.ndarray) -> float:
    """The share of the uncertainty in a uniform pick that the logits remove, 0 to 100."""
    share = 1 - pick_loglik(rows, logits).mean() / pick_loglik(rows, pick_baseline(rows)).mean()
    return float(100 * np.clip(share, 0, 1))


def pick_score(rows: Rows, logits: np.ndarray) -> float:
    return pick_share(rows, logits + pick_baseline(rows))


def _scores(rows: Rows, start: np.ndarray, eta: np.ndarray, pick: float) -> dict:
    """An entry's scores from its win rate logits. Its skill levels are fitted to the rows, as the baseline's are."""
    g, board_par = gain(rows, skill_levels(rows, eta), skill_levels(rows, start)), par(rows, start)
    return {
        "drafts": len(rows),
        "gain": 1000 * g,
        "par": 1000 * board_par,
        "result": PAR_SCORE * max(g, 0.0) / board_par,
        "pick": pick,
    }


def score(model: Model, rows: Rows) -> dict:
    start = skill_start(rows)
    return _scores(rows, start, start + model.shift(rows), pick_score(rows, model.pick_logits(rows)))


def score_answers(answers: Answers, rows: Rows) -> dict:
    start = skill_start(rows)
    return _scores(rows, start, answers.logit(rows, start), pick_share(rows, answers.pick))
