"""Scores on the scale of the Draft Bench boards."""

import numpy as np
from scipy.special import expit, logsumexp

from draftbench.baseline import baseline, fit_records, pick_baseline, record_loglik, skill_levels, skill_start
from draftbench.model import Model
from draftbench.protocol import Answers
from draftbench.rows import Rows

PAR_SCORE = 90
# Prior sd of a card's effect on the win rate logit. It only keeps rare cards stable.
CARD_SD = 0.2


def par(rows: Rows, base: np.ndarray) -> float:
    """The gain of the best card values fitted in hindsight on these rows, less what they gain by overfitting."""
    w, l = rows.record
    x = rows.pool.astype(float)
    x[np.arange(len(x)), rows.at_taken(rows.pack)] += 1
    for s in np.unique(rows.slot):
        at = rows.slot == s
        x[at] -= x[at].mean(axis=0)
    x = x[:, np.abs(x).sum(axis=0) > 0]
    ridge = 1 / (2 * CARD_SD**2)
    eta = base + x @ fit_records(x, w, l, base, ridge)
    gain = float((record_loglik(eta, w, l) - record_loglik(base, w, l)).mean())
    p = expit(eta)
    h = x.T @ (x * ((w + l) * p * (1 - p))[:, None])
    dof = float(np.trace(np.linalg.solve(h + 2 * ridge * np.eye(len(h)), h)))
    return gain - dof / (2 * len(w))


def gain(rows: Rows, base: np.ndarray, shift: np.ndarray) -> float:
    """Average log likelihood per draft gained over the baseline."""
    w, l = rows.record
    return float((record_loglik(base + shift, w, l) - record_loglik(base, w, l)).mean())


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


def _scores(rows: Rows, base: np.ndarray, shift: np.ndarray, pick: float) -> dict:
    g, board_par = gain(rows, base, shift), par(rows, base)
    return {
        "drafts": len(rows),
        "gain": 1000 * g,
        "par": 1000 * board_par,
        "result": PAR_SCORE * max(g, 0.0) / board_par,
        "pick": pick,
    }


def score(model: Model, rows: Rows) -> dict:
    base = baseline(rows)
    return _scores(rows, base, model.shift(rows, base), pick_score(rows, model.pick_logits(rows)))


def score_answers(answers: Answers, rows: Rows) -> dict:
    """A pretrained model's scores. Its skill levels are fitted to the rows, as the baseline's are."""
    start = skill_start(rows)
    base, fitted = skill_levels(rows, start), skill_levels(rows, answers.logit(rows, start))
    return _scores(rows, base, fitted - base, pick_share(rows, answers.pick))
