"""The zero line: what the drafter's skill and rank predict, plus a small fixed penalty for basic lands."""

import numpy as np
import polars as pl
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit

from draftbench.rows import SKILL, Rows

START = (0.54, 150.0)  # prior win rate and pseudo-games the fit starts from
# Basics are almost never taken at a scored pick, so these are placeholders rather than fits: a basic in the pool costs
# about as much as a bottom-5% card, and is rarely the pick.
BASIC_LOGIT = -0.06
BASIC_PICK_LOGIT = -4.0
# Prior sd of a skill group's and a rank's effect on the win rate logit. It is wide so that a model gains nothing by
# knowing these levels in advance.
LEVEL_SD = 1.0


def record_loglik(eta: np.ndarray, wins: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """Log likelihood of each match record at win rate logit eta."""
    return wins * log_expit(eta) + losses * log_expit(-eta)


def fit_records(
    x: np.ndarray, wins: np.ndarray, losses: np.ndarray, offset: np.ndarray, ridge: float = 0.0
) -> np.ndarray:
    """Weights for the columns of x, fitted to match records by logistic regression on top of the offset."""
    sd = x.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    z, penalty = x / sd, ridge / sd**2

    def loss(b):
        eta = offset + z @ b
        grad = -z.T @ (wins - (wins + losses) * expit(eta)) + 2 * penalty * b
        return -record_loglik(eta, wins, losses).sum() + penalty @ b**2, grad

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-14}).x / sd


def skill_logit(rows: Rows, prior_wr: float, prior_games: float) -> np.ndarray:
    """The drafter's win rate shrunk toward prior_wr by prior_games pseudo-games; unknown skill is the prior."""
    r = rows.df["user_game_win_rate_bucket"].to_numpy().astype(float)
    n = rows.df["user_n_games_bucket"].fill_null(0).to_numpy().astype(float)
    n = np.where(np.isnan(r), 0.0, n)
    return logit((np.nan_to_num(r) * n + prior_wr * prior_games) / (n + prior_games))


def skill_levels(rows: Rows, eta: np.ndarray) -> np.ndarray:
    """eta plus the best adjustment on these rows overall, for each rank and for each pair of games and win rate buckets."""
    codes = [
        rows.df.select(pl.struct(columns).rank("dense")).to_series().to_numpy().astype(int) - 1
        for columns in ([*SKILL], ["rank"])
    ]
    n = len(rows)
    groups = [sparse.csr_matrix((np.ones(n), (np.arange(n), c))) for c in codes]
    x = sparse.hstack([np.ones((n, 1)), *groups]).tocsr()
    w, l = rows.record
    ridge = np.full(x.shape[1], 1 / LEVEL_SD**2)
    ridge[0] = 0
    b = np.zeros(x.shape[1])
    for _ in range(50):
        p = expit(eta + x @ b)
        grad = x.T @ (w - (w + l) * p) - ridge * b
        h = (x.T @ x.multiply(((w + l) * p * (1 - p))[:, None])).toarray() + np.diag(ridge)
        step = np.linalg.solve(h, grad)
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return eta + x @ b


def skill_start(rows: Rows) -> np.ndarray:
    """Each row's skill and basic lands before its skill levels are fitted."""
    w, l = rows.record

    def nll(theta):
        return -record_loglik(skill_logit(rows, expit(theta[0]), np.exp(theta[1])), w, l).sum()

    theta = minimize(nll, [logit(START[0]), np.log(START[1])], method="Nelder-Mead").x
    basics = rows.pool[:, rows.basic].sum(axis=1) + rows.basic[rows.at_taken(rows.pack)]
    expected = np.zeros(len(rows))
    for s in np.unique(rows.slot):
        at = rows.slot == s
        expected[at] = basics[at].mean()
    skill = skill_logit(rows, expit(theta[0]), np.exp(theta[1]))
    return skill + BASIC_LOGIT * (basics - expected)


def baseline(rows: Rows) -> np.ndarray:
    """Each row's baseline logit, fitted to these rows."""
    return skill_levels(rows, skill_start(rows))


def pick_baseline(rows: Rows) -> np.ndarray:
    """Every card in the pack alike, except basic lands."""
    return BASIC_PICK_LOGIT * rows.basic[rows.pack]
