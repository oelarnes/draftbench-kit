"""The zero line: the drafter's skill, plus a small fixed penalty for basic lands."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit

from draftbench.rows import Rows

START = (0.54, 150.0)  # prior win rate and pseudo-games the fit starts from
# Basics are almost never taken at a scored pick, so these are placeholders rather than fits: a basic in the pool costs
# about as much as a bottom-5% card, and is rarely the pick.
BASIC_LOGIT = -0.06
BASIC_PICK_LOGIT = -4.0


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


def baseline(rows: Rows) -> np.ndarray:
    """Each row's baseline logit, with the prior win rate and pseudo-games fitted to these rows."""
    w, l = rows.record

    def nll(theta):
        return -record_loglik(skill_logit(rows, expit(theta[0]), np.exp(theta[1])), w, l).sum()

    theta = minimize(nll, [logit(START[0]), np.log(START[1])], method="Nelder-Mead").x
    basics = rows.pool[:, rows.basic].sum(axis=1) + rows.basic[rows.at_taken(rows.pack)]
    expected = np.zeros(len(rows))
    for s in np.unique(rows.slot):
        at = rows.slot == s
        expected[at] = basics[at].mean()
    return skill_logit(rows, expit(theta[0]), np.exp(theta[1])) + BASIC_LOGIT * (basics - expected)


def pick_baseline(rows: Rows) -> np.ndarray:
    """Every card in the pack alike, except basic lands."""
    return BASIC_PICK_LOGIT * rows.basic[rows.pack]
