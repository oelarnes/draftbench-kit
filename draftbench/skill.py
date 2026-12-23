"""The drafter's skill: 17lands' win rate bucket with this event's own games taken out."""

import numpy as np
import polars as pl

BUCKETS = [1, 5, 10, 50, 100, 500, 1000]
UPPER = {1: 5, 5: 10, 10: 50, 50: 100, 100: 500, 500: 1000, 1000: 5000}
# Too few games remain once this event is removed, so skill is unknown for these buckets.
NULLED = {1, 5}
GRID = 0.02
MIN_DRAFTS = 1000
# Change in event win rate per unit of true win rate: 1.01 ± 0.06 over the training sets' largest games bucket.
SKILL_SLOPE = 1.0


def debiased_skill(df: pl.DataFrame, n_hat: dict[int, float]) -> pl.DataFrame:
    """Replace user_game_win_rate_bucket with its leave-this-event-out value, on the same 0.02 grid."""
    n = pl.col("user_n_games_bucket").replace_strict(n_hat, default=None, return_dtype=pl.Float64)
    w = pl.col("event_match_wins")
    m = pl.col("event_match_wins") + pl.col("event_match_losses")
    loo = (pl.col("user_game_win_rate_bucket") * n - w) / pl.max_horizontal(n - m, pl.lit(1.0))
    snapped = ((loo.clip(0.0, 1.0) / GRID).round() * GRID).round(2)
    return df.with_columns(user_game_win_rate_bucket=snapped)


def _bucket_stats(b: pl.DataFrame, n: float) -> dict:
    adj = debiased_skill(b, {int(b["user_n_games_bucket"][0]): n})
    x, y = adj["user_game_win_rate_bucket"].to_numpy(), b["event_wr"].to_numpy()
    ok = ~np.isnan(x)
    return {
        "corr": float(np.corrcoef(x[ok], y[ok])[0, 1]),
        "var_adj": float(np.var(x[ok])),
        "sd_event": float(np.std(y[ok])),
        "other_games": n - b["matches"].mean(),
    }


def _expected_corr(var_skill: float, s: dict) -> float:
    """Correlation an honest skill estimate from `other_games` games has with the event's win rate."""
    return SKILL_SLOPE * var_skill / (np.sqrt(var_skill + 0.25 / s["other_games"]) * s["sd_event"])


def calibrate(drafts: pl.DataFrame, iterations: int = 4) -> dict[int, float]:
    """Assumed game count for each games bucket, from one row per draft: the count at which the corrected win rate
    predicts the event only as well as binomial noise allows.

    Skill variance comes from the largest well-populated bucket. Buckets too sparse to fit take their range's geometric
    midpoint.
    """
    m = pl.col("event_match_wins") + pl.col("event_match_losses")
    rows = drafts.filter(m > 0).with_columns(event_wr=pl.col("event_match_wins") / m, matches=m)
    counts = dict(rows.group_by("user_n_games_bucket").len().iter_rows())
    fit = [k for k in BUCKETS if k not in NULLED and counts.get(k, 0) >= MIN_DRAFTS]
    n_hat = {k: float(np.sqrt(max(k, 12) * UPPER[k])) for k in BUCKETS if k not in NULLED}
    if not fit:
        return n_hat
    ref = max(fit)
    for _ in range(iterations):
        r = _bucket_stats(rows.filter(pl.col("user_n_games_bucket") == ref), n_hat[ref])
        var_skill = r["var_adj"] - 0.25 / r["other_games"]
        for k in fit:
            b = rows.filter(pl.col("user_n_games_bucket") == k)
            grid = np.geomspace(max(k, b["matches"].max() + 2), UPPER[k], 40)
            gaps = [abs((s := _bucket_stats(b, n))["corr"] - _expected_corr(var_skill, s)) for n in grid]
            n_hat[k] = float(grid[int(np.argmin(gaps))])
    return n_hat
