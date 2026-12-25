import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from draftbench import rows
from draftbench.chips import line_up
from draftbench.sheets import Sheet

CARDS = {
    "Red One": ("{R}", 0.03, "BR"),
    "Red Two": ("{1}{R}{R}", 0.01, "BR"),
    "Black One": ("{B}", 0.02, "BR"),
    "Green One": ("{G}", 0.00, "GW"),
    "White One": ("{W/G}", -0.01, "GW"),
    "White Two // Back": ("{W}", -0.02, "GW"),
    "Relic": ("{2}", 0.01, "GW"),
}


@pytest.fixture(scope="session")
def sheet() -> Sheet:
    cards = {}
    for i, (name, (cost, deq, arch)) in enumerate(CARDS.items()):
        wr = 0.55 + deq
        cards[name] = {
            "deq": deq,
            "npr": 100 * deq,
            "pick_equity": deq / 2,
            "deck": 0.01 * (i % 3),
            "gp_wr": wr,
            "gih_wr": wr + 0.01 * (i % 2),
            "oh_wr": wr - 0.01 * (i % 3),
            "iwd": 0.01 * (i % 4),
            "gp": 4000,
            "num_gih": 2000,
            "mana_cost": cost,
            "archetypes": {arch: [3000, round(3000 * (wr + 0.01))], "UB": [100, None]},
        }
    return Sheet("TST", dt.date(2026, 1, 10), cards)


@pytest.fixture(scope="session")
def draft_path(tmp_path_factory) -> Path:
    """600 drafts of random picks, in 17lands' column layout."""
    rng = np.random.default_rng(1)
    names = [n.split(" // ")[0] for n in CARDS] + ["Forest"]
    out = []
    for d in range(600):
        pool = np.zeros(len(names), int)
        wins = int(rng.integers(0, 8))
        who = {
            "draft_id": f"d{d}",
            "draft_time": f"2026-01-{1 + d % 20:02d} 12:00:00",
            "rank": str(rng.choice(["gold", "mythic"])),
            "user_n_games_bucket": int(rng.choice([10, 50, 100])),
            "user_game_win_rate_bucket": float(rng.choice([0.5, 0.54, 0.58, 0.62])),
            "event_match_wins": wins,
            "event_match_losses": 3 if wins < 7 else int(rng.integers(0, 3)),
        }
        for pack in range(2):
            for pick in range(8):
                counts = np.bincount(rng.integers(0, len(names), 14 - pick), minlength=len(names))
                card = int(rng.choice(np.flatnonzero(counts)))
                row = who | {"pack_number": pack, "pick_number": pick, "pick": names[card]}
                row |= {f"pool_{n}": int(k) for n, k in zip(names, pool)}
                row |= {f"pack_card_{n}": int(k) for n, k in zip(names, counts)}
                out.append(row)
                pool[card] += 1
    path = tmp_path_factory.mktemp("drafts") / "tst.parquet"
    pl.DataFrame(out).write_parquet(path)
    return path


@pytest.fixture(scope="session")
def data(draft_path) -> rows.DraftData:
    return rows.load("TST", draft_path)


@pytest.fixture(scope="session")
def history(data, draft_path) -> list[rows.EarlierPick]:
    return rows.load_history("TST", data.rows, draft_path)


@pytest.fixture(scope="session")
def cards(sheet, data):
    return line_up(sheet, data)
