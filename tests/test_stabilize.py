import numpy as np
import pandas as pd

from src import stabilize as S


def _bb(k=150, p=0.36, players=600, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.beta(p * k, (1 - p) * k, players)
    n = rng.integers(50, 600, players)
    return true, n, rng.binomial(n, true)


def test_stable_rate_formula():
    assert S.stable_rate(10, 20, 0.5, 20) == 0.5
    assert np.isclose(S.stable_rate(30, 100, 0.36, 100), (30 + 36) / 200)
    assert S.stable_rate(0, 0, 0.4, 50) == 0.4


def test_beta_binomial_recovers_k():
    _, n, m = _bb()
    p, k = S.fit_beta_binomial(m, n)
    assert abs(p - 0.36) < 0.01
    assert 100 < k < 225


def test_split_half_recovers_k():
    rng = np.random.default_rng(1)
    true, n, _ = _bb(players=400, seed=1)
    trials = pd.DataFrame({
        "player_id": np.repeat(np.arange(len(n)), n),
        "made": rng.random(n.sum()) < np.repeat(true, n),
    })
    out = S.split_half_k(trials, min_trials=100, reps=5, seed=2)
    assert 80 < out["k"] < 280


def test_oos_k_prefers_moderate_padding():
    rng = np.random.default_rng(3)
    k, p, players = 150, 0.36, 500
    true = rng.beta(p * k, (1 - p) * k, players)
    rows = []
    for s in ("a", "b", "c"):
        n = rng.integers(50, 600, players)
        rows.append(pd.DataFrame({"player_id": np.arange(players), "season": s,
                                  "m": rng.binomial(n, true), "n": n}))
    out = S.oos_k(pd.concat(rows), [1, 10, 50, 100, 150, 200, 400, 1000, 5000], ["a", "b", "c"])
    assert 50 <= out["k"] <= 400 and not out["at_edge"]


def test_split_half_games_recovers_k():
    rng = np.random.default_rng(4)
    true, _, _ = _bb(players=400, seed=4)
    n = rng.integers(2, 12, (400, 60))
    games = pd.DataFrame({
        "player_id": np.repeat(np.arange(400), 60), "game_id": np.tile(np.arange(60), 400),
        "m": rng.binomial(n, true[:, None]).ravel(), "n": n.ravel()})
    out = S.split_half_k_games(games, min_trials=100, reps=5, seed=5)
    assert 80 < out["k"] < 280


def test_traded_player_opportunities_add_up():
    """Two team rows at 10% on 100 misses each are 200 opportunities, not 100."""
    cols = ["FG2A", "FG3A", "FG2M", "FG3M", "FtPoints", "FTA", "AtRimFGM", "AtRimFGA",
            "Turnovers"]
    row = {**dict.fromkeys(cols, 1), "OffPoss": 200, "OffTwoPtRebounds": 5,
           "OffTwoPtReboundPct": 0.1, "OffThreePtRebounds": 5, "OffThreePtReboundPct": 0.1}
    c = S.season_counts(pd.DataFrame([{"EntityId": 1, **row}, {"EntityId": 1, **row},
                                      {"EntityId": 2, **row}]))
    n = c[c.stat == "oreb"].set_index("player_id").n
    assert n[1] == 200 and n[2] == 100
