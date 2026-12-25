import numpy as np
import pandas as pd

from src import box_prior as B
from src import rapm


def _league(seed=0, games=150, per=40, g_off=0.8, g_def=0.5, noise=60.0):
    """20 players whose offense and defense are partly set by one box stat."""
    r = np.random.default_rng(seed)
    box = r.normal(0, 2, 20)
    off = g_off * box + r.normal(0, 0.5, 20)
    dfn = g_def * box + r.normal(0, 0.5, 20)
    rows = []
    for g in range(games):
        for _ in range(per):
            p = r.permutation(20)
            a, b = np.sort(p[:5]), np.sort(p[5:10])
            n = int(r.integers(3, 9))
            y = 110 + off[a].sum() - dfn[b].sum() + r.normal(0, noise / np.sqrt(n))
            rows.append((g, *a, *b, n, y))
    st = pd.DataFrame(rows, columns=["game_id", *rapm.OFF, *rapm.DEF, "poss", "y"])
    return st, box


def _G(box):
    z = np.zeros_like(box)
    return np.column_stack([np.r_[box, z], np.r_[z, box]])


def test_joint_recovers_box_effects_that_regressing_shrunk_rapm_understates():
    st, box = _league()
    d = rapm.Design(st)
    r = d.y - np.average(d.y, weights=d.w)
    j = B.joint(B.Moments(d, r), _G(box), 6000.0)
    assert abs(j["g"][0] - 0.8) < 0.15 and abs(-j["g"][1] - 0.5) < 0.15
    c, _ = rapm.fit(st, 6000.0)
    assert np.polyfit(box, c.off, 1)[0] < 0.8 * j["g"][0]
    assert np.sqrt(np.diag(j["cov"])).max() < 0.2


def test_joint_matches_a_direct_penalized_solve():
    st, box = _league(games=20)
    d = rapm.Design(st)
    r = d.y - np.average(d.y, weights=d.w)
    G = _G(box)
    X = d.X.toarray()
    Z = np.column_stack([np.ones(len(r)), X @ G, X])
    P = np.diag(np.r_[0, 0, 0, np.full(40, 500.0)])
    s = np.linalg.solve(Z.T @ (d.w[:, None] * Z) + P, Z.T @ (d.w * r))
    j = B.joint(B.Moments(d, r), G, 500.0)
    assert np.allclose(j["g"], s[1:3]) and np.allclose(j["beta"], G @ s[1:3] + s[3:])
    m = B.Moments(d, r)
    want = d.w @ (r - j["a"] - X @ j["beta"]) ** 2
    assert np.isclose(m.sse(j["beta"], j["a"]), want)


def test_prior_fit_is_rapm_at_zero_and_solve_with_b0_otherwise():
    st, box = _league(games=20)
    d = rapm.Design(st)
    b0 = B.centre(box, 0.5 * box, d)
    assert abs(d.w @ (d.X @ b0)) < 1e-6
    base, per_scale, w = B.PriorFit(d, d.y, b0).at(800.0)
    assert np.allclose(base, rapm.solve(d.X, d.y, d.w, 800.0)[0])
    assert np.allclose(base + 0.5 * per_scale, rapm.solve(d.X, d.y, d.w, 800.0, b0=0.5 * b0)[0])
    assert ((w > 0) & (w < 1)).all()
    cv = B.cv_prior(d, d.y, 0 * b0, [100.0, 800.0], 5, 3)
    assert np.allclose(cv.wmse, rapm.cv_lambda(st, [100.0, 800.0], 5, 3).wmse)


def test_features_compare_with_own_season_and_pad_toward_it():
    rows = []
    for s, p in (("a", 0.30), ("b", 0.40)):
        for stat in [*B.SHOOTING, "tov", "oreb", "ftr", *B.NEW_STATS]:
            rows += [(1, stat, 100 * p, 100, s), (2, stat, 900 * p, 900, s)]
    c = pd.DataFrame(rows, columns=["player_id", "stat", "m", "n", "season"])
    k = pd.Series(100.0, index=c.stat.unique())
    assert np.allclose(B.features(c, k), 0)                       # league average in both seasons
    hot = c.copy()
    pick = (hot.player_id == 1) & (hot.season == "a") & (hot.stat == "stl")
    hot.loc[pick, "m"] += 20
    raw, pad = B.features(hot, None), B.features(hot, k)
    assert raw.loc[1, "stl"] > pad.loc[1, "stl"] > 0
    assert np.isclose(pad.loc[1, "stl"] / raw.loc[1, "stl"], 200 / 300)
    pick = (hot.player_id == 1) & (hot.stat == "fg3")
    hot.loc[pick, "m"] += 10
    assert B.features(hot, None).loc[1, "ts"] > B.features(hot, k).loc[1, "ts"] > 0


def test_decide_and_weights():
    tc = {"strongly_negative": -1.0, "near_zero": -0.5, "low_weight": 0.5}
    w = B.implied_weight(-2.0, 3.0, -3.0)
    assert np.isclose(w, 1 / 6)
    assert B.decide(-3.0, w, tc) == "location_and_strength"
    assert B.implied_weight(-2.0, 3.0, -1.5) < 0
    assert B.decide(-1.5, B.implied_weight(-2.0, 3.0, -1.5), tc) == "partial"
    assert B.decide(-0.2, B.implied_weight(-2.0, 3.0, -0.2), tc) == "something_else"
    assert B.decide(-0.7, -0.4, tc) == "partial"
