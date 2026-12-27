import numpy as np
import pandas as pd

from src import rapm
from src import simulate as S
from src.analysis.test7_scaling import decide, split_stints


def _poss(seed=0, games=12, stretches=10, length=6):
    """Team 1 (players 0-7) against team 2 (players 10-17); one row per possession."""
    r = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        for _ in range(stretches):
            a, b = np.sort(r.choice(8, 5, replace=False)), 10 + np.sort(r.choice(8, 5, False))
            for i in range(length):
                rows.append((g, 1, 2, *a, *b, 1) if i % 2 else (g, 2, 1, *b, *a, 1))
    return pd.DataFrame(rows, columns=["game_id", "off_team", "def_team", *S.SIX, "poss"])


def test_expand_adds_whole_stretches_up_to_the_target():
    p = _poss()
    before = p[rapm.OFF].eq(3).any(axis=1).sum()
    q, added = S.expand(p, 1, 3, before + 30, np.random.default_rng(1))
    after = q[rapm.OFF].eq(3).any(axis=1).sum()
    assert 20 < after - before <= 30
    changed = (q[S.SIX] != p[S.SIX]).sum(axis=1).to_numpy()
    assert (changed == added).all()                                   # one swap per added row
    assert (q[S.SIX].apply(lambda r: len(set(r)), axis=1) == 10).all()
    same, none = S.expand(p, 1, 3, 0, np.random.default_rng(1))
    assert not none.any() and same.equals(p)


def test_shortcut_matches_drawing_stints_and_refitting():
    p, added = S.expand(_poss(), 1, 3, 290, np.random.default_rng(1))
    st = S.to_stints(p, added, {g: g for g in range(12)})
    d = rapm.Design(st)
    r = np.random.default_rng(2)
    w = S.World(d, 110 + r.normal(0, 40, len(st)), 30.0)
    ends = np.array([int((st.order < 6).sum()), len(st)])
    j = int(np.flatnonzero(d.players == 3)[0])
    a = S.weights(d.X, d.w, ends, j, 30.0)
    y = 100 + d.X @ r.normal(0, 3, d.X.shape[1]) + r.normal(0, 50, len(st))
    for c, e in enumerate(ends):
        assert np.isclose(a[:, c] @ y, rapm.solve(d.X[:e], y[:e], d.w[:e], 30.0)[0][j])
    got = S.paths(st, ends, w, 3, 4000, np.random.default_rng(3))
    # brute force: draw effects and every stint, then refit
    B = w.draw(4000, r)
    B[j] = 2.0
    Y = d.X @ B + r.normal(0, 1, (len(st), 4000)) * np.sqrt(w.sigma2 / d.w)[:, None]
    est = a.T @ Y
    sim = S.estimates(got, 2.0)
    assert np.allclose(sim.mean(0), est.mean(1), atol=0.1 * est.std())
    assert np.allclose(sim.std(0), est.std(1), rtol=0.06)
    assert got["added"][1] > 0 and np.isclose(got["poss"][-1], d.w[d.X[:, [j, j + d.m]]
                                                                  .sum(axis=1).A1 > 0].sum())


def test_conditioning_on_the_player_matches_the_joint_posterior():
    p, added = S.expand(_poss(), 1, 3, 290, np.random.default_rng(1))
    st = S.to_stints(p, added, {g: g for g in range(12)})
    d = rapm.Design(st)
    w = S.World(d, 110 + np.random.default_rng(2).normal(0, 40, len(st)), 30.0)
    j = int(np.flatnonzero(d.players == 3)[0])
    B = w.draw(200000, np.random.default_rng(4))
    slope = np.cov(B)[:, j] / B[j].var()
    slope[j] = 0
    assert np.allclose(slope, w.implied(j), atol=0.02)


def test_separation_point():
    n = np.array([100.0, 200.0, 300.0])
    z = np.random.default_rng(0).normal(0, 1, (20000, 3))
    hi, lo = z + np.array([0.5, 1.0, 2.0]), z - np.array([0.5, 1.0, 2.0])
    at = S.separated_at(n, hi, lo, [10, 90])
    assert 200 < at < 300 and S.separated_at(n[:2], hi[:, :2], lo[:, :2], [10, 90]) is None


def test_splitting_stints_keeps_points_on_rows_without_a_possession():
    p = _poss(games=1, stretches=1, length=4)
    p = p.assign(poss=[1, 1, 1, 0], points=[2, 1, 0, 2], period=[1, 1, 2, 2], garbage_time=False)
    st = split_stints(p.assign(points_adj=p.points))
    assert st.points.sum() == p.points.sum() and st.poss.sum() == 3
    assert (st.poss > 0).all()


def test_decide_branches():
    def j(**kw):
        return pd.DataFrame({"sharp": [False, False], "detectable": [0.6, 0.4],
                             "below": [0.1, 0.0]} | kw)
    assert decide(j(), 1 / 3) == "holds"
    assert decide(j(below=[0.5, 0.0]), 1 / 3) == "mixed"
    assert decide(j(detectable=[1.3, 0.4]), 1 / 3) == "too_thin"
    assert decide(j(detectable=[1.3, 0.4], sharp=[False, True]), 1 / 3) == "concentrated"
