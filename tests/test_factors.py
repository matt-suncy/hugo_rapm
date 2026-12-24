import numpy as np
import pandas as pd

from src import factors as F
from src import rapm


def _poss(n=3000, seed=0):
    """Random but internally consistent rows with two possible lineups per side."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"game_id": r.integers(0, 40, n), "off_team": 1, "poss": 1})
    for side, base in ((rapm.OFF, 0), (rapm.DEF, 100)):
        five = np.sort(np.argsort(r.random((n, 8)), axis=1)[:, :5], axis=1) + base
        d[side] = five
    kind = r.choice(4, n, p=[0.45, 0.35, 0.1, 0.1])
    d["fga2"], d["fga3"] = (kind == 0).astype(int), (kind == 1).astype(int)
    d["fgm2"] = d.fga2 * (r.random(n) < 0.55)
    d["fgm3"] = d.fga3 * (r.random(n) < 0.36)
    d["fta"] = 2 * (kind == 2)
    d["ftm"] = r.binomial(d.fta, 0.78)
    d["tov"] = (kind == 3).astype(int)
    d["oreb_available"] = d.fga2 + d.fga3 - d.fgm2 - d.fgm3
    d["oreb"] = d.oreb_available * (r.random(n) < 0.3)
    d["points"] = 2 * d.fgm2 + 3 * d.fgm3 + d.ftm
    return d


def test_terms_add_up_and_average_zero():
    p = _poss()
    v = F.league_values(p)
    t = F.split_points(p, v)
    assert np.allclose(t.sum(axis=1), p.points - v["c"] * p.poss)
    assert np.allclose([t.fg2.sum() + t.fg3.sum(), t.turnover.sum(), t.rebound.sum(), t.ft.sum()],
                       0, atol=1e-8)
    assert np.isclose(v["c"], v["q"] * (1 - v["t"]))


def test_terms_follow_rates_not_volume():
    p = _poss()
    v = F.league_values(p)
    avg = p[rapm.STAT_COLS].sum().astype(float)
    # more shots, same efficiency: the shooting terms still cancel out
    more = avg.copy()
    more[["fga2", "fgm2", "fga3", "fgm3"]] *= 1.2
    s = F.split_points(more.to_frame().T, v).iloc[0]
    assert abs(s.fg2 + s.fg3) < 1e-8
    # one more turnover costs a non-turnover play; one more board is worth a possession
    base = F.split_points(avg.to_frame().T, v).iloc[0]
    tov, reb = avg.copy(), avg.copy()
    tov["tov"] += 1
    reb["oreb"] += 1
    assert np.isclose(F.split_points(tov.to_frame().T, v).iloc[0].turnover - base.turnover, -v["q"])
    assert np.isclose(F.split_points(reb.to_frame().T, v).iloc[0].rebound - base.rebound, v["c"])


def test_exact_split_sums_to_rapm_and_shares_its_bootstrap():
    p = _poss()
    st = F.stints(p, F.split_points(p, F.league_values(p)))
    ref = rapm.stints(p)
    assert np.allclose(st.y, ref.y) and np.allclose(st.poss, ref.poss)
    m = F.FactorModel(st, list(F.FACTORS), 50.0)
    c, _ = rapm.fit(ref, 50.0)
    off, dfn = m.fit()
    assert np.allclose(off.sum(1), c.off) and np.allclose(dfn.sum(1), c["def"])
    boot = rapm.game_bootstrap(ref, 50.0, 3, 7, track=[2])
    mine = [m.fit(w)[0][m.players == 2].sum() for w in F.game_counts(m.d.groups, 3, 7)]
    assert np.allclose(mine, boot.off)


def test_own_denominator_model_finds_the_better_rebounder():
    p = _poss(20000)
    r = np.random.default_rng(1)
    has = p[rapm.OFF].eq(3).any(axis=1)
    p["oreb"] = p.oreb_available * (r.random(len(p)) < np.where(has, 0.4, 0.2))
    p["points"] = 2 * p.fgm2 + 3 * p.fgm3 + p.ftm
    v = F.league_values(p)
    m = F.FactorModel(F.stints(p, F.split_points(p, v)), ["rebound"], 1.0, "oreb_available")
    off = m.fit()[0][:, 0][m.players < 100]
    assert off.argmax() == 3
    # 20 points of OREB% x chances per 100 possessions x value of a possession
    gap = off[3] - np.delete(off, 3).mean()
    want = 0.2 * 100 * p.oreb_available.sum() / p.poss.sum() * v["c"]
    assert abs(gap / want - 1) < 0.15


def test_decide_handles_mixed_signs_and_no_offense():
    def d(fg2=0.0, fg3=0.0, tov=0.0, oreb=0.0, ft=0.0):
        return F.decide({"fg2": fg2, "fg3": fg3, "turnover": tov, "rebound": oreb, "ft": ft},
                        0.5)
    assert d(fg2=0.5, fg3=0.6, oreb=0.4) == "shooting"
    assert d(fg3=0.4, oreb=0.5, tov=0.4) == "rebounds_turnovers"
    assert d(fg3=0.4, oreb=0.4, ft=0.4) == "mixed"
    assert d(fg3=0.5, oreb=0.5) == "mixed"                  # exactly half is not "more than"
    assert d(fg3=1.0, oreb=1.0, ft=-0.5) == "mixed"         # both pass
    assert d(fg3=2.2, tov=-0.9) == "shooting"
    assert d(fg3=-1.0, oreb=0.5) == "none"
