import numpy as np
import pandas as pd

from src import context as C
from src import rapm

ME, MATE, OTHER = 0, 1, 2


def _stints(games=60, per=30, together=0.0, seed=0):
    """Team 1 (players 0-9) against team 2 (100-109). Stints are worth `together` extra
    points per possession when ME and MATE are both on offense."""
    r = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        for _ in range(per):
            a = np.sort(r.choice(10, 5, replace=False))
            b = np.sort(r.choice(10, 5, replace=False)) + 100
            both = ME in a and MATE in a
            for o, d in ((a, b), (b, a)):
                n = int(r.integers(3, 9))
                bonus = together if both and o is a else 0.0
                rows.append((g, 1 if o is a else 2, *o, *d, n,
                             n * (1.1 + bonus) + r.normal(0, 0.3 * np.sqrt(n))))
    st = pd.DataFrame(rows, columns=["game_id", "off_team", *rapm.OFF, *rapm.DEF, "poss",
                                     "points"])
    return st.assign(y=100 * st.points / st.poss)


def test_base_and_drop_match_plain_refits():
    st = _stints(20)
    m = C.ContextModel(st, ["points"], 100.0, ME)
    c = rapm.fit(st, 100.0)[0].set_index("player_id").loc[ME]
    assert np.allclose(m.base()[0], c[["off", "def", "total"]])
    both = m.with_mates([MATE])[:, 0]
    keep = np.ones(len(st), bool)
    keep[m.mine[both]] = False
    c = rapm.fit(st[keep].reset_index(drop=True), 100.0)[0].set_index("player_id").loc[ME]
    assert np.allclose(m.drop(both)[0], c[["off", "def", "total"]])


def test_interaction_matches_a_direct_solve():
    st = _stints(20, together=0.2)
    m = C.ContextModel(st, ["points"], 100.0, ME)
    masks = m.with_mates([MATE, OTHER])
    main, inter = m.interact(masks, 2.0)
    Z = np.zeros((len(st), 4))
    Z[m.mine, :2] = masks & m.is_off[:, None]
    Z[m.mine, 2:] = masks & ~m.is_off[:, None]
    X = np.hstack([m.d.X.toarray(), Z])
    w = m.w[:, None]
    pen = np.r_[np.full(m.d.X.shape[1], 100.0), np.full(4, 200.0)]
    b = np.linalg.solve(X.T @ (w * X) + np.diag(pen), X.T @ (w * (m.Y - m.mu)))[:, 0]
    assert np.allclose(main[0, :2], [b[m.j[0]], -b[m.j[1]]])
    n = m.d.X.shape[1]
    assert np.allclose(inter[:, 0, 0], b[n:n + 2]) and np.allclose(inter[:, 0, 1], -b[n + 2:])


def _judge(st):
    m = C.ContextModel(st, ["points"], 100.0, ME)
    masks = m.with_mates([MATE, OTHER])
    real = np.array([m.drop(masks[:, i])[0, 2] for i in range(2)])
    pl = C.placebo_drops(m, masks, C.shifts(len(m.mine), 60, 1))[:, :, 0, 2]
    return C.judge(real, pl, 1 / 3, 0.10)


def test_credit_that_depends_on_a_teammate_is_caught_and_own_value_is_not():
    shared = _judge(_stints(together=0.3))
    assert shared.sharp.tolist() == [True, False]
    own = _stints(together=0.0)
    on = own[rapm.OFF].eq(ME).any(axis=1)
    own["points"] += 0.15 * own.poss * on
    own["y"] = 100 * own.points / own.poss
    assert not _judge(own).sharp.any()


def test_shared_possessions_lineups_and_condition_number():
    p = pd.DataFrame([[1, 2, 0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 3, 4],
                      [1, 2, 0, 2, 3, 4, 5, 10, 11, 12, 13, 14, 1, 0],
                      [2, 1, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 2, 2],
                      [2, 1, 10, 11, 12, 13, 14, 1, 2, 3, 4, 5, 4, 0]],
                     columns=["off_team", "def_team", *rapm.OFF, *rapm.DEF, "poss", "points"])
    s = C.shared_possessions(p, 1, 0)
    assert s.loc[1, "with"] == 5 and s.loc[1, "without"] == 4
    assert np.isclose(s.loc[1, "share_of_player"], 5 / 6)
    u = C.lineups(p, 1, 0)
    assert u.index[0] == (0, 1, 2, 3, 4) and u.iloc[0].poss == 5
    assert np.isclose(u.iloc[0].net, 100 * (4 / 3 - 1))
    st = _stints(20)
    st["def_team"] = 3 - st.off_team
    assert C.condition_number(st, 1, 1) > 100      # all ten always sum to five


def test_placebos_are_fair_for_unrelated_pairs():
    st = _stints(40)
    m = C.ContextModel(st, ["points"], 100.0, ME)
    ids = np.r_[0:10, 100:110]
    z = C.calibrate(m, ids, (0.2, 0.7), 40, 1).z
    assert len(z) == 20 and abs(z.mean()) < 0.7 and 0.6 < z.std() < 1.6
    assert np.allclose(m.focus(3).base(), C.ContextModel(st, ["points"], 100.0, 3).base())
