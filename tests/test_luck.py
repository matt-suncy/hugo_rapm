import numpy as np
import pandas as pd

from src import luck as L
from src.analysis.test2_luck import decide


def _shots():
    # player 1: two games in 2023-24, two in 2024-25 (ids deliberately not in date order)
    rows = [("2023-24", 20231101, 10, [1, 0]), ("2023-24", 20231103, 11, [1, 1]),
            ("2024-25", 20241105, 21, [0, 0, 1]), ("2024-25", 20241101, 22, [1])]
    return pd.DataFrame([{"shooter_id": 1, "season": s, "date": d, "game_id": g, "made": bool(m)}
                         for s, d, g, ms in rows for m in ms])


def test_prior_counts_use_only_earlier_games():
    s = _shots()
    c = L.prior_counts(s, 0.5)
    by = c.groupby(s.game_id).first()
    assert by.loc[10].tolist() == [0, 0]
    assert by.loc[11].tolist() == [1, 2]
    assert by.loc[22].tolist() == [1.5, 2.0]         # first by date: only last season, halved
    assert by.loc[21].tolist() == [2.5, 3.0]         # plus game 22
    # flipping a result never changes that game's own prior
    flipped = s.assign(made=np.where(s.game_id == 21, ~s.made, s.made).astype(bool))
    assert L.prior_counts(flipped, 0.5)[s.game_id == 21].equals(c[s.game_id == 21])


def test_unused_shots_get_a_prior_but_add_nothing():
    s = _shots()
    c = L.prior_counts(s, 1.0, use=s.game_id != 22).groupby(s.game_id).first()
    assert c.loc[22].tolist() == [3, 4]
    assert c.loc[21].tolist() == [3, 4]


def test_season_other_games_excludes_current():
    s = _shots()
    c = L.season_other_games(s).groupby(s.game_id).first()
    assert c.loc[10].tolist() == [2, 2]
    assert c.loc[21].tolist() == [1, 1]


def test_context_ignores_outcome_labels():
    t = pd.DataFrame({"zone": ["Left Corner 3", "Above the Break 3", None],
                      "dist_ft": [22.0, 27.5, np.nan],
                      "descriptor": ["running bank", "pullup bank", None],
                      "qualifiers": ["fastbreak", "", ""], "assisted": [True, False, False]})
    x = L.context_features(t, [25, 26, 27, 28])
    assert not {"assisted", "bank", "running", "fastbreak"} & set(x.columns)
    assert x.iloc[0].sum() == 1                      # the corner flag only
    assert x.corner.tolist() == [1, 0, 0]
    assert x["dist_27+"].tolist() == [0, 1, 0]
    assert x.pullup.tolist() == [0, 1, 0]
    assert x.iloc[2].sum() == 0


def test_cross_fit_is_calibrated_and_out_of_fold():
    rng = np.random.default_rng(0)
    n = 20000
    x = pd.DataFrame({"a": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(-0.6 + 0.5 * x.a)))
    y = pd.Series(rng.random(n) < p)
    est, coef = L.cross_fit(x, y, pd.Series(rng.integers(0, 200, n)), 5, 1)
    assert abs(coef["a"] - 0.5) < 0.06
    assert np.abs(est - p).max() < 0.05
    assert abs(L.calibration(y, est)["slope"] - 1) < 0.1


def test_decide_branches():
    tc = {"near_min_total": 2.5, "collapse_max_total": 1.0}
    assert [decide(v, tc) for v in (3.0, 2.5, 1.7, 1.0, -1.0)] == [
        "stays", "stays", "partial", "collapses", "collapses"]


def test_row_luck_sums_to_rows():
    poss = pd.DataFrame({"row_id": ["a", "b", "c"]})
    shots = pd.DataFrame({"row_id": ["c", "a", "a"]})
    assert L.row_luck(poss, shots, np.array([1.0, 2.0, -0.5])).tolist() == [1.5, 0.0, 1.0]
