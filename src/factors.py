"""Factor decomposition of points and factor RAPM (analysis plan Test 5).

Exact split. For every possession row,

    points - c * poss = fg2 + fg3 + turnover + rebound + ft

where each term is points above what league-average rates would give on the same chances:

    fg2      = 2 * FGM2 + c * r * miss2 - e * FGA2
    fg3      = 3 * FGM3 + c * r * miss3 - e * FGA3
    turnover = -q * (TOV - t * plays)                 plays = poss + OREB
    rebound  = c * (OREB - r * chances)
    ft       = the rest: FT points and the plays that end in FTs instead of a shot

c = points per possession, r = OREB per chance, t = turnovers per play, e = value of a shot
(points plus the rebound chance a miss leaves, c * r), q = value of a play that isn't a
turnover. All are league averages of the season, so shooting (fg2 + fg3) and each other term
sum to zero league-wide, and a team's rates, not its number of chances, drive its terms. 2s
and 3s share one `e`, so choosing the better shot type counts as shooting, as in eFG%. A
turnover costs q and a rebound is worth c = q * (1 - t), because the new play can itself end
in a turnover.

Ridge is linear in the outcome, so at one λ the factor coefficients add up to RAPM exactly.
The plan's version (one ridge per factor, own denominator and λ) uses the same terms but
shrinks each factor differently, so it only roughly adds up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg as sla

from src import rapm

FACTORS = ("fg2", "fg3", "turnover", "rebound", "ft")
# plan-style models: outcome terms and denominator
OWN = {"shooting": (("fg2", "fg3"), "fga"), "turnover": (("turnover",), "plays"),
       "rebound": (("rebound",), "oreb_available"), "ft": (("ft",), "fga")}


def league_values(p: pd.DataFrame) -> dict[str, float]:
    s = p[rapm.STAT_COLS].sum()
    c, r = s.points / s.poss, s.oreb / s.oreb_available
    fga, fgm = s.fga2 + s.fga3, s.fgm2 + s.fgm3
    plays = s.poss + s.oreb
    return {"c": c, "r": r, "t": s.tov / plays,
            "q": (s.points + c * r * s.oreb_available) / (plays - s.tov),
            "e": (2 * s.fgm2 + 3 * s.fgm3 + c * r * (fga - fgm)) / fga}


def split_points(p: pd.DataFrame, v: dict[str, float]) -> pd.DataFrame:
    """Factor terms in points, one row per possession row."""
    cr = v["c"] * v["r"]
    out = pd.DataFrame({
        "fg2": 2 * p.fgm2 + cr * (p.fga2 - p.fgm2) - v["e"] * p.fga2,
        "fg3": 3 * p.fgm3 + cr * (p.fga3 - p.fgm3) - v["e"] * p.fga3,
        "turnover": -v["q"] * (p.tov - v["t"] * (p.poss + p.oreb)),
        "rebound": v["c"] * (p.oreb - v["r"] * p.oreb_available)})
    out["ft"] = p.points - v["c"] * p.poss - out.sum(axis=1)
    return out


def stints(poss: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    """`rapm.stints` rows (same rows, same order) plus summed terms and denominators."""
    d = pd.concat([poss, terms], axis=1)
    st = (d.groupby(["game_id", "off_team", *rapm.OFF, *rapm.DEF], sort=False)
          [[*rapm.STAT_COLS, *terms.columns]].sum().reset_index())
    st = st[st.poss > 0].reset_index(drop=True)
    return st.assign(y=100 * st.points / st.poss, fga=st.fga2 + st.fga3, plays=st.poss + st.oreb)


def solve_many(X, Y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """`rapm.solve` for several outcomes (columns of Y) at once."""
    R = Y - (w @ Y) / w.sum()
    Xw = X.multiply(w[:, None]).tocsr()
    A = (X.T @ Xw).toarray()
    A[np.diag_indices_from(A)] += lam
    return sla.solve(A, Xw.T @ R, assume_a="pos")


def game_counts(groups: np.ndarray, reps: int, seed: int):
    """Per-stint bootstrap multiplicities; the same draws as `rapm.game_bootstrap`."""
    rng = np.random.default_rng(seed)
    games, inv = np.unique(groups, return_inverse=True)
    for _ in range(reps):
        yield rng.multinomial(len(games), np.full(len(games), 1 / len(games)))[inv]


class FactorModel:
    """Several outcomes on one design. Coefficients come back as (player, outcome) arrays
    for offense and defense, in points per 100 possessions, positive = good."""

    def __init__(self, st: pd.DataFrame, cols: list[str], lam: float, den: str = "poss"):
        # per unit of denominator, then scaled to league-average units per 100 possessions
        scale = 100 * st[den].sum() / st.poss.sum()
        st = st[st[den] > 0]
        self.d = rapm.Design(st.assign(poss=st[den]))
        self.lam = lam
        self.Y = scale * st[cols].to_numpy(float) / st[[den]].to_numpy(float)
        self.players = self.d.players

    def fit(self, times: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        w = self.d.w if times is None else self.d.w * times
        k = w > 0
        b = solve_many(self.d.X[k], self.Y[k], w[k], self.lam)
        return b[: self.d.m], -b[self.d.m:]

    def on_floor(self, times: np.ndarray | None = None) -> np.ndarray:
        """Denominator units on the floor, (player, offense/defense)."""
        w = self.d.w if times is None else self.d.w * times
        u = self.d.X.T @ w
        return np.column_stack([u[: self.d.m], u[self.d.m:]])


def split_half(model: FactorModel, keep: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """Mean correlation between random halves of the season, (offense/defense, outcome),
    over the players in `keep`, raised to full-season length by Spearman-Brown."""
    rng = np.random.default_rng(seed)
    games, inv = np.unique(model.d.groups, return_inverse=True)
    rs = []
    for _ in range(reps):
        first = (rng.permutation(len(games)) < len(games) // 2)[inv]
        a, b = model.fit(first), model.fit(~first)
        seen = (model.on_floor(first) > 0).all(1) & (model.on_floor(~first) > 0).all(1) & keep
        rs.append([[np.corrcoef(x[seen, j], y[seen, j])[0, 1] for j in range(x.shape[1])]
                   for x, y in zip(a, b, strict=True)])
    r = np.mean(rs, axis=0)
    return 2 * r / (1 + r)


def decide(parts: dict[str, float], cut: float) -> str:
    """Which group holds more than `cut` of the offensive total. `parts` has FACTORS."""
    total = sum(parts[f] for f in FACTORS)
    if total <= 0:
        return "none"
    shooting = (parts["fg2"] + parts["fg3"]) / total > cut
    hustle = (parts["rebound"] + parts["turnover"]) / total > cut
    if shooting == hustle:
        return "mixed"
    return "shooting" if shooting else "rebounds_turnovers"
