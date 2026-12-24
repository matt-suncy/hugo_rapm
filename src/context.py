"""Lineup context: overlap, collinearity, leave-one-teammate-out and interactions (Test 4).

Dropping the possessions Hugo shared with a teammate, or giving those possessions their own
column, takes sample away from his own column. Ridge then pulls his estimate toward zero even
if the teammate had nothing to do with it. So each result is compared with placebos: the
teammates' on/off patterns are slid along Hugo's stints in game order (one random shift for all
teammates at once). That keeps how much time was shared, its clumping by game and the overlap
between teammates, and breaks only the link to what happened on the floor.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import scipy.linalg as sla

from src import rapm


def shared_possessions(poss: pd.DataFrame, team: int, pid: int) -> pd.DataFrame:
    """Per teammate: possessions (offense + defense) with and without `pid`, and the
    possession-weighted correlation of their on-court indicators, over the team's games."""
    parts = []
    for col, five in (("off_team", rapm.OFF), ("def_team", rapm.DEF)):
        d = poss.loc[(poss[col] == team) & (poss.poss > 0), [*five, "poss"]]
        parts.append(d.set_axis([*range(5), "poss"], axis=1))
    d = pd.concat(parts, ignore_index=True)
    five, w = d[list(range(5))].to_numpy(), d.poss.to_numpy(float)
    me = (five == pid).any(axis=1)
    rows = []
    for q in np.unique(five):
        on = (five == q).any(axis=1)
        rows.append({"player_id": q, "with": w[on & me].sum(), "without": w[on & ~me].sum(),
                     "corr": weighted_corr(on, me, w) if q != pid else 1.0})
    out = pd.DataFrame(rows).set_index("player_id")
    out["share_of_player"] = out["with"] / w[me].sum()
    out["share_when_off"] = out["without"] / w[~me].sum()
    return out.sort_values("with", ascending=False)


def weighted_corr(a, b, w) -> float:
    c = np.cov(np.vstack([a, b]).astype(float), aweights=w)
    v = c[0, 0] * c[1, 1]
    return float(c[0, 1] / np.sqrt(v)) if v > 0 else float("nan")      # someone never sat


def condition_number(poss: pd.DataFrame, team: int, min_poss: float) -> float:
    """Condition number of the correlation matrix of the regulars' on-court indicators.
    Everyone together always sums to five, so players under `min_poss` are left out."""
    parts = [poss.loc[poss[c] == team, [*f, "poss"]].set_axis([*range(5), "poss"], axis=1)
             for c, f in (("off_team", rapm.OFF), ("def_team", rapm.DEF))]
    d = pd.concat(parts, ignore_index=True)
    five, w = d[list(range(5))].to_numpy(), d.poss.to_numpy(float)
    x = np.column_stack([(five == q).any(axis=1) for q in np.unique(five)]).astype(float)
    x = x[:, w @ x >= min_poss]
    c = np.cov(x, rowvar=False, aweights=w)
    s = np.sqrt(np.diag(c))
    return float(np.linalg.cond(c / np.outer(s, s)))


def lineups(poss: pd.DataFrame, team: int, pid: int) -> pd.DataFrame:
    """The player's five-man units, offense and defense together, with net rating."""
    out = []
    for side, col, five in (("off", "off_team", rapm.OFF), ("def", "def_team", rapm.DEF)):
        d = poss[(poss[col] == team) & poss[five].eq(pid).any(axis=1)]
        key = pd.Series([tuple(sorted(r)) for r in d[five].to_numpy()], index=d.index)
        g = d.groupby(key)[["poss", "points"]].sum()
        out.append(g.add_prefix(f"{side}_"))
    d = pd.concat(out, axis=1).fillna(0)
    d["poss"] = d.off_poss + d.def_poss
    d["net"] = 100 * (d.off_points / d.off_poss - d.def_points / d.def_poss)
    return d.sort_values("poss", ascending=False)


class ContextModel:
    """Ridge RAPM for several outcomes, with one player's estimate under changed data.

    `st` must keep each game's stints in order. `cols` are outcomes in points. Results are
    (outcome, [off, def, total]) arrays for `pid`.
    """

    def __init__(self, st: pd.DataFrame, cols: list[str], lam: float, pid: int):
        self.d = d = rapm.Design(st)
        self.lam, self.w = lam, d.w
        self.Y = 100 * st[cols].to_numpy(float) / d.w[:, None]
        self.off5, self.def5 = st[rapm.OFF].to_numpy(), st[rapm.DEF].to_numpy()
        self._focus(pid)
        Xw = d.X.multiply(self.w[:, None]).tocsr()
        self.A = (d.X.T @ Xw).toarray()
        self.XwY, self.Xw1 = Xw.T @ self.Y, np.asarray(Xw.sum(axis=0)).ravel()
        self._reg = self.A + lam * np.eye(len(self.A))
        self._cho = sla.cho_factor(self._reg)
        self.mu = (self.w @ self.Y) / self.w.sum()
        self.beta = sla.cho_solve(self._cho, self.XwY - np.outer(self.Xw1, self.mu))

    def _focus(self, pid: int) -> None:
        self.j = np.flatnonzero(self.d.players == pid)[0] + np.array([0, self.d.m])
        x = self.d.X[:, self.j].toarray().astype(bool)
        self.mine = np.flatnonzero(x.any(axis=1))              # the player's stints, in order
        self.is_off = x[self.mine, 0]
        # teammates are on the same side as the player in each of his stints
        self.five = np.where(self.is_off[:, None], self.off5[self.mine], self.def5[self.mine])

    def focus(self, pid: int) -> ContextModel:
        """The same fit, seen from another player."""
        m = copy.copy(self)
        m._focus(pid)
        return m

    def _out(self, b2: np.ndarray) -> np.ndarray:
        off, dfn = b2[0], -b2[1]
        return np.column_stack([off, dfn, off + dfn])

    def base(self) -> np.ndarray:
        return self._out(self.beta[self.j])

    def with_mates(self, mates: list[int]) -> np.ndarray:
        """(player's stints, teammate) on-court matrix."""
        return np.column_stack([(self.five == q).any(axis=1) for q in mates])

    def drop(self, mask: np.ndarray) -> np.ndarray:
        """Estimate after dropping the player's stints where `mask` is true."""
        rows = self.mine[mask]
        X, w, Y = self.d.X[rows], self.w[rows], self.Y[rows]
        Xw = X.multiply(w[:, None]).tocsr()
        mu = (self.w @ self.Y - w @ Y) / (self.w.sum() - w.sum())
        rhs = self.XwY - Xw.T @ Y - np.outer(self.Xw1 - np.asarray(Xw.sum(axis=0)).ravel(), mu)
        A = self._reg - (X.T @ Xw).toarray()
        cho = sla.cho_factor(A, overwrite_a=True, check_finite=False)
        return self._out(sla.cho_solve(cho, rhs, check_finite=False)[self.j])

    def interact(self, masks: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray]:
        """Add player x teammate columns (separate on offense and defense), penalized by
        `penalty` * λ. Returns his main effect, and the interactions as (teammate, outcome,
        [off, def, total])."""
        k = masks.shape[1]
        Z = np.hstack([masks & self.is_off[:, None], masks & ~self.is_off[:, None]]).astype(float)
        w = self.w[self.mine][:, None]
        C = self.d.X[self.mine].T @ (w * Z)
        AiC = sla.cho_solve(self._cho, C)
        S = Z.T @ (w * Z) + penalty * self.lam * np.eye(2 * k) - C.T @ AiC
        resid = Z.T @ (w * (self.Y[self.mine] - self.mu)) - C.T @ self.beta
        u = sla.solve(S, resid, assume_a="pos")
        main = self.beta[self.j] - AiC[self.j] @ u
        return self._out(main), np.stack([self._out(u[[i, i + k]]) for i in range(k)])


def shifts(n: int, reps: int, seed: int) -> np.ndarray:
    """Distinct non-zero circular shifts of n stints."""
    return np.random.default_rng(seed).choice(np.arange(1, n), size=min(reps, n - 1),
                                              replace=False)


def placebo_drops(m: ContextModel, masks: np.ndarray, by: np.ndarray, threads: int = 4
                  ) -> np.ndarray:
    """Leave-one-out estimates with the pattern slid by each shift: (shift, teammate, ...)."""
    def one(s):
        r = np.roll(masks, s, axis=0)
        return np.stack([m.drop(r[:, i]) for i in range(masks.shape[1])])
    with ThreadPoolExecutor(threads) as ex:
        return np.stack(list(ex.map(one, by)))


def judge(real: np.ndarray, placebo: np.ndarray, sharp_drop: float, family_p: float
          ) -> pd.DataFrame:
    """One row per check. `real` is (check,), `placebo` (shift, check).

    `below` is the fall relative to the placebo mean. The family p-value compares each check's
    standardized fall with the largest standardized fall over all checks in every shift.
    `detectable` is the smallest relative fall that could have passed both conditions.
    """
    mean, sd = placebo.mean(0), placebo.std(0, ddof=1)
    z, zp = (real - mean) / sd, (placebo - mean) / sd
    worst = zp.min(axis=1)
    n = len(placebo)
    out = pd.DataFrame({"estimate": real, "placebo_mean": mean, "placebo_sd": sd,
                        "p10": np.percentile(placebo, 10, axis=0),
                        "p90": np.percentile(placebo, 90, axis=0),
                        "below": 1 - real / mean,
                        "p_single": [(1 + (zp[:, i] <= z[i]).sum()) / (n + 1)
                                     for i in range(len(real))],
                        "p_family": [(1 + (worst <= v).sum()) / (n + 1) for v in z]})
    need = -np.quantile(worst, family_p) * sd / mean
    out["detectable"] = np.maximum(need, sharp_drop)
    out["sharp"] = (out.below >= sharp_drop) & (out.p_family <= family_p)
    return out


def calibrate(m: ContextModel, players: np.ndarray, share: tuple[float, float], reps: int,
              seed: int, threads: int = 4) -> pd.DataFrame:
    """Run leave-one-out on ordinary pairs: for each player, one random teammate who shared
    between share[0] and share[1] of his possessions. If the placebos are fair, `z` (first
    outcome, total) has mean 0 and standard deviation about 1."""
    def one(job):
        n, pid = job
        rng, v = np.random.default_rng([seed, n]), m.focus(pid)
        w = v.w[v.mine]
        ids = np.setdiff1d(np.unique(v.five), [pid])
        on = v.with_mates(list(ids))
        ok = np.flatnonzero((w @ on / w.sum() >= share[0]) & (w @ on / w.sum() <= share[1]))
        if not len(ok):
            return None
        i = rng.choice(ok)
        pl = np.array([v.drop(np.roll(on[:, i], s))[0, 2]
                       for s in shifts(len(w), reps, int(rng.integers(2**31)))])
        real = v.drop(on[:, i])[0, 2]
        return pid, ids[i], pl.mean() - real, (real - pl.mean()) / pl.std(ddof=1)
    with ThreadPoolExecutor(threads) as ex:
        rows = [r for r in ex.map(one, enumerate(players)) if r]
    return pd.DataFrame(rows, columns=["player_id", "teammate_id", "fall", "z"])


def drop_bootstrap(m: ContextModel, mask: np.ndarray, reps: int, seed: int, threads: int = 4
                   ) -> np.ndarray:
    """Game bootstrap of the first outcome's [off, def, total] without the masked stints.
    Same game draws as `rapm.game_bootstrap`."""
    keep = np.ones(len(m.w), bool)
    keep[m.mine[mask]] = False
    rng = np.random.default_rng(seed)
    games, inv = np.unique(m.d.groups, return_inverse=True)
    draws = [rng.multinomial(len(games), np.full(len(games), 1 / len(games)))
             for _ in range(reps)]

    def one(t):
        w = m.w * t[inv] * keep
        k = w > 0
        b, _ = rapm.solve(m.d.X[k], m.Y[k, 0], w[k], m.lam)
        return m._out(b[m.j][:, None])[0]
    with ThreadPoolExecutor(threads) as ex:
        return np.stack(list(ex.map(one, draws)))


def two_by_two(poss: pd.DataFrame, luck_pts: np.ndarray, team: int, pid: int, mate: int
               ) -> pd.DataFrame:
    """The team's results by who of the two was on, in games `pid` played."""
    d = poss.assign(adj=poss.points - luck_pts)
    d = d[d.game_id.isin(d.game_id[d[rapm.OFF + rapm.DEF].eq(pid).any(axis=1)].unique())]
    out = []
    for side, col, five in (("off", "off_team", rapm.OFF), ("def", "def_team", rapm.DEF)):
        q = d[d[col] == team]
        g = (q.assign(player=q[five].eq(pid).any(axis=1), mate=q[five].eq(mate).any(axis=1))
             .groupby(["player", "mate"])[[*rapm.STAT_COLS, "adj"]].sum())
        out.append(pd.DataFrame({"side": side, "poss": g.poss, "per100": 100 * g.points / g.poss,
                                 "per100_adj": 100 * g.adj / g.poss, "fg2": g.fgm2 / g.fga2,
                                 "fg3": g.fgm3 / g.fga3,
                                 "tov": g.tov / (g.poss + g.oreb)}).reset_index())
    return pd.concat(out, ignore_index=True)
