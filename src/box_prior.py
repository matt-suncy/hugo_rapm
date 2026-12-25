"""Box-score prior and prior-informed RAPM (analysis plan Test 3).

Prior. Each player's offense and defense are modelled as box stats plus a remainder,

    beta = G g + u,      ridge penalty on u only,

fitted together with RAPM over the seasons before the primary one (`joint`). The plan's literal
version, regressing finished RAPM on box stats (`regress`), understates g because that RAPM has
already been pulled toward zero. Players below the "established" cut share one replacement-level
term instead of box stats, so small samples don't drive g.

Box stats are padded rates minus the league rate of the same seasons, in percentage points
(true shooting is rebuilt from padded 3P%, rim, other 2P and FT%). Counts are summed per player
first; pbpstats percentage columns are never averaged.

Prior-informed RAPM shrinks toward the prior instead of zero. With S = X'WX + λI,

    beta(scale) = S^-1 X'Wy + scale * λ S^-1 b0,

so estimates are linear in the prior, and 1 - λ (S^-1)_jj is the weight the data gets in player
j's own estimate. Defense columns are points allowed, so their prior enters with the sign flipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg as sla

from src import rapm
from src.stabilize import fit_beta_binomial, oos_k, season_counts

FEATURES = ("usg", "ts", "ast", "tov", "oreb", "dreb", "stl", "blk", "fg3_rate", "ftr")
NEW_STATS = ("usg", "ast", "dreb", "stl", "blk", "fg3_rate")      # k not in stabilize_k.csv
SHOOTING = {"fg3": 3, "fg2_rim": 2, "fg2_nonrim": 2, "ft": 1}


def box_counts(tot: pd.DataFrame) -> pd.DataFrame:
    """(m, n) per player for the stats section 4.4 didn't cover, plus those it did."""
    num = tot.select_dtypes("number").columns.drop("EntityId")
    t = tot[["EntityId", *num]].fillna(0).groupby("EntityId").sum()
    fga = t.FG2A + t.FG3A
    new = {"usg": (fga + 0.44 * t.FTA + t.Turnovers, t.OffPoss), "ast": (t.Assists, t.OffPoss),
           "dreb": (t.DefRebounds, t.DefPoss), "stl": (t.Steals, t.DefPoss),
           "blk": (t.Blocks, t.DefPoss), "fg3_rate": (t.FG3A, fga)}
    rows = [pd.DataFrame({"player_id": t.index, "stat": s, "m": m.to_numpy(float),
                          "n": n.to_numpy(float)}) for s, (m, n) in new.items()]
    return pd.concat([season_counts(tot), *rows], ignore_index=True)


def estimate_k(counts: pd.DataFrame, k_grid: list[float], seasons: list[str]) -> pd.DataFrame:
    """k for NEW_STATS by two of section 4.4's methods; `counts` has a season column."""
    rows = []
    for s in NEW_STATS:
        c = counts[(counts.stat == s) & (counts.n >= 1)]
        c = c.assign(n=c.n.round(), m=np.minimum(c.m.round(), c.n.round()))
        bb = float(np.median([fit_beta_binomial(d.m, d.n)[1] for _, d in c.groupby("season")]))
        o = oos_k(c, k_grid, seasons)
        rows.append({"stat": s, "k_beta_binomial": bb, "k_oos": o["k"], "at_edge": o["at_edge"],
                     "k_chosen": float(np.sqrt(bb * o["k"]))})
    return pd.DataFrame(rows)


def features(counts: pd.DataFrame, k: pd.Series | None) -> pd.DataFrame:
    """Per player: FEATURES as deviations from the league, in percentage points. `counts` may
    cover several seasons; each is compared with its own league rate. k=None means raw."""
    c = counts[counts.n > 0]
    lg = c.groupby(["season", "stat"])[["m", "n"]].sum()
    c = c.join((lg.m / lg.n).rename("p"), on=["season", "stat"])
    c = c.assign(exp=c.n * c.p)
    g = c.groupby(["stat", "player_id"])[["m", "n", "exp"]].sum()
    pad = 0.0 if k is None else g.index.get_level_values("stat").map(k).to_numpy(float)
    dev = ((g.m - g.exp) / (g.n + pad)).unstack("stat").fillna(0.0)
    n, exp = g.n.unstack("stat").fillna(0.0), g.exp.unstack("stat").fillna(0.0)
    tsa = 2 * (n.fg3 + n.fg2_rim + n.fg2_nonrim + 0.44 * n.ft)
    pts = sum(v * (exp[s] + n[s] * dev[s]) for s, v in SHOOTING.items())
    # league true shooting of the player's own seasons, weighted by their attempts
    a = c[c.stat.isin(SHOOTING)].assign(
        pts=lambda d: d.m * d.stat.map(SHOOTING),
        tsa=lambda d: 2 * d.n * np.where(d.stat == "ft", 0.44, 1.0))
    s = a.groupby("season")[["pts", "tsa"]].sum()
    own = a.groupby(["player_id", "season"]).tsa.sum().reset_index()
    own["lg"] = own.tsa * own.season.map(s.pts / s.tsa)
    own = own.groupby("player_id")[["lg", "tsa"]].sum()
    dev["ts"] = np.where(tsa > 0, pts / tsa.where(tsa > 0, 1) - (own.lg / own.tsa).reindex(
        dev.index), 0.0)
    return 100 * dev[list(FEATURES)].fillna(0.0)


def design_prior(players: np.ndarray, feats: pd.DataFrame, regular: np.ndarray) -> np.ndarray:
    """G: box stats for regulars, one shared level for everyone else; offense block then
    defense block (defense in points allowed, like the design matrix)."""
    f = feats.reindex(players).fillna(0.0).to_numpy() * regular[:, None]
    f = np.column_stack([f, ~regular])
    z = np.zeros_like(f)
    return np.block([[f, z], [z, f]])


class Moments:
    """X'WX and X'Wr with an unpenalized intercept projected out."""

    def __init__(self, d: rapm.Design, r: np.ndarray, keep: np.ndarray | None = None):
        X, w, r = (d.X, d.w, r) if keep is None else (d.X[keep], d.w[keep], r[keep])
        Xw = X.multiply(w[:, None]).tocsr()
        self.A, self.b = (X.T @ Xw).toarray(), Xw.T @ r
        self.x1, self.r1 = np.asarray(Xw.sum(axis=0)).ravel(), float(w @ r)
        self.rr, self.W, self.n = float(w @ r**2), float(w.sum()), len(w)

    def minus(self, o: Moments) -> Moments:
        m = object.__new__(Moments)
        for a in ("A", "b", "x1", "r1", "rr", "W", "n"):
            setattr(m, a, getattr(self, a) - getattr(o, a))
        return m

    def centred(self) -> tuple[np.ndarray, np.ndarray]:
        return self.A - np.outer(self.x1, self.x1) / self.W, self.b - self.x1 * self.r1 / self.W

    def sse(self, beta: np.ndarray, a: float) -> float:
        """Weighted squared error of r - a - X beta."""
        return float(self.rr - 2 * a * self.r1 - 2 * beta @ self.b + a * a * self.W
                     + 2 * a * (self.x1 @ beta) + beta @ self.A @ beta)


def joint(m: Moments, G: np.ndarray, lam: float) -> dict:
    """Fit beta = G g + u with ridge on u. Returns g, its covariance and beta."""
    A, b = m.centred()
    cho = sla.cho_factor(A + lam * np.eye(len(A)))
    AG = A @ G
    M = G.T @ AG - AG.T @ sla.cho_solve(cho, AG)
    g = np.linalg.solve(M, G.T @ b - AG.T @ sla.cho_solve(cho, b))
    beta = G @ g + sla.cho_solve(cho, b - AG @ g)
    a = (m.r1 - m.x1 @ beta) / m.W
    sigma2 = m.sse(beta, a) / m.n
    return {"g": g, "cov": sigma2 * np.linalg.inv(M), "beta": beta, "a": a, "sigma2": sigma2}


def cv_joint(d: rapm.Design, r: np.ndarray, G: np.ndarray | None, grid: list[float], folds: int,
             seed: int) -> tuple[pd.DataFrame, Moments]:
    """Game-grouped CV error per λ, for the joint fit (or plain ridge if G is None)."""
    games, inv = np.unique(d.groups, return_inverse=True)
    f = (np.random.default_rng(seed).permutation(len(games)) % folds)[inv]
    parts = [Moments(d, r, f == k) for k in range(folds)]
    full = Moments(d, r)
    out = []
    for lam in grid:
        sse = 0.0
        for p in parts:
            tr = full.minus(p)
            if G is None:
                A, b = tr.centred()
                beta = sla.solve(A + lam * np.eye(len(A)), b, assume_a="pos")
                a = (tr.r1 - tr.x1 @ beta) / tr.W
            else:
                j = joint(tr, G, lam)
                beta, a = j["beta"], j["a"]
            sse += p.sse(beta, a)
        out.append({"lambda": lam, "wmse": sse / full.W})
    return pd.DataFrame(out), full


def regress(coefs: pd.DataFrame, feats: pd.DataFrame, folds: int, seed: int
            ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """The plan's literal prior: possession-weighted regression of finished RAPM (off, def)
    on box stats. Also the correlation with RAPM for players left out of the fit."""
    d = coefs.merge(feats, left_on="player_id", right_index=True)
    X = np.column_stack([d[list(FEATURES)], np.ones(len(d))])
    s = np.sqrt(d.poss_on.to_numpy(float))
    f = np.random.default_rng(seed).permutation(len(d)) % folds
    fit, held = {}, {}
    for c in ("off", "def"):
        y = d[c].to_numpy()

        def ls(k, y=y):
            return np.linalg.lstsq(X[k] * s[k, None], y[k] * s[k], rcond=None)[0]
        fit[c] = ls(np.ones(len(d), bool))
        pred = np.zeros(len(d))
        for j in range(folds):
            pred[f == j] = X[f == j] @ ls(f != j)
        held[c] = float(np.corrcoef(pred, y)[0, 1])
    return fit, held


def centre(off: np.ndarray, dfn: np.ndarray, d: rapm.Design) -> np.ndarray:
    """b0 for `rapm.solve` from offense and defense priors (positive = good), each shifted to a
    possession-weighted mean of zero so the prior can't move the league level."""
    u = d.X.T @ d.w
    o, q = u[: d.m], u[d.m:]
    return np.r_[off - o @ off / o.sum(), -(dfn - q @ dfn / q.sum())]


class PriorFit:
    """Prior-informed RAPM on one season for any prior scale and strength. Scale 0 is
    `rapm.fit` exactly."""

    def __init__(self, d: rapm.Design, y: np.ndarray, b0: np.ndarray):
        self.d, self.b0 = d, b0
        Xw = d.X.multiply(d.w[:, None]).tocsr()
        self.A = (d.X.T @ Xw).toarray()
        self.b = Xw.T @ (y - np.average(y, weights=d.w))

    def at(self, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(estimates with no prior, change per unit of prior scale, data weight per column)."""
        inv = sla.inv(self.A + lam * np.eye(len(self.A)))
        return inv @ self.b, lam * (inv @ self.b0), 1 - lam * np.diag(inv)


def cv_prior(d: rapm.Design, y: np.ndarray, b0: np.ndarray, grid: list[float], folds: int,
             seed: int) -> pd.DataFrame:
    """`rapm.cv_lambda` (same folds) for shrinking toward b0."""
    rng = np.random.default_rng(seed)
    games, inv = np.unique(d.groups, return_inverse=True)
    f = (rng.permutation(len(games)) % folds)[inv]
    full, parts = Moments(d, y), [Moments(d, y, f == k) for k in range(folds)]
    out = []
    for lam in grid:
        sse = 0.0
        for p in parts:
            tr = full.minus(p)
            mu = tr.r1 / tr.W
            rhs = tr.b - mu * tr.x1 - tr.A @ b0
            beta = b0 + sla.solve(tr.A + lam * np.eye(len(b0)), rhs, assume_a="pos")
            sse += p.sse(beta, mu)
        out.append({"lambda": lam, "wmse": sse / full.W})
    return pd.DataFrame(out)


def implied_weight(target: float, x: float, m: float) -> float:
    """w in target = w x + (1 - w) m."""
    return (target - m) / (x - m)


def decide(prior: float, w: float, tc: dict) -> str:
    if prior <= tc["strongly_negative"] and 0 <= w <= tc["low_weight"]:
        return "location_and_strength"
    return "something_else" if prior >= tc["near_zero"] else "partial"
