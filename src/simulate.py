"""How Hugo's offensive RAPM would evolve with more possessions (Test 7).

Synthetic seasons reuse the real 2025-26 stints. To reach a larger workload, whole stretches that
Hugo sat out are handed to them in place of the least-used teammate on the floor. For stints with
y = mu + X beta + e, e ~ N(0, sigma2 / poss), ridge estimates are linear in y, so one player's
estimate after any set of games is a' y with

    a = W (X v - weighted mean),   v = (X'WX + lam I)^-1 e_j.

It is therefore exactly normal given beta. We draw it from that distribution, jointly over the
checkpoints, instead of drawing every stint and refitting; a test checks the two agree. The other
players' true effects are drawn from the fitted model's posterior, N(b, sigma2 (X'WX + lam I)^-1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sp

from src import rapm

SIX = [*rapm.OFF, *rapm.DEF]


def boston_view(poss: pd.DataFrame, team: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows of `team`, whether it is on offense, its five) in play order."""
    off = (poss.off_team == team).to_numpy()
    rows = np.flatnonzero(off | (poss.def_team == team).to_numpy())
    five = np.where(off[rows, None], poss[rapm.OFF].to_numpy()[rows],
                    poss[rapm.DEF].to_numpy()[rows])
    return rows, off[rows], five


def expand(poss: pd.DataFrame, team: int, pid: int, off_poss: float, rng: np.random.Generator
           ) -> tuple[pd.DataFrame, np.ndarray]:
    """Give `pid` whole stretches they sat out, in games they played, until they reach `off_poss`
    offensive possessions. Returns the new possessions and a mask of the added rows."""
    rows, is_off, five = boston_view(poss, team)
    game, n = poss.game_id.to_numpy()[rows], poss.poss.to_numpy()[rows]
    ids, inv = np.unique(five, return_inverse=True)
    use = np.bincount(inv.ravel(), weights=np.repeat(n, 5))
    use = dict(zip(ids, use, strict=True))
    srt = np.sort(five, axis=1)
    new = np.r_[True, (srt[1:] != srt[:-1]).any(axis=1) | (game[1:] != game[:-1])]
    stretch = np.cumsum(new) - 1
    on = (five == pid).any(axis=1)
    played = np.isin(game, np.unique(game[on]))
    need = off_poss - n[on & is_off].sum()
    free = np.unique(stretch[~on & played])
    size = np.bincount(stretch, weights=n * is_off)
    order = rng.permutation(free)
    take = order[np.cumsum(size[order]) <= need] if need > 0 else order[:0]
    add = np.isin(stretch, take)
    out = {c: poss[c].to_numpy().copy() for c in SIX}
    for r, o, f in zip(rows[add], is_off[add], five[add], strict=True):
        spot = min(range(5), key=lambda i: use[f[i]])
        out[(rapm.OFF if o else rapm.DEF)[spot]][r] = pid
    added = np.zeros(len(poss), bool)
    added[rows[add]] = True
    return poss.assign(**out), added


def to_stints(poss: pd.DataFrame, added: np.ndarray, order: dict[int, int]) -> pd.DataFrame:
    """Stints in date order, with `added` marking the stretches handed to the player."""
    st = (poss.assign(added=added).groupby(["game_id", "off_team", *SIX, "added"], sort=False)
          .poss.sum().reset_index())
    st = st[st.poss > 0]
    return st.assign(y=0.0, order=st.game_id.map(order)).sort_values(
        "order", kind="stable").reset_index(drop=True)


class World:
    """What the simulation needs from the real season: effects, their posterior, noise."""

    def __init__(self, d: rapm.Design, y: np.ndarray, lam: float):
        Xw = d.X.multiply(d.w[:, None]).tocsr()
        A = (d.X.T @ Xw).toarray()
        self.players, self.lam = d.players, lam
        self.mu = float(d.w @ y / d.w.sum())
        reg = A + lam * np.eye(len(A))
        self.cho = sla.cholesky(reg, lower=True)
        self.beta = sla.cho_solve((self.cho, True), Xw.T @ (y - self.mu))
        inv = sla.cho_solve((self.cho, True), np.eye(len(A)))
        df = float(np.sum(inv * A))                         # effective parameters
        r = y - self.mu - d.X @ self.beta
        self.sigma2 = float(d.w @ r**2 / (len(y) - df))
        self.inv_diag = np.diag(inv)

    def draw(self, reps: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal((len(self.beta), reps))
        e = sla.solve_triangular(self.cho.T, z, lower=False)
        return self.beta[:, None] + np.sqrt(self.sigma2) * e


    def implied(self, j: int) -> np.ndarray:
        """Change in every other effect per unit of column j's true effect, given the season's
        data: if the player was really worse, the data say the teammates were better."""
        e = np.zeros(len(self.beta))
        e[j] = 1.0
        c = sla.cho_solve((self.cho, True), e)
        s = c / c[j]
        s[j] = 0.0
        return s


def weights(X: sp.csr_matrix, w: np.ndarray, ends: np.ndarray, j: int, lam: float) -> np.ndarray:
    """(stint, checkpoint): the vector `a` for column j, using the first `ends[c]` stints."""
    p = X.shape[1]
    A, out, start = np.zeros((p, p)), np.zeros((len(w), len(ends))), 0
    e = np.zeros(p)
    e[j] = 1.0
    for c, end in enumerate(ends):
        B = X[start:end]
        A += (B.T @ B.multiply(w[start:end, None]).tocsr()).toarray()
        v = sla.solve(A + lam * np.eye(p), e, assume_a="pos")
        f = X[:end] @ v
        out[:end, c] = w[:end] * (f - w[:end] @ f / w[:end].sum())
        start = end
    return out


def prepare(st: pd.DataFrame, ends: np.ndarray, world: World, pid: int) -> tuple:
    d = rapm.Design(st, world.players)
    j = int(np.flatnonzero(world.players == pid)[0])
    return d, weights(d.X, d.w, ends, j, world.lam)


def paths(st: pd.DataFrame, ends: np.ndarray, world: World, pid: int, reps: int,
          rng: np.random.Generator, ready: tuple | None = None) -> dict:
    """Pieces of the estimate at each checkpoint: the response to a unit of true offense in the
    player's ordinary stints and in the added ones, and (rep, checkpoint) draws of the rest.
    `ready` is `prepare` for the same stints, so that worlds sharing a λ can share it."""
    d, a = ready or prepare(st, ends, world, pid)
    j = int(np.flatnonzero(world.players == pid)[0])
    x = np.asarray(d.X[:, j].todense()).ravel()
    add = st.added.to_numpy(bool)
    others = world.draw(reps, rng)
    drawn = others[j].copy()
    others[j] = 0.0
    cov = world.sigma2 * (a.T @ (a / d.w[:, None]))
    noise = rng.standard_normal((reps, len(ends))) @ np.linalg.cholesky(
        cov + 1e-12 * np.trace(cov) * np.eye(len(ends))).T
    mine = d.X[:, j] + d.X[:, j + len(world.players)]
    on = np.asarray(mine.todense()).ravel() * d.w
    return {"link": (d.X.T @ a).T @ world.implied(j), "drawn": drawn,
            "own": a.T @ (x * ~add), "added": a.T @ (x * add),
            "rest": ((d.X.T @ a).T @ others).T + noise, "noise_sd": np.sqrt(np.diag(cov)),
            "poss": np.cumsum(on)[ends - 1]}


def estimates(p: dict, own: float, added: float | None = None) -> np.ndarray:
    """(rep, checkpoint) estimates; the same draws whatever the true effect."""
    return p["rest"] + own * p["own"] + (own if added is None else added) * p["added"]


def linked(p: dict, own: float) -> np.ndarray:
    """`estimates`, with the other players' true effects conditioned on this one as well as on
    the real season (they are drawn regardless of it in `estimates`)."""
    return estimates(p, own) + np.outer(own - p["drawn"], p["link"])


def separated_at(poss: np.ndarray, hi: np.ndarray, lo: np.ndarray, q: list[float]
                 ) -> float | None:
    """First possession count (interpolated) from which hi's lower percentile stays above lo's
    upper one; None if that doesn't happen by the last checkpoint."""
    gap = np.percentile(hi, q[0], axis=0) - np.percentile(lo, q[1], axis=0)
    if gap[-1] < 0:
        return None
    below = np.flatnonzero(gap < 0)
    if not len(below):
        return float(poss[0])
    i = below[-1]
    return float(np.interp(0.0, gap[i:i + 2], poss[i:i + 2]))
