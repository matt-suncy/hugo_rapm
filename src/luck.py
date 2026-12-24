"""Expected 3P and FT makes, and luck-adjusted points (analysis plan Test 2).

Every attempt stays in the data; only its make/miss is replaced by an expected value:

    points_adj = points - 3 * sum(made3 - x3) - sum(madeFT - xFT)

  * Shooter skill: the padded rate (section 4.4) over the shooter's earlier games only, so
    neither this game nor anything after it leaks into the expectation. Older seasons are
    down-weighted by `decay` per season.
  * x3: logistic model of logit(skill), log prior attempts and shot context (corner,
    distance, shot type, second chance, after a turnover), cross-fitted over games of the
    same season, so each shot is scored by coefficients that never saw its game. Prior
    attempts matter because low-volume shooters are worse than the league mean that the
    padding pulls them toward.
  * xFT: the padded FT%.

Play-by-play labels that depend on the result are kept out of the context: `assisted`
exists only on makes; "bank" is mostly added to shots that went in; "running" and
"fastbreak" mark nearly the same threes, but where they disagree the result shows through
(fastbreak only: 54% made; running only: 18%; 2025-26).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from src import config, ingest
from src.stabilize import stable_rate

SHOT_TYPES = ("pullup", "step back", "fadeaway", "turnaround")
SITUATIONS = ("2ndchance", "fromturnover")


def load_shots(seasons: list[str]) -> pd.DataFrame:
    """3PA and FTA of the given seasons with season, game date and distance in feet."""
    out = []
    for s in seasons:
        d = pd.read_parquet(config.PROCESSED / f"shots_{s}.parquet")
        d = d[d.value != 2]
        dates = ingest.archive("shotdetail", s).drop_duplicates("GAME_ID")
        dates = dates.set_index("GAME_ID").GAME_DATE.astype(int)
        out.append(d.assign(season=s, date=d.game_id.map(dates)))
    df = pd.concat(out, ignore_index=True)
    if df.date.isna().any():
        raise ValueError("games without a date in shotdetail")
    df["made"] = df.made.astype(bool)
    df["dist_ft"] = np.hypot(df.loc_x.astype(float), df.loc_y.astype(float)) / 10
    return df


# --------------------------------------------------------------------------- shooter skill

def prior_counts(shots: pd.DataFrame, decay: float, use: pd.Series | None = None
                 ) -> pd.DataFrame:
    """(m0, n0) makes and attempts before each shot's game, aligned to `shots`.

    Same-season games count fully; a season g seasons back counts decay**g. Shots where
    `use` is False get a prior but don't add to anyone's record.
    """
    key = ["shooter_id", "season", "date", "game_id"]
    use = pd.Series(True, index=shots.index) if use is None else use
    g = (shots[key].assign(m=(shots.made & use).astype(int), n=use.astype(int))
         .groupby(key)[["m", "n"]].sum().reset_index().sort_values(key))
    by = g.groupby(["shooter_id", "season"])[["m", "n"]]
    g[["m0", "n0"]] = by.cumsum() - g[["m", "n"]]
    carry = []
    seasons = sorted(shots.season.unique())
    tot = by.sum()
    for c in ("m", "n"):
        w = tot[c].unstack("season", fill_value=0).reindex(columns=seasons, fill_value=0)
        acc = pd.DataFrame(0.0, index=w.index, columns=seasons)
        for a, b in zip(seasons, seasons[1:], strict=False):
            gap = config.season_start_year(b) - config.season_start_year(a)
            acc[b] = decay**gap * (acc[a] + w[a])
        carry.append(acc.stack().rename(f"c{c}"))
    g = g.join(pd.concat(carry, axis=1), on=["shooter_id", "season"])
    g["m0"] += g.cm
    g["n0"] += g.cn
    return shots[key].merge(g, on=key, how="left", validate="many_to_one")[
        ["m0", "n0"]].set_index(shots.index)


def season_other_games(shots: pd.DataFrame, use: pd.Series | None = None) -> pd.DataFrame:
    """(m0, n0) from the shooter's other games of the same season (sensitivity check)."""
    use = pd.Series(True, index=shots.index) if use is None else use
    m, n = (shots.made & use).astype(int), use.astype(int)
    s = [shots.shooter_id, shots.season]
    g = [*s, shots.game_id]
    return pd.DataFrame({
        "m0": m.groupby(s).transform("sum") - m.groupby(g).transform("sum"),
        "n0": n.groupby(s).transform("sum") - n.groupby(g).transform("sum")})


def previous_league_mean(shots: pd.DataFrame) -> pd.Series:
    """League rate of the season before each shot's (own season for the first one)."""
    rate = shots.groupby("season").made.mean().sort_index()
    return shots.season.map(rate.shift(1).fillna(rate))


def log_loss(y, p) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tune_decay(shots: pd.DataFrame, k: float, grid: list[float], seasons: list[str]) -> dict:
    """Decay with the lowest log loss of the padded rate over `seasons`."""
    p_lg, test = previous_league_mean(shots), shots.season.isin(seasons)
    curve = {}
    for d in grid:
        c = prior_counts(shots, d)
        curve[float(d)] = log_loss(shots.made[test],
                                   stable_rate(c.m0, c.n0, p_lg, k)[test.to_numpy()])
    return {"decay": min(curve, key=curve.get), "curve": curve}


# --------------------------------------------------------------------------- expected 3P

def zone_features(t: pd.DataFrame, bins: list[float]) -> pd.DataFrame:
    """Corner flag plus distance bins for the rest (first bin is the reference)."""
    corner = t.zone.fillna("").str.contains("Corner").to_numpy()
    # a handful of threes have no location: treat them as the reference bin
    b = np.where(corner | t.dist_ft.isna(), 0, np.digitize(t.dist_ft.fillna(0), bins))
    x = {"corner": corner.astype(float)}
    for i in range(1, len(bins) + 1):
        x[f"dist_{bins[i - 1]:g}+"] = (b == i).astype(float)
    return pd.DataFrame(x, index=t.index)


def context_features(t: pd.DataFrame, bins: list[float]) -> pd.DataFrame:
    x = zone_features(t, bins)
    desc = t.descriptor.fillna("").astype(str)
    for s in SHOT_TYPES:
        x[s] = desc.str.contains(s, regex=False).astype(float)
    for q in SITUATIONS:
        x[q] = t.qualifiers.str.contains(q, regex=False).astype(float)
    return x


def cross_fit(x: pd.DataFrame, y: pd.Series, games: pd.Series, folds: int, seed: int
              ) -> tuple[np.ndarray, pd.Series]:
    """Out-of-fold make probabilities (folds are whole games) and full-sample coefficients."""
    rng = np.random.default_rng(seed)
    ids = np.unique(games)
    fold = games.map(dict(zip(ids, rng.permutation(len(ids)) % folds, strict=True))).to_numpy()
    X, Y = x.to_numpy(float), y.to_numpy(int)

    def model():
        return LogisticRegression(C=1e3, max_iter=2000)

    p = np.empty(len(Y))
    for f in range(folds):
        p[fold == f] = model().fit(X[fold != f], Y[fold != f]).predict_proba(X[fold == f])[:, 1]
    full = model().fit(X, Y)
    coef = pd.Series(np.r_[full.intercept_, full.coef_[0]], index=["intercept", *x.columns])
    return p, coef


def expected_threes(t: pd.DataFrame, skill: np.ndarray, attempts: np.ndarray,
                    features: pd.DataFrame, folds: int, seed: int
                    ) -> tuple[np.ndarray, pd.Series]:
    x = features.assign(skill=logit(np.clip(skill, 0.01, 0.99)),
                        log_attempts=np.log1p(np.asarray(attempts, float)))
    return cross_fit(x, t.made, t.game_id, folds, seed)


def calibration(y, p) -> dict:
    """Brier score, log loss, mean error, and the slope of the outcome on logit(p)
    (1 = right spread; below 1 = predictions too spread out)."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0.01, 0.99)
    slope = LogisticRegression(C=1e6).fit(logit(p)[:, None], y.astype(int)).coef_[0, 0]
    return {"n": len(y), "brier": float(np.mean((y - p) ** 2)), "log_loss": log_loss(y, p),
            "actual": float(y.mean()), "expected": float(p.mean()), "slope": float(slope)}


# --------------------------------------------------------------------------- luck

def row_luck(poss: pd.DataFrame, shots: pd.DataFrame, luck: np.ndarray) -> np.ndarray:
    """Sum per-shot luck points onto possession rows (aligned to `poss`)."""
    s = pd.Series(np.asarray(luck, float)).groupby(shots.row_id.to_numpy()).sum()
    return poss.row_id.map(s).fillna(0.0).to_numpy()


def second_chance_value(poss: pd.DataFrame, shots: pd.DataFrame) -> float:
    """Second-chance points per missed shot that could be rebounded. A made three gives
    this up, so its net value is 3 minus it (sensitivity check only)."""
    second = shots.qualifiers.str.contains("2ndchance", regex=False) & shots.made.astype(bool)
    return float(shots.value[second].sum() / poss.oreb_available.sum())


# --------------------------------------------------------- side check: defender distance

BUCKETS = ("close", "open", "wide")


def openness(threes: pd.DataFrame, buckets: pd.DataFrame, hid: int, reps: int, seed: int
             ) -> dict:
    """How open a team's threes were with player `hid` on the floor.

    `threes`: the team's 3PA with game_id, shooter_id and `on` (hid on the floor).
    `buckets`: league-wide `ingest.defender_buckets` for the same games.

    Openness of a player-game is the 3P% its defender-distance mix would give at league
    average shooting. The source doesn't say which shot was which, so teammates' on-off
    difference comes from regressing it on the share of the shooter's threes that game
    taken with hid on, with shooter and game effects. hid's own threes are all "on", so they
    are compared with the league average instead. `combined` weights the two by attempts.
    Differences are in percentage points; draws resample the team's games.
    """
    a, m = (buckets[[f"{s}_{b}" for b in BUCKETS]].to_numpy(float) for s in "am")
    rate = m.sum(0) / a.sum(0)
    lg = np.array([a.sum(0) @ rate, a.sum(0)[2]]) / a.sum()        # implied 3P%, wide share
    n = a.sum(1)
    b = buckets.assign(n=n, implied=a @ rate / np.where(n > 0, n, 1),
                       wide=a[:, 2] / np.where(n > 0, n, 1))
    g = (threes.groupby(["game_id", "shooter_id"]).on.agg(["size", "sum"]).reset_index()
         .merge(b[b.n > 0], on=["game_id", "shooter_id"]))
    game, games = pd.factorize(g.game_id)
    own = (g.shooter_id == hid).to_numpy()
    t = g[~own]
    y, y_own = t[["implied", "wide"]].to_numpy(), g.loc[own, ["implied", "wide"]].to_numpy()
    x = np.column_stack([t["sum"] / t["size"], pd.get_dummies(t.shooter_id),
                         pd.get_dummies(t.game_id).iloc[:, 1:]]).astype(float)

    def estimate(times: np.ndarray) -> np.ndarray:
        """[teammates, own, combined] x [implied 3P%, wide-open share]."""
        wt, wo = t.n * times[game[~own]], g.n[own] * times[game[own]]
        sw = np.sqrt(wt.to_numpy())[:, None]
        mates = np.linalg.lstsq(x * sw, y * sw, rcond=None)[0][0]
        mine = wo.to_numpy() @ y_own / wo.sum() - lg
        n_mates = (t["sum"] * times[game[~own]]).sum()
        n_mine = (g["size"][own] * times[game[own]]).sum()
        return 100 * np.stack([mates, mine, (n_mates * mates + n_mine * mine)
                               / (n_mates + n_mine)])

    rng, k = np.random.default_rng(seed), len(games)
    est = estimate(np.ones(k))
    draws = np.stack([estimate(np.bincount(rng.integers(0, k, k), minlength=k))
                      for _ in range(reps)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    out = {who: {what: {"est": est[i, j], "p2.5": lo[i, j], "p97.5": hi[i, j],
                        "se": draws[:, i, j].std()}
                 for j, what in enumerate(("implied", "wide"))}
           for i, who in enumerate(("teammates", "own", "combined"))}
    return {**out, "bucket_3p": dict(zip(BUCKETS, rate, strict=True)), "league_wide": lg[1],
            "covered": n.sum(), "n_on_teammates": int(t["sum"].sum()),
            "n_on_own": int(g["size"][own].sum())}
