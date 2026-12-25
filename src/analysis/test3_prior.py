"""Test 3: how much of LEBRON's low offensive number is its prior (H4)?

A box-score prior is trained on the seasons before Hugo's (src/box_prior.py), applied to Hugo's
2025-26 box stats, and used as the target that ridge RAPM shrinks toward. The branch rests on two
numbers fixed in config.yaml `test3` before the prior was computed: their offensive prior, and the
data weight w that would turn it into published LEBRON offense. LEBRON's own prior isn't public,
so this shows what a prior like it does; it doesn't rebuild LEBRON.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.linalg as sla  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from src import box_prior as bp  # noqa: E402
from src import config, factors, ingest, luck, rapm  # noqa: E402
from src.analysis import common  # noqa: E402
from src.analysis.test2_luck import expected_shots, interval  # noqa: E402

TARGETS = ("raw", "adj")
TARGET_LABELS = {"raw": "Raw points", "adj": "Luck-adjusted points"}
JOBS = 4
FEATURE_LABELS = {"usg": "Usage", "ts": "True shooting", "ast": "Assists", "tov": "Turnovers",
                  "oreb": "Offensive rebounds", "dreb": "Defensive rebounds", "stl": "Steals",
                  "blk": "Blocks", "fg3_rate": "Share of shots from 3",
                  "ftr": "Free throw rate"}


def parallel(fn, calls: list[tuple]) -> list:
    """[fn(*c) for c in calls], in separate processes."""
    with ProcessPoolExecutor(JOBS) as ex:
        return list(ex.map(fn, *zip(*calls, strict=True)))


def on_court(poss: pd.DataFrame) -> pd.Series:
    on = poss.melt(id_vars="poss", value_vars=rapm.OFF + rapm.DEF, value_name="player_id")
    return on.groupby("player_id").poss.sum()


def train(cfg: dict, counts: pd.DataFrame, k: pd.Series) -> dict:
    """Prior coefficients from the seasons before the primary one, three ways."""
    tc, folds, seed = cfg["test3"], cfg["rapm"]["cv_folds"], cfg["seed"]
    seasons = cfg["seasons"]["history"]
    st, on = [], []
    for s in seasons:
        poss = common.load_possessions(s)
        a = rapm.stints(poss, exclude_garbage=cfg["rapm"]["exclude_garbage_time"])
        st.append(a.assign(y=a.y - np.average(a.y, weights=a.poss)))    # league level by season
        on.append(on_court(poss))
    d = rapm.Design(pd.concat(st, ignore_index=True))
    on = pd.concat(on).groupby(level=0).sum().reindex(d.players).to_numpy(float)
    reg = on >= tc["established_min_possessions"]
    c = counts[counts.season.isin(seasons)]
    out = {"n_established": int(reg.sum()), "n_players": d.m, "on": pd.Series(on, d.players)}
    grid = tc["train_lambda_grid"]
    F = {"stabilized": bp.features(c, k), "raw": bp.features(c, None)}
    Gs = {kind: bp.design_prior(d.players, f, reg) for kind, f in F.items()}
    cvs = parallel(bp.cv_joint, [(d, d.y, G, grid, folds, seed) for G in (None, *Gs.values())])
    plain, full = cvs[0]
    out["cv"] = {"ridge": plain}
    for (kind, G), (cv, _) in zip(Gs.items(), cvs[1:], strict=True):
        f = F[kind]
        lam = float(cv.loc[cv.wmse.idxmin(), "lambda"])
        j = bp.joint(full, G, lam)
        out["cv"][kind] = cv
        out[kind] = {"g": j["g"], "cov": j["cov"], "lambda": lam, "feats": f}
    lam = float(plain.loc[plain.wmse.idxmin(), "lambda"])
    A, b = full.centred()
    beta = sla.solve(A + lam * np.eye(len(A)), b, assume_a="pos")
    coefs = rapm.coefficients(d, beta).assign(poss_on=on)[reg]
    fit, held = bp.regress(coefs, out["stabilized"]["feats"], folds, seed)
    out["regress"] = {"off": fit["off"], "def": fit["def"], "held_out_r": held, "lambda": lam}
    return out


def split_g(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(offense, defense) coefficients, FEATURES then replacement level; positive = good."""
    n = len(bp.FEATURES) + 1
    return g[:n], -g[n:]


def prior_table(players: np.ndarray, feats: pd.DataFrame, regular: np.ndarray, go: np.ndarray,
                gd: np.ndarray) -> pd.DataFrame:
    f = feats.reindex(players).fillna(0.0).to_numpy() * regular[:, None]
    f = np.column_stack([f, ~regular])
    return pd.DataFrame({"off": f @ go, "def": f @ gd}, index=players)


def draw_prior(counts: pd.DataFrame, k: pd.Series, t: dict, shift: float, hid: int, reps: int,
               seed: int) -> np.ndarray:
    """Their offensive prior with both of its uncertainties: coefficients (their covariance) and
    their true rates (beta posterior given their counts and the padding)."""
    rng = np.random.default_rng(seed)
    n = len(bp.FEATURES)
    g = rng.multivariate_normal(t["g"][:n], t["cov"][:n, :n], size=reps)
    p = counts.groupby("stat")[["m", "n"]].sum()
    p = p.m / p.n
    c = counts.reset_index(drop=True)
    mine = c.index[c.player_id == hid]
    h = c.loc[mine]
    pl, kk = h.stat.map(p).to_numpy(), h.stat.map(k).to_numpy()
    a, b = h.m + kk * pl, h.n - h.m + kk * (1 - pl)
    out = np.empty(reps)
    for i in range(reps):
        # the league rate shouldn't move with their draw, so their row is swapped in after it is set
        c.loc[mine, "m"] = h.n * rng.beta(a, b)
        out[i] = bp.features(c, None).loc[hid].to_numpy() @ g[i] - shift
    return out


def bootstrap(d: rapm.Design, Y: np.ndarray, b0: np.ndarray, lam_x: float, lam: float, j: int,
              reps: int, seed: int, part: int = 0, parts: int = 1) -> np.ndarray:
    """Game resamples of their offense: (rep, target, [x, no prior, full prior]). `part` of
    `parts` does every parts-th resample; the draws are the same however it is split."""
    out = np.full((reps, Y.shape[1], 3), np.nan)
    eye = np.arange(d.X.shape[1])
    for r, times in enumerate(factors.game_counts(d.groups, reps, seed)):
        if r % parts != part:
            continue
        keep = times > 0
        X, w = d.X[keep], d.w[keep] * times[keep]
        Xw = X.multiply(w[:, None]).tocsr()
        A = (X.T @ Xw).toarray()
        b = Xw.T @ (Y[keep] - (w @ Y[keep]) / w.sum())
        A[eye, eye] += lam_x
        out[r, :, 0] = sla.solve(A, b, assume_a="pos")[j]
        A[eye, eye] += lam - lam_x
        s = sla.solve(A, np.column_stack([b, lam * b0]), assume_a="pos")[j]
        out[r, :, 1], out[r, :, 2] = s[:-1], s[:-1] + s[-1]
    return out


def compute() -> dict:
    cfg = config.load()
    rc, tc, seed = cfg["rapm"], cfg["test3"], cfg["seed"]
    hid, primary = cfg["player"]["id"], cfg["seasons"]["primary"]
    t1, t2 = common.load_result("test1"), common.load_result("test2")
    lam, target = t1["lambda"], cfg["published_hugo"]["lebron"]["off"]
    lam_x = tc["signal_multiplier"] * lam
    seasons = [*cfg["seasons"]["totals_history"], primary]
    counts = pd.concat([bp.box_counts(ingest.pbpstats_totals(s)).assign(season=s)
                        for s in seasons], ignore_index=True)
    new_k = bp.estimate_k(counts, cfg["stabilize"]["k_grid"], seasons)
    k = pd.concat([pd.read_csv(config.PROCESSED / "stabilize_k.csv").set_index("stat").k_chosen,
                   new_k.set_index("stat").k_chosen])
    tr = train(cfg, counts, k)

    # the primary season, raw and luck-adjusted
    poss = common.load_possessions(primary)
    if rc["exclude_garbage_time"]:
        poss = poss[~poss.garbage_time].reset_index(drop=True)
    x = expected_shots(cfg)
    luck_pts = sum(luck.row_luck(poss, x[s]["shots"], v * (x[s]["shots"].made - x[s]["p"][m]))
                   for s, v, m in (("fg3", 3, "full"), ("ft", 1, "stable")))
    st = rapm.stints(poss.assign(points_adj=poss.points - luck_pts), value_col="points_adj")
    d = rapm.Design(st)
    Y = np.column_stack([100 * st.points / st.poss, st.y])
    j = int(np.flatnonzero(d.players == hid)[0])
    on = on_court(poss).reindex(d.players).to_numpy(float)
    regular = on >= tc["regular_min_possessions"]
    cur = counts[counts.season == primary]
    feats = {"stabilized": bp.features(cur, k), "raw": bp.features(cur, None)}

    # their prior, by method
    priors, b0, shift = {}, {}, {}
    co = {"stabilized": split_g(tr["stabilized"]["g"]), "raw": split_g(tr["raw"]["g"]),
          "regress": tuple(np.append(tr["regress"][c][:-1], 0.0) for c in ("off", "def"))}
    # the regression's intercept applies to everyone, so centring removes it
    for m, (go, gd) in co.items():
        p = prior_table(d.players, feats["raw" if m == "raw" else "stabilized"], regular, go, gd)
        b0[m] = bp.centre(p.off.to_numpy(), p["def"].to_numpy(), d)
        priors[m] = pd.DataFrame({"off": b0[m][: d.m], "def": -b0[m][d.m:]}, index=d.players)
        shift[m] = float(p.off.iloc[j] - priors[m].off.iloc[j])
    m = "raw_inputs"          # stabilized coefficients, their unpadded box stats
    p = prior_table(d.players, feats["raw"], regular, *co["stabilized"])
    b0[m] = bp.centre(p.off.to_numpy(), p["def"].to_numpy(), d)
    priors[m] = pd.DataFrame({"off": b0[m][: d.m], "def": -b0[m][d.m:]}, index=d.players)

    # 2D grid; estimates are linear in the prior scale
    mults = sorted({*tc["strength_multipliers"], *rc["lambda_sensitivity_multipliers"]})
    grid, own = [], {}
    for ti, tgt in enumerate(TARGETS):
        fit = bp.PriorFit(d, Y[:, ti], b0["stabilized"])
        for mult in mults:
            base, per, wt = fit.at(mult * lam)
            own[mult] = float(wt[j])
            for s in tc["prior_scales"]:
                e = base + s * per
                grid.append({"target": tgt, "multiplier": mult, "scale": s, "off": e[j],
                             "def": -e[d.m + j]})
    grid = pd.DataFrame(grid)
    zero = grid[grid.scale == 0].set_index(["target", "multiplier"])
    for r in t1["lambda_sensitivity"]:
        if abs(zero.off["raw", r["multiplier"]] - r["off"]) > 1e-6 or \
                abs(zero["def"]["raw", r["multiplier"]] - r["def"]) > 1e-6:
            raise SystemExit("scale 0 does not match Test 1; rerun it")
    if abs(zero.off["adj", 1.0] - t2["hugo_adjusted"]["off"]) > 1e-6:
        raise SystemExit("scale 0 does not match Test 2; rerun it")

    xs = {t: float(zero.off[t, tc["signal_multiplier"]]) for t in TARGETS}
    mine = {m: {c: float(priors[m][c].iloc[j]) for c in ("off", "def")} for m in priors}
    w = {t: bp.implied_weight(target, xs[t], mine["stabilized"]["off"]) for t in TARGETS}
    branch = bp.decide(mine["stabilized"]["off"], w["raw"], tc)

    reps = rc["bootstrap_reps"]
    dr = draw_prior(cur, k, tr["stabilized"], shift["stabilized"], hid, reps, seed)
    bs = np.nansum(parallel(bootstrap, [(d, Y, b0["stabilized"], lam_x, lam, j, reps, seed, i,
                                         JOBS) for i in range(JOBS)]), axis=0)
    for i, want in enumerate((t1["bootstrap"]["off"], t2["intervals"]["adj"]["off"])):
        got = interval(pd.Series(bs[:, i, 1]))
        if any(abs(got[q] - want[q]) > 1e-6 for q in ("p2.5", "p10", "p90", "p97.5")):
            raise SystemExit("bootstrap with no prior does not match Tests 1 and 2; rerun them")
    fired = pd.Series([bp.decide(a, bp.implied_weight(target, b, a), tc)
                       for a, b in zip(dr, bs[:, 0, 0], strict=True)]).value_counts() / reps

    # does shrinking toward a box prior predict held-out games better?
    old = tr["on"].reindex(d.players).fillna(0).to_numpy() >= tc["regular_min_possessions"]
    lag = prior_table(d.players, tr["stabilized"]["feats"], old, *co["stabilized"])
    b_lag = bp.centre(lag.off.to_numpy(), lag["def"].to_numpy(), d)
    tried = {"none": 0 * b_lag, "half_earlier": 0.5 * b_lag, "earlier_seasons": b_lag,
             "same_season": b0["stabilized"]}
    cv = dict(zip(tried, parallel(bp.cv_prior, [
        (d, Y[:, 0], b, rc["lambda_grid"], rc["cv_folds"], seed) for b in tried.values()]),
        strict=True))
    # error when no player effects are used at all: the scale for the gains above
    blank = bp.cv_prior(d, Y[:, 0], 0 * b_lag, [1e12], rc["cv_folds"], seed).wmse.iloc[0]
    rapm_gain = float(blank - cv["none"].wmse.min())
    return locals()



def plot(grid: pd.DataFrame, contrib: pd.DataFrame, target: float, path) -> None:
    fig = plt.figure(figsize=(14, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], hspace=0.55, wspace=0.42)
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    norm = TwoSlopeNorm(0, -3.3, 3.3)
    for i, t in enumerate(TARGETS):
        ax = fig.add_subplot(gs[i, 0])
        a = grid[grid.target == t].pivot(index="scale", columns="multiplier", values="off")
        ax.pcolormesh(a.to_numpy(), cmap=cmap, norm=norm, edgecolors="white", linewidth=2)
        near = np.abs(a.to_numpy() - target) <= 0.15
        for (r, c), v in np.ndenumerate(a.to_numpy()):
            ax.text(c + 0.5, r + 0.5, f"{v:+.2f}", ha="center", va="center", fontsize=10,
                    color="#0b0b0b", fontweight="bold" if near[r, c] else "normal")
            if near[r, c]:
                ax.add_patch(plt.Rectangle((c + 0.04, r + 0.06), 0.92, 0.88, fill=False,
                                           ec="#0b0b0b", lw=1.8))
        ax.set_xticks(np.arange(a.shape[1]) + 0.5, [f"{m:g}x" for m in a.columns])
        ax.set_yticks(np.arange(3) + 0.5, ["none", "half", "full"])
        ax.set_ylabel("box prior")
        ax.set_title(f"{TARGET_LABELS[t]}: Hugo's offense", loc="left", fontsize=11)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    ax.set_xlabel(f"prior strength (multiple of RAPM's usual \u03bb)\n"
                  f"outlined: within 0.15 of LEBRON's {target:+.1f}")
    ax = fig.add_subplot(gs[:, 1])
    c = contrib.sort_values("stabilized", key=np.abs)
    y = np.arange(len(c))
    ax.barh(y, c.stabilized, height=0.6, color=["#e34948" if v < 0 else "#2a78d6"
                                                for v in c.stabilized])
    for i, v in enumerate(c.stabilized):
        ax.annotate(f"{v:+.2f}", (v, i), xytext=(-4 if v < 0 else 4, 0), va="center",
                    textcoords="offset points", ha="right" if v < 0 else "left", fontsize=9)
    ax.axvline(0, color="#999", lw=1)
    ax.set_yticks(y, [FEATURE_LABELS[f] for f in c.index])
    ax.set_xlim(c.stabilized.min() - 0.45, c.stabilized.max() + 0.45)
    ax.set_xlabel("points per 100 possessions, against a league-average player")
    ax.set_title("What sets Hugo's offensive prior", loc="left", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


BRANCHES = {
    "location_and_strength": "Both prior location and strength drive LEBRON's number",
    "something_else": "Something else in LEBRON (luck adjustment, role or rookie adjustments) is "
                      "responsible",
    "partial": "Neither of the plan's branches: the prior alone doesn't account for LEBRON",
}


def main() -> None:
    v = compute()
    cfg, tc, tr, d, j = (v[a] for a in ("cfg", "tc", "tr", "d", "j"))
    hid, lam, target, xs, mine, grid = (v[a] for a in ("hid", "lam", "target", "xs", "mine",
                                                       "grid"))
    prior, w, own, bs, dr, fired = (v[a] for a in ("mine", "w", "own", "bs", "dr", "fired"))
    prior = mine["stabilized"]["off"]
    go, gd = v["co"]["stabilized"]
    contrib = pd.DataFrame({
        "rate": v["feats"]["stabilized"].loc[hid], "rate_raw": v["feats"]["raw"].loc[hid]})
    contrib["stabilized"] = contrib.rate * go[:-1]
    contrib["raw"] = contrib.rate_raw * go[:-1]
    contrib["def"] = contrib.rate * gd[:-1]
    contrib = contrib.round(12) + 0.0                        # no "-0.00" for a zero
    contrib = contrib.mask(contrib.abs() < 0.005, 0.0)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    plot(grid[grid.multiplier.isin(tc["strength_multipliers"])], contrib, target,
         config.FIGURES / "test3_prior.png")

    q = v["regular"]
    pct = {c: float((v["priors"]["stabilized"][c][q] < mine["stabilized"][c]).mean())
           for c in ("off", "def")}
    g = grid.set_index(["target", "scale", "multiplier"]).sort_index()
    at = {t: {"none": g.off[t, 0.0, 1.0], "full": g.off[t, 1.0, 1.0]} for t in TARGETS}
    hit = {}                       # strength at which the full prior gives LEBRON's number
    for t in TARGETS:
        e = g.off[t, 1.0].sort_index()
        hit[t] = float(np.exp(np.interp(-target, -e.to_numpy(), np.log(e.index.to_numpy())))) \
            if e.min() <= target <= e.max() else None
    scale_needed = (target - at["raw"]["none"]) / (at["raw"]["full"] - at["raw"]["none"])
    est = {t: {n: interval(pd.Series(bs[:, i, c])) for c, n in enumerate(("x", "none", "full"))}
           for i, t in enumerate(TARGETS)}
    pr_iv = interval(pd.Series(dr))
    wd = bp.implied_weight(target, bs[:, 0, 0], dr)
    ok = dr <= target
    w_iv = np.percentile(wd[ok], [10, 90])
    cv = {n: {"lambda": float(c.loc[c.wmse.idxmin(), "lambda"]),
              "change": float(c.wmse.min() - v["cv"]["none"].wmse.min())}
          for n, c in v["cv"].items()}
    train_gain = float(tr["cv"]["stabilized"].wmse.min() - tr["cv"]["ridge"].wmse.min())

    ms = [("Our prior, stabilized box stats (decides)", prior),
          ("Our prior, raw box stats", mine["raw"]["off"]),
          ("Regression on finished RAPM (the plan's version)", mine["regress"]["off"]),
          *((f"Assumed {m:+.1f}", m) for m in tc["prior_means"])]
    signals = [xs["raw"], xs["adj"], at["raw"]["none"]]

    def cell(m, x):
        a = bp.implied_weight(target, x, m)
        return f"{a:.0%}" if a >= 0 else "none"

    vs = [bp.implied_weight(target, x, m) for _, m in ms[:3] for x in signals]
    vs = [a for a in vs if a >= 0]
    share = float(fired.get(v["branch"], 0.0))
    others = ", ".join(f"{n} {s:.0%}" for n, s in fired.items() if n != v["branch"])
    mults = tc["strength_multipliers"]

    def grid_rows(comp):
        for t in TARGETS:
            for s in tc["prior_scales"]:
                yield (f"| {TARGET_LABELS[t]} | {s:g} | " + " | ".join(
                    f"{g[comp][t, s, m]:+.2f}" for m in mults) + " |")

    head = "| Target | Prior scale | " + " | ".join(f"{m:g}x" for m in mults) + " |"
    sep = "|---" * (len(mults) + 2) + "|"
    low_role = contrib.stabilized[["usg", "ast"]].sum()
    lines = [
        "# Test 3: prior location and strength (H4)",
        "",
        f"**Decision:** {BRANCHES[v['branch']]} (branch `{v['branch']}`).",
        "",
        f"Hugo's box stats alone predict **{prior:+.2f}** on offense (80% interval "
        f"{pr_iv['p10']:+.2f} to {pr_iv['p90']:+.2f}), lower than {1 - pct['off']:.0%} of the "
        f"{int(q.sum())} players with at least {tc['regular_min_possessions']} possessions. "
        f"Blending that with Hugo's RAPM signal ({xs['raw']:+.2f}) gives LEBRON's "
        f"{target:+.1f} when "
        f"the signal gets **{w['raw']:.0%}** of the weight. The same branch fires in {share:.0%} "
        f"of {v['reps']} resamples ({others}); the rest are mostly draws whose prior sits above "
        "LEBRON's number, where no weight works.",
        "",
        f"The {w['raw']:.0%} depends on how the prior is built. Across our three versions "
        f"and three "
        f"readings of the signal it runs from {min(vs):.0%} to {max(vs):.0%}. The plan's own "
        f"version puts the prior at {mine['regress']['off']:+.2f}, already LEBRON's number, so it "
        "leaves almost no weight for the signal. Every version is low, and the branch is the same.",
        "",
        "The rule, in `config.yaml` `test3`, was written before Hugo's prior was computed; the "
        "numbers are our choices, not the plan's. \"Strongly negative\" is a prior at or below "
        f"{tc['strongly_negative']:+.1f}, \"low\" is a weight of at most {tc['low_weight']:.0%}, "
        f"and \"near 0\" is a prior at or above {tc['near_zero']:+.1f}. We already knew LEBRON's "
        "number, Hugo's RAPM at every \u03bb and, from Test 5, most of Hugo's shooting and "
        "rebounding rates.",
        "",
        "## Location or strength?",
        "",
        "Hugo's offensive estimate for each prior and strength. Scale 0 is ordinary RAPM (prior "
        "mean 0), scale 1 the full box prior; 1x is RAPM's usual \u03bb "
        f"({lam:g}).",
        "",
        head, sep, *grid_rows("off"),
        "",
        f"- **Strength alone can't do it.** With a prior of 0, more shrinkage only pulls "
        f"the estimate "
        f"toward 0: {g.off['raw', 0.0, mults[-1]]:+.2f} at {mults[-1]:g}x.",
        f"- **Location alone gets part of the way.** At the usual strength the full prior moves "
        f"it from {at['raw']['none']:+.2f} to {at['raw']['full']:+.2f}. Reaching {target:+.1f} "
        f"there would take a prior {scale_needed:.1f} times as large.",
        f"- **Together they reach it**, at about {hit['raw']:.1f}x the usual strength on raw "
        f"points and {hit['adj']:.1f}x on luck-adjusted points." if all(hit.values()) else
        "- **Together they don't reach it on both targets** at the strengths tried.",
        f"- **Is that a plausible strength?** The \u03bb that best predicts held-out 2025-26 games "
        f"with a box prior is {cv['earlier_seasons']['lambda'] / lam:.1f}x (earlier seasons' box "
        f"stats) to {cv['same_season']['lambda'] / lam:.1f}x (same-season), so "
        "the luck-adjusted strength is ordinary and the raw one is on the heavy side.",
        "",
        f"At 1x, Hugo's own possessions carry {own[1.0]:.0%} of the weight in the offensive "
        f"estimate; at 4x, {own[4.0]:.0%}. With the full prior at 1x the 80% interval over games "
        f"is {est['raw']['full']['p10']:+.2f} to {est['raw']['full']['p90']:+.2f} raw and "
        f"{est['adj']['full']['p10']:+.2f} to {est['adj']['full']['p90']:+.2f} luck-adjusted "
        "(prior held fixed).",
        "",
        "![Prior location and strength](figures/test3_prior.png)",
        "",
        "## Implied weight on Hugo's RAPM signal",
        "",
        f"`w` in {target:+.1f} = w \u00d7 signal + (1 \u2212 w) \u00d7 prior. The signal is Hugo's "
        f"offensive RAPM at {tc['signal_multiplier']:g}x \u03bb, where little shrinkage is left. "
        "\"None\" means the prior is above LEBRON's number, so no blend with a positive signal "
        "gets there.",
        "",
        f"| Prior mean | Value | Signal {xs['raw']:+.2f} (raw) | Signal {xs['adj']:+.2f} "
        f"(luck-adjusted) | Signal {at['raw']['none']:+.2f} (raw, 1x) |",
        "|---|---|---|---|---|",
        *(f"| {n} | {m:+.2f} | " + " | ".join(cell(m, x) for x in signals) + " |"
          for n, m in ms),
        "",
        f"Over the resamples, the prior is below LEBRON's number {ok.mean():.0%} of the time, and "
        f"then the middle 80% of weights runs from {w_iv[0]:.0%} to {w_iv[1]:.0%}.",
        "",
        "## Where the prior comes from",
        "",
        "Hugo's rates are padded and shown against the league, in percentage points. Contributions "
        f"add up to the offensive prior before centring ({v['shift']['stabilized']:+.2f} is then "
        "taken off so the league averages 0).",
        "",
        "| Box stat | Hugo's rate vs league | Unpadded | Offense | Offense, unpadded | Defense |",
        "|---|---|---|---|---|---|",
        *(f"| {FEATURE_LABELS[f]} | {r.rate:+.1f} | {r.rate_raw:+.1f} | {r.stabilized:+.2f} | "
          f"{r.raw:+.2f} | {r['def']:+.2f} |" for f, r in contrib.iterrows()),
        "",
        f"Low usage and few assists supply {low_role:+.2f} of it; true shooting supplies only "
        f"{contrib.stabilized['ts']:+.2f}. So the prior marks Hugo down mainly for a small "
        "offensive role, not for missing shots.",
        "",
        "| Version | Offense | Defense |",
        "|---|---|---|",
        f"| Stabilized box stats (decides) | {prior:+.2f} | {mine['stabilized']['def']:+.2f} |",
        f"| Same coefficients, Hugo's unpadded box stats | {mine['raw_inputs']['off']:+.2f} | "
        f"{mine['raw_inputs']['def']:+.2f} |",
        f"| Trained and applied on unpadded box stats | {mine['raw']['off']:+.2f} | "
        f"{mine['raw']['def']:+.2f} |",
        f"| Regression on finished RAPM (the plan's version) | {mine['regress']['off']:+.2f} | "
        f"{mine['regress']['def']:+.2f} |",
        "",
        f"Padding Hugo's box stats raises the offensive prior by "
        f"{prior - mine['raw_inputs']['off']:.2f}.",
        "",
        "## How the prior was built, and how far to trust it",
        "",
        f"- **Training.** {tr['n_established']} players with at least "
        f"{tc['established_min_possessions']:,} possessions over {cfg['seasons']['history'][0]} "
        f"to {cfg['seasons']['history'][-1]}. 2025-26 is left out, so Hugo's own results aren't in "
        "the coefficients. Everyone else shares one replacement level.",
        "- **Joint fit.** Regressing finished RAPM on box stats, as the plan describes, "
        "understates the coefficients because that RAPM has already been pulled toward 0. We fit "
        "box stats and player effects together instead. The plan's version is in the tables; its "
        f"correlation with RAPM for players left out of the fit is "
        f"{tr['regress']['held_out_r']['off']:.2f} on offense and "
        f"{tr['regress']['held_out_r']['def']:.2f} on defense.",
        f"- **It predicts better than no prior.** On held-out games the squared error falls by "
        f"{-train_gain:.1f} in the training seasons. In 2025-26 it falls by "
        f"{-cv['earlier_seasons']['change']:.1f} using only earlier seasons' box stats "
        f"({-cv['half_earlier']['change']:.1f} at half scale). Same-season box stats give "
        f"{-cv['same_season']['change']:.1f}, but they include the held-out games, so that "
        f"number is too good. For scale, ordinary RAPM improves on using no player information "
        f"by {v['rapm_gain']:.1f}.",
        f"- **Defense doesn't line up as well.** The defensive prior is "
        f"{mine['stabilized']['def']:+.2f}. With the full prior at 4x, where raw offense is "
        f"{g.off['raw', 1.0, 4.0]:+.2f}, defense is {g['def']['raw', 1.0, 4.0]:+.2f} against "
        f"LEBRON's {cfg['published_hugo']['lebron']['def']:+.1f}. The defensive grid is below.",
        "- **Limits.** LEBRON's real prior and weights aren't public. It also adjusts for role and "
        "luck, so this shows that a prior like ours is enough to produce its number, not that "
        "LEBRON works this way. The signal at 0.25x \u03bb is still partly shrunk; a purer one "
        "would be larger and make the implied weight lower. The intervals cover Hugo's box-stat "
        "noise, the coefficients and game-to-game noise (drawn independently), not the choice of "
        "box stats.",
        "- **DARKO is measuring a different thing.** It is mostly a box-score model with "
        "plus-minus as a secondary input, and box stats are data that accumulate every game, so "
        "\"prior strength\" describes it poorly. This test explains LEBRON, not DARKO.",
        "",
        "Defensive estimate, same grid:",
        "",
        head, sep, *grid_rows("def"),
        "",
        "Padding constants estimated for this test (possessions, or shots for 3-point share). They "
        "are the geometric mean of two of the plan's three methods; split-half was skipped, unlike "
        "for the seven in `stabilize_k.csv`, which are used as they are:",
        "",
        "| Box stat | Beta-binomial | Next-season error | Used |",
        "|---|---|---|---|",
        *(f"| {FEATURE_LABELS[r.stat]} | {r.k_beta_binomial:.0f} | {r.k_oos:.0f} | "
          f"{r.k_chosen:.0f} |" for r in v["new_k"].itertuples()),
    ]
    (config.REPORTS / "test3_prior.md").write_text("\n".join(lines) + "\n")
    common.save_result("test3", {
        "lambda": lam, "decision": v["branch"], "branch_share": fired.to_dict(),
        "hugo_prior": mine, "prior_interval_off": pr_iv, "prior_percentile": pct,
        "signal_off": xs, "implied_weight": w, "implied_weight_p10_p90": w_iv.tolist(),
        "share_prior_below_lebron": float(ok.mean()), "own_data_weight": own,
        "strength_matching_lebron": hit, "prior_scale_needed_at_1x": scale_needed,
        "estimate_intervals_off": est, "grid": grid.to_dict("records"),
        "contributions": contrib.rename_axis("stat").reset_index().to_dict("records"),
        "coefficients": {"stats": [*bp.FEATURES, "replacement"], "off": go.tolist(),
                         "def": gd.tolist(), "lambda": tr["stabilized"]["lambda"]},
        "regress_held_out_r": tr["regress"]["held_out_r"], "n_established": tr["n_established"],
        "training_cv_change": train_gain, "ordinary_rapm_cv_gain": v["rapm_gain"], "cv_2025_26": cv,
        "new_k": v["new_k"].to_dict("records")})
    print("\n".join(lines[:44]))


if __name__ == "__main__":
    main()
