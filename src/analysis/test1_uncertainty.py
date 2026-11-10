"""Test 1: uncertainty and winner's curse (H1).

Four parts, all on 1-year ridge RAPM (same procedure as Test 0's 1-year fit):
  1. game bootstrap of Hugo's O/D/total at the CV-optimal λ (80% / 95% percentile intervals)
  2. λ sensitivity at the configured multipliers of that λ
  3. winner's curse: among players with on-court possessions within ±band of Hugo's, how
     often a top-share RAPM player in season N is still top-share in N+1 (seasons from
     config.yaml `seasons.history`)
  4. split-half reliability over random game halves of the primary season

The decision rule thresholds live in config.yaml `test1`.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, rapm  # noqa: E402
from src.analysis import common  # noqa: E402
from src.analysis.test0_baseline import fit_window  # noqa: E402

COMPONENTS = ("off", "def", "total")
COLORS = {"off": "#2a78d6", "def": "#eb6834", "total": "#1baf7a"}  # dataviz default slots 1-3
LABELS = {"off": "Offense", "def": "Defense", "total": "Total"}


def in_band(poss_on: pd.Series, center: float, band: float) -> pd.Series:
    return (poss_on - center).abs() <= band * center


def top_cut(coefs: pd.DataFrame, share: float) -> int:
    """Highest qualified rank that counts as top `share`."""
    return math.ceil(share * coefs.rank_qualified.notna().sum())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (mid - half, mid + half)


def bootstrap(st, coefs, lam, hid, reps, seed, share) -> tuple[pd.DataFrame, dict]:
    """Hugo's bootstrap draws, plus his rank among full-season qualified players per draw."""
    qualified = coefs.loc[coefs.rank_qualified.notna(), "player_id"].to_numpy()
    bs = rapm.game_bootstrap(st, lam, reps, seed, track=list(qualified))
    bs["rank"] = bs.groupby("rep").total.rank(ascending=False)
    h = bs[bs.player_id == hid].reset_index(drop=True)
    summary = {}
    for c in COMPONENTS:
        q = np.percentile(h[c], [2.5, 10, 50, 90, 97.5])
        summary[c] = {"p2.5": q[0], "p10": q[1], "median": q[2], "p90": q[3], "p97.5": q[4],
                      "sd": float(h[c].std()), "share_above_0": float((h[c] > 0).mean())}
    summary["rank"] = {"p10": float(np.percentile(h["rank"], 10)),
                       "median": float(h["rank"].median()),
                       "p90": float(np.percentile(h["rank"], 90)),
                       "share_top": float((h["rank"] <= math.ceil(share * len(qualified))).mean())}
    return h, summary


def lambda_sensitivity(st, lam, mults, hid, poss_on, min_poss) -> pd.DataFrame:
    rows = []
    for m in mults:
        c, _ = rapm.fit(st, lam * m)
        c = c.merge(poss_on, on="player_id")
        q = c[c.poss_on >= min_poss].sort_values("total", ascending=False).reset_index()
        rank = int(q.index[q.player_id == hid][0]) + 1
        h = c[c.player_id == hid].iloc[0]
        rows.append({"multiplier": m, "lambda": lam * m, "off": h.off, "def": h["def"],
                     "total": h.total, "rank": rank, "n_qualified": len(q),
                     "rank_pct": rank / len(q)})
    return pd.DataFrame(rows)


def persistence(fits: dict[str, dict], center: float, band: float, share: float
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Season-pair persistence of similar-sample standouts.

    Returns (per-pair table, cohort players who qualified in both seasons). A standout who
    doesn't qualify in N+1 counts as not staying; `n_requalified` shows how many did.
    """
    seasons = list(fits)
    pairs, rows = [], []
    for a_s, b_s in zip(seasons, seasons[1:], strict=False):
        a, b = fits[a_s]["coefs"], fits[b_s]["coefs"]
        cut_a, cut_b = top_cut(a, share), top_cut(b, share)
        cohort = a[in_band(a.poss_on, center, band)]
        m = cohort.merge(b[b.rank_qualified.notna()], on="player_id", suffixes=("_n", "_n1"))
        m["season_n"] = a_s
        m["standout"] = m.rank_qualified_n <= cut_a
        m["top_n1"] = m.rank_qualified_n1 <= cut_b
        pairs.append(m)
        standouts = cohort[cohort.rank_qualified <= cut_a]
        nxt = b.set_index("player_id").reindex(standouts.player_id)
        stayed = int((nxt.rank_qualified <= cut_b).sum())
        req = m[m.standout]
        rows.append({
            "season_n": a_s, "season_n1": b_s, "cohort": len(cohort),
            "standouts": len(standouts), "stayed": stayed, "n_requalified": len(req),
            "mean_total_n": float(req.total_n.mean()), "mean_total_n1": float(req.total_n1.mean()),
            "base_rate": float(m.top_n1.mean()) if len(m) else float("nan"),
        })
    return pd.DataFrame(rows), pd.concat(pairs, ignore_index=True)


def slope(x: pd.Series, y: pd.Series) -> float:
    return float(np.polyfit(x, y, 1)[0])


def split_half_summary(sh: pd.DataFrame, cohort_ids, qualified_ids, hid) -> tuple[pd.DataFrame,
                                                                                  dict]:
    wide = sh.pivot_table(index=["rep", "player_id"], columns="half",
                          values=[*COMPONENTS, "poss_on"])
    wide = wide[(wide[("poss_on", 0)] > 0) & (wide[("poss_on", 1)] > 0)].reset_index()
    rows = []
    for rep, g in wide.groupby("rep"):
        for group, ids in (("cohort", cohort_ids), ("qualified", qualified_ids)):
            s = g[g.player_id.isin(ids)]
            for c in COMPONENTS:
                rows.append({"rep": rep, "group": group, "component": c, "n": len(s),
                             "r": float(np.corrcoef(s[(c, 0)], s[(c, 1)])[0, 1])})
    r = pd.DataFrame(rows)
    h = sh[sh.player_id == hid]
    hugo = {c: {"mean": float(h[c].mean()), "p10": float(np.percentile(h[c], 10)),
                "p90": float(np.percentile(h[c], 90)), "share_above_0": float((h[c] > 0).mean())}
            for c in COMPONENTS}
    return r, hugo


def spearman_brown(r: float) -> float:
    return 2 * r / (1 + r)


def plot(h_bs, bs_sum, sens, sh_r, est, pub, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4),
                             gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    for i, c in enumerate(COMPONENTS):
        s = bs_sum[c]
        ax.plot([s["p2.5"], s["p97.5"]], [i, i], color=COLORS[c], lw=2, solid_capstyle="round")
        ax.plot([s["p10"], s["p90"]], [i, i], color=COLORS[c], lw=7, solid_capstyle="round")
        ax.plot([est[c]], [i], "o", ms=9, color="white", mec=COLORS[c], mew=2, zorder=3)
        for name, marker in (("darko", "D"), ("lebron", "s")):
            ax.plot([pub[name][c]], [i + 0.22], marker, ms=7, color="#52514e", zorder=3)
    ax.axvline(0, color="#999", lw=1, zorder=0)
    ax.set_yticks(range(3), [LABELS[c] for c in COMPONENTS])
    ax.set_xlabel("points per 100 possessions")
    ax.set_title("Bootstrap intervals (thick 80%, thin 95%)")
    ax.plot([], [], "D", color="#52514e", label="DARKO")
    ax.plot([], [], "s", color="#52514e", label="LEBRON")
    ax.plot([], [], "o", color="white", mec="#52514e", mew=2, label="RAPM estimate")
    ax.set_ylim(2.6, -0.5)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)

    ax = axes[1]
    for c in COMPONENTS:
        ax.semilogx(sens["lambda"], sens[c], marker="o", ms=8, lw=2, color=COLORS[c],
                    label=LABELS[c])
    ax.axhline(0, color="#999", lw=1, zorder=0)
    ax.set_xticks(sens["lambda"], [f"{m:g}×" for m in sens.multiplier])
    ax.minorticks_off()
    ax.set_xlabel("λ multiplier (1× = CV optimum)")
    ax.set_ylabel("Hugo, points per 100")
    ax.set_title("λ sensitivity")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    bins = np.linspace(0, 0.6, 25)
    for c in COMPONENTS:
        v = sh_r[(sh_r.group == "cohort") & (sh_r.component == c)].r
        ax.hist(v, bins=bins, histtype="step", lw=2, color=COLORS[c],
                label=f"{LABELS[c]} (mean {v.mean():.2f})")
    ax.set_xlabel("correlation between halves")
    ax.set_ylabel("random splits")
    ax.set_title("Split-half reliability, similar-sample cohort")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = config.load()
    hid, rc, tc = cfg["player"]["id"], cfg["rapm"], cfg["test1"]
    primary, seed = cfg["seasons"]["primary"], cfg["seed"]
    min_poss, band, share = rc["min_possessions_report"], tc["cohort_band"], tc["top_share"]

    # 1-year fits for every season with lineups (Test 0's procedure, CV-tuned per season)
    seasons = [*cfg["seasons"]["history"], primary]
    fits = {s: fit_window([s], s) for s in seasons}
    one = fits[primary]
    coefs, lam = one["coefs"], one["lambda"]
    hugo = coefs[coefs.player_id == hid].iloc[0]
    est = {c: float(hugo[c]) for c in COMPONENTS}
    center = float(hugo.poss_on)

    poss = common.load_possessions(primary)
    st = rapm.stints(poss, exclude_garbage=rc["exclude_garbage_time"])

    # 1. bootstrap
    h_bs, bs_sum = bootstrap(st, coefs, lam, hid, rc["bootstrap_reps"], seed, share)

    # 2. λ sensitivity
    sens = lambda_sensitivity(st, lam, rc["lambda_sensitivity_multipliers"], hid,
                              coefs[["player_id", "poss_on"]], min_poss)

    # 3. winner's curse
    per_pair, pairs = persistence(fits, center, band, share)
    standouts, stayed = int(per_pair.standouts.sum()), int(per_pair.stayed.sum())
    stay_rate = stayed / standouts if standouts else float("nan")
    stay_ci = wilson(stayed, standouts)
    req = pairs[pairs.standout]
    retention = {c: float(req[f"{c}_n1"].mean() / req[f"{c}_n"].mean()) for c in COMPONENTS}
    slopes = {c: slope(pairs[f"{c}_n"], pairs[f"{c}_n1"]) for c in COMPONENTS}
    base_rate = float(pairs.top_n1.mean())

    # 4. split-half
    cohort_ids = coefs.loc[in_band(coefs.poss_on, center, band), "player_id"]
    qualified_ids = coefs.loc[coefs.rank_qualified.notna(), "player_id"]
    sh = rapm.split_half(st, lam, rc["split_half_reps"], seed)
    sh_r, sh_hugo = split_half_summary(sh, cohort_ids, qualified_ids, hid)
    rel = (sh_r.groupby(["group", "component"])
           .agg(n=("n", "min"), r_mean=("r", "mean"), r_p10=("r", lambda v: v.quantile(.1)),
                r_p90=("r", lambda v: v.quantile(.9)))
           .reset_index())
    rel["full_season"] = rel.r_mean.map(spearman_brown)
    rel_c = rel.set_index(["group", "component"])
    cohort_rel = float(rel_c.loc[("cohort", "total"), "full_season"])

    # decision
    checks = {
        f"80% interval for total above 0 (lower end {bs_sum['total']['p10']:+.2f})":
            bs_sum["total"]["p10"] > 0,
        f"stable across λ (total > 0 and top {share:.0%} at every multiplier; worst rank "
        f"{sens['rank'].max()} of {sens.n_qualified.iloc[0]})":
            bool((sens.total > 0).all() and (sens.rank_pct <= tc["stable_max_rank_pct"]).all()),
        f"decent split-half reliability (cohort full-season {cohort_rel:.2f} ≥ "
        f"{tc['decent_reliability']})": cohort_rel >= tc["decent_reliability"],
        f"similar-sample standouts persist (stay rate {stay_rate:.0%} ≥ "
        f"{tc['low_persistence']:.0%})": stay_rate >= tc["low_persistence"],
    }
    failed = [c for c, ok in checks.items() if not ok]
    if not failed:
        branch = "Noise is not the main story; investigate mechanisms"
    else:
        branch = "Noise/winner's curse is substantial; treat RAPM as weak evidence"

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    pub = cfg["published_hugo"]
    plot(h_bs, bs_sum, sens, sh_r, est, pub, config.FIGURES / "test1_uncertainty.png")

    lo, hi = int((1 - band) * center), int((1 + band) * center)
    pair_tbl = per_pair.assign(pair=per_pair.season_n + " → " + per_pair.season_n1)[
        ["pair", "cohort", "standouts", "stayed", "n_requalified", "mean_total_n",
         "mean_total_n1", "base_rate"]]
    pair_tbl.columns = ["Seasons", "Cohort", "Top-10% standouts", "Still top 10%",
                        "Qualified in N+1", "Their total, N", "Their total, N+1",
                        "Base rate, any cohort player"]

    def pct(x):
        return f"{x:.0%}"

    lams = ", ".join(f"{s} {fits[s]['lambda']:g}" for s in seasons)
    lines = [
        "# Test 1: uncertainty and winner's curse (H1)",
        "",
        f"**Decision:** {branch}.",
        "",
        "| Check (thresholds in config.yaml `test1`) | Result |",
        "|---|---|",
        *[f"| {c} | {'yes' if ok else '**no**'} |" for c, ok in checks.items()],
        "",
        f"1-year {primary} fit: λ = {lam:g} (CV), {len(st):,} stints, Hugo {est['off']:+.2f} O "
        f"/ {est['def']:+.2f} D / {est['total']:+.2f} total on {int(center):,} on-court "
        f"possessions. Ranks are among the {int(coefs.rank_qualified.notna().sum())} players "
        f"with ≥{min_poss} possessions; top {share:.0%} = rank ≤ {top_cut(coefs, share)}. "
        f"The similar-sample cohort is players with {lo:,}–{hi:,} possessions (±{band:.0%}).",
        "",
        "## 1. Game bootstrap",
        "",
        f"{rc['bootstrap_reps']} resamples of {primary} games, refit at λ = {lam:g}.",
        "",
        "| | Estimate | 95% interval | 80% interval | Bootstrap SD | Share of draws > 0 |",
        "|---|---|---|---|---|---|",
        *[f"| {LABELS[c]} | {est[c]:+.2f} | {bs_sum[c]['p2.5']:+.2f} to "
          f"{bs_sum[c]['p97.5']:+.2f} | {bs_sum[c]['p10']:+.2f} to {bs_sum[c]['p90']:+.2f} | "
          f"{bs_sum[c]['sd']:.2f} | {pct(bs_sum[c]['share_above_0'])} |" for c in COMPONENTS],
        "",
        f"Rank among qualified players: median {bs_sum['rank']['median']:.0f}, 80% interval "
        f"{bs_sum['rank']['p10']:.0f}–{bs_sum['rank']['p90']:.0f}; top {share:.0%} in "
        f"{pct(bs_sum['rank']['share_top'])} of draws.",
        "",
        "Where the published estimates fall in these intervals: DARKO "
        f"{pub['darko']['off']:+.1f} O / {pub['darko']['total']:+.1f} total, LEBRON "
        f"{pub['lebron']['off']:+.1f} O / {pub['lebron']['total']:+.1f} total. Bootstrap draws "
        f"at or below DARKO's offense: {pct((h_bs.off <= pub['darko']['off']).mean())}; at or "
        f"below LEBRON's: {pct((h_bs.off <= pub['lebron']['off']).mean())}. These intervals "
        "only describe sampling noise around the ridge estimate. Ridge pulls every estimate "
        "toward 0, so they are not intervals for Hugo's true impact.",
        "",
        "## 2. λ sensitivity",
        "",
        sens.assign(rank=sens["rank"].astype(str) + " / " + sens.n_qualified.astype(str))[
            ["multiplier", "lambda", "off", "def", "total", "rank"]].rename(columns={
                "multiplier": "λ multiplier", "lambda": "λ", "off": "Off", "def": "Def",
                "total": "Total", "rank": "Rank"}).to_markdown(
                    index=False, floatfmt=("g", "g", "+.2f", "+.2f", "+.2f", "")),
        "",
        "## 3. Winner's curse: do similar-sample standouts persist?",
        "",
        f"Each season gets its own CV-tuned 1-year fit (λ: "
        f"{lams}). A standout is a "
        f"cohort player ranked in the top {share:.0%} in season N (cohort defined by Hugo's "
        f"{primary} possession count). A standout who doesn't qualify in N+1 counts as not "
        f"staying. {len(per_pair)} season pairs. Seasons before "
        f"{cfg['sources']['cdn_pbp_first_season']} are parsed from stats.nba.com v2 "
        "play-by-play (see their validation reports). The cohort band is in raw "
        "possessions, so in the shortened 2019-20 and 2020-21 seasons it covers players "
        "with a larger share of their team's minutes.",
        "",
        pair_tbl.to_markdown(index=False,
                             floatfmt=("", "g", "g", "g", "g", "+.2f", "+.2f", ".0%")),
        "",
        f"**Pooled:** {stayed} of {standouts} standouts stayed in the top {share:.0%} "
        f"({pct(stay_rate)}, 95% Wilson interval {pct(stay_ci[0])}–{pct(stay_ci[1])}). "
        f"Base rate for any cohort player that qualified in N+1: {pct(base_rate)}. "
        f"{len(req)} of the {standouts} standouts qualified in N+1. Their average total went "
        f"from {req.total_n.mean():+.2f} to {req.total_n1.mean():+.2f} (kept "
        f"{pct(retention['total'])}); offense {req.off_n.mean():+.2f} to "
        f"{req.off_n1.mean():+.2f}, defense {req.def_n.mean():+.2f} to "
        f"{req.def_n1.mean():+.2f}.",
        "",
        "Year-over-year regression slope for all cohort players who qualified in N+1 "
        f"(n = {len(pairs)}): offense {slopes['off']:.2f}, defense {slopes['def']:.2f}, "
        f"total {slopes['total']:.2f}. A slope of 0.4 means a player's next-season RAPM keeps "
        "about 40% of the deviation from average. Applied naively to Hugo's 1-year total, "
        f"{slopes['total']:.2f} × {est['total']:+.2f} = {slopes['total'] * est['total']:+.2f}; "
        f"offense {slopes['off']:.2f} × {est['off']:+.2f} = {slopes['off'] * est['off']:+.2f}. "
        "That treats Hugo as a typical cohort player, which is what the later tests check.",
        "",
        "## 4. Split-half reliability",
        "",
        f"{rc['split_half_reps']} random splits of {primary} games into halves, each fit at "
        f"λ = {lam:g}. Same λ on half the data means more shrinkage per half, which lowers "
        "the half-season correlation; Spearman-Brown converts the mean half-season correlation "
        "to a full-season reliability, 2r / (1 + r).",
        "",
        rel.assign(group=rel.group.map({"cohort": "Similar-sample cohort",
                                        "qualified": f"All with ≥{min_poss} poss"}),
                   component=rel.component.map(LABELS),
                   r80=rel.r_p10.map("{:.2f}".format) + " to " + rel.r_p90.map("{:.2f}".format))[
            ["group", "component", "n", "r_mean", "r80", "full_season"]].rename(columns={
                "group": "Players", "component": "", "n": "n",
                "r_mean": "Half-season r, mean", "r80": "80% of splits",
                "full_season": "Full-season reliability"}).to_markdown(index=False,
                                                                      floatfmt=".2f"),
        "",
        "Hugo's half-season estimates across splits: " + "; ".join(
            f"{LABELS[c].lower()} mean {sh_hugo[c]['mean']:+.2f} (80% of halves "
            f"{sh_hugo[c]['p10']:+.2f} to {sh_hugo[c]['p90']:+.2f}, above 0 in "
            f"{pct(sh_hugo[c]['share_above_0'])})" for c in COMPONENTS) + ".",
        "",
        "![Bootstrap intervals, λ sensitivity and split-half reliability]"
        "(figures/test1_uncertainty.png)",
    ]
    (config.REPORTS / "test1_uncertainty.md").write_text("\n".join(lines) + "\n")
    common.save_result("test1", {
        "lambda": lam, "hugo": est, "hugo_poss_on": int(center), "bootstrap": bs_sum,
        "lambda_sensitivity": sens.to_dict("records"),
        "persistence": {"pairs": per_pair.to_dict("records"), "standouts": standouts,
                        "stayed": stayed, "stay_rate": stay_rate, "stay_ci95": stay_ci,
                        "base_rate": base_rate, "retention": retention,
                        "yoy_slope": slopes, "n_slope": len(pairs)},
        "split_half": {"summary": rel.to_dict("records"), "hugo": sh_hugo},
        "checks": checks, "decision": branch})
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
