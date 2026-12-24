"""Test 4: lineup context and collinearity (H5).

Is Hugo's RAPM really credit for the teammates he plays with? Two refits check it: dropping the
possessions he shared with each high-overlap teammate, and adding Hugo x teammate interactions.
Both take sample away from his own estimate, which shrinks it whoever the teammate is, so each
is judged against placebos (src/context.py). The rule was written to config.yaml `test4` before
any refit. The branch uses his raw total at Test 1's λ; offense, the luck-adjusted total
(Test 2) and offensive rebounding (Test 5) are shown beside it but don't decide.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, context, factors, luck  # noqa: E402
from src.analysis import common  # noqa: E402
from src.analysis.test1_uncertainty import in_band  # noqa: E402
from src.analysis.test2_luck import expected_shots  # noqa: E402

EST, PLACEBO, INK = "#2a78d6", "#b9b8b3", "#0b0b0b"
# (label, outcome index, component index) of the numbers followed through every refit
VIEWS = {"total": (0, 2), "off": (0, 0), "def": (0, 1), "total_adj": (1, 2), "rebound": (2, 0)}
VIEW_LABELS = {"total": "Total", "off": "Offense", "def": "Defense",
               "total_adj": "Luck-adjusted total", "rebound": "Offensive rebounds"}

FACTOR_LABELS = {"fg2": "2P shooting", "fg3": "3P shooting", "turnover": "Turnovers",
                 "rebound": "Offensive rebounds (defense: opponents')", "ft": "Free throws"}


def views(a: np.ndarray) -> np.ndarray:
    """(..., outcome, component) -> (..., view)."""
    return np.stack([a[..., i, j] for i, j in VIEWS.values()], axis=-1)


def plot(over: pd.DataFrame, res: pd.DataFrame, labels: list[str], base: float, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    y = np.arange(len(over))
    ax.barh(y - 0.19, over.share_of_player, height=0.34, color=EST, label="Hugo on")
    ax.barh(y + 0.19, over.share_when_off, height=0.34, color=PLACEBO, label="Hugo off")
    ax.set_yticks(y, over.name)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("share of Boston's possessions the teammate played")
    ax.set_title("Who shares the floor with Hugo")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax = axes[1]
    y = np.arange(len(res))
    ax.hlines(y, res.p10, res.p90, color=PLACEBO, lw=9, label="placebo, middle 80%")
    ax.plot(res.placebo_mean, y, "|", color=INK, ms=13, mew=1.5, label="placebo average")
    ax.plot(res.estimate, y, "o", color=EST, ms=9, mec="white", mew=1.5, label="Hugo's estimate")
    for i, v in enumerate(res.estimate):
        ax.annotate(f"{v:+.2f}", (v, i), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=9, color=INK)
    ax.axvline(base, color="#999", lw=1, ls="--")
    ax.annotate(f"all data {base:+.2f}", (base, len(res) - 0.45), xytext=(4, 0), fontsize=8,
                textcoords="offset points", color="#52514e")
    ax.axvline(0, color="#999", lw=1)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(res) - 0.3, -0.7)
    ax.set_xlabel("total RAPM, points per 100 possessions")
    ax.set_title("His RAPM without each teammate, against placebos")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = config.load()
    rc, tc, seed = cfg["rapm"], cfg["test4"], cfg["seed"]
    hid, team, primary = cfg["player"]["id"], cfg["player"]["team_id"], cfg["seasons"]["primary"]
    t1, t2, t5 = (common.load_result(f"test{i}") for i in (1, 2, 5))
    lam = t1["lambda"]
    names = common.player_names(primary).set_index("player_id").name

    poss = common.load_possessions(primary)
    if rc["exclude_garbage_time"]:
        poss = poss[~poss.garbage_time].reset_index(drop=True)
    terms = factors.split_points(poss, factors.league_values(poss))
    x = expected_shots(cfg)
    luck_pts = sum(luck.row_luck(poss, x[s]["shots"], v * (x[s]["shots"].made - x[s]["p"][m]))
                   for s, v, m in (("fg3", 3, "full"), ("ft", 1, "stable")))
    terms["points_adj"] = poss.points - luck_pts
    st = factors.stints(poss, terms)
    parts = [f for f in factors.FACTORS if f != "rebound"]
    cols = ["points", "points_adj", "rebound", *parts]
    model = context.ContextModel(st, cols, lam, hid)
    base = dict(zip(VIEWS, views(model.base()), strict=True))
    want = {"total": t1["hugo"]["total"], "off": t1["hugo"]["off"], "def": t1["hugo"]["def"],
            "total_adj": t2["hugo_adjusted"]["total"],
            "rebound": t5["exact"]["off"]["rebound"]["est"]}
    if any(abs(base[k] - want[k]) > 1e-6 for k in want):
        raise SystemExit("base fit does not match Tests 1, 2 and 5; rerun them")

    # 1-2. overlap and collinearity
    over = context.shared_possessions(poss, team, hid)
    over["name"] = names.reindex(over.index)
    mates = over.drop(hid)
    flagged = mates[mates["corr"] > tc["collinear_corr"]]
    teams = sorted(poss.off_team.unique())
    cond = pd.Series({t: context.condition_number(poss, t, tc["regular_min_possessions"])
                      for t in teams})
    units = context.lineups(poss, team, hid)

    # 4-5. the refits and their placebos (one shift moves every teammate together)
    high = mates[mates.share_of_player >= tc["high_overlap_share"]]
    top = high.index[:tc["interaction_top"]]
    masks = model.with_mates(list(high.index))
    k = len(top)                                        # `high` is sorted, so top = first k
    pen = tc["interaction_penalty"]
    real_loo = np.stack([model.drop(masks[:, i]) for i in range(len(high))])
    main_eff, inter = model.interact(masks[:, :k], pen)
    by = context.shifts(len(model.mine), tc["placebo_reps"], seed)
    pl_loo = context.placebo_drops(model, masks, by)
    pl_int = [model.interact(np.roll(masks[:, :k], s, axis=0), pen) for s in by]
    real = views(np.concatenate([real_loo, main_eff[None]]))
    placebo = views(np.concatenate([pl_loo, np.stack([p[0] for p in pl_int])[:, None]], axis=1))
    judged = {v: context.judge(real[:, i], placebo[:, :, i], tc["sharp_drop"], tc["family_p"])
              for i, v in enumerate(VIEWS)}
    res = judged["total"]
    res.insert(0, "check", [*high.name, "interactions"])

    w = model.w[model.mine]
    kept = [1 - w[masks[:, i]].sum() / w.sum() for i in range(len(high))]
    none = 1 - w[masks[:, :k].any(axis=1)].sum() / w.sum()

    int_tab = []
    pl_u = np.stack([p[1][:, 0, 2] for p in pl_int])
    for i, q in enumerate(top):
        int_tab.append({"name": names[q], "off": inter[i, 0, 0], "def": inter[i, 0, 1],
                        "total": inter[i, 0, 2], "p10": np.percentile(pl_u[:, i], 10),
                        "p90": np.percentile(pl_u[:, i], 90)})
    alts = {}
    for a in (pen, *tc["interaction_penalty_alternatives"]):
        m_ = model.interact(masks[:, :k], a)[0]
        p_ = np.array([model.interact(np.roll(masks[:, :k], s, axis=0), a)[0][0, 2] for s in by])
        alts[a] = {"main": m_[0, 2], "placebo_mean": p_.mean(),
                   "p_single": (1 + (p_ <= m_[0, 2]).sum()) / (len(p_) + 1)}

    # follow-up on the largest fall (added after seeing it; never decides)
    iw = int(np.argmax(res.below.to_numpy()[:-1]))
    mate = int(high.index[iw])
    mname = str(names[mate])
    zw = (res.estimate[iw] - res.placebo_mean[iw]) / res.placebo_sd[iw]
    boot = context.drop_bootstrap(model, masks[:, iw], rc["bootstrap_reps"], seed)
    biv = {c: np.percentile(boot[:, i], [10, 90]).tolist()
           for i, c in enumerate(("off", "def", "total"))}
    grid = context.two_by_two(poss, luck_pts, team, hid, mate)
    gs = np.unique(st.game_id.to_numpy()[model.mine])
    halves_tab = []
    for lab, part in (("First half", gs[: len(gs) // 2]), ("Second half", gs[len(gs) // 2:])):
        mine = np.zeros(len(st), bool)
        mine[model.mine] = True
        s2 = st[~mine | st.game_id.isin(part)].reset_index(drop=True)
        m2 = context.ContextModel(s2, ["points"], lam, hid)
        on2 = m2.with_mates([mate])
        p2 = context.placebo_drops(m2, on2, context.shifts(len(on2), 60, seed))
        halves_tab.append({"half": lab, "poss": float(m2.w[m2.mine].sum()),
                           "all": m2.base()[0, 2], "without": m2.drop(on2[:, 0])[0, 2],
                           "placebo_mean": p2[:, 0, 0, 2].mean()})
    base_all, pl_mean = model.base(), pl_loo[:, iw].mean(axis=0)
    fac = pd.DataFrame([{"factor": f, "side": side, "all": base_all[cols.index(f), i],
                         "without": real_loo[iw, cols.index(f), i],
                         "placebo_mean": pl_mean[cols.index(f), i]}
                        for i, side in enumerate(("off", "def")) for f in factors.FACTORS])
    on_all = model.d.X.T @ model.w
    on_all = pd.Series(on_all[: model.d.m] + on_all[model.d.m:], index=model.d.players)
    cohort = on_all.index[in_band(on_all, on_all[hid], cfg["test1"]["cohort_band"])]
    pick = np.random.default_rng(seed).permutation(cohort[cohort != hid].to_numpy())
    cal = context.calibrate(model, pick[: tc["calibration_pairs"]], tc["calibration_share"],
                            tc["calibration_reps"], seed)

    sharp = res[res.sharp]
    branch = "sharp" if len(sharp) else "robust"
    worst = res.loc[res.below.idxmax()]
    loo = res.iloc[:-1]
    sens = pd.DataFrame(t1["lambda_sensitivity"])
    halves = sens.set_index("multiplier").total
    concentrated = len(flagged) > 0
    decision = {
        "sharp": "Estimate drops sharply (" + ", ".join(sharp.check) + "): credit-sharing or fit "
                 "effects inflate his RAPM",
        "robust": f"Estimate robust: no sharp drop in any of the {len(res)} checks, so context is "
                  "not a major driver"}[branch]

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    labels = [f"without {n}" for n in high.name] + [f"interactions with top {k}"]
    plot(mates.head(10), res, labels, base["total"], config.FIGURES / "test4_context.png")

    def pct(v):
        return f"{v:.0%}"

    def prob(v):
        return "<0.01" if v < 0.01 else f"{v:.2f}"

    def iv(q):
        return f"{q[0]:+.2f} to {q[1]:+.2f}"

    def fall(v, i):
        return judged[v].placebo_mean[i] - judged[v].estimate[i]

    def check_row(lab, share, r):
        return (f"| {lab} | {share} | {r.estimate:+.2f} | {r.placebo_mean:+.2f} | {r.p10:+.2f} to "
                f"{r.p90:+.2f} | {pct(r.below)} | {prob(r.p_single)} | {prob(r.p_family)} | "
                f"{pct(r.detectable)} | {'yes' if r.sharp else 'no'} |")

    short = {q: str(n).split(" ", 1)[-1] for q, n in names.items()}
    lines = [
        "# Test 4: lineup context and collinearity (H5)", "",
        f"**Decision:** {decision}.", "",
        "The plan says \"drops sharply\" without a number. Our rule, set before any refit "
        f"(config.yaml `test4`): his total falls at least {pct(tc['sharp_drop'])} below its "
        f"placebo average, and a fall that unusual has at most a {pct(tc['family_p'])} chance "
        f"across all {len(res)} checks together.", "",
        "**Why placebos?** Taking away possessions he shared with someone shrinks a ridge estimate "
        "toward zero whoever that is. Each placebo slides the teammates' on/off pattern along "
        "Hugo's season, so it removes about as many of his possessions, clumped the same way, "
        "without following what the teammate did.", "",
        f"**How firm is that branch?** The largest fall is {pct(worst.below)} "
        f"({worst.check}), with a chance of {prob(worst.p_family)} of one that unusual anywhere in "
        f"the {len(res)} checks. The checks could only have flagged falls of "
        f"{pct(res.detectable.min())} to {pct(res.detectable.max())} or more, so smaller "
        "context effects can't be ruled out.", "",
        f"**What drives it:** without {mname}, defense falls {fall('def', iw):.2f} below its "
        f"placebo average and offense {fall('off', iw):.2f}. His gap to DARKO and LEBRON is on "
        "offense. The interaction model "
        + ("also flags a drop" if res.sharp.iloc[-1] else "doesn't pass the rule")
        + "".join(f", though it too gives him {i['total']:+.2f} of extra value next to "
                  f"{mname} (placebo 80% range {iv((i['p10'], i['p90']))})"
                  for i in int_tab if i["name"] == mname)
        + ". The correlation flag "
        + ("fires" if concentrated else "doesn't fire, so this is dependence on a teammate "
           "rather than two players who can't be told apart") + ". Whether that is a fit that "
        "would repeat or luck in the possessions they shared, this test can't say.", "",
        "## 1. Dropping each teammate", "",
        f"His total with all data is {base['total']:+.2f} (λ = {lam:g}, as in Test 1). Each row "
        "drops every possession he shared with that teammate. Teammates on for at least "
        f"{pct(tc['high_overlap_share'])} of his possessions are tested.", "",
        "| Without | Possessions kept | Total | Placebo average | Placebo 80% range | Below "
        "placebo | Chance, this check | Chance, all checks | Smallest detectable | Sharp? |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *[check_row(r.check, pct(q), r) for r, q in zip(loo.itertuples(), kept, strict=True)], "",
        "A negative \"below placebo\" means he looks better than the placebo. The same drops for "
        "the other estimates, as estimate (placebo average); these don't decide:", "",
        "| Without | " + " | ".join(VIEW_LABELS[v] for v in VIEWS if v != "total") + " |",
        "|---|" + "---|" * (len(VIEWS) - 1),
        "| All data | " + " | ".join(f"{base[v]:+.2f}" for v in VIEWS if v != "total") + " |",
        *[f"| {n} | " + " | ".join(
            f"{judged[v].estimate[i]:+.2f} ({judged[v].placebo_mean[i]:+.2f})"
            + ("†" if judged[v].p_family[i] <= tc["family_p"] else "")
            for v in VIEWS if v != "total") + " |"
          for i, n in enumerate([*high.name, "Interactions, main effect"])], "",
        f"† unusual fall: at most a {pct(tc['family_p'])} chance across the checks of that column.",
        "", "## 2. Interactions", "",
        f"Adds Hugo × {', '.join(names[q] for q in top)} columns, each penalized at {pen:g} × λ. "
        "His main effect is then his value with none of them on, "
        f"{pct(none)} of his possessions.", "",
        "| | Total | Placebo average | Placebo 80% range | Below placebo | Chance, this check | "
        "Chance, all checks | Smallest detectable | Sharp? |",
        "|---|---|---|---|---|---|---|---|---|",
        check_row("Main effect", "", res.iloc[-1]).replace("|  | ", "| ", 1), "",
        "| Extra value next to | Offense | Defense | Total | Placebo 80% range |",
        "|---|---|---|---|---|",
        *[f"| {i['name']} | {i['off']:+.2f} | {i['def']:+.2f} | {i['total']:+.2f} | "
          f"{i['p10']:+.2f} to {i['p90']:+.2f} |" for i in int_tab], "",
        "| Interaction penalty | Main effect | Placebo average | Chance, this check |",
        "|---|---|---|---|",
        *[f"| {a:g} × λ{' (used)' if a == pen else ''} | {q['main']:+.2f} | "
          f"{q['placebo_mean']:+.2f} | {prob(q['p_single'])} |"
          for a, q in sorted(alts.items())], "",
        "## 3. Who he plays with", "",
        f"Boston possessions, offense and defense, all games ({int(over.loc[hid, 'with']):,} with "
        "Hugo on). Correlation is between on-court indicators.", "",
        "| Teammate | Shared possessions | On, Hugo on | On, Hugo off | Correlation |",
        "|---|---|---|---|---|",
        *[f"| {r.name_} | {int(r.shared):,} | {pct(r.share_of_player)} | {pct(r.share_when_off)} "
          f"| {r.corr:+.2f} |" for r in mates.head(12).rename(
              columns={"name": "name_", "with": "shared"}).itertuples()], "",
        f"- **Collinearity flag** (correlation above {tc['collinear_corr']}): "
        + (", ".join(flagged.name) if concentrated else
           f"none. The highest is {mates['corr'].max():+.2f} "
           f"({mates.name[mates['corr'].idxmax()]}).") ,
        f"- **Condition number** of the on-court indicators of Boston players with at least "
        f"{tc['regular_min_possessions']} possessions: {cond[team]:.1f}, rank "
        f"{int((cond > cond[team]).sum()) + 1} of {len(cond)} teams (league median "
        f"{cond.median():.1f}; higher is more tangled).",
        f"- **λ sensitivity** (Test 1): his total runs from {halves.max():+.2f} at "
        f"{sens.multiplier.min():g} × λ to {halves.min():+.2f} at {sens.multiplier.max():g} × λ, "
        f"while his rank stays between {sens['rank'].min()} and {sens['rank'].max()} of "
        f"{sens.n_qualified.iloc[0]}. The plan reads strong movement as collinearity only when "
        f"overlap is also concentrated, which it is{'' if concentrated else ' not'} here.", "",
        "## 4. His ten most-used lineups", "",
        "| With | Possessions | Points per 100 | Allowed per 100 | Net |", "|---|---|---|---|---|",
        *[f"| {', '.join(short[q] for q in r.Index if q != hid)} | {r.poss:,.0f} | "
          f"{100 * r.off_points / r.off_poss:.0f} | {100 * r.def_points / r.def_poss:.0f} | "
          f"{r.net:+.0f} |" for r in units.head(10).itertuples()], "",
        f"The ten hold {pct(units.poss.head(10).sum() / units.poss.sum())} of his possessions, "
        f"spread over {len(units)} lineups in all. At these sample sizes the net ratings are "
        "mostly noise.", "",
        f"## 5. A closer look at {mname}", "",
        "Added after seeing the result, to test it. None of this decides the branch.", "",
        "Boston per 100 possessions in games Hugo played. \"Adjusted\" removes shooting luck "
        "on threes and free throws (Test 2).", "",
        "| | On the floor | Possessions | Points per 100 | Adjusted | 2P% | 3P% | Turnovers per "
        "play |", "|---|---|---|---|---|---|---|---|",
        *[f"| {'Boston' if q.side == 'off' else 'Opponents'} | "
          + {(True, True): f"Hugo and {short[mate]}", (True, False): f"Hugo, no {short[mate]}",
             (False, True): f"{short[mate]}, no Hugo", (False, False): "Neither"}[
                 (bool(q.player), bool(q.mate))]
          + f" | {q.poss:,.0f} | {q.per100:.1f} | {q.per100_adj:.1f} | {q.fg2:.1%} | {q.fg3:.1%} "
          f"| {q.tov:.1%} |" for q in grid.sort_values(
              ["side", "player", "mate"], ascending=False).itertuples()], "",
        f"Test 5's factors, with all data and without {short[mate]} (placebo average):", "",
        "| Factor | Offense, all | Offense, without | Defense, all | Defense, without |",
        "|---|---|---|---|---|",
        *[f"| {FACTOR_LABELS[f]} | " + " | ".join(
            f"{q['all'].iloc[0]:+.2f} | {q['without'].iloc[0]:+.2f} "
            f"({q.placebo_mean.iloc[0]:+.2f})" for q in (
                fac[(fac.factor == f) & (fac.side == sd)] for sd in ("off", "def"))) + " |"
          for f in factors.FACTORS], "",
        f"- **Interval:** without {short[mate]}, his total is {res.estimate[iw]:+.2f} (80% "
        f"interval {iv(biv['total'])}; offense {iv(biv['off'])}, defense {iv(biv['def'])}), from "
        f"{len(boot)} resamples of games.",
        f"- **Halves of his season**, without {short[mate]} against the placebo average: "
        + "; ".join(f"{h['half'].lower()} {h['without']:+.2f} against {h['placebo_mean']:+.2f}"
                    for h in halves_tab) + ". Half a season is shrunk harder, so compare within "
        "a half, not with the full-season numbers.",
        f"- **Are the placebos fair?** The same check on {len(cal)} ordinary pairs (players with "
        f"similar minutes, a teammate on for {pct(tc['calibration_share'][0])} to "
        f"{pct(tc['calibration_share'][1])} of their possessions) gives falls averaging "
        f"{-cal.z.mean():+.1f} placebo standard deviations with a spread of {cal.z.std():.1f}; "
        f"fair placebos give 0 and about 1. The most extreme is {-cal.z.min():.1f} below; Hugo "
        f"without {short[mate]} is {-zw:.1f} below.", "",
        "## Method and limits", "",
        f"- {len(by)} placebo shifts, the same ones for every teammate, so the chance across all "
        "checks allows for how the teammates overlap. It compares each fall, in placebo standard "
        "deviations, with the largest one in every shift.",
        "- The checks look for his value depending on one teammate, or on the top "
        f"{k} together. They can't see a benefit shared by every lineup he plays in, such as a "
        "coach using him only in good spots; Test 7 looks at that.",
        "- A placebo keeps the clumping of shared time but not exactly its length: the "
        "possessions removed vary a little from shift to shift.", "",
        "![Teammate overlap, and Hugo's RAPM without each teammate against placebos]"
        "(figures/test4_context.png)",
    ]
    (config.REPORTS / "test4_context.md").write_text("\n".join(lines) + "\n")
    common.save_result("test4", {
        "lambda": lam, "base": base, "checks": {v: d.to_dict("records") for v, d in judged.items()},
        "possessions_kept": dict(zip(high.name, kept, strict=True)), "interactions": int_tab,
        "interaction_penalties": {str(a): q for a, q in alts.items()},
        "share_without_top": none, "overlap": mates.reset_index().to_dict("records"),
        "condition_number": {"team": cond[team], "median": cond.median(),
                             "rank": int((cond > cond[team]).sum()) + 1},
        "follow_up": {"teammate": mname, "z": zw, "without_interval_80": biv,
                      "factors": fac.to_dict("records"),
                      "two_by_two": grid.to_dict("records"), "halves": halves_tab,
                      "calibration": {"pairs": len(cal), "z_mean": cal.z.mean(),
                                      "z_sd": cal.z.std(), "z_min": cal.z.min(),
                                      "largest_fall": cal.fall.max()}},
        "collinear_flagged": list(flagged.name), "branch": branch, "decision": decision})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
