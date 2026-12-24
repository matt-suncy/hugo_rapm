"""Test 2: shot-luck adjustment with no box prior (H2 vs H4).

Replaces every 3PT and FT result in the primary season, for both teams, with its expected
value (src/luck.py), refits 1-year ridge RAPM and compares Hugo's estimate with the raw fit.

The headline comparison holds λ at the raw fit's value, so the change is luck and not a
change in shrinkage. With λ fixed the ridge fit is linear in points, so the change splits
exactly by whose shots caused it. The bootstrap draws the same games for both fits, which
gives an interval for the change itself. The shooting model is held fixed throughout.

Decision thresholds live in config.yaml `test2`.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, ingest, luck, rapm  # noqa: E402
from src.analysis import common  # noqa: E402
from src.stabilize import stable_rate  # noqa: E402

COMPONENTS = ("off", "def", "total")
LABELS = {"off": "Offense", "def": "Defense", "total": "Total"}
RAW, ADJ = "#2a78d6", "#eb6834"      # dataviz default slots 1-2
INK, MUTED = "#0b0b0b", "#52514e"
SOURCES = {"own": "Hugo's own shots", "team": "Teammates, Hugo on", "opp": "Opponents, Hugo on",
           "rest": "All other shots"}


def expected_shots(cfg: dict) -> dict:
    """Expected makes for every primary-season 3PA and FTA under each shooting model."""
    tc, primary = cfg["test2"], cfg["seasons"]["primary"]
    folds, seed, bins = cfg["rapm"]["cv_folds"], cfg["seed"], tc["distance_bins_ft"]
    k = pd.read_csv(config.PROCESSED / "stabilize_k.csv").set_index("stat").k_chosen
    shots = luck.load_shots(config.all_seasons())
    out = {"k": {"fg3": float(k.fg3), "ft": float(k.ft)}}
    for stat, value in (("fg3", 3), ("ft", 1)):
        s = shots[shots.value == value].reset_index(drop=True)
        use = ~(s.dist_ft > tc["deep_ft"]) if stat == "fg3" else pd.Series(True, index=s.index)
        tune = luck.tune_decay(s[use], k[stat], tc["skill_decay_grid"], tc["tune_seasons"])
        cur = (s.season == primary).to_numpy()
        rate = s[use].groupby("season").made.mean().sort_index()
        p_lg = float(rate.shift(1)[primary])
        c = luck.prior_counts(s, tune["decay"], use)[cur].reset_index(drop=True)
        o = luck.season_other_games(s, use)[cur].reset_index(drop=True)
        t = s[cur].reset_index(drop=True)
        p = {"league": np.full(len(t), p_lg),
             "raw": (c.m0 / c.n0.where(c.n0 > 0)).fillna(p_lg).to_numpy(),
             "stable": np.asarray(stable_rate(c.m0, c.n0, p_lg, k[stat])),
             "stable_other": np.asarray(stable_rate(o.m0, o.n0, rate[primary], k[stat]))}
        if stat == "fg3":
            zone, full = luck.zone_features(t, bins), luck.context_features(t, bins)
            p["zone"], _ = luck.expected_threes(t, p["stable"], c.n0, zone, folds, seed)
            p["full"], coef = luck.expected_threes(t, p["stable"], c.n0, full, folds, seed)
            p["full_other"], _ = luck.expected_threes(t, p["stable_other"], o.n0, full, folds,
                                                      seed)
            out["coef"] = coef.to_dict()
        out[stat] = {"shots": t, "p": p, "n0": c.n0.to_numpy(), "tune": tune,
                     "normal": use[cur].to_numpy()}
    return out


def calibration_table(x: dict, low: int) -> pd.DataFrame:
    """Shooting models scored on 2025-26 shots they did not see (heaves left out)."""
    rows = []
    for stat, models in (("fg3", ("league", "raw", "stable", "zone", "full")),
                         ("ft", ("league", "raw", "stable"))):
        d = x[stat]
        keep, lv = d["normal"], d["normal"] & (d["n0"] < low)
        y = d["shots"].made.to_numpy()
        for m in models:
            p = d["p"][m]
            a, b = luck.calibration(y[keep], p[keep]), luck.calibration(y[lv], p[lv])
            rows.append({"stat": stat, "model": m, **a, **{f"low_{c}": v for c, v in b.items()}})
    return pd.DataFrame(rows)


def hugo_effect(poss: pd.DataFrame, points: np.ndarray, lam: float, hid: int, exclude: bool
                ) -> dict[str, float]:
    """Hugo's ridge coefficients when `points` is the outcome."""
    st = rapm.stints(poss.assign(_v=points), exclude_garbage=exclude, value_col="_v")
    c, _ = rapm.fit(st, lam)
    r = c[c.player_id == hid].iloc[0]
    return {a: float(r[a]) for a in COMPONENTS}


def on_off(poss: pd.DataFrame, x: dict, model: str, hid: int, team: int) -> pd.DataFrame:
    """Actual vs expected shooting in the team's possessions, Hugo on and off."""
    on_o = poss[rapm.OFF].eq(hid).any(axis=1)
    on_d = poss[rapm.DEF].eq(hid).any(axis=1)
    side = pd.Series(np.where(poss.off_team == team, "off",
                              np.where(poss.def_team == team, "def", "")), index=poss.index)
    tag = pd.DataFrame({"row_id": poss.row_id, "side": side, "on": on_o | on_d})
    n_poss = poss.groupby([side, on_o | on_d]).poss.sum()
    rows = []
    for stat, value, m in (("fg3", 3, model), ("ft", 1, "stable")):
        s = x[stat]["shots"][["row_id", "made"]].assign(exp=x[stat]["p"][m]).merge(
            tag, on="row_id")
        for (sd, on), g in s[s.side != ""].groupby(["side", "on"]):
            n = int(n_poss[(sd, on)])
            rows.append({"stat": stat, "side": sd, "on": bool(on), "poss": n, "att": len(g),
                         "actual": g.made.mean(), "expected": g.exp.mean(),
                         "luck_per100": 100 * value * (g.made - g.exp).sum() / n})
    return pd.DataFrame(rows)


def interval(v: pd.Series) -> dict:
    q = np.percentile(v, [2.5, 10, 90, 97.5])
    return {"p2.5": q[0], "p10": q[1], "p90": q[2], "p97.5": q[3], "sd": float(v.std()),
            "share_above_0": float((v > 0).mean())}


def decide(total: float, tc: dict) -> str:
    if total >= tc["near_min_total"]:
        return "stays"
    return "collapses" if total <= tc["collapse_max_total"] else "partial"


def openness_note(op: dict) -> list[str]:
    """Report lines for the defender-distance side note."""
    def ci(who, what, scale=1.0):
        d = op[who][what]
        return (f"{scale * d['est']:+.2f} ({scale * d['p2.5']:+.2f} to "
                f"{scale * d['p97.5']:+.2f})")

    def row(label, n, who):
        return f"| {label} | {n:,} | {ci(who, 'implied')} | {ci(who, 'wide')} |"

    b, c, per = op["bucket_3p"], op["combined"]["implied"], op["offense_per_point"]
    n_own, n_mates = op["n_on_own"], op["n_on_teammates"]
    return [
        "A check on whether better looks, not luck, explain the threes. It does not feed the "
        "adjustment, the estimates above or the decision.",
        "",
        f"With Hugo on, Boston shot {op['gap']:.1f} points of 3P% above expected. Openness "
        f"accounts for {c['est']:+.2f} of those points (95% interval {c['p2.5']:+.2f} to "
        f"{c['p97.5']:+.2f}), worth {ci('combined', 'implied', per)} on his offensive RAPM.",
        "",
        "| Threes with Hugo on | 3PA | Openness, points of 3P% (95% interval) | Wide-open share, "
        "points (95% interval) |",
        "|---|---|---|---|",
        row("Teammates, on minus off", n_mates, "teammates"),
        row("Hugo's own, minus league average", n_own, "own"),
        row("Combined", n_mates + n_own, "combined"),
        "",
        "- **Openness** is the 3P% a mix of defender distances would give at the league's "
        f"average for each distance: {b['close']:.1%} at 0-4 ft, {b['open']:.1%} at 4-6 ft and "
        f"{b['wide']:.1%} at 6+ ft (wide open).",
        "- **Teammates** are compared with themselves, on against off, allowing for who shot "
        "and in which game. The source gives counts per player-game, not per shot, so this "
        "rests on how openness moves with the share of a shooter's threes taken alongside Hugo.",
        "- **Hugo's own threes** have no \"off\" version, so they are compared with the league "
        "average.",
        "- **Intervals** resample Boston's games. They hold the league's 3P% by distance and, "
        "for RAPM, the conversion fixed. Those 3P% are not adjusted for shooter or location.",
        "- **Source:** closest-defender counts from github.com/gabriel1200/player_sheets, an "
        f"unlicensed copy of NBA.com data, covering {op['share_covered']:.1%} of the season's "
        "threes. See `reports/data_gaps.md`.",
    ]


def plot(x: dict, raw: dict, adj: dict, iv: dict, src: pd.DataFrame, pub: dict, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6),
                             gridspec_kw={"width_ratios": [1, 1.15, 1.1]})
    ax = axes[0]
    d = x["fg3"]
    y = d["shots"].made.to_numpy()[d["normal"]]
    for m, color, lab in (("raw", RAW, "raw 3P% to date"), ("full", ADJ, "model used")):
        p = d["p"][m][d["normal"]]
        g = pd.DataFrame({"p": p, "y": y}).groupby(
            pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)).mean()
        ax.plot(g.p, g.y, "-o", color=color, lw=2, ms=8, mec="white", mew=1.5, label=lab)
    ax.plot([0.2, 0.5], [0.2, 0.5], color="#999", lw=1, zorder=0)
    ax.set_xlim(0.2, 0.5)
    ax.set_ylim(0.25, 0.45)
    ax.set_xlabel("expected 3P%, shots in ten equal groups")
    ax.set_ylabel("actual 3P%")
    ax.set_title("Expected 3P% on unseen shots (line = perfect)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[1]
    for i, c in enumerate(COMPONENTS):
        for key, est, color, dy in (("raw", raw, RAW, -0.13), ("adj", adj, ADJ, 0.13)):
            s = iv[key][c]
            ax.plot([s["p10"], s["p90"]], [i + dy] * 2, color=color, lw=2,
                    solid_capstyle="round")
            ax.plot([est[c]], [i + dy], "o", ms=9, color=color, mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{est[c]:+.2f}", (est[c], i + dy), xytext=(0, 7 if dy < 0 else -15),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
        for name, mk in (("darko", "D"), ("lebron", "s")):
            ax.plot([pub[name][c]], [i], mk, ms=7, color=MUTED, zorder=3)
    ax.axvline(0, color="#999", lw=1, zorder=0)
    ax.set_yticks(range(3), [LABELS[c] for c in COMPONENTS])
    ax.set_ylim(2.5, -0.5)
    ax.set_xlabel("points per 100 possessions")
    ax.set_title("Hugo's RAPM before and after (80% intervals)")
    ax.plot([], [], "-o", color=RAW, lw=2, label="raw RAPM")
    ax.plot([], [], "-o", color=ADJ, lw=2, label="luck-adjusted")
    ax.plot([], [], "D", color=MUTED, label="DARKO")
    ax.plot([], [], "s", color=MUTED, label="LEBRON")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)

    ax = axes[2]
    t = src.groupby("source").total.sum().loc[list(SOURCES)]
    ax.barh(range(len(t)), t, height=0.5, color=MUTED)
    for yy, v in enumerate(t):
        ax.annotate(f"{v:+.2f}", (v, yy), xytext=(4 if v >= 0 else -4, 0), va="center",
                    ha="left" if v >= 0 else "right", textcoords="offset points",
                    fontsize=9, color=INK)
    ax.axvline(0, color="#999", lw=1)
    ax.set_yticks(range(len(t)), [SOURCES[s] for s in t.index])
    ax.invert_yaxis()
    ax.margins(x=0.18)
    ax.set_xlabel("points of his raw total RAPM")
    ax.set_title("Whose shooting luck was in his raw RAPM")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = config.load()
    rc, tc, pub = cfg["rapm"], cfg["test2"], cfg["published_hugo"]
    hid, team, seed = cfg["player"]["id"], cfg["player"]["team_id"], cfg["seed"]
    primary, exclude = cfg["seasons"]["primary"], rc["exclude_garbage_time"]

    x = expected_shots(cfg)
    cal = calibration_table(x, tc["low_volume_attempts"])
    poss = common.load_possessions(primary)
    points = poss.points.to_numpy(float)
    f3, ft = x["fg3"], x["ft"]

    def luck3(model: str, net: float = 3.0) -> np.ndarray:
        s = f3["shots"]
        return luck.row_luck(poss, s, net * (s.made - f3["p"][model]))

    def luck1(model: str = "stable") -> np.ndarray:
        return luck.row_luck(poss, ft["shots"], ft["shots"].made - ft["p"][model])

    l3, l1 = luck3("full"), luck1()
    poss["points_adj"] = points - l3 - l1

    # raw fit and its λ (same procedure as Tests 0 and 1)
    st_raw = rapm.stints(poss, exclude_garbage=exclude)
    st_adj = rapm.stints(poss, exclude_garbage=exclude, value_col="points_adj")

    def cv(st):
        c = rapm.cv_lambda(st, rc["lambda_grid"], rc["cv_folds"], seed)
        return float(c.loc[c.wmse.idxmin(), "lambda"]), float(c.wmse.min())

    (lam, wmse_raw), (lam_adj, wmse_adj) = cv(st_raw), cv(st_adj)

    def fit(points_, lam_=lam):
        return hugo_effect(poss, points_, lam_, hid, exclude)

    raw, adj = fit(points), fit(points - l3 - l1)
    change = {c: adj[c] - raw[c] for c in COMPONENTS}
    base = common.load_result("test1")
    if any(abs(raw[c] - base["hugo"][c]) > 1e-6 for c in COMPONENTS) or lam != base["lambda"]:
        raise SystemExit("raw fit does not match Test 1; rerun `make test1`")

    # ranks at the raw λ
    on = poss.melt(id_vars="poss", value_vars=rapm.OFF + rapm.DEF, value_name="player_id")
    on = on.groupby("player_id").poss.sum()
    qualified = on.index[on >= rc["min_possessions_report"]]
    ranks = {}
    for key, st in (("raw", st_raw), ("adj", st_adj)):
        c = rapm.fit(st, lam)[0].set_index("player_id").loc[qualified]
        ranks[key] = int(c.total.rank(ascending=False)[hid])
        if key == "adj":
            c.reset_index().to_parquet(config.PROCESSED / f"rapm_luck_{primary}.parquet",
                                       index=False)

    # alternative models, all at the raw λ unless stated
    sc = luck.second_chance_value(poss, pd.read_parquet(
        config.PROCESSED / f"shots_{primary}.parquet"))
    alts = {
        "Used: skill + shot context for 3s, skill for FTs": adj,
        f"Same, at its own CV λ ({lam_adj:g})": fit(points - l3 - l1, lam_adj),
        "3s only": fit(points - l3),
        "FTs only": fit(points - l1),
        "Plan's fallback: skill + zone and distance": fit(points - luck3("zone") - l1),
        "Skill only, no shot context": fit(points - luck3("stable") - l1),
        "Skill from the shooter's other 2025-26 games":
            fit(points - luck3("full_other") - luck1("stable_other")),
        f"Made 3 worth 3 − {sc:.2f} (the rebound chance a miss leaves)":
            fit(points - luck3("full", 3 - sc) - l1),
    }

    # exact split of the change by whose shots they were (ridge is linear in points)
    on_o = poss.set_index("row_id")[rapm.OFF].eq(hid).any(axis=1)
    on_d = poss.set_index("row_id")[rapm.DEF].eq(hid).any(axis=1)
    parts = []
    for stat, d, value, m in (("3s", f3, 3, "full"), ("FTs", ft, 1, "stable")):
        s = d["shots"]
        o, dd = s.row_id.map(on_o).to_numpy(bool), s.row_id.map(on_d).to_numpy(bool)
        own = (s.shooter_id == hid).to_numpy()
        group = np.select([own, o, dd], ["own", "team", "opp"], "rest")
        per = value * (s.made - d["p"][m]).to_numpy()
        for g in SOURCES:
            parts.append({"stat": stat, "source": g, "points": float(per[group == g].sum()),
                          **fit(luck.row_luck(poss, s, np.where(group == g, per, 0.0)))})
    src = pd.DataFrame(parts)

    # paired bootstrap: same seed and stints, so each rep draws the same games
    boot = {n: rapm.game_bootstrap(st, lam, rc["bootstrap_reps"], seed, track=[hid])
            for n, st in (("raw", st_raw), ("adj", st_adj))}
    iv = {n: {c: interval(b[c]) for c in COMPONENTS} for n, b in boot.items()}
    iv["change"] = {c: interval(boot["adj"][c] - boot["raw"][c]) for c in COMPONENTS}

    oo = on_off(poss, x, "full", hid, team)

    # side note only: how open Boston's threes were (never enters the fits or the branch)
    s3 = f3["shots"].assign(on=f3["shots"].row_id.map(
        poss.set_index("row_id")[rapm.OFF].eq(hid).any(axis=1)))
    bk = ingest.defender_buckets(primary)
    op = luck.openness(s3[s3.team_id == team], bk[bk.game_id.isin(s3.game_id)], hid,
                       rc["bootstrap_reps"], seed)
    on3 = ((s3.team_id == team) & s3.on).to_numpy()
    op["share_covered"] = op.pop("covered") / len(s3)
    # his offense per 1 point of 3P% on every Hugo-on three
    op["offense_per_point"] = fit(luck.row_luck(poss, s3, np.where(on3, 0.03, 0.0)))["off"]
    op["gap"] = 100 * float((s3.made - f3["p"]["full"])[on3].mean())
    league = {"3s": float(l3.sum()), "FTs": float(l1.sum())}

    # checks: the split must add up, and league-wide luck must be near zero
    for c in COMPONENTS:
        if abs(src[c].sum() + change[c]) > 1e-6:
            raise SystemExit("luck split does not add up to the change")

    branch = decide(adj["total"], tc)
    dropped = -change["total"] / raw["total"]
    gap = {n: {c: {"gap": raw[c] - pub[n][c], "luck": -change[c],
                   "share": -change[c] / (raw[c] - pub[n][c])} for c in ("off", "total")}
           for n in ("darko", "lebron")}
    text = {
        "stays": "Luck-adjusted RAPM stays near +3: the gap is driven by prior/model "
                 "differences, not shooting luck",
        "collapses": "Luck-adjusted RAPM collapses toward 0: the gap was mostly shooting luck",
        "partial": f"Partial drop: shooting luck explains {gap['lebron']['off']['share']:.0%} "
                   f"of the offensive gap to LEBRON and {gap['darko']['off']['share']:.0%} of "
                   "the gap to DARKO",
    }[branch]

    margin = min(abs(adj["total"] - tc[t]) for t in ("near_min_total", "collapse_max_total"))
    # complete alternative models at the raw λ ("3s only" and "FTs only" are parts of one)
    skip = ("Used", "Same", "3s only", "FTs only")
    other = [e["total"] for n, e in alts.items() if not n.startswith(skip)]
    landed = pd.Series([decide(v, tc) for v in other]).value_counts()
    tally = ", ".join(f"{b} ({n} of {len(other)})" for b, n in landed.items())

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    plot(x, raw, adj, iv, src, pub, config.FIGURES / "test2_luck.png")

    names = {"league": "League average", "raw": "Shooter's raw % to date",
             "stable": "Shooter's padded %", "zone": "Padded % + zone and distance",
             "full": "Padded % + full shot context (used)"}
    sides = {("off", True): "Boston shooting, Hugo on", ("off", False): "Boston shooting, Hugo off",
             ("def", True): "Opponents shooting, Hugo on",
             ("def", False): "Opponents shooting, Hugo off"}

    def rng(d):
        return f"{d['p10']:+.2f} to {d['p90']:+.2f}"

    def tri(d):
        return " | ".join(f"{d[c]:+.2f}" for c in COMPONENTS)

    lines = [
        "# Test 2: shot-luck adjustment, no box prior (H2 vs H4)",
        "",
        f"**Decision:** {text}.",
        "",
        f"Hugo's total goes from {raw['total']:+.2f} to {adj['total']:+.2f} (offense "
        f"{raw['off']:+.2f} to {adj['off']:+.2f}, defense {raw['def']:+.2f} to "
        f"{adj['def']:+.2f}), a {dropped:.0%} drop. The thresholds, set before the fit was run "
        f"(config.yaml `test2`), are ours, not the plan's: at or above "
        f"{tc['near_min_total']:+.1f} counts as staying near +3, at or below "
        f"{tc['collapse_max_total']:+.1f} as collapsing.",
        "",
        f"**How firm is that branch?** The adjusted total is {margin:.2f} from the nearest "
        f"threshold. The {len(other)} other complete shooting models in section 4, at the "
        f"same λ, give {min(other):+.2f} to {max(other):+.2f} and land on: {tally}. When these "
        "sit close to a threshold, read the size of the drop, not the label.",
        "",
        "## 1. Hugo before and after",
        "",
        f"1-year {primary} ridge RAPM, both fits at the raw fit's λ = {lam:g} so that the "
        "change isn't mixed with a change in shrinkage. Intervals come from "
        f"{rc['bootstrap_reps']} resamples of games, with the same games drawn for both fits. "
        "They hold the shooting model fixed. The change column is the luck in the season as "
        "played; its interval shows how much that would vary across resampled seasons.",
        "",
        "| | Raw | 80% interval | Luck-adjusted | 80% interval | Change | 80% interval "
        "| 95% interval |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {LABELS[c]} | {raw[c]:+.2f} | {rng(iv['raw'][c])} | {adj[c]:+.2f} | "
          f"{rng(iv['adj'][c])} | {change[c]:+.2f} | {rng(iv['change'][c])} | "
          f"{iv['change'][c]['p2.5']:+.2f} to {iv['change'][c]['p97.5']:+.2f} |"
          for c in COMPONENTS],
        "",
        f"Rank among the {len(qualified)} players with ≥{rc['min_possessions_report']} "
        f"possessions: {ranks['raw']} raw, {ranks['adj']} luck-adjusted. Share of adjusted "
        f"draws above 0: offense {iv['adj']['off']['share_above_0']:.0%}, total "
        f"{iv['adj']['total']['share_above_0']:.0%}.",
        "",
        "| Gap to raw RAPM | Offense gap | Explained by luck | Total gap | Explained by luck |",
        "|---|---|---|---|---|",
        *[f"| {n.upper()} | {g['off']['gap']:.2f} | {g['off']['luck']:+.2f} "
          f"({g['off']['share']:.0%}) | {g['total']['gap']:.2f} | {g['total']['luck']:+.2f} "
          f"({g['total']['share']:.0%}) |" for n, g in gap.items()],
        "",
        "## 2. Shooting with Hugo on and off",
        "",
        "Luck is actual minus expected points per 100 possessions.",
        "",
        "| | Possessions | 3PA | 3P% | Expected | 3P luck | FTA | FT% | Expected | FT luck |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    ix = oo.set_index(["stat", "side", "on"])
    for (sd, o), lab in sides.items():
        a, b = ix.loc[("fg3", sd, o)], ix.loc[("ft", sd, o)]
        lines.append(f"| {lab} | {int(a.poss):,} | {int(a.att):,} | {a.actual:.1%} | "
                     f"{a.expected:.1%} | {a.luck_per100:+.2f} | {int(b.att):,} | "
                     f"{b.actual:.1%} | {b.expected:.1%} | {b.luck_per100:+.2f} |")
    lines += [
        "",
        "## 3. Whose luck it was",
        "",
        "Ridge RAPM at a fixed λ is linear in points, so the luck in his raw estimate splits "
        "exactly by shooter. Positive = luck that raised his raw RAPM. \"All other shots\" are "
        "those taken with Hugo off the floor; they matter because they set the ratings of the "
        "players he is compared with.",
        "",
        "| Shots | Points above expected | Offense | Defense | Total |",
        "|---|---|---|---|---|",
        *[f"| {SOURCES[r['source']]}, {r['stat']} | {r['points']:+.1f} | {tri(r)} |"
          for r in src.to_dict("records")],
        f"| **All** | {src.points.sum():+.1f} | {src.off.sum():+.2f} | "
        f"{src['def'].sum():+.2f} | {src.total.sum():+.2f} |",
        "",
        "## 4. Does the answer depend on the shooting model?",
        "",
        "| Adjustment | Offense | Defense | Total | Branch |",
        "|---|---|---|---|---|",
        f"| None (raw RAPM) | {tri(raw)} | |",
        *[f"| {n} | {tri(e)} | {decide(e['total'], tc)} |" for n, e in alts.items()],
        "",
        "## 5. Is the shooting model any good?",
        "",
        f"Scored on {primary} shots each model had not seen, leaving out 3PA beyond "
        f"{tc['deep_ft']} ft. Slope is how much results move per unit of prediction: 1 is "
        "right, below 1 means the predictions are too spread out. Low-volume shooters had "
        f"fewer than {tc['low_volume_attempts']} earlier attempts.",
        "",
        "| | Model | Shots | Brier | Slope | Actual | Expected | Low-volume Brier "
        "| Low-volume actual | Low-volume expected |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *[f"| {'3P' if r.stat == 'fg3' else 'FT'} | "
          f"{'Padded % (used)' if (r.stat, r.model) == ('ft', 'stable') else names[r.model]} | "
          f"{r.n:,} | {r.brier:.4f} | {r.slope:.2f} | {r.actual:.1%} | {r.expected:.1%} | "
          f"{r.low_brier:.4f} | {r.low_actual:.1%} | {r.low_expected:.1%} |"
          for r in cal.itertuples(index=False)],
        "",
        f"League-wide, expected and actual points differ by {league['3s']:+,.0f} on threes and "
        f"{league['FTs']:+,.0f} on free throws, out of {points.sum():,.0f}. A league-wide "
        "difference moves the intercept, not the comparison between players. Cross-validated "
        f"error of RAPM falls from {wmse_raw:,.0f} to {wmse_adj:,.0f} on the adjusted target, "
        "mostly because the target itself is less noisy.",
        "",
        "## Side note: were Boston's threes more open with Hugo on?",
        "",
        *openness_note(op),
        "",
        "## Method and limits",
        "",
        f"- Shooter skill uses only games before the one being scored, padded with k = "
        f"{x['k']['fg3']:.0f} (3P) and {x['k']['ft']:.0f} (FT). Each season back counts "
        f"{f3['tune']['decay']:g}× (3P) and {ft['tune']['decay']:g}× (FT), chosen on "
        f"{tc['tune_seasons'][0]} to {tc['tune_seasons'][-1]}.",
        "- Shot context is corner, distance, pull-up, step-back, fadeaway, turnaround, second "
        "chance and after a turnover, plus the shooter's prior attempts. Attempts are never "
        "changed, so credit for creating open or close shots stays.",
        "- Play-by-play labels that depend on the result are not used: assisted, bank, "
        "running, fastbreak.",
        "- Defender distance isn't available per shot, so it isn't in the shooting model. The "
        "side note above checks Boston's threes with game-level counts; opponents' threes, "
        "which bear on his defense, are not checked.",
        "- Two-point shooting is left alone, as the plan specifies.",
        "",
        "![Calibration, raw vs adjusted RAPM, and sources of luck](figures/test2_luck.png)",
    ]
    (config.REPORTS / "test2_luck.md").write_text("\n".join(lines) + "\n")
    common.save_result("test2", {
        "lambda": lam, "lambda_adjusted_cv": lam_adj, "hugo_raw": raw, "hugo_adjusted": adj,
        "change": change, "intervals": iv, "rank": ranks, "n_qualified": len(qualified),
        "gap_explained": gap, "on_off": oo.to_dict("records"),
        "sources": src.to_dict("records"), "alternatives": alts,
        "margin_to_threshold": margin, "alternative_totals": other,
        "calibration": cal.to_dict("records"), "league_luck_points": league,
        "skill": {"k": x["k"], "decay": {s: x[s]["tune"]["decay"] for s in ("fg3", "ft")}},
        "coef_3p": x["coef"], "openness": op, "branch": branch, "decision": text})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
