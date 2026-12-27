"""Test 7: minutes context and scaling (H6).

Does Hugo's impact come from soft minutes, and how many possessions would show what their offense
is really worth? Part 1 refits RAPM on parts of Hugo's 2025-26 minutes and judges each against
Test 4's placebos. Part 2 (src/simulate.py) plays out future seasons under assumed true effects.
The rules were written to config.yaml `test7` after counting possessions per split and before any
split result.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, context, ingest, luck, rapm, simulate  # noqa: E402
from src.analysis import common  # noqa: E402
from src.analysis.test2_luck import expected_shots  # noqa: E402

JOBS = 4
KEY = ["game_id", "off_team", *rapm.OFF, *rapm.DEF, "period", "garbage_time"]


def split_stints(poss: pd.DataFrame) -> pd.DataFrame:
    """Stints that don't mix periods or garbage time. Ridge at a fixed λ doesn't care how
    identical lineups are grouped, so the full fit is unchanged."""
    cols = ["poss", "points", "points_adj"]
    st = poss.groupby(KEY, sort=False)[cols].sum().reset_index()
    # Points can sit on a row without a possession (lineup change mid-possession). If a split
    # leaves such rows alone, they join the same lineup's first stint of that game.
    first = st[st.poss > 0].reset_index().groupby(KEY[:-2], sort=False)["index"].first()
    lone = st[st.poss == 0].join(first.rename("to"), on=KEY[:-2]).dropna(subset="to")
    st[cols] = st[cols].add(lone.groupby(lone.to.astype(int))[cols].sum(), fill_value=0)
    st["moved"] = lone.groupby(lone.to.astype(int)).points.sum()
    st = st[st.poss > 0].fillna({"moved": 0}).reset_index(drop=True)
    return st.assign(y=100 * st.points / st.poss)


def minutes_per_game(tot: pd.DataFrame) -> pd.Series:
    g = tot.groupby("EntityId")[["SecondsPlayed", "GamesPlayed"]].sum()
    return g.SecondsPlayed / 60 / g.GamesPlayed


def five_mean(five: np.ndarray, value: pd.Series) -> np.ndarray:
    return value.reindex(five.ravel()).to_numpy(float).reshape(five.shape).mean(axis=1)


def decide(j: pd.DataFrame, sharp: float) -> str:
    """`j`: context.judge rows for the deciding checks."""
    if j.sharp.any():
        return "concentrated"
    if (j.detectable > 1).any():
        return "too_thin"
    return "holds" if (j.below < sharp).all() else "mixed"


def on_off(poss: pd.DataFrame, team: int, pid: int, masks: dict[str, np.ndarray], reps: int,
           seed: int) -> pd.DataFrame:
    """The team's net points per 100 with the player on minus off, inside each split."""
    rows, is_off, five = simulate.boston_view(poss, team)
    on = (five == pid).any(axis=1)
    _, g = np.unique(poss.game_id.to_numpy()[rows], return_inverse=True)
    n, G = poss.poss.to_numpy(float)[rows], g.max() + 1
    draws = np.random.default_rng(seed).multinomial(G, np.full(G, 1 / G), size=reps)
    out = []
    for name, m in masks.items():
        r = {"split": name, "on_poss": n[m & on].sum(), "off_poss": n[m & ~on].sum()}
        for tag, col in (("raw", "points"), ("adj", "points_adj")):
            v = poss[col].to_numpy(float)[rows]
            net, bs = 0.0, 0.0
            for who, s1 in ((on, 1), (~on, -1)):
                for side, s2 in ((is_off, 1), (~is_off, -1)):
                    k = m & who & side
                    a, b = (np.bincount(g[k], w[k], minlength=G) for w in (v, n))
                    net += s1 * s2 * 100 * a.sum() / b.sum()
                    with np.errstate(invalid="ignore", divide="ignore"):
                        bs = bs + s1 * s2 * 100 * (draws @ a) / (draws @ b)
            r[tag] = net
            r[f"{tag}_p10"], r[f"{tag}_p90"] = np.nanpercentile(bs, [10, 90])
        out.append(r)
    return pd.DataFrame(out)


def sim_job(poss, team, pid, target, seasons, per_season, worlds, reps, seed) -> dict:
    """One random assignment of the added minutes, over all seasons, for each world."""
    rng = np.random.default_rng(seed)
    games = np.unique(poss.game_id)
    parts = []
    for s in range(seasons):
        p, added = simulate.expand(poss, team, pid, target, rng)
        parts.append(simulate.to_stints(p, added, {g: s * len(games) + i
                                                   for i, g in enumerate(games)}))
    st = pd.concat(parts, ignore_index=True)
    cut = np.arange(1, seasons * per_season + 1) * len(games) / per_season
    ends = np.searchsorted(st.order.to_numpy(), np.round(cut), side="left")
    ready = simulate.prepare(st, ends, next(iter(worlds.values())), pid)
    return {t: simulate.paths(st, ends, w, pid, reps, rng, ready) for t, w in worlds.items()}


def compute() -> dict:
    cfg = config.load()
    tc, seed = cfg["test7"], cfg["seed"]
    hid, team, primary = cfg["player"]["id"], cfg["player"]["team_id"], cfg["seasons"]["primary"]
    t1, t2, t3, t4 = (common.load_result(f"test{i}") for i in (1, 2, 3, 4))
    lam = t1["lambda"]
    names = common.player_names(primary).set_index("player_id").name
    tot = ingest.pbpstats_totals(primary)

    poss = common.load_possessions(primary)
    if cfg["rapm"]["exclude_garbage_time"]:
        raise SystemExit("Test 7 needs garbage time in the data to test for it")
    x = expected_shots(cfg)
    luck_pts = sum(luck.row_luck(poss, x[s]["shots"], v * (x[s]["shots"].made - x[s]["p"][m]))
                   for s, v, m in (("fg3", 3, "full"), ("ft", 1, "stable")))
    poss = poss.assign(points_adj=poss.points - luck_pts)
    st = split_stints(poss)
    model = context.ContextModel(st, ["points", "points_adj"], lam, hid)
    base = model.base()
    if abs(base[0, 2] - t1["hugo"]["total"]) > 1e-6 or \
            abs(base[1, 2] - t2["hugo_adjusted"]["total"]) > 1e-6:
        raise SystemExit("base fit does not match Tests 1 and 2; rerun them")

    # split definitions, for Boston's possessions and for Hugo's stints
    mpg = minutes_per_game(tot)
    b = tot[tot.TeamId.astype(int) == team].set_index("EntityId").SecondsPlayed
    top = b.sort_values(ascending=False).index[:tc["boston_top"]]
    white = int(names.index[names == "Derrick White"][0])
    away = poss[(poss.off_team != team) & (poss.def_team != team)]
    away = away[~away.game_id.isin(poss.game_id[(poss.off_team == team)
                                                | (poss.def_team == team)])]
    ext = rapm.fit(rapm.stints(away), lam)[0].set_index("player_id").total

    def frame(own5, opp5, period, garbage):
        return {"minutes": five_mean(opp5, mpg), "rapm": np.nan_to_num(five_mean(
            opp5, ext.reindex(mpg.index).fillna(0.0))), "ntop": np.isin(own5, top).sum(axis=1),
            "white": (own5 == white).any(axis=1), "period": period, "garbage": garbage}

    rows, is_off, five = simulate.boston_view(poss, team)
    opp = np.where(is_off[:, None], poss[rapm.DEF].to_numpy()[rows],
                   poss[rapm.OFF].to_numpy()[rows])
    F = frame(five, opp, poss.period.to_numpy()[rows], poss.garbage_time.to_numpy()[rows])
    n = poss.poss.to_numpy()[rows] > 0
    edges = {k: np.quantile(F[k][n], np.arange(1, tc["strength_buckets"])
                            / tc["strength_buckets"]) for k in ("minutes", "rapm")}
    s = st.iloc[model.mine]
    hopp = np.where(model.is_off[:, None], s[rapm.DEF].to_numpy(), s[rapm.OFF].to_numpy())
    H = frame(model.five, hopp, s.period.to_numpy(), s.garbage_time.to_numpy())

    def splits(f):
        q = {k: np.searchsorted(edges[k], f[k], side="left") for k in edges}
        last = tc["strength_buckets"] - 1
        return {
            "Strongest third of opponents": q["minutes"] == last,
            "Outside garbage time": ~f["garbage"],
            "Middle third of opponents": q["minutes"] == 1,
            "Weakest third of opponents": q["minutes"] == 0,
            "Strongest third, by opponents' RAPM": q["rapm"] == last,
            "Weakest third, by opponents' RAPM": q["rapm"] == 0,
            "3+ of Boston's top five": f["ntop"] >= 3, "2 of Boston's top five": f["ntop"] == 2,
            "0-1 of Boston's top five": f["ntop"] <= 1,
            "White on": f["white"], "White off": ~f["white"],
            **{f"Quarter {i}": f["period"] == i for i in range(1, 5)},
            "Garbage time": f["garbage"]}
    keep, team_masks = splits(H), splits(F)
    labels = list(keep)
    drop = np.column_stack([~keep[k] for k in labels])
    real = np.stack([model.drop(drop[:, i]) for i in range(len(labels))])
    if abs(real[labels.index("White off"), 0, 2]
           - {c["check"]: c for c in t4["checks"]["total"]}["Derrick White"]["estimate"]) > 1e-6:
        raise SystemExit("the White-off refit does not match Test 4; rerun it")
    by = context.shifts(len(model.mine), tc["placebo_reps"], seed)
    pl = context.placebo_drops(model, drop, by, threads=8)
    judged = {}
    for v, (o, c) in {"total": (0, 2), "off": (0, 0), "def": (0, 1), "total_adj": (1, 2)}.items():
        parts = [context.judge(real[i, o, c], pl[:, i, o, c], tc["sharp_drop"], tc["family_p"])
                 for i in (slice(0, 2), slice(2, None))]      # the deciding pair, then the rest
        judged[v] = pd.concat(parts, ignore_index=True).set_index(pd.Index(labels))
    branch = decide(judged["total"].iloc[:2], tc["sharp_drop"])
    w = model.w[model.mine]
    held = pd.Series({k: w[keep[k]].sum() for k in labels})
    oo = on_off(poss, team, hid, {"All possessions": np.ones(len(rows), bool), **team_masks},
                cfg["rapm"]["bootstrap_reps"], seed).set_index("split")
    main_eff, inter = model.interact(keep[labels[0]][:, None], 1.0)
    vs_top = main_eff[0] + inter[0, 0]
    int_pl = np.array([(lambda r: r[0][0] + r[1][0, 0])(
        model.interact(np.roll(keep[labels[0]], k)[:, None], 1.0)) for k in by])

    # simulation
    d = rapm.Design(st)
    j = int(np.flatnonzero(d.players == hid)[0])
    worlds = {"raw": simulate.World(d, d.y, lam),
              "adj": simulate.World(d, 100 * st.points_adj.to_numpy() / d.w, lam)}
    rng = np.random.default_rng(seed)
    games = {g: i for i, g in enumerate(np.unique(poss.game_id))}
    now_st = simulate.to_stints(poss, np.zeros(len(poss), bool), games)
    boot = {"raw": t1["bootstrap"]["off"]["sd"], "adj": t2["intervals"]["adj"]["off"]["sd"]}
    seen = {"raw": base[0, 0], "adj": base[1, 0]}
    now = {}
    for t, wd in worlds.items():
        p = simulate.paths(now_st, np.array([len(now_st)]), wd, hid, 20000, rng)
        now[t] = {"response": float(p["own"][0]), "noise_sd": float(p["noise_sd"][0]),
                  "bootstrap_sd": boot[t], "sigma": float(np.sqrt(wd.sigma2)), "seen": seen[t],
                  **{k: np.percentile(simulate.estimates(p, e), [10, 50, 90]).tolist()
                     for k, e in tc["scenarios"].items()},
                  **{f"share_{k}_at_least_seen": float(
                      (simulate.estimates(p, e) >= seen[t]).mean())
                     for k, e in tc["scenarios"].items()}}
    own3 = t3["own_data_weight"]["1.0"]
    for v in now.values():
        if abs(v["response"] - own3) > 0.01 or \
                abs(v["noise_sd"] / v["bootstrap_sd"] - 1) > tc["calibration_tolerance"]:
            raise SystemExit("the simulation doesn't reproduce Tests 1-3; its noise is wrong")
    me = tot[tot.EntityId.astype(int) == hid]
    rate = float(me.OffPoss.sum() / (me.SecondsPlayed.sum() / 60))
    g_played = int(me.GamesPlayed.sum())
    jobs = [(m, i) for m in tc["minutes_per_game"] for i in range(tc["assignments"])]
    slim = poss[["game_id", "off_team", "def_team", *simulate.SIX, "poss"]]
    sims = {}
    with ProcessPoolExecutor(JOBS) as ex:
        bs = [ex.submit(context.drop_bootstrap, model, drop[:, i], cfg["rapm"]["bootstrap_reps"],
                        seed, 2) for i in range(2)]
        fs = [ex.submit(sim_job, slim, team, hid, m * g_played * rate, tc["horizon_seasons"],
                        tc["checkpoints_per_season"], worlds, tc["draws_per_assignment"],
                        [seed, m, i]) for m, i in jobs]
        for (m, _), f in zip(jobs, fs, strict=True):
            for t, p in f.result().items():
                sims.setdefault((t, m), []).append(p)
        deciding = [np.percentile(b.result()[:, 2], [10, 90]) for b in bs]
    moved = float(s.moved.sum())
    return locals()



EST, PLACEBO, INK = "#257de0", "#b9b8b3", "#0b0b0b"
SCENARIO = {"S1": ("#257de0", "-", "S1: true offense +2"),
            "S2": ("#f47230", "-", "S2: true offense \u22122"),
            "S3": ("#00a888", "--", "S3: added minutes at the measured effect vs strong fives"),
            "S3 worst": ("#6a4ce2", ":", "S3, worst case: added minutes at \u22122")}


def plot_splits(j: pd.DataFrame, held: pd.Series, base: float, path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.2))
    y = np.arange(len(j)) + np.r_[0, 0, np.full(len(j) - 2, 0.6)]
    ax.hlines(y, j.p10, j.p90, color=PLACEBO, lw=9, label="placebo, middle 80%")
    ax.plot(j.placebo_mean, y, "|", color=INK, ms=13, mew=1.5, label="placebo average")
    ax.plot(j.estimate, y, "o", color=EST, ms=9, mec="white", mew=1.5, label="Hugo's estimate")
    for v, yy in zip(j.estimate, y, strict=True):
        ax.annotate(f"{v:+.2f}", (v, yy), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.axvline(0, color="#999", lw=1)
    ax.axvline(base, color="#999", lw=1, ls="--")
    ax.annotate(f"all data {base:+.2f}", (base, y[-1] + 0.75), xytext=(4, 0), fontsize=8,
                textcoords="offset points", color="#52514e")
    ax.axhline(1.8, color="#ddd", lw=1)
    ax.set_yticks(y, [f"{k}  ({held[k]:,.0f})" for k in j.index])
    ax.set_ylim(y[-1] + 0.9, -0.8)
    ax.set_xlabel("total RAPM using only these stints of Hugo's, points per 100 possessions")
    ax.set_title("Hugo's RAPM by kind of minutes (possessions); the top two decide",
                 loc="left", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.4, -0.09), ncol=3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fans(fans: dict, seps: dict, mpg: list[int], path) -> None:
    fig, axes = plt.subplots(2, len(mpg), figsize=(14, 7.2), sharey=True, sharex="col")
    for r, (t, label) in enumerate((("raw", "raw points"), ("adj", "luck-adjusted points"))):
        for ax, m in zip(axes[r], mpg, strict=True):
            n, e = fans[t, m]
            for k, (c, ls, lab) in SCENARIO.items():
                lo, mid, hi = np.percentile(e[k], [10, 50, 90], axis=0)
                if k in ("S1", "S2"):
                    ax.fill_between(n / 1000, lo, hi, color=c, alpha=0.2, lw=0)
                ax.plot(n / 1000, mid, color=c, ls=ls, lw=2, label=lab)
            if seps[t, m]:
                ax.axvline(seps[t, m] / 1000, color=INK, lw=1)
                ax.annotate(f"clear at {seps[t, m] / 1000:.1f}k", (seps[t, m] / 1000, 3.9),
                            xytext=(4, 0), textcoords="offset points", fontsize=9, color=INK)
            ax.axhline(0, color="#999", lw=1)
            ax.set_title(f"{m} minutes a game, {label}", loc="left", fontsize=10.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(-3.6, 4.4)
        axes[r, 0].set_ylabel("estimated offensive RAPM (shaded: 80%)")
    for ax in axes[1]:
        ax.set_xlabel("new on-court possessions, thousands")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.03),
               fontsize=9.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


BRANCHES = {
    "holds": "Impact holds against starter-heavy opponents and outside garbage time: likely to "
             "scale with a bigger role",
    "concentrated": "Impact is concentrated in soft minutes: expect it to fall as minutes rise",
    "too_thin": "Not settled. Neither of the plan's branches fires, because Hugo has too few "
                "possessions against starter-heavy lineups to tell",
    "mixed": "Neither of the plan's branches: part of the impact fades in harder minutes, but "
             "within what chance would give",
}


def main() -> None:
    v = compute()
    tc, jt, held, oo, now = (v[a] for a in ("tc", "judged", "held", "oo", "now"))
    total, branch, base = jt["total"], v["branch"], v["base"]
    s1, s2 = tc["scenarios"]["S1"], tc["scenarios"]["S2"]
    s3 = min(float(v["vs_top"][0]), s1)
    truths = {"S1": (s1, s1), "S2": (s2, s2), "S3": (s1, s3), "S3 worst": (s1, tc["s3_worst"])}
    fans, seps, season, seps2 = {}, {}, {}, {}
    for key, ps in v["sims"].items():
        n = np.mean([p["poss"] for p in ps], axis=0)
        e = {k: np.concatenate([simulate.estimates(p, *t) for p in ps])
             for k, t in truths.items()}
        fans[key] = (n, e)
        seps[key] = simulate.separated_at(n, e["S1"], e["S2"], tc["separation"])
        seps2[key] = simulate.separated_at(
            n, *(np.concatenate([simulate.linked(p, t) for p in ps]) for t in (s1, s2)),
            tc["separation"])
        season[key] = n[tc["checkpoints_per_season"] - 1]
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    plot_splits(total, held, base[0, 2], config.FIGURES / "test7_splits.png")
    plot_fans(fans, seps, tc["minutes_per_game"], config.FIGURES / "test7_simulation.png")

    strong, garb = total.iloc[0], total.iloc[1]
    few, ci = tc["few_possessions"], v["deciding"]
    flag = {k: " \u2691" if held[k] < few else "" for k in held.index}
    H, w = v["H"], v["w"]
    soft = w[H["garbage"] & v["keep"]["Weakest third of opponents"]].sum() / w[H["garbage"]].sum()
    sep_rows, year_rows, sims = [], [], []

    def nice(x):                             # draws move these by a few percent
        return 500 * np.round(x / 500)

    one = tc["checkpoints_per_season"] - 1
    for (t, m), (n, e) in fans.items():
        cut = (np.median(e["S1"][:, one]) + np.median(e["S2"][:, one])) / 2
        wrong = ((e["S1"][:, one] < cut).mean() + (e["S2"][:, one] > cut).mean()) / 2
        q = {k: np.percentile(x[:, one], [10, 50, 90]) for k, x in e.items()}
        at = seps[t, m]
        sims.append({"target": t, "mpg": m, "poss_per_season": season[t, m], "separated_at": at,
                     "separated_at_linked": seps2[t, m],
                     "seasons": at / season[t, m] if at else None, "wrong_after_one": wrong,
                     "after_one_season": {k: x.tolist() for k, x in q.items()}})
        name = {"raw": "Raw", "adj": "Luck-adjusted"}[t]
        sep_rows.append(f"| {name} | {m} | {season[t, m]:,.0f} | " + (
            f"{nice(at):,.0f} | {at / season[t, m]:.1f} | " if at else
            f"more than {n[-1]:,.0f} | more than {tc['horizon_seasons']} | ") + (
            f"{nice(seps2[t, m]):,.0f} | " if seps2[t, m] else f"more than {n[-1]:,.0f} | "
        ) + f"{wrong:.0%} |")
        year_rows.append(f"| {name} | {m} | " + " | ".join(
            f"{x[1]:+.2f} ({x[0]:+.2f} to {x[2]:+.2f})" for x in q.values()) + " |")

    def gap(t, key="separated_at"):
        a = [s for s in sims if s["target"] == t]
        lo, hi = (nice(f(s[key] or np.inf for s in a)) for f in (min, max))
        return f"{lo:,.0f} to {hi:,.0f}" if lo < hi else f"{lo:,.0f}"

    won, woff = total.loc["White on"], total.loc["White off"]
    outside = [k for k in total.index[2:] if not total.p10[k] <= total.estimate[k] <= total.p90[k]]
    lines = [
        "# Test 7: minutes context and scaling (H6)",
        "",
        f"**Decision:** {BRANCHES[branch]} (branch `{branch}`).",
        "",
        f"- **Garbage time isn't the source.** Without it, Hugo's total is {garb.estimate:+.2f}, "
        f"against {base[0, 2]:+.2f} with it and a placebo average of {garb.placebo_mean:+.2f}."
        if garb.below < tc["sharp_drop"] else
        f"- **Garbage time matters.** Without it, Hugo's total is {garb.estimate:+.2f}, against "
        f"a placebo average of {garb.placebo_mean:+.2f}.",
        f"- **Strong opponents: {'can' + chr(39) + 't tell' if strong.detectable > 1 else 'read'}"
        f".** Against the most starter-heavy third of lineups the total is {strong.estimate:+.2f}, "
        f"against a placebo average of {strong.placebo_mean:+.2f} (80% range {strong.p10:+.2f} to "
        f"{strong.p90:+.2f}). With only {held.iloc[0]:,.0f} possessions, the smallest fall this "
        f"check could have flagged is {strong.detectable:.0%}"
        + (", more than all of the impact." if strong.detectable > 1 else "."),
        f"- **One new season won't settle the offense.** Telling a true {s1:+.0f} from a true "
        f"{s2:+.0f} takes about {gap('raw')} new on-court possessions on raw points and "
        f"{gap('adj')} on luck-adjusted points, depending on the workload, and "
        f"probably somewhat more (see below). A season at the "
        f"2025-26 workload is about {season['raw', tc['minutes_per_game'][0]]:,.0f}.",
        "",
        f"Resampling games, the 80% interval is {ci[1][0]:+.2f} to {ci[1][1]:+.2f} without garbage "
        f"time and {ci[0][0]:+.2f} to {ci[0][1]:+.2f} against the strongest third. There is no "
        "share of resamples for the branch, as in Test 4: placebos would have to be redone for "
        "each one.",
        "",
        "The rules are in `config.yaml` `test7`. They were written after counting possessions per "
        "split and before any split result; Test 4's result without Derrick White was already "
        "known. The numbers are our choices, not the plan's.",
        "",
        "## Splits",
        "",
        "Each row refits RAPM with only that part of Hugo's minutes. Ridge shrinks any refit on "
        "fewer possessions, so compare the estimate with its placebo, not with "
        f"{base[0, 2]:+.2f}. Placebos keep the same share of Hugo's stints but slide the pattern "
        f"along the season ({tc['placebo_reps']} times). The first two rows decide. \u2691 marks "
        f"fewer than {few:,} possessions.",
        "",
        "| Hugo's minutes | Possessions | Total | Placebo average (80% range) | Family p | "
        "Smallest fall it could flag | Offense (placebo) | Defense (placebo) | "
        "Luck-adjusted total (placebo) |",
        "|" + "---|" * 9,
        *(f"| {k} | {held[k]:,.0f}{flag[k]} | {r.estimate:+.2f} | "
          f"{r.placebo_mean:+.2f} ({r.p10:+.2f} to {r.p90:+.2f}) | {r.p_family:.2f} | "
          f"{r.detectable:.0%} | " + " | ".join(
              f"{jt[c].estimate[k]:+.2f} ({jt[c].placebo_mean[k]:+.2f})"
              for c in ("off", "def", "total_adj")) + " |" for k, r in total.iterrows()),
        "",
        "![Splits](figures/test7_splits.png)",
        "",
        "- **How strength is measured.** Opposing lineups are ranked by the average season minutes "
        "per game of their five players, which has no results in it. The check by RAPM uses a fit "
        "on games without Boston. \"Boston's top five\" are the leaders in total minutes: "
        f"{', '.join(v['names'][i] for i in v['top'])}. That leaves out Jayson Tatum, who played "
        "16 games.",
        f"- **Outside the placebo range**, apart from the deciding rows: "
        f"{', '.join(outside) if outside else 'none'}. With {len(total) - 2} descriptive rows "
        f"and an 80% range, about {0.2 * (len(total) - 2):.0f} would land there by chance, but not "
        f"this far out: the White-off family p-value is {woff.p_family:.3f}.",
        "",
        "### With and without Derrick White",
        "",
        f"With White on, Hugo's total is {won.estimate:+.2f} (placebo average "
        f"{won.placebo_mean:+.2f}); with White off, {woff.estimate:+.2f} "
        f"({woff.placebo_mean:+.2f}). Most of the difference is defense: "
        f"{jt['def'].estimate['White on']:+.2f} against {jt['def'].estimate['White off']:+.2f}. "
        f"Luck adjustment narrows it ({jt['total_adj'].estimate['White on']:+.2f} against "
        f"{jt['total_adj'].estimate['White off']:+.2f}) but doesn't remove it. This is Test 4's "
        "result seen from both sides, on the same games, so it isn't new evidence. It is a much "
        "bigger split than opponent strength, and the one to follow in 2026-27 (Test 8).",
        "",
        "### On/off within each split",
        "",
        "Boston's net points per 100 with Hugo on minus off, with 80% intervals over games. "
        "Nothing here accounts for teammates or opponents.",
        "",
        "| Split | Possessions on / off | Raw | Luck-adjusted |",
        "|---|---|---|---|",
        *(f"| {k} | {r.on_poss:,.0f} / {r.off_poss:,.0f} | {r.raw:+.1f} ({r.raw_p10:+.1f} to "
          f"{r.raw_p90:+.1f}) | {r.adj:+.1f} ({r.adj_p10:+.1f} to {r.adj_p90:+.1f}) |"
          for k, r in oo.iterrows()),
        "",
        "## How many possessions would tell?",
        "",
        "The simulation replays the 2025-26 schedule for up to "
        f"{tc['horizon_seasons']} seasons, gives Hugo a known true offense and works out the "
        f"RAPM estimate, {tc['assignments']} random ways of adding minutes with "
        f"{tc['draws_per_assignment']:,} draws each. At a fixed \u03bb the estimate's exact "
        "distribution is known, so it is drawn directly rather than refitted each time; a unit "
        "test checks that against drawing every stint. Only "
        "the new games count: 2025-26 isn't pooled in, because its result is what is in question. "
        f"\"Clear\" means the {tc['separation'][0]}th percentile of estimates under a true "
        f"{s1:+.0f} is above the {tc['separation'][1]}th percentile under a true {s2:+.0f}.",
        "",
        "| Points | Minutes a game | Possessions a season | Possessions needed | Seasons | "
        "If teammates are linked | Wrong call after one season |",
        "|---|---|---|---|---|---|---|",
        *sep_rows,
        "",
        "Possessions are on-court, offense plus defense; the needed counts are "
        "rounded to 500. \"Wrong call\" is how often a cut halfway "
        "between the two medians picks the wrong one. More minutes shorten the wait in seasons, "
        "not in possessions.",
        "",
        "**If teammates are linked** was added after seeing the results. The main version draws "
        "teammates' true effects the same way whatever Hugo's is. But if Hugo's offense were "
        f"really {s2:+.0f}, the 2025-26 results would mean their teammates were better, and part "
        "of that credit would leak back into Hugo's new estimate. Allowing for it raises the "
        f"counts to {gap('raw', 'separated_at_linked')} raw and "
        f"{gap('adj', 'separated_at_linked')} luck-adjusted, so treat the main version as a lower "
        "bound.",
        "",
        "![Simulated estimates](figures/test7_simulation.png)",
        "",
        "Estimated offensive RAPM after one season, median (80% range). Shrinkage keeps every "
        f"estimate well short of the truth: a true {s1:+.0f} doesn't show up as {s1:+.0f}.",
        "",
        "| Points | Minutes a game | S1 | S2 | S3 | S3, worst case |",
        "|---|---|---|---|---|---|",
        *year_rows,
        "",
        f"- **S1 and S2**: true offense {s1:+.0f} (about Hugo's RAPM) and {s2:+.0f} (about LEBRON "
        "and DARKO).",
        f"- **S3**: {s1:+.0f} in the 2025-26 workload, and {s3:+.2f} in minutes beyond it. That is "
        "Hugo's offense against the strongest third from a fit on all their minutes with an extra "
        f"term for those lineups. It differs from the split table's {v['real'][0, 0, 0]:+.2f} "
        "because that refit drops every other possession and so shrinks harder. It is also about "
        f"what a placebo gives ({np.median(v['int_pl'][:, 0]):+.2f}), so there is no sign of a "
        f"drop and S3 is nearly S1. The worst case puts the added minutes at "
        f"{tc['s3_worst']:+.0f}.",
        f"- **{tc['minutes_per_game'][0]} minutes is the current role**: Hugo averaged "
        f"{float(v['me'].SecondsPlayed.sum()) / 60 / v['g_played']:.1f} over {v['g_played']} "
        "games, so S3 has almost no added minutes there.",
        "",
        "### What 2025-26 already says",
        "",
        "Running the simulation on Hugo's actual 2025-26 minutes shows how surprising the real "
        "estimate would be under each truth.",
        "",
        f"| Points | Actual estimate | At least this high if true {s1:+.0f} | At least this high "
        f"if true {s2:+.0f} |",
        "|---|---|---|---|",
        *(f"| {n} | {now[t]['seen']:+.2f} | {now[t]['share_S1_at_least_seen']:.0%} | "
          f"{now[t]['share_S2_at_least_seen']:.1%} |"
          for t, n in (("raw", "Raw"), ("adj", "Luck-adjusted"))),
        "",
        f"So a true {s2:+.0f} is hard to square with 2025-26 taken alone. But Hugo is being "
        "studied because the estimate was high, and among about 500 players a few with a true "
        f"{s2:+.0f} would reach it by luck. That is Test 1's winner's curse, and it makes these "
        "shares look stronger than they are.",
        "",
        "## Checks and limits",
        "",
        f"- **Calibration.** On the 2025-26 design the simulated noise is "
        f"{now['raw']['noise_sd']:.2f} raw and {now['adj']['noise_sd']:.2f} luck-adjusted, against "
        f"{now['raw']['bootstrap_sd']:.2f} and {now['adj']['bootstrap_sd']:.2f} from the game "
        f"bootstraps of Tests 1 and 2. The estimate moves {now['raw']['response']:.2f} per point "
        f"of true offense, matching Test 3 ({v['own3']:.2f}). The run stops if these don't match.",
        "- **The future roster is assumed.** Teammates, opponents and schedule are 2025-26's, and "
        "true effects stay constant. Added minutes are whole stretches taken from the least-used "
        "teammate on the floor, whatever their position.",
        "- **Luck adjustment is assumed to be free.** If part of Hugo's true offense works through "
        "teammates' three-point percentage, adjusting would remove it, and the luck-adjusted "
        "possession counts would be too low.",
        f"- **Splits overlap.** {soft:.0%} of Hugo's garbage time came against the weakest third "
        "of lineups, for example. Overtime (11 possessions) isn't shown.",
        f"- **Points moved between splits.** When a lineup changes mid-possession, points can sit "
        f"on a row without a possession. {v['st'].moved.sum():.0f} such points league-wide, "
        f"{v['moved']:.0f} of them in Hugo's stints, were "
        "assigned to the same lineup's stint in another quarter or in or out of garbage time.",
    ]
    (config.REPORTS / "test7_scaling.md").write_text("\n".join(lines) + "\n")
    common.save_result("test7", {
        "decision": BRANCHES[branch], "branch": branch, "lambda": v["lam"],
        "splits": {c: d.rename_axis("split").reset_index().assign(
            possessions=held.to_numpy()).to_dict("records") for c, d in jt.items()},
        "on_off": oo.reset_index().to_dict("records"),
        "strength_edges": {k: x.tolist() for k, x in v["edges"].items()},
        "offense_vs_strongest": float(v["vs_top"][0]), "points_moved": v["moved"],
        "deciding_interval_80": [list(map(float, c)) for c in ci],
        "calibration": now, "simulation": sims,
        "minutes_per_game_2025_26": float(v["me"].SecondsPlayed.sum()) / 60 / v["g_played"]})
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
