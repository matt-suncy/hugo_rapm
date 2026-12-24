"""Test 5: factor decomposition (H3 vs H2).

Where does Hugo's raw offensive RAPM come from: team shooting (slow to stabilize, prone to
luck) or rebounds and turnovers (more likely real, and missed by box scores)?

The branch is decided on the exact split of raw offensive RAPM (src/factors.py): same stints,
weights and λ as Test 1, so the factor coefficients add up to it. The plan's version, one
ridge per factor with its own denominator and λ, is reported as a cross-check. The rule was
written to config.yaml `test5` before any of Hugo's factor numbers were looked at.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, factors, luck, rapm  # noqa: E402
from src.analysis import common  # noqa: E402
from src.analysis.test1_uncertainty import in_band  # noqa: E402
from src.analysis.test2_luck import expected_shots  # noqa: E402
from src.factors import FACTORS  # noqa: E402
from src.stabilize import stable_rate  # noqa: E402

LABELS = {"fg2": "2P shooting", "fg3": "3P shooting", "turnover": "Turnovers",
          "rebound": "Offensive rebounds", "ft": "Free throws", "shooting": "Shooting (2P + 3P)"}
DEF_LABELS = {"fg2": "Opponents' 2P shooting", "fg3": "Opponents' 3P shooting",
              "turnover": "Forcing turnovers", "rebound": "Defensive rebounding",
              "ft": "Opponents' free throws", "shooting": "Opponents' shooting (2P + 3P)"}
BRANCHES = {"shooting": "mostly team shooting", "rebounds_turnovers": "mostly rebounds and "
            "turnovers", "mixed": "mixed", "none": "no positive offense to split"}
RAW, ADJ, INK = "#2a78d6", "#eb6834", "#0b0b0b"      # raw / luck-adjusted, as in Test 2
RATES = {"efg": "eFG%", "tov": "Turnovers per play", "oreb": "Offensive rebound %",
         "ftr": "FTA per FGA", "ft": "FT%"}


def rates(d: pd.DataFrame) -> pd.DataFrame:
    """Team factor rates from summed counts."""
    fga = d.fga2 + d.fga3
    return pd.DataFrame({"efg": (d.fgm2 + 1.5 * d.fgm3) / fga, "tov": d.tov / (d.poss + d.oreb),
                         "oreb": d.oreb / d.oreb_available, "ftr": d.fta / fga,
                         "ft": d.ftm / d.fta})


def on_off(poss: pd.DataFrame, hid: int, team: int, reps: int, seed: int) -> pd.DataFrame:
    """Team factor rates with hid on and off, with a game bootstrap of the difference."""
    rows = []
    for side, col, five in (("off", "off_team", rapm.OFF), ("def", "def_team", rapm.DEF)):
        d = poss[poss[col] == team]
        g = (d.assign(on=d[five].eq(hid).any(axis=1)).groupby(["on", "game_id"])
             [rapm.STAT_COLS].sum().unstack(fill_value=0).stack(future_stack=True))
        on, off = g.loc[True], g.loc[False]
        n = len(on)
        times = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=reps)

        def boot(x, t=times):
            return rates(pd.DataFrame(t @ x.to_numpy(float), columns=x.columns))
        diff = boot(on) - boot(off)
        a, b = (rates(x.sum().to_frame().T).iloc[0] for x in (on, off))
        rows += [{"side": side, "rate": r, "on": a[r], "off": b[r], "diff": a[r] - b[r],
                  "p2.5": np.percentile(diff[r], 2.5), "p97.5": np.percentile(diff[r], 97.5)}
                 for r in RATES]
    return pd.DataFrame(rows)


def summarize(est: np.ndarray, draws: np.ndarray) -> dict:
    q = np.percentile(draws, [2.5, 10, 90, 97.5])
    return {"est": float(est), "p2.5": q[0], "p10": q[1], "p90": q[2], "p97.5": q[3],
            "sd": float(np.std(draws, ddof=1)), "share_above_0": float((draws > 0).mean())}


def own_rates(season: str, hid: int) -> pd.DataFrame:
    """Hugo's own rates, raw and padded, with his sample next to k."""
    c = pd.read_parquet(config.PROCESSED / "stat_counts_by_season.parquet")
    c = c[c.season == season]
    k = pd.read_csv(config.PROCESSED / "stabilize_k.csv").set_index("stat").k_chosen
    lg = c.groupby("stat")[["m", "n"]].sum()
    h = c[c.player_id == hid].set_index("stat")
    p = lg.m / lg.n
    d = pd.DataFrame({"m": h.m, "n": h.n, "raw": h.m / h.n, "league": p, "k": k})
    d["padded"] = stable_rate(d.m, d.n, d.league, d.k)
    d["n_over_k"] = d.n / d.k
    return d.loc[["fg2_rim", "fg2_nonrim", "fg3", "tov", "oreb", "ftr", "ft"]]


def rebound_check(reb: pd.DataFrame, hid: int, season: str, min_chances: float) -> dict:
    """Does the team rebound better with him on than his own boards would explain?

    Regresses every regular's offensive-rebound RAPM (points per 100) on his own padded
    offensive-rebound rate; Hugo's residual is the part his own boards don't explain.
    """
    c = pd.read_parquet(config.PROCESSED / "stat_counts_by_season.parquet")
    c = c[(c.season == season) & (c.stat == "oreb")]
    k = pd.read_csv(config.PROCESSED / "stabilize_k.csv").set_index("stat").k_chosen["oreb"]
    c = c.assign(own=stable_rate(c.m, c.n, c.m.sum() / c.n.sum(), k))
    d = reb.merge(c[["player_id", "own"]], on="player_id")
    d = d[d.chances >= min_chances]
    others = d[d.player_id != hid]
    b, a = np.polyfit(others.own, others.coef, 1, w=np.sqrt(others.chances))
    resid = others.coef - (a + b * others.own)
    h = d[d.player_id == hid].iloc[0]
    left = h.coef - (a + b * h.own)
    return {"players": len(d), "slope_per_point": b / 100, "intercept": a,
            "r": float(np.corrcoef(others.own, others.coef)[0, 1]), "own_padded": h.own,
            "own_rank": int((d.own > h.own).sum()) + 1, "coef": h.coef,
            "coef_rank": int((d.coef > h.coef).sum()) + 1, "explained": a + b * h.own,
            "unexplained": left, "unexplained_pct": float((resid < left).mean())}


def plot(exact: dict, adj: dict, rel: pd.DataFrame, total: dict, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    y = np.arange(len(FACTORS))
    lims = [exact[s][f][q] for s in exact for f in FACTORS for q in ("p10", "p90")]
    for ax, side, name in ((axes[0], "off", "offensive"), (axes[1], "def", "defensive")):
        v = [exact[side][f]["est"] for f in FACTORS]
        ax.barh(y, v, height=0.5, color=RAW, label="raw RAPM")
        for i, f in enumerate(FACTORS):
            s = exact[side][f]
            ax.plot([s["p10"], s["p90"]], [i, i], color=INK, lw=1.2)
            ax.annotate(f"{s['est']:+.2f}", (s["p90"], i), xytext=(5, 0), va="center",
                        textcoords="offset points", fontsize=9, color=INK)
            if f in adj[side]:
                ax.plot(adj[side][f], i, "o", ms=9, color=ADJ, mec="white", mew=1.5, zorder=4)
        ax.plot([], [], "o", ms=9, color=ADJ, label="without shooting luck")
        ax.plot([], [], "-", color=INK, lw=1.2, label="80% interval")
        ax.axvline(0, color="#999", lw=1)
        ax.set_xlim(min(lims) - 0.2, max(lims) + 0.45)
        ax.set_yticks(y, [(LABELS if side == "off" else DEF_LABELS)[f] for f in FACTORS])
        ax.invert_yaxis()
        ax.set_xlabel("points per 100 possessions")
        ax.set_title(f"Parts of his {total[side]:+.2f} {name} RAPM")
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                   ncol=3)
    ax = axes[2]
    r = rel[rel.side == "off"].set_index("factor").reliability
    names = [*FACTORS, "total"]
    ax.barh(range(len(names)), r[names], height=0.5, color="#52514e")
    for i, n in enumerate(names):
        ax.annotate(f"{r[n]:.2f}", (max(r[n], 0), i), xytext=(4, 0), va="center", fontsize=9,
                    textcoords="offset points", color=INK)
    ax.axvline(0, color="#999", lw=1)
    ax.set_yticks(range(len(names)), [*[LABELS[f] for f in FACTORS], "Offensive RAPM"])
    ax.invert_yaxis()
    ax.set_xlim(min(0, r.min()) - 0.02, max(0.6, r.max() + 0.1))
    ax.set_xlabel("full-season reliability, offense")
    ax.set_title("Does each part repeat between halves?")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = config.load()
    rc, tc, seed = cfg["rapm"], cfg["test5"], cfg["seed"]
    hid, team = cfg["player"]["id"], cfg["player"]["team_id"]
    primary, cut = cfg["seasons"]["primary"], tc["concentrated_share"]
    t1, t2 = common.load_result("test1"), common.load_result("test2")
    lam = t1["lambda"]

    poss = common.load_possessions(primary)
    if rc["exclude_garbage_time"]:
        poss = poss[~poss.garbage_time].reset_index(drop=True)
    v = factors.league_values(poss)
    terms = factors.split_points(poss, v)
    x = expected_shots(cfg)
    for name, stat, value, m in (("luck3", "fg3", 3, "full"), ("luck1", "ft", 1, "stable")):
        s = x[stat]["shots"]
        terms[name] = luck.row_luck(poss, s, value * (s.made - x[stat]["p"][m]))
    st = factors.stints(poss, terms)

    # 1. exact split at Test 1's λ, with luck pieces, and its bootstrap
    cols = [*FACTORS, "luck3", "luck1"]
    model = factors.FactorModel(st, cols, lam)
    ih = int(np.flatnonzero(model.players == hid)[0])
    point = {s: dict(zip(cols, c[ih], strict=True))
             for s, c in zip(("off", "def"), model.fit(), strict=True)}

    # 2. the plan's version: own denominator, own λ
    def pick(name):
        parts, den = factors.OWN[name]
        d = st[st[den] > 0]
        d = d.assign(y=100 * d[list(parts)].sum(axis=1) / d[den], poss=d[den])
        c = rapm.cv_lambda(d, tc["lambda_grid"], rc["cv_folds"], seed)
        s = st.assign(shooting=st.fg2 + st.fg3)
        return float(c.loc[c.wmse.idxmin(), "lambda"]), s

    with ThreadPoolExecutor(4) as ex:
        picked = dict(zip(factors.OWN, ex.map(pick, factors.OWN), strict=True))
    own = {n: factors.FactorModel(s, [n], lo, factors.OWN[n][1]) for n, (lo, s) in picked.items()}
    own_i = {n: int(np.flatnonzero(m.players == hid)[0]) for n, m in own.items()}

    # checks against Tests 1 and 2 before anything is reported
    for s in ("off", "def"):
        if abs(sum(point[s][f] for f in FACTORS) - t1["hugo"][s]) > 1e-6:
            raise SystemExit("factors do not add up to Test 1's RAPM; rerun `make test1`")
        for col, lab in (("luck3", "3s"), ("luck1", "FTs")):
            want = sum(r[s] for r in t2["sources"] if r["stat"] == lab)
            if abs(point[s][col] - want) > 1e-6:
                raise SystemExit("luck does not match Test 2; rerun `make test2`")

    # the same game draws for every model
    games = np.unique(st.game_id)
    rng = np.random.default_rng(seed)
    draws = [rng.multinomial(len(games), np.full(len(games), 1 / len(games)))
             for _ in range(rc["bootstrap_reps"])]
    where = {n: np.searchsorted(games, m.d.groups) for n, m in {"exact": model, **own}.items()}

    def one(t):
        a = model.fit(t[where["exact"]])
        b = {n: m.fit(t[where[n]]) for n, m in own.items()}
        return ([a[0][ih], a[1][ih]],
                [[b[n][s][own_i[n], 0] for n in own] for s in (0, 1)])

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, draws))
    bx, bo = np.array([r[0] for r in res]), np.array([r[1] for r in res])

    for i, s in enumerate(("off", "def")):
        q = np.percentile(bx[:, i, :len(FACTORS)].sum(axis=1), [10, 90])
        if np.abs(q - [t1["bootstrap"][s]["p10"], t1["bootstrap"][s]["p90"]]).max() > 1e-6:
            raise SystemExit("bootstrap does not match Test 1; rerun `make test1`")

    exact = {s: {c: summarize(point[s][c], bx[:, i, j]) for j, c in enumerate(cols)}
             for i, s in enumerate(("off", "def"))}
    plan = {s: {n: summarize(own[n].fit()[i][own_i[n], 0], bo[:, i, j])
                for j, n in enumerate(own)} for i, s in enumerate(("off", "def"))}

    def group(p):
        return {"shooting": p["fg2"] + p["fg3"], "rebounds_turnovers": p["rebound"] + p["turnover"],
                "ft": p["ft"]}

    def no_luck(p):
        return {**{f: p[f] for f in FACTORS}, "fg3": p["fg3"] - p["luck3"],
                "ft": p["ft"] - p["luck1"]}

    def own_parts(p):
        return {"fg2": p["shooting"], "fg3": 0.0, "turnover": p["turnover"],
                "rebound": p["rebound"], "ft": p["ft"]}

    raw = point["off"]
    versions = {
        "raw": (raw, [dict(zip(cols, d, strict=True)) for d in bx[:, 0]]),
        "luck_removed": (no_luck(raw), [no_luck(dict(zip(cols, d, strict=True)))
                                        for d in bx[:, 0]]),
        "own_lambda": (own_parts({n: plan["off"][n]["est"] for n in own}),
                       [own_parts(dict(zip(own, d, strict=True))) for d in bo[:, 0]])}
    fired = {}
    for n, (p, dr) in versions.items():
        tally = pd.Series([factors.decide(d, cut) for d in dr]).value_counts(normalize=True)
        tot = sum(p[f] for f in FACTORS)
        fired[n] = {"branch": factors.decide(p, cut), "total": tot, "groups": group(p),
                    "shares": {g: a / tot for g, a in group(p).items()},
                    "resamples": {b: float(tally.get(b, 0)) for b in BRANCHES}}
    main_ = fired["raw"]
    branch = main_["branch"]
    raw_draws = [group(d) for d in versions["raw"][1]]
    groups_iv = {g: summarize(e, np.array([d[g] for d in raw_draws]))
                 for g, e in main_["groups"].items()}
    gap = np.array([d["shooting"] - d["rebounds_turnovers"] for d in raw_draws])
    gap_iv = summarize(main_["groups"]["shooting"] - main_["groups"]["rebounds_turnovers"], gap)

    # 3. stability: split halves for similar-minute players (Test 1's cohort), exact split
    st_tot = st.assign(total=st.points - v["c"] * st.poss)
    rel_model = factors.FactorModel(st_tot, [*FACTORS, "total"], lam)
    on = rel_model.on_floor().sum(1)
    cohort = in_band(pd.Series(on), on[ih], cfg["test1"]["cohort_band"]).to_numpy()
    r = factors.split_half(rel_model, cohort, rc["split_half_reps"], seed)
    rel = pd.DataFrame([{"side": s, "factor": f, "reliability": r[i, j]}
                        for i, s in enumerate(("off", "def"))
                        for j, f in enumerate([*FACTORS, "total"])])
    t1_rel = {q["component"]: q["full_season"] for q in t1["split_half"]["summary"]
              if q["group"] == "cohort"}

    # 4. team rates on/off, own rates, rebounds beyond his own
    oo = on_off(poss, hid, team, rc["bootstrap_reps"], seed)
    mine = own_rates(primary, hid)
    m = own["rebound"]
    reb = pd.DataFrame({"player_id": m.players, "coef": m.fit()[0][:, 0],
                        "chances": m.on_floor()[:, 0]})
    scale = st.oreb_available.sum() / st.poss.sum()
    rb = rebound_check(reb, hid, primary, rc["min_possessions_report"] / 2 * scale)

    j = list(own).index("rebound")
    rb["unexplained_interval"] = summarize(rb["unexplained"], bo[:, 0, j] - rb["explained"])

    adj = {s: {f: no_luck(point[s])[f] for f in ("fg3", "ft")} for s in ("off", "def")}
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    plot(exact, adj, rel, t1["hugo"], config.FIGURES / "test5_factors.png")

    meaning = {
        "shooting": "be suspicious: shooting stabilizes slowly and is prone to luck",
        "rebounds_turnovers": "more likely real, and it helps explain why box metrics miss it",
        "mixed": "the plan has no rule for this; neither reading is supported on its own",
        "none": "there is no positive offensive value to explain"}[branch]
    decision = (f"Offensive value is {BRANCHES[branch]} (shooting "
                f"{main_['shares']['shooting']:.0%} of his offensive RAPM, rebounds and turnovers "
                f"{main_['shares']['rebounds_turnovers']:.0%}, free throws "
                f"{main_['shares']['ft']:.0%}): {meaning}")

    def ci(d, lo="p10", hi="p90"):
        return f"{d[lo]:+.2f} to {d[hi]:+.2f}"

    def star(lam_):
        return "*" if lam_ in (tc["lambda_grid"][0], tc["lambda_grid"][-1]) else ""

    def pct(b):
        return f"{b:.0%}"

    short = point["off"]["luck3"] * v["c"] * v["r"] / 3
    vlabel = {"raw": "Raw RAPM, exact split (decides)",
              "luck_removed": "Same, shooting luck removed",
              "own_lambda": "Plan's version: a ridge per factor, own λ"}
    lines = [
        "# Test 5: factor decomposition (H3 vs H2)", "",
        f"**Decision:** {decision}.", "",
        f"The plan says \"concentrated\" without a number. The rule, fixed before any of Hugo's "
        f"factor numbers were looked at (config.yaml `test5`), is more than {cut:.0%} of raw "
        "offensive RAPM: 2P and 3P shooting on one side, rebounds and turnovers on the other. "
        "Free throws belong to neither. If neither side passes, or both do, it is mixed. "
        "One "
        "part was known in advance: Test 2 had already put "
        f"{point['off']['luck3'] + point['off']['luck1']:.2f} of his offensive RAPM down to "
        "shooting luck.", "",
        f"**How firm is that branch?** Across {rc['bootstrap_reps']} resamples of games it fires "
        f"{pct(main_['resamples'][branch])} of the time. Shooting minus rebounds and turnovers is "
        f"{gap_iv['est']:+.2f} points (80% interval {ci(gap_iv)}). The three versions below land "
        f"on: {', '.join(f['branch'].replace('_', ' + ') for f in fired.values())}. Where they "
        "differ, read the parts, not the label.", "",
        "| Version | Offense | Shooting | Rebounds + turnovers | Free throws | Branch | "
        "Resamples: shooting / reb + tov / mixed / none |",
        "|---|---|---|---|---|---|---|",
        *[f"| {vlabel[n]} | {f['total']:+.2f} | "
          + " | ".join(f"{f['groups'][g]:+.2f} ({f['shares'][g]:.0%})" for g in f["groups"])
          + f" | {f['branch'].replace('_', ' + ')} | "
          + " / ".join(pct(f["resamples"][b]) for b in BRANCHES) + " |"
          for n, f in fired.items()], "",
        "## 1. Where his RAPM comes from", "",
        f"Points per 100 possessions at λ = {lam:g}, the same fit as Test 1, so each column adds "
        "up to his raw RAPM.", "",
        "| Offense | | 80% interval | 95% interval | Defense | | 80% interval |",
        "|---|---|---|---|---|---|---|",
        *[f"| {LABELS[f]} | {exact['off'][f]['est']:+.2f} | {ci(exact['off'][f])} | "
          f"{ci(exact['off'][f], 'p2.5', 'p97.5')} | "
          f"{DEF_LABELS[f]} | {exact['def'][f]['est']:+.2f} | "
          f"{ci(exact['def'][f])} |" for f in FACTORS],
        f"| **Total** | {t1['hugo']['off']:+.2f} | {ci(t1['bootstrap']['off'])} | "
        f"{ci(t1['bootstrap']['off'], 'p2.5', 'p97.5')} | **Total** | {t1['hugo']['def']:+.2f} | "
        f"{ci(t1['bootstrap']['def'])} |", "",
        "Shooting luck inside those rows, from Test 2:", "",
        "| | Offense | Left after removing it | Defense | Left after removing it |",
        "|---|---|---|---|---|",
        *[f"| {lab} | {point['off'][c]:+.2f} | {adj['off'][f]:+.2f} | {point['def'][c]:+.2f} | "
          f"{adj['def'][f]:+.2f} |" for lab, c, f in (("3P shooting", "luck3", "fg3"),
                                                    ("Free throws", "luck1", "ft"))], "",
        "## 2. The plan's version: one ridge per factor", "",
        "Each factor is fitted on its own chances with its own cross-validated λ, then converted "
        "to points per 100. Heavily shrunk factors come out smaller, so the parts only roughly "
        "add up. The defense columns are what opponents did with him on, flipped so that "
        "positive is good for Boston. λ is in the same units as the chances, so chances ÷ λ "
        "below 1 means the "
        "estimate is mostly shrinkage.", "",
        "| Factor | λ | Chances, Hugo on offense | Chances ÷ λ | Offense | 80% interval | Defense "
        "| 80% interval |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {LABELS[n]} | {m.lam:,.0f}{star(m.lam)} "
          f"| {m.on_floor()[own_i[n], 0]:,.0f} | {m.on_floor()[own_i[n], 0] / m.lam:.2f} | "
          f"{plan['off'][n]['est']:+.2f} | {ci(plan['off'][n])} | {plan['def'][n]['est']:+.2f} | "
          f"{ci(plan['def'][n])} |" for n, m in own.items()], "",
        *(["\\* at the edge of the λ grid.", ""] if any(star(m.lam) for m in own.values())
          else []),
        "## 3. Boston's factors with Hugo on and off", "",
        "Raw team rates, not adjusted for who else was on the floor.", "",
        "| | Rate | On | Off | Difference | 95% interval |",
        "|---|---|---|---|---|---|",
        *[f"| {'Boston' if q.side == 'off' else 'Opponents'} | {RATES[q.rate]} | {q.on:.1%} | "
          f"{q.off:.1%} | {100 * q.diff:+.1f} | {100 * q._6:+.1f} to {100 * q._7:+.1f} |"
          for q in oo.itertuples()], "",
        "## 4. How far to trust each factor", "",
        f"Full-season reliability of each part for the {int(cohort.sum())} players within "
        f"±{cfg['test1']['cohort_band']:.0%} of Hugo's possessions: "
        f"{rc['split_half_reps']} random splits of the season into halves, as in Test 1 (whole "
        f"offensive RAPM there: {t1_rel['off']:.2f}). This tests directly whether rebounds and "
        "turnovers are steadier than shooting at this sample size.", "",
        "| Factor | Offense | Defense |", "|---|---|---|",
        *[f"| {LABELS.get(f, 'Whole RAPM')} | "
          + " | ".join(f"{rel[(rel.side == s) & (rel.factor == f)].reliability.iloc[0]:.2f}"
                       for s in ("off", "def")) + " |" for f in [*FACTORS, "total"]], "",
        "His own rates against k (plan section 4.4). These describe him, not the team with him "
        "on. Below 1 the padded rate is mostly the league average.", "",
        "| His own rate | Sample | k | Sample ÷ k | Raw | Padded | League |",
        "|---|---|---|---|---|---|---|",
        *[f"| {n} | {q.n:,.0f} | {q.k:.0f} | {q.n_over_k:.1f} | {q.raw:.1%} | {q.padded:.1%} | "
          f"{q.league:.1%} |" for n, q in zip(
              ("2P% at the rim", "2P% elsewhere", "3P%", "Turnover rate", "Offensive rebound %",
               "FTA / (FTA + FGA)", "FT%"), mine.itertuples(), strict=True)], "",
        "## 5. Offensive rebounds: his own, or the team's?", "",
        f"Among {rb['players']} players with enough chances, each extra point of own offensive "
        f"rebound % goes with {rb['slope_per_point']:+.2f} points per 100 of team rebounding "
        f"value (correlation {rb['r']:.2f}). Hugo's own rate, {rb['own_padded']:.1%} after "
        f"padding, ranks {rb['own_rank']}. That predicts {rb['explained']:+.2f}; his rebounding "
        f"RAPM is {rb['coef']:+.2f} in the plan's version of section 2 "
        f"({exact['off']['rebound']['est']:+.2f} in the exact split), rank {rb['coef_rank']}. "
        f"The {rb['unexplained']:+.2f} left "
        f"over (80% interval {ci(rb['unexplained_interval'])}, holding the league line fixed) is "
        "value his own boards don't account for, higher than "
        f"{rb['unexplained_pct']:.0%} of players.", "",
        "## Method and limits", "",
        f"- League values, {primary}: a possession is worth {v['c']:.3f} points, a non-turnover "
        f"play {v['q']:.3f}, a shot {v['e']:.3f} (with the rebound chance a miss leaves). Teams "
        f"rebound {v['r']:.1%} of their misses and turn over {v['t']:.1%} of plays.",
        "- Shooting is value per shot above the league average for all shots, as in eFG%, so "
        "taking more threes counts as shooting. Drawing free throws counts under free throws.",
        "- Luck is counted as in Test 2, 3 points per made three. A make also gives up a rebound "
        f"chance, so what is left of 3P shooting on offense is about {short:.2f} too low.",
        "- Two-point shooting has no luck adjustment, so \"shooting luck removed\" still "
        "contains whatever luck was in the twos.",
        "- Intervals resample games and hold λ, the league values and the shooting model fixed.",
        "- Team rebounds (no player credited) and rebounds of missed free throws count in the "
        "team's rebounding but not in his own rate.",
        "- The plan's cross-check against nbarapm's six-factor tab was skipped: its robots.txt "
        "disallows the data (`reports/data_gaps.md`).", "",
        "![Offensive and defensive RAPM by factor, and each factor's reliability]"
        "(figures/test5_factors.png)",
    ]
    (config.REPORTS / "test5_factors.md").write_text("\n".join(lines) + "\n")
    common.save_result("test5", {
        "lambda": lam, "league_values": v, "exact": exact, "plan_version": plan,
        "plan_lambda": {n: m.lam for n, m in own.items()}, "versions": fired,
        "groups": groups_iv, "shooting_minus_rebounds_turnovers": gap_iv,
        "on_off": oo.to_dict("records"), "reliability": rel.to_dict("records"),
        "own_rates": mine.reset_index(names="stat").to_dict("records"), "rebounds": rb,
        "branch": branch, "decision": decision})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
