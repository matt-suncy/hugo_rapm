# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A basketball analytics study: why Hugo Gonzalez's (nba id 1642864, BOS) RAPM disagrees with
DARKO/LEBRON. `hugo_gonzalez_rapm_analysis_plan.md` is the spec. Its tests (0–8), hypotheses
(H1–H6) and section-6 decision rules define the work. Every test runner must report which
decision-rule branch fired.

## Commands

```bash
uv sync                      # env (Python 3.11); always run code via `uv run`
make all                     # ingest -> possessions -> validate -> test0 -> stabilize -> test1 -> test2 -> test5 -> test4 -> test3 -> test7
make possessions SEASON=2025-26   # one season; blank = all seasons in config.yaml
make test                    # uv run pytest -q
uv run pytest tests/test_possessions.py::test_ft_credit_uses_lineup_at_foul   # single test
make lint                    # ruff, line length 100
```

Modules run as `python -m src.<module>` (e.g. `src.analysis.test0_baseline`). Imports are
`from src import ...`. pytest sets `pythonpath = ["."]`.

## Ground rules from the plan

- Never fabricate data. If a source is unavailable, add a row to `reports/data_gaps.md` with
  the fallback used.
- Raw pulls are cached in `data/raw/` and never re-downloaded or edited. Go through
  `src/ingest.py` (`archive()`, `pbpstats()`), which caches, rate-limits and logs every fetch
  to `data/raw/manifest.csv`.
- nbarapm.com's robots.txt disallows `/api/`, so don't scrape it. Published league-wide
  values are supplied by hand. Test 0's reference is a user-supplied **multi-year**
  (2020-21 to 2026-27) RAPM spreadsheet configured under `reference_rapm`. Its `Def`
  column is points allowed, so flip the sign. Compare it against our multi-year fit,
  never the 1-year one.
- Turning a qualitative decision rule ("decent reliability") into a number is our choice,
  not the plan's: put the threshold in `config.yaml` (e.g. the `test1` block) and say so in
  the report.
- All parameters (seasons, λ grid, garbage-time rule, seeds, bootstrap reps) live in
  `config.yaml`; don't hard-code them. In YAML, quote the keys `"off"`/`"on"`/`"no"`, since
  YAML 1.1 parses them as booleans.

## Data flow

1. **Source.** stats.nba.com and cdn.nba.com are blocked from the dev machine. Play-by-play
   comes from shufinskiy/nba_data `cdnnba_<start year>` archives (CDN live PBP, so 2025-26
   is `cdnnba_2025`; they start in 2020-21). 2018-19 and 2019-20 come from the same repo's
   `nbastats_<year>` (stats.nba.com v2) archives; `src/pbp_v2.py` converts them to CDN
   columns and infers the missing `possession` field, so `parse_game` is shared. Keep v2
   rows in file order (EVENTNUM isn't chronological). api.pbpstats.com provides game possession
   counts and player season totals. Its `get-totals` caps at 500 rows, so `pbpstats_totals`
   re-queries per team, and traded players then have one row per team; aggregate by
   `EntityId`. The API omits zero-valued fields, so `fillna(0)`.
2. **`src/possessions.py`** reconstructs lineups (no source provides them):
   - Period starters are players whose first appearance in the period isn't a sub-in.
   - When that doesn't give 5, starters are filled from pbpstats' per-period lineup list.
   - A possession is a run of consecutive events with the same CDN `possession` value.
   - Each event emits `(run, lineup key, stat, n)` increments, and rows are their sums.
     One possession can therefore span several rows (lineup changes mid-possession), and
     only one row has `poss=1`.
   - FT points and possession credit go to the lineup on the floor at the foul.
   - A period's last run with no shot, FT or turnover isn't counted as a possession.
   - `shots_<season>.parquet` links each FGA/FTA to its possession row via `row_id`. Use its
     `zone`/`loc_x`/`loc_y` (ShotChartDetail, every season); `area` and `x`/`y` come from the
     play-by-play, are missing in early seasons, and label ~3% of shots differently.
   - Garbage time is flagged per config and reverted if the game gets close again.
3. **`src/validate.py`** checks the parse against pbpstats (`reports/validation_<season>.md`).
   Points match exactly, player plus-minus is within ±5, and game possessions are within ±1
   for 95% of team-games. Compare players on OffPoss: pbpstats' DefPoss uses a different
   convention (its league sum is 0.75% above OffPoss). Re-run this after any parser change.
4. **`src/rapm.py`** aggregates rows to stints `(game, off five, def five)`. The target is
   100·points/poss, weighted by poss. Each player has separate O and D columns, and defense
   is reported sign-flipped so positive = good. `solve()` uses dense normal equations
   (about 1,200 columns) and takes an optional prior mean `b0` (prior-informed RAPM for
   Test 3) and per-column penalties. CV and bootstrap resample by **game**, never by stint.
5. **`src/stabilize.py`**: padded rates `(m + k·p_lg)/(n + k)`, with k estimated by
   beta-binomial MLE, split-half reliability and next-season out-of-sample error (`ftr` skips
   beta-binomial, because free throws come in pairs). Never sum pbpstats percentage columns
   across a traded player's team rows. Results
   go to `data/processed/stabilize_k.csv`; use those k values wherever the plan says
   "stabilized".
6. **`src/analysis/testN_*.py`**: one runner per plan test. Each writes `reports/testN_*.md`,
   figures in `reports/figures/`, and a machine-readable `reports/results/testN.json` (via
   `common.save_result`) so later tests and the final report read numbers, not markdown.
   `notebooks/` are meant to be thin wrappers over these.

7. **`src/luck.py`** (Test 2): expected 3P/FT makes from strictly earlier games, and luck
   points per possession row. Pass `points_adj` to `rapm.stints(value_col=...)`. Never use
   `assisted`, `bank`, `running` or `fastbreak` as features: those labels depend on the
   result. Compare raw and adjusted fits at the same λ; at fixed λ the fit is linear in
   points, so differences split exactly by source.
   `openness()` is a side note only: `ingest.defender_buckets` has defender distance per
   player-game, not per shot, so never use it to score shots or to move the decision.

8. **`src/factors.py`** (Test 5): splits points into 2P, 3P, turnover, rebound and FT terms at
   league values. At one λ the factor coefficients add up to RAPM exactly; that split decides
   the branch. One ridge per factor (own denominator and λ) is the cross-check. The terms are
   named `turnover`/`rebound` so they don't clash with the `tov`/`oreb` counts. Team `oreb`
   includes team rebounds and missed-FT rebounds; a player's own `oreb` rate doesn't.

9. **`src/context.py`** (Test 4): leave-one-teammate-out and interaction refits. Never read a
   refit on fewer possessions at face value: ridge shrinks it whoever was removed. Compare it
   with `placebo_drops` (teammate patterns slid along the player's own stints); `calibrate`
   checks the placebos on ordinary pairs.

10. **`src/box_prior.py`** (Test 3): box-score prior and prior-informed RAPM. Train only on seasons
   before the primary one, and fit box stats and player effects together (`joint`): regressing
   finished RAPM understates the coefficients. Centre a prior with `centre` before passing it as
   `b0` (defense in points allowed). Estimates are linear in the prior scale, and scale 0 must
   reproduce Tests 1 and 2. Same-season box stats contain the held-out games, so judge a prior's
   predictions with earlier seasons' box stats. Its six extra k values (usage, assists, defensive
   rebounds, steals, blocks, 3-point share) are in `test3.json`, not `stabilize_k.csv`.

11. **`src/simulate.py`** (Test 7): future seasons under an assumed true offense. Ridge is linear
   in points, so Hugo's estimate is drawn from its exact distribution instead of refitting every
   draw. The run stops unless its noise matches the Test 1-2 bootstraps and its response matches
   Test 3. Splits by context reuse Test 4's placebos. When splitting stints more finely, keep
   points on rows without a possession (`test7_scaling.split_stints`), or the base fit changes.

The order of work is in plan section 8.
