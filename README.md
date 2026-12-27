# Hugo Gonzalez: RAPM vs DARKO/LEBRON

Why does Hugo Gonzalez (BOS) rate around +3.5 in 1-year RAPM but around 0 in DARKO and LEBRON,
with almost the whole gap on offense? The full plan, with hypotheses H1–H6, Tests 0–8 and
their decision rules, is in [hugo_gonzalez_rapm_analysis_plan.md](hugo_gonzalez_rapm_analysis_plan.md).

## Run

```bash
uv sync            # Python 3.11 env from pyproject.toml / uv.lock
make all           # ingest -> possessions -> validate -> Test 0 -> k estimation -> Tests 1, 2, 5, 4, 3 and 7
make test          # unit tests
```

All downloads are cached in `data/raw/` and logged with retrieval times in
`data/raw/manifest.csv`. Once the cache is filled, `make all` runs offline.

`make all` builds every season the tests need (2018-19 to 2025-26). Set `SEASON` to work on
one, e.g. `make possessions SEASON=2025-26`. One input can't be downloaded: Test 0 needs the
user-supplied RAPM spreadsheet at the path in `config.yaml` `reference_rapm`.

## Data sources

| Source | Used for | Retrieved |
|---|---|---|
| [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) `cdnnba_<year>` (NBA CDN play-by-play dumps) | lineups, possessions, shots | see manifest |
| shufinskiy/nba_data `shotdetail_<year>` (ShotChartDetail dumps) | shot zones and locations, every season | see manifest |
| [gabriel1200/player_sheets](https://github.com/gabriel1200/player_sheets) (third-party copy of NBA.com tracking, no licence) | defender distance per player-game, Test 2 side note only | see manifest |
| shufinskiy/nba_data `nbastats_<year>` (stats.nba.com v2 play-by-play) | lineups and possessions for 2018-19 and 2019-20 | see manifest |
| api.pbpstats.com `get-games`, `get-totals`, `get-game-stats` | parse validation, season totals for k estimation, fallback for 5 OT period starters | see manifest |
| User-supplied multi-year RAPM spreadsheet (2020-21 to 2026-27) | Test 0 league-wide check | `config.yaml` `reference_rapm` |

stats.nba.com and cdn.nba.com are not reachable from the dev machine. Every substitution is
logged in [reports/data_gaps.md](reports/data_gaps.md).

## Status

| Step | State | Output |
|---|---|---|
| Ingest + possession table | done | `data/processed/possessions_<season>.parquet`, `reports/validation_<season>.md` |
| Test 0 baseline RAPM | done (1-year and multi-year fits) | `reports/test0_baseline.md` |
| §4.4 padding k | done | `reports/stabilize_k.md` |
| Test 1 uncertainty / winner's curse | done: noise is substantial (reliability and persistence checks fail) | `reports/test1_uncertainty.md` |
| Test 2 shot-luck adjustment | done: partial drop, +3.41 to +2.46; luck explains about a fifth of the offensive gap (borderline with "stays near +3") | `reports/test2_luck.md` |
| Test 5 factor decomposition | done: shooting is 68% of his raw offensive RAPM, so that branch fires, but it flips to rebounds and turnovers once shooting luck is removed; offensive rebounding (+0.68) is the steadiest part | `reports/test5_factors.md` |
| Test 4 lineup context | done: total falls from +3.41 to −1.49 without the possessions he shared with Derrick White, far beyond what losing the sample explains; mostly on defense. No other teammate passes the rule, and there is no collinearity | `reports/test4_context.md` |
| Test 3 prior location vs strength | done: both. Hugo's box stats alone predict −2.82 on offense, mostly from low usage and few assists, and LEBRON's −2.0 follows if Hugo's RAPM signal gets about 14% of the weight (1–24% across versions; branch fires in 82% of resamples). LEBRON's own prior isn't public | `reports/test3_prior.md` |
| Test 7 minutes context and scaling | done: not settled. Garbage time isn't the source (+3.68 without it), but 762 possessions against starter-heavy lineups are too few to read. Telling a true +2 offense from −2 takes at least 8,500–9,500 new on-court possessions on luck-adjusted points, 16,000–18,000 on raw (2025-26 had about 4,200) | `reports/test7_scaling.md` |
| Tests 6, 8 | not started | |
