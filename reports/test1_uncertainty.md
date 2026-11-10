# Test 1: uncertainty and winner's curse (H1)

**Decision:** Noise/winner's curse is substantial; treat RAPM as weak evidence.

| Check (thresholds in config.yaml `test1`) | Result |
|---|---|
| 80% interval for total above 0 (lower end +1.21) | yes |
| stable across λ (total > 0 and top 10% at every multiplier; worst rank 30 of 494) | yes |
| decent split-half reliability (cohort full-season 0.42 ≥ 0.5) | **no** |
| similar-sample standouts persist (stay rate 20% ≥ 33%) | **no** |

1-year 2025-26 fit: λ = 3000 (CV), 67,241 stints, Hugo +1.65 O / +1.76 D / +3.41 total on 4,238 on-court possessions. Ranks are among the 494 players with ≥500 possessions; top 10% = rank ≤ 50. The similar-sample cohort is players with 2,966–5,509 possessions (±30%).

## 1. Game bootstrap

500 resamples of 2025-26 games, refit at λ = 3000.

| | Estimate | 95% interval | 80% interval | Bootstrap SD | Share of draws > 0 |
|---|---|---|---|---|---|
| Offense | +1.65 | -0.33 to +3.52 | +0.32 to +2.86 | 1.00 | 94% |
| Defense | +1.76 | -0.57 to +4.18 | +0.21 to +3.12 | 1.17 | 92% |
| Total | +3.41 | +0.39 to +6.80 | +1.21 to +5.43 | 1.62 | 99% |

Rank among qualified players: median 42, 80% interval 8–137; top 10% in 56% of draws.

Where the published estimates fall in these intervals: DARKO -1.8 O / -0.7 total, LEBRON -2.0 O / -0.1 total. Bootstrap draws at or below DARKO's offense: 0%; at or below LEBRON's: 0%. These intervals only describe sampling noise around the ridge estimate. Ridge pulls every estimate toward 0, so they are not intervals for Hugo's true impact.

## 2. λ sensitivity

|   λ multiplier |     λ |   Off |   Def |   Total | Rank     |
|---------------:|------:|------:|------:|--------:|:---------|
|           0.25 |   750 | +3.22 | +3.21 |   +6.43 | 21 / 494 |
|           0.5  |  1500 | +2.38 | +2.51 |   +4.88 | 24 / 494 |
|           1    |  3000 | +1.65 | +1.76 |   +3.41 | 25 / 494 |
|           2    |  6000 | +1.09 | +1.13 |   +2.22 | 25 / 494 |
|           4    | 12000 | +0.69 | +0.68 |   +1.37 | 30 / 494 |

## 3. Winner's curse: do similar-sample standouts persist?

Each season gets its own CV-tuned 1-year fit (λ: 2018-19 3000, 2019-20 3000, 2020-21 3000, 2021-22 3000, 2022-23 3000, 2023-24 3000, 2024-25 3000, 2025-26 3000). A standout is a cohort player ranked in the top 10% in season N (cohort defined by Hugo's 2025-26 possession count). A standout who doesn't qualify in N+1 counts as not staying. 7 season pairs. Seasons before 2020-21 are parsed from stats.nba.com v2 play-by-play (see their validation reports). The cohort band is in raw possessions, so in the shortened 2019-20 and 2020-21 seasons it covers players with a larger share of their team's minutes.

| Seasons           |   Cohort |   Top-10% standouts |   Still top 10% |   Qualified in N+1 |   Their total, N |   Their total, N+1 |   Base rate, any cohort player |
|:------------------|---------:|--------------------:|----------------:|-------------------:|-----------------:|-------------------:|-------------------------------:|
| 2018-19 → 2019-20 |      113 |                   2 |               0 |                  2 |            +2.63 |              +0.63 |                             6% |
| 2019-20 → 2020-21 |      131 |                  13 |               3 |                 13 |            +2.81 |              +0.77 |                            11% |
| 2020-21 → 2021-22 |      146 |                   9 |               3 |                  8 |            +2.92 |              +1.58 |                             6% |
| 2021-22 → 2022-23 |      124 |                  12 |               3 |                 11 |            +2.96 |              +1.54 |                             9% |
| 2022-23 → 2023-24 |      118 |                   5 |               0 |                  3 |            +2.82 |              -0.67 |                             5% |
| 2023-24 → 2024-25 |      110 |                   9 |               0 |                  9 |            +3.37 |              -0.32 |                             6% |
| 2024-25 → 2025-26 |      116 |                  14 |               4 |                 12 |            +2.95 |              +1.51 |                            10% |

**Pooled:** 13 of 64 standouts stayed in the top 10% (20%, 95% Wilson interval 12%–32%). Base rate for any cohort player that qualified in N+1: 8%. 58 of the 64 standouts qualified in N+1. Their average total went from +2.96 to +0.93 (kept 31%); offense +1.18 to -0.01, defense +1.78 to +0.94.

Year-over-year regression slope for all cohort players who qualified in N+1 (n = 712): offense 0.21, defense 0.29, total 0.28. A slope of 0.4 means a player's next-season RAPM keeps about 40% of the deviation from average. Applied naively to Hugo's 1-year total, 0.28 × +3.41 = +0.96; offense 0.21 × +1.65 = +0.34. That treats Hugo as a typical cohort player, which is what the later tests check.

## 4. Split-half reliability

100 random splits of 2025-26 games into halves, each fit at λ = 3000. Same λ on half the data means more shrinkage per half, which lowers the half-season correlation; Spearman-Brown converts the mean half-season correlation to a full-season reliability, 2r / (1 + r).

| Players               |         |   n |   Half-season r, mean | 80% of splits   |   Full-season reliability |
|:----------------------|:--------|----:|----------------------:|:----------------|--------------------------:|
| Similar-sample cohort | Defense | 134 |                  0.21 | 0.14 to 0.28    |                      0.34 |
| Similar-sample cohort | Offense | 134 |                  0.26 | 0.20 to 0.34    |                      0.42 |
| Similar-sample cohort | Total   | 134 |                  0.26 | 0.19 to 0.33    |                      0.42 |
| All with ≥500 poss    | Defense | 490 |                  0.34 | 0.30 to 0.38    |                      0.50 |
| All with ≥500 poss    | Offense | 490 |                  0.39 | 0.35 to 0.42    |                      0.56 |
| All with ≥500 poss    | Total   | 490 |                  0.42 | 0.39 to 0.47    |                      0.60 |

Hugo's half-season estimates across splits: offense mean +1.09 (80% of halves +0.29 to +1.86, above 0 in 98%); defense mean +1.11 (80% of halves +0.18 to +2.02, above 0 in 94%); total mean +2.20 (80% of halves +1.01 to +3.49, above 0 in 98%).

![Bootstrap intervals, λ sensitivity and split-half reliability](figures/test1_uncertainty.png)
