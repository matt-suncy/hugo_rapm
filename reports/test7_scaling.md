# Test 7: minutes context and scaling (H6)

**Decision:** Not settled. Neither of the plan's branches fires, because Hugo has too few possessions against starter-heavy lineups to tell (branch `too_thin`).

- **Garbage time isn't the source.** Without it, Hugo's total is +3.68, against +3.41 with it and a placebo average of +3.26.
- **Strong opponents: can't tell.** Against the most starter-heavy third of lineups the total is +1.06, against a placebo average of +1.04 (80% range +0.06 to +2.05). With only 762 possessions, the smallest fall this check could have flagged is 130%, more than all of the impact.
- **One new season won't settle the offense.** Telling a true +2 from a true -2 takes about 16,000 to 18,000 new on-court possessions on raw points and 8,500 to 9,500 on luck-adjusted points, depending on the workload, and probably somewhat more (see below). A season at the 2025-26 workload is about 4,355.

Resampling games, the 80% interval is +1.51 to +5.71 without garbage time and +0.12 to +2.12 against the strongest third. There is no share of resamples for the branch, as in Test 4: placebos would have to be redone for each one.

The rules are in `config.yaml` `test7`. They were written after counting possessions per split and before any split result; Test 4's result without Derrick White was already known. The numbers are our choices, not the plan's.

## Splits

Each row refits RAPM with only that part of Hugo's minutes. Ridge shrinks any refit on fewer possessions, so compare the estimate with its placebo, not with +3.41. Placebos keep the same share of Hugo's stints but slide the pattern along the season (300 times). The first two rows decide. ⚑ marks fewer than 1,000 possessions.

| Hugo's minutes | Possessions | Total | Placebo average (80% range) | Family p | Smallest fall it could flag | Offense (placebo) | Defense (placebo) | Luck-adjusted total (placebo) |
|---|---|---|---|---|---|---|---|---|
| Strongest third of opponents | 762 ⚑ | +1.06 | +1.04 (+0.06 to +2.05) | 0.75 | 130% | +0.33 (+0.50) | +0.72 (+0.54) | +1.48 (+0.82) |
| Outside garbage time | 3,814 | +3.68 | +3.26 (+2.73 to +3.77) | 0.96 | 33% | +1.91 (+1.60) | +1.77 (+1.66) | +2.61 (+2.38) |
| Middle third of opponents | 1,361 | +1.70 | +1.73 (+0.59 to +2.91) | 1.00 | 138% | +0.33 (+0.82) | +1.37 (+0.91) | +0.44 (+1.24) |
| Weakest third of opponents | 2,115 | +2.28 | +2.25 (+1.06 to +3.34) | 1.00 | 97% | +1.70 (+1.14) | +0.58 (+1.11) | +1.82 (+1.64) |
| Strongest third, by opponents' RAPM | 1,139 | +1.20 | +1.50 (+0.16 to +2.70) | 1.00 | 162% | +1.04 (+0.77) | +0.16 (+0.73) | +0.99 (+1.07) |
| Weakest third, by opponents' RAPM | 1,726 | +1.85 | +1.79 (+0.54 to +3.24) | 1.00 | 144% | +1.17 (+0.88) | +0.68 (+0.91) | +0.91 (+1.35) |
| 3+ of Boston's top five | 1,464 | +2.57 | +1.72 (+0.42 to +2.84) | 1.00 | 139% | +0.67 (+0.85) | +1.90 (+0.87) | +0.85 (+1.28) |
| 2 of Boston's top five | 1,646 | +2.32 | +1.96 (+0.76 to +3.22) | 1.00 | 120% | +1.54 (+0.98) | +0.78 (+0.97) | +2.73 (+1.49) |
| 0-1 of Boston's top five | 1,128 | +0.07 | +1.44 (+0.06 to +2.73) | 0.74 | 175% | +0.24 (+0.68) | -0.18 (+0.76) | +0.03 (+1.00) |
| White on | 2,063 | +5.91 | +2.17 (+1.17 to +3.32) | 1.00 | 101% | +1.71 (+1.07) | +4.20 (+1.10) | +3.74 (+1.61) |
| White off | 2,175 | -1.49 | +2.40 (+1.29 to +3.38) | 0.00 | 90% | +0.41 (+1.17) | -1.90 (+1.23) | -0.49 (+1.74) |
| Quarter 1 | 1,056 | +1.67 | +1.43 (+0.23 to +2.72) | 1.00 | 168% | +0.60 (+0.71) | +1.08 (+0.73) | +1.33 (+1.04) |
| Quarter 2 | 940 ⚑ | +2.37 | +1.38 (+0.01 to +2.65) | 1.00 | 182% | +1.75 (+0.69) | +0.62 (+0.69) | +1.55 (+1.07) |
| Quarter 3 | 914 ⚑ | +0.43 | +1.16 (-0.09 to +2.41) | 0.99 | 205% | -0.09 (+0.57) | +0.53 (+0.59) | +0.52 (+0.88) |
| Quarter 4 | 1,317 | +0.94 | +1.48 (+0.24 to +2.70) | 1.00 | 157% | +0.42 (+0.73) | +0.52 (+0.75) | +0.69 (+1.04) |
| Garbage time | 424 ⚑ | -0.14 | +0.50 (-0.36 to +1.43) | 0.94 | 337% | -0.22 (+0.22) | +0.08 (+0.28) | +0.02 (+0.34) |

![Splits](figures/test7_splits.png)

- **How strength is measured.** Opposing lineups are ranked by the average season minutes per game of their five players, which has no results in it. The check by RAPM uses a fit on games without Boston. "Boston's top five" are the leaders in total minutes: Derrick White, Payton Pritchard, Jaylen Brown, Sam Hauser, Neemias Queta. That leaves out Jayson Tatum, who played 16 games.
- **Outside the placebo range**, apart from the deciding rows: White on, White off. With 14 descriptive rows and an 80% range, about 3 would land there by chance, but not this far out: the White-off family p-value is 0.003.

### With and without Derrick White

With White on, Hugo's total is +5.91 (placebo average +2.17); with White off, -1.49 (+2.40). Most of the difference is defense: +4.20 against -1.90. Luck adjustment narrows it (+3.74 against -0.49) but doesn't remove it. This is Test 4's result seen from both sides, on the same games, so it isn't new evidence. It is a much bigger split than opponent strength, and the one to follow in 2026-27 (Test 8).

### On/off within each split

Boston's net points per 100 with Hugo on minus off, with 80% intervals over games. Nothing here accounts for teammates or opponents.

| Split | Possessions on / off | Raw | Luck-adjusted |
|---|---|---|---|
| All possessions | 4,238 / 11,272 | +6.3 (-0.1 to +12.5) | +4.0 (-0.3 to +8.1) |
| Strongest third of opponents | 762 / 4,401 | +9.5 (+0.1 to +18.9) | +10.6 (+3.4 to +17.8) |
| Outside garbage time | 3,814 / 11,153 | +7.9 (+1.0 to +14.5) | +4.7 (+0.3 to +9.0) |
| Middle third of opponents | 1,361 / 3,815 | +1.2 (-9.5 to +10.7) | -3.6 (-11.6 to +4.2) |
| Weakest third of opponents | 2,115 / 3,056 | +4.5 (-4.6 to +13.2) | +6.4 (-0.3 to +13.0) |
| Strongest third, by opponents' RAPM | 1,139 / 4,027 | +4.0 (-5.9 to +14.4) | +6.8 (-1.0 to +15.4) |
| Weakest third, by opponents' RAPM | 1,726 / 3,460 | +8.1 (-3.3 to +18.5) | +1.9 (-5.0 to +8.3) |
| 3+ of Boston's top five | 1,464 / 8,843 | +10.6 (+0.8 to +19.8) | +1.1 (-5.5 to +7.7) |
| 2 of Boston's top five | 1,646 / 1,802 | +18.5 (+8.4 to +28.3) | +17.4 (+9.3 to +25.3) |
| 0-1 of Boston's top five | 1,128 / 627 | -11.5 (-27.6 to +2.9) | -2.8 (-21.1 to +9.7) |
| White on | 2,063 / 8,243 | +22.7 (+15.3 to +30.2) | +13.4 (+7.9 to +18.8) |
| White off | 2,175 / 3,029 | -8.6 (-17.6 to -0.0) | -2.5 (-8.5 to +3.4) |
| Quarter 1 | 1,056 / 2,923 | +5.5 (-4.5 to +16.8) | +0.0 (-8.8 to +8.4) |
| Quarter 2 | 940 / 2,973 | +12.4 (-0.3 to +24.2) | +10.1 (+1.8 to +17.7) |
| Quarter 3 | 914 / 2,989 | +0.6 (-10.8 to +10.9) | +0.7 (-6.7 to +8.1) |
| Quarter 4 | 1,317 / 2,355 | +8.0 (-4.2 to +19.3) | +6.8 (-1.9 to +15.0) |
| Garbage time | 424 / 119 | -54.1 (-91.8 to -19.6) | -19.5 (-55.8 to +12.9) |

## How many possessions would tell?

The simulation replays the 2025-26 schedule for up to 5 seasons, gives Hugo a known true offense and works out the RAPM estimate, 8 random ways of adding minutes with 1,000 draws each. At a fixed λ the estimate's exact distribution is known, so it is drawn directly rather than refitted each time; a unit test checks that against drawing every stint. Only the new games count: 2025-26 isn't pooled in, because its result is what is in question. "Clear" means the 10th percentile of estimates under a true +2 is above the 90th percentile under a true -2.

| Points | Minutes a game | Possessions a season | Possessions needed | Seasons | If teammates are linked | Wrong call after one season |
|---|---|---|---|---|---|---|
| Raw | 15 | 4,355 | 16,000 | 3.7 | 17,000 | 23% |
| Luck-adjusted | 15 | 4,355 | 8,500 | 1.9 | 9,000 | 17% |
| Raw | 20 | 5,801 | 16,000 | 2.8 | 17,000 | 22% |
| Luck-adjusted | 20 | 5,801 | 9,000 | 1.5 | 9,500 | 14% |
| Raw | 25 | 7,240 | 18,000 | 2.5 | 19,000 | 20% |
| Luck-adjusted | 25 | 7,240 | 9,500 | 1.3 | 10,000 | 13% |

Possessions are on-court, offense plus defense; the needed counts are rounded to 500. "Wrong call" is how often a cut halfway between the two medians picks the wrong one. More minutes shorten the wait in seasons, not in possessions.

**If teammates are linked** was added after seeing the results. The main version draws teammates' true effects the same way whatever Hugo's is. But if Hugo's offense were really -2, the 2025-26 results would mean their teammates were better, and part of that credit would leak back into Hugo's new estimate. Allowing for it raises the counts to 17,000 to 19,000 raw and 9,000 to 10,000 luck-adjusted, so treat the main version as a lower bound.

![Simulated estimates](figures/test7_simulation.png)

Estimated offensive RAPM after one season, median (80% range). Shrinkage keeps every estimate well short of the truth: a true +2 doesn't show up as +2.

| Points | Minutes a game | S1 | S2 | S3 | S3, worst case |
|---|---|---|---|---|---|
| Raw | 15 | +0.86 (-0.46 to +2.15) | -0.60 (-1.93 to +0.68) | +0.86 (-0.47 to +2.15) | +0.82 (-0.51 to +2.11) |
| Luck-adjusted | 15 | +0.78 (-0.20 to +1.76) | -0.69 (-1.67 to +0.30) | +0.78 (-0.21 to +1.76) | +0.74 (-0.25 to +1.72) |
| Raw | 20 | +1.02 (-0.30 to +2.37) | -0.65 (-1.97 to +0.71) | +0.98 (-0.33 to +2.34) | +0.56 (-0.75 to +1.93) |
| Luck-adjusted | 20 | +0.94 (-0.06 to +1.96) | -0.72 (-1.72 to +0.30) | +0.91 (-0.09 to +1.93) | +0.49 (-0.50 to +1.51) |
| Raw | 25 | +1.15 (-0.21 to +2.50) | -0.64 (-2.00 to +0.72) | +1.10 (-0.26 to +2.46) | +0.42 (-0.94 to +1.78) |
| Luck-adjusted | 25 | +1.06 (+0.04 to +2.08) | -0.72 (-1.74 to +0.30) | +1.02 (-0.01 to +2.04) | +0.34 (-0.68 to +1.36) |

- **S1 and S2**: true offense +2 (about Hugo's RAPM) and -2 (about LEBRON and DARKO).
- **S3**: +2 in the 2025-26 workload, and +1.73 in minutes beyond it. That is Hugo's offense against the strongest third from a fit on all their minutes with an extra term for those lineups. It differs from the split table's +0.33 because that refit drops every other possession and so shrinks harder. It is also about what a placebo gives (+1.86), so there is no sign of a drop and S3 is nearly S1. The worst case puts the added minutes at -2.
- **15 minutes is the current role**: Hugo averaged 14.6 over 74 games, so S3 has almost no added minutes there.

### What 2025-26 already says

Running the simulation on Hugo's actual 2025-26 minutes shows how surprising the real estimate would be under each truth.

| Points | Actual estimate | At least this high if true +2 | At least this high if true -2 |
|---|---|---|---|
| Raw | +1.65 | 22% | 1.3% |
| Luck-adjusted | +0.89 | 45% | 2.3% |

So a true -2 is hard to square with 2025-26 taken alone. But Hugo is being studied because the estimate was high, and among about 500 players a few with a true -2 would reach it by luck. That is Test 1's winner's curse, and it makes these shares look stronger than they are.

## Checks and limits

- **Calibration.** On the 2025-26 design the simulated noise is 1.01 raw and 0.76 luck-adjusted, against 1.00 and 0.76 from the game bootstraps of Tests 1 and 2. The estimate moves 0.36 per point of true offense, matching Test 3 (0.36). The run stops if these don't match.
- **The future roster is assumed.** Teammates, opponents and schedule are 2025-26's, and true effects stay constant. Added minutes are whole stretches taken from the least-used teammate on the floor, whatever their position.
- **Luck adjustment is assumed to be free.** If part of Hugo's true offense works through teammates' three-point percentage, adjusting would remove it, and the luck-adjusted possession counts would be too low.
- **Splits overlap.** 85% of Hugo's garbage time came against the weakest third of lineups, for example. Overtime (11 possessions) isn't shown.
- **Points moved between splits.** When a lineup changes mid-possession, points can sit on a row without a possession. 7 such points league-wide, 0 of them in Hugo's stints, were assigned to the same lineup's stint in another quarter or in or out of garbage time.
