# Test 5: factor decomposition (H3 vs H2)

**Decision:** Offensive value is mostly team shooting (shooting 68% of his offensive RAPM, rebounds and turnovers 44%, free throws -11%): be suspicious: shooting stabilizes slowly and is prone to luck.

The plan says "concentrated" without a number. The rule, fixed before any of Hugo's factor numbers were looked at (config.yaml `test5`), is more than 50% of raw offensive RAPM: 2P and 3P shooting on one side, rebounds and turnovers on the other. Free throws belong to neither. If neither side passes, or both do, it is mixed. One part was known in advance: Test 2 had already put 0.76 of his offensive RAPM down to shooting luck.

**How firm is that branch?** Across 500 resamples of games it fires 55% of the time. Shooting minus rebounds and turnovers is +0.40 points (80% interval -0.78 to +1.60). The three versions below land on: shooting, rebounds + turnovers, mixed. Where they differ, read the parts, not the label.

| Version | Offense | Shooting | Rebounds + turnovers | Free throws | Branch | Resamples: shooting / reb + tov / mixed / none |
|---|---|---|---|---|---|---|
| Raw RAPM, exact split (decides) | +1.65 | +1.11 (68%) | +0.72 (44%) | -0.18 (-11%) | shooting | 55% / 21% / 18% / 6% |
| Same, shooting luck removed | +0.89 | +0.28 (32%) | +0.72 (80%) | -0.11 (-12%) | rebounds + turnovers | 19% / 56% / 13% / 12% |
| Plan's version: a ridge per factor, own λ | +1.62 | +0.83 (51%) | +0.97 (60%) | -0.18 (-11%) | mixed | 33% / 46% / 16% / 5% |

## 1. Where his RAPM comes from

Points per 100 possessions at λ = 3000, the same fit as Test 1, so each column adds up to his raw RAPM.

| Offense | | 80% interval | 95% interval | Defense | | 80% interval |
|---|---|---|---|---|---|---|
| 2P shooting | +0.56 | -0.11 to +1.21 | -0.47 to +1.54 | Opponents' 2P shooting | +0.93 | +0.30 to +1.48 |
| 3P shooting | +0.56 | -0.23 to +1.42 | -0.70 to +1.70 | Opponents' 3P shooting | +0.38 | -0.59 to +1.41 |
| Turnovers | +0.04 | -0.50 to +0.58 | -0.74 to +0.92 | Forcing turnovers | +0.64 | +0.12 to +1.13 |
| Offensive rebounds | +0.68 | +0.22 to +1.11 | +0.01 to +1.43 | Defensive rebounding | -0.26 | -0.63 to +0.16 |
| Free throws | -0.18 | -0.49 to +0.08 | -0.63 to +0.23 | Opponents' free throws | +0.07 | -0.35 to +0.42 |
| **Total** | +1.65 | +0.32 to +2.86 | -0.33 to +3.52 | **Total** | +1.76 | +0.21 to +3.12 |

Shooting luck inside those rows, from Test 2:

| | Offense | Left after removing it | Defense | Left after removing it |
|---|---|---|---|---|
| 3P shooting | +0.83 | -0.27 | +0.26 | +0.12 |
| Free throws | -0.07 | -0.11 | -0.08 | +0.15 |

## 2. The plan's version: one ridge per factor

Each factor is fitted on its own chances with its own cross-validated λ, then converted to points per 100. Heavily shrunk factors come out smaller, so the parts only roughly add up. The defense columns are what opponents did with him on, flipped so that positive is good for Boston. λ is in the same units as the chances, so chances ÷ λ below 1 means the estimate is mostly shrinkage.

| Factor | λ | Chances, Hugo on offense | Chances ÷ λ | Offense | 80% interval | Defense | 80% interval |
|---|---|---|---|---|---|---|---|
| Shooting (2P + 3P) | 4,000 | 2,024 | 0.51 | +0.83 | +0.03 to +1.65 | +1.04 | +0.12 to +1.92 |
| Turnovers | 3,000 | 2,493 | 0.83 | +0.02 | -0.55 to +0.60 | +0.71 | +0.13 to +1.23 |
| Offensive rebounds | 500 | 1,104 | 2.21 | +0.95 | +0.24 to +1.64 | -0.60 | -1.20 to +0.09 |
| Free throws | 3,000 | 2,024 | 0.67 | -0.18 | -0.44 to +0.03 | +0.08 | -0.26 to +0.38 |

## 3. Boston's factors with Hugo on and off

Raw team rates, not adjusted for who else was on the floor.

| | Rate | On | Off | Difference | 95% interval |
|---|---|---|---|---|---|
| Boston | eFG% | 56.2% | 54.9% | +1.3 | -1.8 to +4.4 |
| Boston | Turnovers per play | 11.6% | 10.9% | +0.7 | -0.9 to +2.2 |
| Boston | Offensive rebound % | 35.0% | 32.5% | +2.5 | -0.7 to +5.7 |
| Boston | FTA per FGA | 19.5% | 21.2% | -1.7 | -4.6 to +1.4 |
| Boston | FT% | 79.0% | 81.3% | -2.2 | -7.4 to +3.1 |
| Opponents | eFG% | 51.2% | 52.7% | -1.4 | -4.9 to +2.6 |
| Opponents | Turnovers per play | 12.8% | 10.9% | +2.0 | +0.6 to +3.4 |
| Opponents | Offensive rebound % | 29.8% | 27.9% | +1.9 | -0.7 to +4.5 |
| Opponents | FTA per FGA | 24.8% | 24.3% | +0.4 | -3.0 to +4.2 |
| Opponents | FT% | 78.5% | 77.1% | +1.4 | -3.9 to +6.2 |

## 4. How far to trust each factor

Full-season reliability of each part for the 134 players within ±30% of Hugo's possessions: 100 random splits of the season into halves, as in Test 1 (whole offensive RAPM there: 0.42). This tests directly whether rebounds and turnovers are steadier than shooting at this sample size.

| Factor | Offense | Defense |
|---|---|---|
| 2P shooting | 0.28 | 0.41 |
| 3P shooting | 0.17 | 0.15 |
| Turnovers | 0.52 | 0.52 |
| Offensive rebounds | 0.70 | 0.51 |
| Free throws | 0.26 | 0.05 |
| Whole RAPM | 0.42 | 0.34 |

His own rates against k (plan section 4.4). These describe him, not the team with him on. Below 1 the padded rate is mostly the league average.

| His own rate | Sample | k | Sample ÷ k | Raw | Padded | League |
|---|---|---|---|---|---|---|
| 2P% at the rim | 83 | 95 | 0.9 | 72.3% | 69.6% | 67.3% |
| 2P% elsewhere | 47 | 136 | 0.3 | 31.9% | 40.6% | 43.6% |
| 3P% | 116 | 391 | 0.3 | 36.2% | 36.0% | 36.0% |
| Turnover rate | 295 | 129 | 2.3 | 12.9% | 12.7% | 12.2% |
| Offensive rebound % | 1,060 | 44 | 24.1 | 5.8% | 5.8% | 4.8% |
| FTA / (FTA + FGA) | 272 | 64 | 4.3 | 9.6% | 11.7% | 20.9% |
| FT% | 26 | 29 | 0.9 | 50.0% | 65.0% | 78.3% |

## 5. Offensive rebounds: his own, or the team's?

Among 496 players with enough chances, each extra point of own offensive rebound % goes with +0.16 points per 100 of team rebounding value (correlation 0.59). Hugo's own rate, 5.8% after padding, ranks 143. That predicts +0.19; his rebounding RAPM is +0.95 in the plan's version of section 2 (+0.68 in the exact split), rank 72. The +0.77 left over (80% interval +0.06 to +1.45, holding the league line fixed) is value his own boards don't account for, higher than 87% of players.

## Method and limits

- League values, 2025-26: a possession is worth 1.163 points, a non-turnover play 1.332, a shot 1.275 (with the rebound chance a miss leaves). Teams rebound 29.9% of their misses and turn over 12.7% of plays.
- Shooting is value per shot above the league average for all shots, as in eFG%, so taking more threes counts as shooting. Drawing free throws counts under free throws.
- Luck is counted as in Test 2, 3 points per made three. A make also gives up a rebound chance, so what is left of 3P shooting on offense is about 0.10 too low.
- Two-point shooting has no luck adjustment, so "shooting luck removed" still contains whatever luck was in the twos.
- Intervals resample games and hold λ, the league values and the shooting model fixed.
- Team rebounds (no player credited) and rebounds of missed free throws count in the team's rebounding but not in his own rate.
- The plan's cross-check against nbarapm's six-factor tab was skipped: its robots.txt disallows the data (`reports/data_gaps.md`).

![Offensive and defensive RAPM by factor, and each factor's reliability](figures/test5_factors.png)
