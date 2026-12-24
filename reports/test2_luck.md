# Test 2: shot-luck adjustment, no box prior (H2 vs H4)

**Decision:** Partial drop: shooting luck explains 21% of the offensive gap to LEBRON and 22% of the gap to DARKO.

Hugo's total goes from +3.41 to +2.46 (offense +1.65 to +0.89, defense +1.76 to +1.57), a 28% drop. The thresholds, set before the fit was run (config.yaml `test2`), are ours, not the plan's: at or above +2.5 counts as staying near +3, at or below +1.0 as collapsing.

**How firm is that branch?** The adjusted total is 0.04 from the nearest threshold. The 4 other complete shooting models in section 4, at the same λ, give +2.52 to +2.62 and land on: stays (4 of 4). When these sit close to a threshold, read the size of the drop, not the label.

## 1. Hugo before and after

1-year 2025-26 ridge RAPM, both fits at the raw fit's λ = 3000 so that the change isn't mixed with a change in shrinkage. Intervals come from 500 resamples of games, with the same games drawn for both fits. They hold the shooting model fixed. The change column is the luck in the season as played; its interval shows how much that would vary across resampled seasons.

| | Raw | 80% interval | Luck-adjusted | 80% interval | Change | 80% interval | 95% interval |
|---|---|---|---|---|---|---|---|
| Offense | +1.65 | +0.32 to +2.86 | +0.89 | -0.05 to +1.84 | -0.76 | -1.67 to +0.17 | -2.00 to +0.59 |
| Defense | +1.76 | +0.21 to +3.12 | +1.57 | +0.76 to +2.37 | -0.19 | -1.23 to +0.98 | -1.84 to +1.57 |
| Total | +3.41 | +1.21 to +5.43 | +2.46 | +1.02 to +3.89 | -0.94 | -2.27 to +0.45 | -3.01 to +1.46 |

Rank among the 494 players with ≥500 possessions: 25 raw, 32 luck-adjusted. Share of adjusted draws above 0: offense 88%, total 98%.

| Gap to raw RAPM | Offense gap | Explained by luck | Total gap | Explained by luck |
|---|---|---|---|---|
| DARKO | 3.45 | +0.76 (22%) | 4.11 | +0.94 (23%) |
| LEBRON | 3.65 | +0.76 (21%) | 3.51 | +0.94 (27%) |

## 2. Shooting with Hugo on and off

Luck is actual minus expected points per 100 possessions.

| | Possessions | 3PA | 3P% | Expected | 3P luck | FTA | FT% | Expected | FT luck |
|---|---|---|---|---|---|---|---|---|---|
| Boston shooting, Hugo on | 2,112 | 948 | 37.4% | 35.8% | +2.25 | 396 | 79.0% | 77.9% | +0.21 |
| Boston shooting, Hugo off | 5,652 | 2,508 | 36.4% | 36.5% | -0.16 | 1,138 | 81.3% | 78.3% | +0.60 |
| Opponents shooting, Hugo on | 2,126 | 896 | 35.3% | 35.3% | -0.08 | 478 | 78.5% | 77.9% | +0.13 |
| Opponents shooting, Hugo off | 5,620 | 2,312 | 36.0% | 35.7% | +0.43 | 1,262 | 77.1% | 77.8% | -0.16 |

## 3. Whose luck it was

Ridge RAPM at a fixed λ is linear in points, so the luck in his raw estimate splits exactly by shooter. Positive = luck that raised his raw RAPM. "All other shots" are those taken with Hugo off the floor; they matter because they set the ratings of the players he is compared with.

| Shots | Points above expected | Offense | Defense | Total |
|---|---|---|---|---|
| Hugo's own shots, 3s | +3.1 | +0.06 | -0.00 | +0.06 |
| Teammates, Hugo on, 3s | +44.4 | +0.81 | +0.00 | +0.81 |
| Opponents, Hugo on, 3s | -1.7 | -0.00 | -0.01 | -0.01 |
| All other shots, 3s | -47.5 | -0.04 | +0.27 | +0.23 |
| Hugo's own shots, FTs | -5.3 | -0.09 | +0.00 | -0.09 |
| Teammates, Hugo on, FTs | +9.6 | +0.16 | +0.00 | +0.16 |
| Opponents, Hugo on, FTs | +2.8 | +0.00 | -0.04 | -0.04 |
| All other shots, FTs | +148.5 | -0.14 | -0.03 | -0.18 |
| **All** | +153.9 | +0.76 | +0.19 | +0.94 |

## 4. Does the answer depend on the shooting model?

| Adjustment | Offense | Defense | Total | Branch |
|---|---|---|---|---|
| None (raw RAPM) | +1.65 | +1.76 | +3.41 | |
| Used: skill + shot context for 3s, skill for FTs | +0.89 | +1.57 | +2.46 | partial |
| Same, at its own CV λ (2000) | +1.11 | +1.92 | +3.03 | stays |
| 3s only | +0.82 | +1.50 | +2.32 | partial |
| FTs only | +1.72 | +1.83 | +3.55 | stays |
| Plan's fallback: skill + zone and distance | +0.98 | +1.56 | +2.54 | stays |
| Skill only, no shot context | +1.22 | +1.40 | +2.62 | stays |
| Skill from the shooter's other 2025-26 games | +0.91 | +1.61 | +2.52 | stays |
| Made 3 worth 3 − 0.30 (the rebound chance a miss leaves) | +0.97 | +1.60 | +2.57 | stays |

## 5. Is the shooting model any good?

Scored on 2025-26 shots each model had not seen, leaving out 3PA beyond 33 ft. Slope is how much results move per unit of prediction: 1 is right, below 1 means the predictions are too spread out. Low-volume shooters had fewer than 200 earlier attempts.

| | Model | Shots | Brier | Slope | Actual | Expected | Low-volume Brier | Low-volume actual | Low-volume expected |
|---|---|---|---|---|---|---|---|---|---|
| 3P | League average | 90,629 | 0.2304 | 0.25 | 36.0% | 36.3% | 0.2255 | 34.2% | 36.3% |
| 3P | Shooter's raw % to date | 90,629 | 0.2310 | 0.20 | 36.0% | 36.0% | 0.2309 | 34.2% | 33.0% |
| 3P | Shooter's padded % | 90,629 | 0.2300 | 1.05 | 36.0% | 36.5% | 0.2251 | 34.2% | 35.8% |
| 3P | Padded % + zone and distance | 90,629 | 0.2295 | 0.96 | 36.0% | 36.0% | 0.2247 | 34.2% | 34.2% |
| 3P | Padded % + full shot context (used) | 90,629 | 0.2293 | 0.96 | 36.0% | 36.0% | 0.2247 | 34.2% | 34.1% |
| FT | League average | 57,768 | 0.1700 | 0.62 | 78.3% | 78.0% | 0.1829 | 76.0% | 78.0% |
| FT | Shooter's raw % to date | 57,768 | 0.1661 | 0.70 | 78.3% | 77.7% | 0.1825 | 76.0% | 75.5% |
| FT | Padded % (used) | 57,768 | 0.1651 | 1.05 | 78.3% | 78.0% | 0.1790 | 76.0% | 76.5% |

League-wide, expected and actual points differ by -2 on threes and +156 on free throws, out of 284,394. A league-wide difference moves the intercept, not the comparison between players. Cross-validated error of RAPM falls from 3,907 to 2,205 on the adjusted target, mostly because the target itself is less noisy.

## Side note: were Boston's threes more open with Hugo on?

A check on whether better looks, not luck, explain the threes. It does not feed the adjustment, the estimates above or the decision.

With Hugo on, Boston shot 1.7 points of 3P% above expected. Openness accounts for +0.07 of those points (95% interval -0.27 to +0.44), worth +0.04 (-0.13 to +0.21) on his offensive RAPM.

| Threes with Hugo on | 3PA | Openness, points of 3P% (95% interval) | Wide-open share, points (95% interval) |
|---|---|---|---|
| Teammates, on minus off | 832 | -0.10 (-0.49 to +0.31) | -1.98 (-9.34 to +6.15) |
| Hugo's own, minus league average | 116 | +1.33 (+0.90 to +1.71) | +28.02 (+19.16 to +36.03) |
| Combined | 948 | +0.07 (-0.27 to +0.44) | +1.69 (-5.15 to +8.88) |

- **Openness** is the 3P% a mix of defender distances would give at the league's average for each distance: 31.9% at 0-4 ft, 34.4% at 4-6 ft and 38.4% at 6+ ft (wide open).
- **Teammates** are compared with themselves, on against off, allowing for who shot and in which game. The source gives counts per player-game, not per shot, so this rests on how openness moves with the share of a shooter's threes taken alongside Hugo.
- **Hugo's own threes** have no "off" version, so they are compared with the league average.
- **Intervals** resample Boston's games. They hold the league's 3P% by distance and, for RAPM, the conversion fixed. Those 3P% are not adjusted for shooter or location.
- **Source:** closest-defender counts from github.com/gabriel1200/player_sheets, an unlicensed copy of NBA.com data, covering 99.7% of the season's threes. See `reports/data_gaps.md`.

## Method and limits

- Shooter skill uses only games before the one being scored, padded with k = 391 (3P) and 29 (FT). Each season back counts 1× (3P) and 0.75× (FT), chosen on 2021-22 to 2024-25.
- Shot context is corner, distance, pull-up, step-back, fadeaway, turnaround, second chance and after a turnover, plus the shooter's prior attempts. Attempts are never changed, so credit for creating open or close shots stays.
- Play-by-play labels that depend on the result are not used: assisted, bank, running, fastbreak.
- Defender distance isn't available per shot, so it isn't in the shooting model. The side note above checks Boston's threes with game-level counts; opponents' threes, which bear on his defense, are not checked.
- Two-point shooting is left alone, as the plan specifies.

![Calibration, raw vs adjusted RAPM, and sources of luck](figures/test2_luck.png)
