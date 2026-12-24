# Test 4: lineup context and collinearity (H5)

**Decision:** Estimate drops sharply (Derrick White): credit-sharing or fit effects inflate his RAPM.

The plan says "drops sharply" without a number. Our rule, set before any refit (config.yaml `test4`): his total falls at least 33% below its placebo average, and a fall that unusual has at most a 10% chance across all 8 checks together.

**Why placebos?** Taking away possessions he shared with someone shrinks a ridge estimate toward zero whoever that is. Each placebo slides the teammates' on/off pattern along Hugo's season, so it removes about as many of his possessions, clumped the same way, without following what the teammate did.

**How firm is that branch?** The largest fall is 168% (Derrick White), with a chance of <0.01 of one that unusual anywhere in the 8 checks. The checks could only have flagged falls of 33% to 114% or more, so smaller context effects can't be ruled out.

**What drives it:** without Derrick White, defense falls 3.02 below its placebo average and offense 0.67. His gap to DARKO and LEBRON is on offense. The interaction model doesn't pass the rule, though it too gives him +2.93 of extra value next to Derrick White (placebo 80% range -0.00 to +1.52). The correlation flag doesn't fire, so this is dependence on a teammate rather than two players who can't be told apart. Whether that is a fit that would repeat or luck in the possessions they shared, this test can't say.

## 1. Dropping each teammate

His total with all data is +3.41 (λ = 3000, as in Test 1). Each row drops every possession he shared with that teammate. Teammates on for at least 30% of his possessions are tested.

| Without | Possessions kept | Total | Placebo average | Placebo 80% range | Below placebo | Chance, this check | Chance, all checks | Smallest detectable | Sharp? |
|---|---|---|---|---|---|---|---|---|---|
| Payton Pritchard | 42% | +2.81 | +1.95 | +0.64 to +3.28 | -44% | 0.80 | 1.00 | 114% | no |
| Derrick White | 51% | -1.49 | +2.21 | +1.01 to +3.38 | 168% | <0.01 | <0.01 | 92% | yes |
| Jaylen Brown | 57% | +2.68 | +2.45 | +1.36 to +3.54 | -9% | 0.60 | 1.00 | 76% | no |
| Anfernee Simons | 59% | +0.62 | +2.57 | +1.11 to +3.93 | 76% | 0.04 | 0.26 | 97% | no |
| Baylor Scheierman | 64% | +3.75 | +2.69 | +1.71 to +3.70 | -40% | 0.90 | 1.00 | 66% | no |
| Luka Garza | 66% | +2.42 | +2.74 | +1.77 to +3.85 | 12% | 0.38 | 0.98 | 67% | no |
| Neemias Queta | 70% | +2.54 | +2.83 | +1.75 to +3.85 | 10% | 0.33 | 0.98 | 62% | no |

A negative "below placebo" means he looks better than the placebo. The same drops for the other estimates, as estimate (placebo average); these don't decide:

| Without | Offense | Defense | Luck-adjusted total | Offensive rebounds |
|---|---|---|---|---|
| All data | +1.65 | +1.76 | +2.46 | +0.68 |
| Payton Pritchard | +0.68 (+0.93) | +2.14 (+1.02) | +1.41 (+1.43) | +0.43 (+0.40) |
| Derrick White | +0.41 (+1.08) | -1.90 (+1.12)† | -0.49 (+1.65)† | +0.61 (+0.45) |
| Jaylen Brown | +1.08 (+1.16) | +1.60 (+1.30) | +2.33 (+1.77) | +0.72 (+0.50) |
| Anfernee Simons | +0.16 (+1.27) | +0.45 (+1.30) | +0.64 (+1.87) | +0.30 (+0.49) |
| Baylor Scheierman | +1.50 (+1.32) | +2.26 (+1.37) | +3.08 (+2.00) | +0.50 (+0.55) |
| Luka Garza | +0.65 (+1.33) | +1.78 (+1.41) | +0.83 (+1.98) | +0.29 (+0.56) |
| Neemias Queta | +1.52 (+1.40) | +1.02 (+1.43) | +2.08 (+2.06) | +0.64 (+0.56) |
| Interactions, main effect | +1.35 (+1.44) | +1.41 (+1.55) | +2.02 (+2.17) | +0.64 (+0.60) |

† unusual fall: at most a 10% chance across the checks of that column.

## 2. Interactions

Adds Hugo × Payton Pritchard, Derrick White, Jaylen Brown columns, each penalized at 2 × λ. His main effect is then his value with none of them on, 13% of his possessions.

| | Total | Placebo average | Placebo 80% range | Below placebo | Chance, this check | Chance, all checks | Smallest detectable | Sharp? |
|---|---|---|---|---|---|---|---|---|
| Main effect | +2.76 | +2.99 | +2.80 to +3.19 | 8% | 0.08 | 0.42 | 33% | no |

| Extra value next to | Offense | Defense | Total | Placebo 80% range |
|---|---|---|---|---|
| Payton Pritchard | +0.55 | -0.27 | +0.28 | +0.05 to +1.57 |
| Derrick White | +0.72 | +2.22 | +2.93 | -0.00 to +1.52 |
| Jaylen Brown | +0.33 | +0.07 | +0.40 | -0.13 to +1.31 |

| Interaction penalty | Main effect | Placebo average | Chance, this check |
|---|---|---|---|
| 1 × λ | +2.30 | +2.70 | 0.08 |
| 2 × λ (used) | +2.76 | +2.99 | 0.08 |
| 4 × λ | +3.05 | +3.18 | 0.08 |

## 3. Who he plays with

Boston possessions, offense and defense, all games (4,238 with Hugo on). Correlation is between on-court indicators.

| Teammate | Shared possessions | On, Hugo on | On, Hugo off | Correlation |
|---|---|---|---|---|
| Payton Pritchard | 2,474 | 58% | 67% | -0.08 |
| Derrick White | 2,063 | 49% | 73% | -0.23 |
| Jaylen Brown | 1,826 | 43% | 71% | -0.25 |
| Anfernee Simons | 1,719 | 41% | 27% | +0.13 |
| Baylor Scheierman | 1,525 | 36% | 36% | +0.00 |
| Luka Garza | 1,448 | 34% | 26% | +0.08 |
| Neemias Queta | 1,288 | 30% | 55% | -0.22 |
| Sam Hauser | 1,247 | 29% | 57% | -0.24 |
| Jordan Walsh | 1,049 | 25% | 32% | -0.07 |
| Ron Harper Jr. | 526 | 12% | 6% | +0.10 |
| Nikola Vučević | 512 | 12% | 7% | +0.08 |
| Josh Minott | 464 | 11% | 14% | -0.04 |

- **Collinearity flag** (correlation above 0.7): none. The highest is +0.13 (Anfernee Simons).
- **Condition number** of the on-court indicators of Boston players with at least 500 possessions: 62.6, rank 30 of 30 teams (league median 167.0; higher is more tangled).
- **λ sensitivity** (Test 1): his total runs from +6.43 at 0.25 × λ to +1.37 at 4 × λ, while his rank stays between 21 and 30 of 494. The plan reads strong movement as collinearity only when overlap is also concentrated, which it is not here.

## 4. His ten most-used lineups

| With | Possessions | Points per 100 | Allowed per 100 | Net |
|---|---|---|---|---|
| Brown, White, Queta, Pritchard | 294 | 114 | 99 | +15 |
| White, Simons, Queta, Hauser | 175 | 150 | 90 | +60 |
| Brown, Pritchard, Garza, Scheierman | 167 | 130 | 125 | +5 |
| White, Simons, Queta, Walsh | 111 | 135 | 104 | +31 |
| White, Simons, Garza, Hauser | 109 | 130 | 118 | +11 |
| Brown, Simons, Pritchard, Garza | 88 | 148 | 127 | +20 |
| White, Pritchard, Garza, Scheierman | 77 | 142 | 108 | +34 |
| Brown, Simons, Queta, Pritchard | 74 | 124 | 108 | +15 |
| Vučević, White, Pritchard, Hauser | 63 | 138 | 74 | +63 |
| Vučević, Brown, Pritchard, Harper Jr. | 62 | 81 | 100 | -19 |

The ten hold 29% of his possessions, spread over 203 lineups in all. At these sample sizes the net ratings are mostly noise.

## 5. A closer look at Derrick White

Added after seeing the result, to test it. None of this decides the branch.

Boston per 100 possessions in games Hugo played. "Adjusted" removes shooting luck on threes and free throws (Test 2).

| | On the floor | Possessions | Points per 100 | Adjusted | 2P% | 3P% | Turnovers per play |
|---|---|---|---|---|---|---|---|
| Boston | Hugo and White | 1,021 | 126.2 | 122.4 | 57.1% | 38.2% | 10.4% |
| Boston | Hugo, no White | 1,091 | 120.1 | 118.9 | 55.5% | 36.8% | 12.7% |
| Boston | White, no Hugo | 3,583 | 119.6 | 120.1 | 55.7% | 35.6% | 11.1% |
| Boston | Neither | 1,215 | 121.0 | 119.5 | 52.6% | 37.4% | 10.3% |
| Opponents | Hugo and White | 1,042 | 96.8 | 101.7 | 44.9% | 31.4% | 14.9% |
| Opponents | Hugo, no White | 1,084 | 123.8 | 119.0 | 54.3% | 38.7% | 10.9% |
| Opponents | White, no Hugo | 3,549 | 113.9 | 114.0 | 51.5% | 35.7% | 10.7% |
| Opponents | Neither | 1,216 | 115.0 | 116.1 | 52.6% | 35.6% | 10.7% |

Test 5's factors, with all data and without White (placebo average):

| Factor | Offense, all | Offense, without | Defense, all | Defense, without |
|---|---|---|---|---|
| 2P shooting | +0.56 | +0.28 (+0.38) | +0.93 | -0.20 (+0.59) |
| 3P shooting | +0.56 | +0.02 (+0.34) | +0.38 | -0.70 (+0.22) |
| Turnovers | +0.04 | -0.28 (+0.03) | +0.64 | -0.35 (+0.43) |
| Offensive rebounds (defense: opponents') | +0.68 | +0.61 (+0.45) | -0.26 | -0.58 (-0.17) |
| Free throws | -0.18 | -0.21 (-0.12) | +0.07 | -0.07 (+0.05) |

- **Interval:** without White, his total is -1.49 (80% interval -3.07 to +0.27; offense -0.67 to +1.52, defense -3.22 to -0.74), from 500 resamples of games.
- **Halves of his season**, without White against the placebo average: first half +0.34 against +2.03; second half -1.98 against +0.47. Half a season is shrunk harder, so compare within a half, not with the full-season numbers.
- **Are the placebos fair?** The same check on 89 ordinary pairs (players with similar minutes, a teammate on for 40% to 62% of their possessions) gives falls averaging +0.2 placebo standard deviations with a spread of 1.1; fair placebos give 0 and about 1. The most extreme is 2.8 below; Hugo without White is 4.1 below.

## Method and limits

- 300 placebo shifts, the same ones for every teammate, so the chance across all checks allows for how the teammates overlap. It compares each fall, in placebo standard deviations, with the largest one in every shift.
- The checks look for his value depending on one teammate, or on the top 3 together. They can't see a benefit shared by every lineup he plays in, such as a coach using him only in good spots; Test 7 looks at that.
- A placebo keeps the clumping of shared time but not exactly its length: the possessions removed vary a little from shift to shift.

![Teammate overlap, and Hugo's RAPM without each teammate against placebos](figures/test4_context.png)
