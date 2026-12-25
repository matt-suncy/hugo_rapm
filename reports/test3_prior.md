# Test 3: prior location and strength (H4)

**Decision:** Both prior location and strength drive LEBRON's number (branch `location_and_strength`).

Hugo's box stats alone predict **-2.82** on offense (80% interval -3.99 to -1.76), lower than 95% of the 494 players with at least 500 possessions. Blending that with Hugo's RAPM signal (+3.22) gives LEBRON's -2.0 when the signal gets **14%** of the weight. The same branch fires in 82% of 500 resamples (partial 18%, something_else 0%); the rest are mostly draws whose prior sits above LEBRON's number, where no weight works.

The 14% depends on how the prior is built. Across our three versions and three readings of the signal it runs from 1% to 24%. The plan's own version puts the prior at -2.08, already LEBRON's number, so it leaves almost no weight for the signal. Every version is low, and the branch is the same.

The rule, in `config.yaml` `test3`, was written before Hugo's prior was computed; the numbers are our choices, not the plan's. "Strongly negative" is a prior at or below -1.0, "low" is a weight of at most 50%, and "near 0" is a prior at or above -0.5. We already knew LEBRON's number, Hugo's RAPM at every λ and, from Test 5, most of Hugo's shooting and rebounding rates.

## Location or strength?

Hugo's offensive estimate for each prior and strength. Scale 0 is ordinary RAPM (prior mean 0), scale 1 the full box prior; 1x is RAPM's usual λ (3000).

| Target | Prior scale | 0.25x | 0.5x | 1x | 2x | 4x | 8x | 16x |
|---|---|---|---|---|---|---|---|---|
| Raw points | 0 | +3.22 | +2.38 | +1.65 | +1.09 | +0.69 | +0.42 | +0.24 |
| Raw points | 0.5 | +2.60 | +1.53 | +0.58 | -0.15 | -0.65 | -0.97 | -1.17 |
| Raw points | 1 | +1.97 | +0.68 | -0.49 | -1.40 | -2.00 | -2.37 | -2.58 |
| Luck-adjusted points | 0 | +1.76 | +1.29 | +0.89 | +0.60 | +0.39 | +0.25 | +0.15 |
| Luck-adjusted points | 0.5 | +1.13 | +0.44 | -0.18 | -0.64 | -0.95 | -1.14 | -1.26 |
| Luck-adjusted points | 1 | +0.51 | -0.41 | -1.25 | -1.88 | -2.30 | -2.54 | -2.67 |

- **Strength alone can't do it.** With a prior of 0, more shrinkage only pulls the estimate toward 0: +0.24 at 16x.
- **Location alone gets part of the way.** At the usual strength the full prior moves it from +1.65 to -0.49. Reaching -2.0 there would take a prior 1.7 times as large.
- **Together they reach it**, at about 4.0x the usual strength on raw points and 2.4x on luck-adjusted points.
- **Is that a plausible strength?** The λ that best predicts held-out 2025-26 games with a box prior is 2.0x (earlier seasons' box stats) to 2.7x (same-season), so the luck-adjusted strength is ordinary and the raw one is on the heavy side.

At 1x, Hugo's own possessions carry 36% of the weight in the offensive estimate; at 4x, 13%. With the full prior at 1x the 80% interval over games is -1.85 to +0.74 raw and -2.22 to -0.27 luck-adjusted (prior held fixed).

![Prior location and strength](figures/test3_prior.png)

## Implied weight on Hugo's RAPM signal

`w` in -2.0 = w × signal + (1 − w) × prior. The signal is Hugo's offensive RAPM at 0.25x λ, where little shrinkage is left. "None" means the prior is above LEBRON's number, so no blend with a positive signal gets there.

| Prior mean | Value | Signal +3.22 (raw) | Signal +1.76 (luck-adjusted) | Signal +1.65 (raw, 1x) |
|---|---|---|---|---|
| Our prior, stabilized box stats (decides) | -2.82 | 14% | 18% | 18% |
| Our prior, raw box stats | -3.13 | 18% | 23% | 24% |
| Regression on finished RAPM (the plan's version) | -2.08 | 1% | 2% | 2% |
| Assumed -1.0 | -1.00 | none | none | none |
| Assumed -2.0 | -2.00 | 0% | 0% | 0% |
| Assumed -2.5 | -2.50 | 9% | 12% | 12% |
| Assumed -3.0 | -3.00 | 16% | 21% | 22% |
| Assumed -4.0 | -4.00 | 28% | 35% | 35% |

Over the resamples, the prior is below LEBRON's number 83% of the time, and then the middle 80% of weights runs from 4% to 34%.

## Where the prior comes from

Hugo's rates are padded and shown against the league, in percentage points. Contributions add up to the offensive prior before centring (+0.15 is then taken off so the league averages 0).

| Box stat | Hugo's rate vs league | Unpadded | Offense | Offense, unpadded | Defense |
|---|---|---|---|---|---|
| Usage | -8.4 | -8.8 | -1.31 | -1.38 | +0.98 |
| True shooting | -0.7 | -2.0 | -0.21 | -0.64 | -0.02 |
| Assists | -3.3 | -3.5 | -1.74 | -1.84 | -0.83 |
| Turnovers | +0.5 | +0.7 | -0.14 | -0.20 | -0.06 |
| Offensive rebounds | +1.0 | +1.1 | +0.38 | +0.39 | -0.05 |
| Defensive rebounds | +1.9 | +2.0 | -0.12 | -0.13 | +0.57 |
| Steals | +0.2 | +0.3 | +0.10 | +0.13 | +0.27 |
| Blocks | +0.0 | +0.0 | +0.00 | +0.00 | +0.00 |
| Share of shots from 3 | +5.5 | +5.6 | +0.27 | +0.27 | +0.04 |
| Free throw rate | -9.1 | -11.3 | +0.11 | +0.14 | -0.29 |

Low usage and few assists supply -3.05 of it; true shooting supplies only -0.21. So the prior marks Hugo down mainly for a small offensive role, not for missing shots.

| Version | Offense | Defense |
|---|---|---|
| Stabilized box stats (decides) | -2.82 | +0.64 |
| Same coefficients, Hugo's unpadded box stats | -3.23 | +0.66 |
| Trained and applied on unpadded box stats | -3.13 | +0.65 |
| Regression on finished RAPM (the plan's version) | -2.08 | +0.57 |

Padding Hugo's box stats raises the offensive prior by 0.41.

## How the prior was built, and how far to trust it

- **Training.** 527 players with at least 8,000 possessions over 2018-19 to 2024-25. 2025-26 is left out, so Hugo's own results aren't in the coefficients. Everyone else shares one replacement level.
- **Joint fit.** Regressing finished RAPM on box stats, as the plan describes, understates the coefficients because that RAPM has already been pulled toward 0. We fit box stats and player effects together instead. The plan's version is in the tables; its correlation with RAPM for players left out of the fit is 0.75 on offense and 0.54 on defense.
- **It predicts better than no prior.** On held-out games the squared error falls by 3.4 in the training seasons. In 2025-26 it falls by 6.9 using only earlier seasons' box stats (5.3 at half scale). Same-season box stats give 14.4, but they include the held-out games, so that number is too good. For scale, ordinary RAPM improves on using no player information by 27.0.
- **Defense doesn't line up as well.** The defensive prior is +0.64. With the full prior at 4x, where raw offense is -2.00, defense is +1.21 against LEBRON's +1.8. The defensive grid is below.
- **Limits.** LEBRON's real prior and weights aren't public. It also adjusts for role and luck, so this shows that a prior like ours is enough to produce its number, not that LEBRON works this way. The signal at 0.25x λ is still partly shrunk; a purer one would be larger and make the implied weight lower. The intervals cover Hugo's box-stat noise, the coefficients and game-to-game noise (drawn independently), not the choice of box stats.
- **DARKO is measuring a different thing.** It is mostly a box-score model with plus-minus as a secondary input, and box stats are data that accumulate every game, so "prior strength" describes it poorly. This test explains LEBRON, not DARKO.

Defensive estimate, same grid:

| Target | Prior scale | 0.25x | 0.5x | 1x | 2x | 4x | 8x | 16x |
|---|---|---|---|---|---|---|---|---|
| Raw points | 0 | +3.21 | +2.51 | +1.76 | +1.13 | +0.68 | +0.39 | +0.22 |
| Raw points | 0.5 | +3.20 | +2.58 | +1.91 | +1.35 | +0.95 | +0.68 | +0.52 |
| Raw points | 1 | +3.19 | +2.66 | +2.07 | +1.57 | +1.21 | +0.97 | +0.83 |
| Luck-adjusted points | 0 | +2.66 | +2.16 | +1.57 | +1.05 | +0.65 | +0.38 | +0.22 |
| Luck-adjusted points | 0.5 | +2.65 | +2.23 | +1.73 | +1.27 | +0.91 | +0.67 | +0.52 |
| Luck-adjusted points | 1 | +2.64 | +2.31 | +1.89 | +1.49 | +1.18 | +0.96 | +0.83 |

Padding constants estimated for this test (possessions, or shots for 3-point share). They are the geometric mean of two of the plan's three methods; split-half was skipped, unlike for the seven in `stabilize_k.csv`, which are used as they are:

| Box stat | Beta-binomial | Next-season error | Used |
|---|---|---|---|
| Usage | 49 | 200 | 99 |
| Assists | 74 | 200 | 122 |
| Defensive rebounds | 105 | 200 | 145 |
| Steals | 641 | 750 | 693 |
| Blocks | 189 | 300 | 238 |
| Share of shots from 3 | 3 | 10 | 6 |
