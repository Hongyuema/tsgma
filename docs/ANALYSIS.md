# Analysis specification

## Data and eligibility

`code/prepare_inputs.py` extracts the frozen inputs and reference outputs. Annual data are joined by country code and year. The source frame contains 192 geographic codes, including all 159 units in the descriptive map roster. Primary country means cover 1992–2017 for non-HDL cholesterol and hypertension and 1992–2014 for diabetes, with matched years for food, outcome and covariates within each pair. Complete records determine the sample at each stage.

## Correlation and temporal models

`code/primary_analysis.py` estimates crude Pearson correlations and partial correlations adjusted for log mean GDP and mean total energy. The respective sample ranges are 155–159 and 140–143 countries. Each crude and adjusted specification uses a separate BH family containing all 48 pairs.

Temporal models retain all adjusted-stage countries over 1997–2014. Food and energy are expressed per 100 kcal/person/day. Current exposure and its preceding five-year mean enter with current and preceding five-year log GDP and energy, country and year effects, and country-specific trends. Country-clustered inference accounts for serial dependence within countries, with a finite-sample correction based on full model rank.

One star requires crude BH q<0.05. A one-star pair receives two stars when adjusted BH q<0.05 and the direction is unchanged. For three stars, all three estimates must agree in direction and the maximum of their unadjusted two-sided P values must pass Holm correction across 48 pairs. A direction mismatch gives a conjunction P of 1. All pairs are fitted at every stage before cumulative grades are assigned. This complete evaluation allows direct adjusted and temporal detection to be compared with cumulative screening.

## Sensitivity analyses

`code/primary_diagnostics.py` evaluates rank correlations, HC3 intervals, exposure curvature, country influence, logit-transformed prevalence and joint food models. The poultry-for-red-meat contrast exchanges 10 kcal/person/day at fixed total energy and the remaining foods.

`code/primary_sensitivity.py` distinguishes sample membership, averaging period, temporal coverage and trend specification. Recalculating crude correlations in adjusted samples isolates country selection. Recalculating country means over 1992–2014 on fixed rosters isolates the averaging period; both comparisons retain the primary temporal model. The 1992–2014 unbalanced-panel model retains only years with complete current observations and five-year input histories, requiring ten eligible years per country. Its estimates describe a broader population with unequal follow-up.

A primary third-star finding is classified as supported under nonlinear adjustment only when a natural cubic spline trend model also meets the full 48-pair Holm conjunction in the same direction. Otherwise it is classified as trend-sensitive. Quadratic trends provide an intermediate comparison.

The exploratory period search evaluates 136 intervals of at least ten consecutive outcome years within 1990–2014 and seven lag definitions, giving 952 settings and 45,696 pair-by-setting tests. Each setting recalculates all stages on fixed pair-specific complete-history samples. Both within-setting and full-search corrections are reported. The selected 1994–2004 cereal–diabetes interval is an illustration of period selection.

## Simulation

`code/simulation.py` generates 1,000 independent panels under each of 12 scenarios. Panels contain 90 countries, 31 input years, 16 foods and three outcomes, supporting the country-mean and temporal period lengths used in the empirical application. Scenarios evaluate null, current and delayed signals, suppression, opposing analytical scales, nonlinear shared trends, measurement error and regional dependence. Outputs include every grade, direct-screen detection, coefficient bias, interval coverage and Monte Carlo uncertainty.

## Complementary analyses

The following pipeline provides country-summary, common-period and source-comparison results. Each output identifies its own variable definitions and eligibility rules.

| Purpose | Scripts | Results |
| --- | --- | --- |
| Country-summary associations and source concordance | `audit_analysis.py`, `recover_outcomes.py` | GDP and contextual adjustment; source-year matching |
| Common 1992–2014 interval | `reconstruct_annual.py` | Annual panel, country rosters and contemporaneous models |
| Common 1990–2014 grading | `grade_extended_period.py`, `third_star.py` | Complete-history eligibility and cumulative grades |
| Observation periods and lags | `search_periods.py`, `fixed_lags.py` | Complete period search and fixed-offset comparisons |
| Covariates and dependence | `current_food_models.py`, `current_model_diagnostics.py`, `regional_years.py` | Joint foods, residual diagnostics and region-year effects |
| Analytical scale and dietary contrasts | `paired_slopes.py`, `compare_scales.py`, `meat_contrast.py`, `within_meat_contrast.py` | Between- and within-country estimates; equal-energy contrasts |
| Simulation benchmarks | `simulate_screen.py`, `panel_benchmark.py`, `third_star_benchmark.py` | Country-mean, annual and fixed-input experiments |
| Numerical verification | `verify_*.py` | Independent calculations and model diagnostics |

`code/reproduce.py` runs this pipeline in dependency order. `third_star.fit` operates on complete balanced panels; the unbalanced temporal sensitivity model uses a separate estimator. The descriptive 18-country trajectories use the annual sources, while the formal grades use full pair-specific eligible samples.
