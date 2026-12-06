# Numerical verification

## Primary estimates

`code/validate_primary.py` checks eligibility, model estimates, multiplicity corrections and cumulative grades against independent calculations. Explicit full-dummy regressions reproduce nine linear, quadratic and spline temporal fits and their country-clustered covariance matrices. Primary reference estimates and native Prism regression exports are stored in `reference_results/outcome_periods`; all 48 Prism fits agree in sample size and displayed R-squared.

Unit tests cover the cumulative criteria, direction agreement, the maximum-P conjunction, complete testing families and the temporal projection. Continuous integration extracts the frozen study inputs, runs the unit tests, recalculates the primary estimates and checks them against the reference results.

## Supplementary numerical reconstruction

The complete supplementary pipeline reproduced 116 numerical tables: 108 were byte-identical and eight agreed within relative tolerance 1e-9 and absolute tolerance 1e-12. All four analysis-metadata comparisons passed. File-level comparisons are recorded in `cumulative_reproduction_report.csv` and `public_data_reproduction_report.csv`.

Checks include the 1990–2014 cumulative grades, timing comparisons, all 952 exploratory settings, and the fixed-input simulation benchmark. The exploratory search contains 17 within-setting third-star findings for cereals and diabetes, with none surviving full-search correction. The fixed-input current-and-delayed scenario assigns three stars in 550 of 600 designated-pair evaluations and none of the other 9,000 evaluations.

## Scope of verification

These checks assess computational reproducibility and agreement between implementations. Statistical performance is evaluated by the generating scenarios described in `ANALYSIS.md`, with 1,000 independent panels for each of 12 scenarios. Country-clustered uncertainty relies on independence between country residuals; the regional-dependence scenarios examine sensitivity to departures from that assumption.
