# Aggregate inputs and reference results

`tsgma-data-v1.4.3.zip` contains frozen inputs and numerical reference results for the dietary application of TSGMA. Extract it with `python code/prepare_inputs.py` from the repository. The README at the repository root gives the complete analysis commands.

| Directory after extraction | Contents |
| --- | --- |
| `data/study/annual_sources` | Food supply, total energy, cereal, GDP and health series, with source metadata |
| `data/study/inputs` | Country summaries, WHO diabetes records, geographic classifications and supplementary covariates |
| `data/study/historical_sources` | Source workbooks and dietary exports for country-summary comparisons |
| `data/study/grading_1990_2014` | Complete-history panel, eligibility and estimates for the common 1990–2014 comparison |
| `data/study/period_search` | All 952 period–lag settings and their estimates |
| `reference_results/outcome_periods` | Outcome-specific primary estimates, eligibility, diagnostics, comparisons and simulations |
| `reference_results/revision_2` | Common-period reference estimates |

Country-summary and annual-source analyses have different definitions and eligibility rules. Their populations and periods are recorded with the estimates. The primary analysis uses documented annual food, health, GDP and energy records. Older versioned archives retain the inputs associated with their respective releases.

All records are national aggregates. Source-specific rights and attribution requirements appear in `SOURCES_AND_LICENCES.md`. Version 1.4.3 is deposited at doi:10.5281/zenodo.24888254.
