# TSGMA research data, version 1.2.0

Hongyue Ma. 2026. TSGMA: data and code for macro association analysis.

This archive contains the frozen numerical inputs and reference results for the dietary application of Three-star Global Macro Association analysis. It supports reproduction of all numerical analyses, including eligibility assessment, country-mean associations, temporal models, sensitivity analyses, simulations and the complete period search. No participant-level records are included.

Version-specific data and code deposit: doi:10.5281/zenodo.24527413.

The framework uses cumulative grading. This example evaluates all 48 pairs at every stage so that findings excluded by sequential screening remain visible. The supplied code is the complete reference implementation, not an optimized early-stopping implementation.

## Reproduction

Use the code in Hongyuema/tsgma, version 1.2.0, and the pinned Python environment described in its README. From the code repository:

```bash
python code/reproduce.py --analysis-only \
  --archive /path/to/tsgma-data-v1.2.0 \
  --output /path/to/new-reconstruction
```

The output directory must be new. The runner first checks SHA-256 hashes, then rebuilds the analyses in that directory and compares all 116 numerical tables and four analysis-metadata records. It does not download replacement data. The public archive excludes publication artwork and published source documents. The numerical observations in eight historical Prism projects are supplied as lossless CSV exports; the original project formatting is not needed for the statistical calculations.

## Contents

| Directory | Contents |
| --- | --- |
| `inputs` | Historical country-mean workbook, frozen WHO diabetes query, World Bank regional classifications and supplementary covariate series |
| `annual_sources` | Frozen dietary, total-energy, cereal, GDP and health series, with source metadata |
| `historical_sources` | Historical workbooks and dietary export used to reconstruct country means and source definitions |
| `historical_plot_inputs` | Numerical observations from eight descriptive time-series examples and the alcohol-source workbook |
| `grading_1990_2014` | Primary annual panel, pair-specific eligibility, grades and timing checks |
| `period_search` | All 952 period–lag settings and their estimates, including unsuccessful settings |
| Other analysis directories | Country-mean results, sensitivity analyses, diagnostics, simulations and source comparisons |

Reference results allow numerical comparison with a fresh execution of the analyses. Historical country summaries and harmonized annual inputs are stored separately because their definitions, source releases and coverage differ. Source vintages are incomplete for some historical country-mean fields. These secondary comparisons are distinguished from the primary models, which use documented annual food, outcome, GDP and energy records. The manifest gives checksums for the distributed files.
