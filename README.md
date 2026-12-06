# TSGMA

Research code accompanying *Three-star Global Macro Association analysis for exploratory screening and the construction of macro association networks* by Hongyue Ma.

TSGMA combines country-mean correlation, covariate-adjusted correlation and within-country temporal analysis. Cumulative stars record concordance across these specified comparisons. The complete estimates, populations and periods provide the basis for interpreting each grade.

## Reproduction

Use Python 3.12 and install `requirements.txt` in a virtual environment. The frozen archive `data/tsgma-data-v1.4.3.zip` supplies aggregate inputs and reference results. The preparation command extracts the inputs to `data/study`; no live download is needed.

```bash
python -m pip install -r requirements.txt
python code/prepare_inputs.py
python code/primary_analysis.py
python code/primary_diagnostics.py
python code/primary_sensitivity.py
python code/simulation.py
python code/validate_primary.py
python -m unittest discover -s tests -v
```

Commands work independently of the current directory. Results are written to `results`; `TSGMA_DATA` and `TSGMA_OUTPUT` override the input and output directories. `OPENBLAS_NUM_THREADS=1` can reduce overhead for small matrix operations. Simulations use 1,000 independent panels under each of 12 scenarios and take longer than the empirical analyses. Set `TSGMA_REPS` only for a shorter development run; such a run does not reproduce the manuscript simulation results.


## Primary analysis

Country means cover 1992–2017 for non-HDL cholesterol and hypertension and 1992–2014 for diabetes. Food, outcome and covariates use identical years within each pair. Complete food and outcome records yield 155–159 countries or regions; GDP and energy availability yield 140–143 adjusted-stage countries. Crude correlations are also reported on those adjusted samples.

Temporal models use outcomes in 1997–2014 and preceding five-year exposure means, with histories beginning in 1992. Every adjusted-stage country is retained. Models include current food supply, current and lagged log GDP and energy, country and year effects, and country-specific linear trends. Quadratic and natural cubic spline trends assess sensitivity to nonlinear trajectories. Each testing family contains all 48 pairs.

The cumulative grades comprise 28 zero-star, 13 one-star, seven two-star and no three-star pairs. Eight additional associations meet the adjusted criterion without meeting the crude criterion. All pairs are evaluated at every stage, allowing cumulative grading to be compared with direct adjusted and temporal screening.

## Sensitivity analyses

The analyses distinguish four sources of variation:

- **Sample membership:** recalculate the crude criterion in each adjusted-stage sample.
- **Country-mean period:** use 1992–2014 means while holding the primary country rosters fixed.
- **Temporal coverage:** fit the lag model to available outcome years in 1992–2014, requiring complete current inputs and preceding five-year histories for every retained year and at least ten eligible years per country. This unbalanced-panel analysis includes 145–149 countries and uses a separate 48-test family.
- **Model specification:** assess nonlinear trends, rank correlations, HC3 inference, exposure curvature, influence, prevalence scale and mutual adjustment for foods.

The first two comparisons retain the primary 1997–2014 temporal model. The exploratory period–lag search evaluates 952 settings on fixed complete-history samples. Its selected 1994–2004 cereal–diabetes example illustrates period selection; it meets the within-setting criterion but fails correction across the full search and nonlinear-trend checks.

Reference estimates are in `reference_results/outcome_periods`. `primary_candidate.csv` gives primary estimates and grades; `primary_comparators.csv` gives the sample-membership and averaging-period comparisons. `reference_results/revision_2` contains the 1990–2014 common-period comparison. `docs/ANALYSIS.md` identifies the scripts and outputs for each scientific question.

## Figures

Radar plots were prepared in Python, scatterplots and descriptive annual area plots in GraphPad Prism 10, and geographic heat maps in Tableau Desktop 2022.2. Panels were assembled in Adobe Illustrator and Python. The public archive includes numerical Prism regression exports; native artwork accompanies the submission package. The 18 displayed countries provide nonprobability descriptive examples. The trajectory atlas uses common axes for all countries eligible for the temporal models of the three displayed pairs.

## Data and citation

Version 1.4.3: doi:10.5281/zenodo.24888254. The release contains aggregate national data and no participant-level records. Code is licensed under MIT; third-party data retain the terms recorded in `data/SOURCES_AND_LICENCES.md`.

## Versions and file verification

The release number identifies the code, documentation and data used together. Cite the release and its DOI when reproducing the analysis. Previous releases remain available in the version history.

`MANIFEST_SHA256.json` records a SHA-256 checksum for each release file. A checksum is calculated from the file contents and can be compared after downloading to check that the file has not changed. The data archive checksums are listed in `data/SHA256SUMS`; they can be checked with `shasum -a 256 -c data/SHA256SUMS` from the repository root.
