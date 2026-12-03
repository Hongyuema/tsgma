# TSGMA

Research code accompanying *Three-star Global Macro Association analysis for exploratory screening and the construction of macro association networks* by Hongyue Ma.

Version 1.4.0 uses outcome-specific country-mean periods and a common temporal interval. Stars record concordance under a specified cumulative rule. They are not probabilities of truth or a universal ranking of scientific credibility.

## Reproduction

Use Python 3.12 and install `requirements.txt` in a virtual environment. The frozen archive `data/tsgma-data-v1.4.0.zip` supplies aggregate inputs and reference results. The preparation command extracts the inputs to `data/study`; no live download is needed.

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

## Primary specification

Country means cover 1992–2017 for non-HDL cholesterol and hypertension and 1992–2014 for diabetes. Within a pair, food, outcome and covariates use identical years. Complete food and outcome records yield 155–159 countries; GDP and energy availability yield 140–143 adjusted-stage countries. Crude correlations are also reported on those adjusted samples.

Temporal outcomes cover 1997–2014, using mean exposure over the preceding five years and histories beginning in 1992. All adjusted-stage countries are retained. Models include current food, current and lagged log GDP and energy, country/year effects and country-specific trends. Linear trends define the primary rule; quadratic and natural cubic spline models assess trend sensitivity. Every testing family includes all 48 pairs.

Primary counts are 28 zero-star, 13 one-star, seven two-star and no three-star pairs. Eight adjusted-only associations fail the crude gate. The main and matched-sample results estimate different quantities and must be read with their samples, periods and uncertainty.

## Reference results and alternatives

`reference_results/outcome_periods` contains the version 1.4.0 reference outputs. The primary file is `primary_candidate.csv`; its filename is retained for reproducibility, but these are the primary estimates. `primary_comparators.csv` isolates crude-sample restriction and a common 1992–2014 mean period. The earlier-start available-case analysis uses 1992–2014 outcomes and separate country-year populations.

`reference_results/revision_2` and earlier scripts preserve the preceding common-period and historical supplementary analyses. They are not the version 1.4.0 primary specification. The selected 1994–2004 cereal–diabetes example remains exploratory and fails full-search correction and nonlinear trend checks.

## Figures

Native Prism projects accompany the submission package; the public archive includes regression exports for numerical verification. Scatterplots use the primary means. The annual curves use the frozen source series; the 18 displayed countries are nonprobability examples. The atlas shows every temporal-eligible country for the corresponding three pairs over 1997–2014. The original geographic-map artwork is retained as descriptive context at the author's request; its source Tableau workbook was not recovered. Do not use its raster colours as numerical inputs. Assembly records preserve working paths and are distinct from the portable numerical commands.

## Data and licensing

Code is licensed under MIT. Aggregate third-party data retain their source-specific terms; see `data/LEGACY_SOURCES_AND_LICENCES.md`. No individual participant records are included. Version 1.4.0: doi:10.5281/zenodo.24787429. The earlier version 1.2.0 remains available at doi:10.5281/zenodo.24527413. The retained version 1.3.0 data archive belongs to the preceding specification.
