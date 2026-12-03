# TSGMA

Research code accompanying *Three-star Global Macro Association analysis for exploratory screening and the construction of macro association networks* by Hongyue Ma.

Version 1.3.0 supplies the unified primary analysis and expanded methodological evaluation for the second revision. Stars record concordance under a specified rule; they are not probabilities of truth or a universal ranking of scientific credibility. Adjusted and temporal results are retained independently of the crude gate.

## Installation

Use Python 3.12 and the versions in `requirements.txt`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the primary analysis

The frozen archive is `data/tsgma-data-v1.3.0.zip`. The extraction command creates `data/study` and the reference-result directories. No live download is required. Run from this repository:

```bash
python code/prepare_inputs.py
python code/empirical.py
python code/diagnostics.py
python code/simulation.py
python code/validate.py
```

The empirical command builds the 192-code source frame, applies pair-specific eligibility, and estimates the 1990–2014 primary, 1992–2014 sensitivity and selected-window models. The diagnostics command calculates primary-sample diagnostics, mutually adjusted food models, a specified equal-energy contrast and available-case temporal models. The simulation command generates 1,000 independent designs for each of 12 scenarios and reports every grade, direct-screen performance and Monte Carlo uncertainty. Runtime depends on the numerical library and available hardware. Setting `OPENBLAS_NUM_THREADS=1` avoids overhead from small multithreaded matrix operations.

Outputs are written to `results`. Set `TSGMA_DATA` and `TSGMA_OUTPUT` to use other input and output locations. Reference outputs for the manuscript are in `reference_results/revision_2`. The validation command independently checks trend-model projections against full-dummy regressions, multiplicity calculations, sample counts, native Prism fits and simulation records. Tests for the original balanced estimator and grading rule can also be run with `python -m unittest discover -s tests -v`.

## Analytical populations

The primary models use 119–122 countries per pair, with outcomes in 1990–2014 and complete histories beginning in 1985. All three grading stages use identical countries within a pair. A 1992–2014 comparison retains the same countries. Available-case temporal models use 145–149 countries with at least ten eligible outcome years and complete five-year histories for each retained observation. They estimate relationships in a different population and do not replace primary grades.

## Figures

Native Prism projects and complete panels accompany the submission archive. The public data archive includes regression exports for numerical verification. Scatterplots use primary pair-specific country means. The annual curves are descriptive examples and do not determine grades. The accompanying atlas includes every primary-eligible country for each of the three displayed pairs with common axes. The original figure arrangement is retained.

## Supplementary and historical analyses

Earlier scripts and frozen outputs are retained for the alternative-sample analyses identified in the supplement. They must not be mistaken for the primary version 1.3.0 estimates. The original cereal country means have no fully recovered formula; the primary analysis uses FAO item 2905 explicitly. The selected 1994–2004 result remains exploratory and fails full-search correction and nonlinear-trend checks.

## Data and licensing

Code is licensed under MIT. Source data retain their original terms; see `data/LEGACY_SOURCES_AND_LICENCES.md`. Source identifiers, definitions and eligibility are documented in the manuscript supplement and data dictionary. This repository contains aggregate national data, with no individual participant records.

## Citation and versions

Record version 1.3.0 when using the analyses for this revision. Version 1.2.0 remains archived at doi:10.5281/zenodo.24527413 and implements the earlier cumulative analysis. That DOI does not identify the new results. See `CHANGELOG.md` for the version differences.
