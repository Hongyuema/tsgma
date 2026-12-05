# Data and source materials

The archive `data/tsgma-data-v1.4.2.zip` supplies frozen aggregate inputs, data documentation and reference estimates. It is deposited with the code at doi:10.5281/zenodo.24870756. Run `python code/prepare_inputs.py` to extract the files, then follow the repository README.

## Primary dataset

Annual national food availability, health indicators, GDP and total energy are joined by country code and year. Country means cover 1992–2017 for non-HDL cholesterol and hypertension and 1992–2014 for diabetes. Crude samples contain 155–159 countries or regions; adjusted and temporal samples contain 140–143. Temporal outcomes cover 1997–2014, with five-year histories beginning in 1992.

The dietary release combines FAO food-balance estimation procedures used through 2009 and from 2010 onward. The latter procedure can use previous supply, changes in real GDP, population and demand elasticities to estimate missing food quantities. Economic information may therefore enter both the dietary estimates and the study covariates. The frozen source metadata preserve the provider's definitions and processing information.

## Complementary datasets

The country-summary dataset supports GDP- and schooling-adjusted comparisons. Some of its contextual fields lack complete source-vintage information, and the cereal field has an unresolved aggregation formula. The primary annual models use explicit FAO item definitions, including the complete cereal group excluding beer (2905).

Common-period analyses, the complete exploratory period search and available-observation temporal estimates are stored separately, with their populations and periods identified. The selected 1994–2004 cereal–diabetes interval illustrates sensitivity to period selection.

## Measurement and reuse

Food supply measures national availability, and health series contain population estimates. Country-level associations describe variation in these aggregate indicators. Source-specific licences and attribution requirements are recorded in `data/SOURCES_AND_LICENCES.md`.
