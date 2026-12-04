# Data and source materials

The current numerical inputs and reference results are distributed in `data/tsgma-data-v1.4.0.zip`. Version 1.4.1 revises documentation and retains those data and numerical results unchanged. The corresponding code and data deposit is doi:10.5281/zenodo.24813926.

## Primary analysis

Run `python code/prepare_inputs.py` to extract the frozen inputs. The repository README gives the analysis and verification commands. Source files contain country-level aggregates, with no participant-level records. The data README describes the archive structure and source-specific terms of reuse.

Country means cover 1992–2017 for non-HDL cholesterol and hypertension and 1992–2014 for diabetes. Crude samples include 155–159 countries or regions; the adjusted samples include 140–143. Temporal outcomes cover 1997–2014, using exposure histories from 1992 and retaining all adjusted-stage countries. The 48 primary grades comprise 28 zero-star, 13 one-star, seven two-star and no three-star pairs.

## Historical comparisons

Earlier versioned archives and reference results retain the historical country means, common-period analyses and complete exploratory period search. Their periods, samples and variable definitions differ from the current primary specification. The 1994–2004 cereal–diabetes example illustrates sensitivity to observation-period selection; it does not survive correction across the full search or nonlinear-trend checks.

Some historical country-mean source vintages remain incompletely documented. Those fields are used for secondary comparisons; primary models use documented annual food, outcome, GDP and total-energy series.

## Interpretation and reuse

Food supply represents availability rather than measured individual intake. Health series are population estimates. The associations do not establish individual effects, causal direction or intervention effects. Source-specific rights and conditions are recorded in `data/SOURCES_AND_LICENCES.md`; the code licence does not replace those terms.
