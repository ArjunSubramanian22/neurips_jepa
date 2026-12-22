# WMHS evaluation source

Copied verbatim from [neurips_WMHS at 7b2f68d](https://github.com/ArjunSubramanian22/neurips_WMHS/tree/7b2f68d5a54275bb95d64eed22013e10acd43cee/WMHS_Anonymous_Artifact/src/patientwm). Retain the MIT license included here. The original paths below are relative to WMHS_Anonymous_Artifact.

* src/patientwm/uncertainty/metrics.py supplies calibration, frozen coverages, ranking, correlations and high-error AUROC.
* src/patientwm/robustness/perturbations.py supplies training-only context statistics and mask sizing.

The adapter lives in ../reliability.py. It uses initial observation pixels as contexts, independent reset groups, model disagreement over action ranks, and simulator regret. The central spatial mask is specific to the raster and replaces a temporal block. The original clinical data, fitted models and reported results are excluded. The old participant-level unit and dropout score do not apply to these planners. Requires numpy and scikit-learn (tested with 1.9.0).
