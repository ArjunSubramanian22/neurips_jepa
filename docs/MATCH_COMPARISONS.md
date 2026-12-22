# Exploratory common-start assignment comparisons

Predicted H5 model assignment minus force-centroid baseline, in tie-adjusted assignment credit. Positive favors the model. Each range spans five historical checkpoints for one objective on the same episodes, not five independent datasets.

| Variant | Episode seed | n | JEPA range | MSE range |
|---|---:|---:|---:|---:|
| reversal | 20261222 | 60 | 0.0167 to 0.0500 | 0.0500 to 0.0500 |
| scale | 20261222 | 60 | -0.0167 to 0.0500 | 0.0500 to 0.0500 |
| scale | 20261224 | 120 | -0.0458 to 0.0375 | 0.0292 to 0.0458 |
| rotation | 20261222 | 60 | 0.0333 to 0.0667 | 0.0500 to 0.0667 |
| rotation | 20261224 | 120 | 0.0250 to 0.0500 | 0.0417 to 0.0500 |
| zero | 20261222 | 60 | 0.0167 to 0.0667 | 0.0667 to 0.0667 |
| zero | 20261224 | 120 | 0.0083 to 0.0417 | 0.0417 to 0.0500 |
| medium_scale | 20261222 | 60 | -0.1583 to -0.0417 | -0.2250 to -0.0750 |
| medium_scale | 20261224 | 120 | -0.2708 to -0.0708 | -0.3292 to -0.1875 |
| persistent_scale | 20261222 | 60 | -0.0167 to 0.0500 | 0.0333 to 0.0667 |
| persistent_scale | 20261224 | 120 | -0.0250 to 0.0417 | 0.0167 to 0.0500 |
| time_reversal | 20261222 | 60 | 0.0167 to 0.3667 | 0.3333 to 0.4333 |
| time_reversal | 20261224 | 120 | 0.1000 to 0.2167 | 0.3667 to 0.4333 |

Both model and baseline use the two goal images jointly; this is assignment, not closed-loop control. The baseline aligns net force difference with goal-density-centroid difference, while model scores use model-specific goal embeddings. Time reversal preserves the action integral and the force baseline ties. Medium and persistent are configuration shifts within the same simulator. The inputs and analyses were exploratory, not preregistered.

Source: `reports/icml27/parallel_pairs_20261221/audit_{family}.csv` for reversal, scale, rotation, zero and time_reversal; `reports/icml27/env_transfer_20261222/audit_{family}.csv` for medium_scale and persistent_scale. All 780 point estimates across these seven audits were independently recomputed from raw per-episode means to below 1e-12 absolute difference. Conditional episode-bootstrap intervals are in those audits, but were not independently checked or adjusted for multiple comparisons. These ranges do not constitute a significance, novelty, or generalization claim.

## Contact-position reversal (exploratory)
Source: `reports/icml27/parallel_pairs_20261221/audit_contact_reversal.csv`. The pair preserves the five force vectors and reverses contact positions; the force-centroid assignment comparator ties by construction. Both goals are used jointly in the transductive assignment.

Ranges below are the minimum and maximum predicted-H5 assignment credit minus tie credit across five historical checkpoints, not confidence intervals or independent replicates:

| Sample | JEPA | MSE |
|---|---:|---:|
| seed 20261222, n=60 | +0.3500 to +0.4500 | +0.3500 to +0.4000 |
| seed 20261224, n=120 | +0.3583 to +0.4083 | +0.4167 to +0.4500 |

`icml27/verify_match_means.py` independently recomputed the 120 point estimates. `icml27/verify_match_intervals.py` separately reconstructed their fixed-seed episode-bootstrap numerical endpoints (maximum difference 5.77e-17); a deliberately shifted bound was rejected. This reproduces the calculation, not the statistical coverage. Intervals condition on each checkpoint, reuse episodes across checkpoints, and are uncorrected for multiplicity. The tie baseline is weak: other spatial/contact shortcuts have not been excluded. These results do not establish closed-loop skill, independent-environment generalization, significance or novelty.
