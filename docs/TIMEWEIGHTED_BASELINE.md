# Exploratory time-weighted force baseline

For the common-start temporal-reversal pairs, compare the two suffixes by the dot product of their time-weighted force difference and the difference of the two observed goal-density centroids. Weights are fixed at [5,4,3,2,1]/3, motivated by a constant-acceleration displacement approximation; no parameters were fit. A score above 1e-8 gets one-to-one assignment credit 1, below -1e-8 gets 0, and otherwise 0.5. This is transductive: it uses both final goal images jointly, as does the model assignment metric. It is not a control policy.

The original and reversed suffixes have equal total action vectors, so the uniform net-force centroid baseline ties by construction. The time-weighted comparator tests whether those pairs nevertheless expose a simple linear order cue. Its near-ceiling performance warns against interpreting a gain over the uniform-force tie as evidence of sophisticated temporal understanding.

| Regime / episodes | Baseline credit (ties) | Predicted-H5 JEPA minus baseline range | MSE minus baseline range |
|---|---:|---:|---:|
| high / 60 | 1.000 (0) | -0.4833 to -0.1333 | -0.1667 to -0.0667 |
| high / 120 | 1.000 (0) | -0.4000 to -0.2833 | -0.1333 to -0.0667 |
| medium / 60 | 0.9833 (0.0333) | -0.3833 to -0.1333 | -0.3000 to -0.0667 |
| medium / 120 | 0.9917 (0) | -0.3167 to -0.1750 | -0.2583 to -0.1583 |
| persistent / 60 | 1.000 (0) | -0.4833 to -0.1000 | -0.2833 to -0.0833 |
| persistent / 120 | 1.000 (0) | -0.3333 to -0.2500 | -0.2250 to -0.1167 |

Each range spans five historical checkpoints for that objective, evaluated on shared episodes; they are not independent trials. Episodes use seeds 20261222 and 20261224 in the same simulator, not independent environments. Regime shifts vary configuration. Goal embeddings are model-specific; the baseline instead uses image centroids. These are exploratory comparisons, not causal, closed-loop, novelty or generalization claims. Bootstrap intervals are conditional on each checkpoint, uncorrected for multiplicity and not independently verified.

Implementation: icml27/temporal_force_baseline.py. Two synthetic tests cover equal-integral order, swaps, ties, paired binding and invalid inputs. Six summary CSVs are reports/icml27/parallel_pairs_20261221/timeweighted_*n*.csv. Independently recomputing centroid/force scores and episode-paired means with icml27/verify_timeweighted.py verified all 120 point estimates, maximum absolute difference 9.50e-17. This check does not verify the bootstrap intervals.

Reproduce verification: OPENBLAS_NUM_THREADS=1 python3.13 -m icml27.verify_timeweighted reports/icml27/parallel_pairs_20261221/timeweighted_*n*.csv
