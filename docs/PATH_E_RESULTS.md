# Held-out prediction of retrieval advantage

The frozen source-only diagnostic missed the transfer criterion on both panels. Both policies were evaluated on each of the 192 held-out goals. The eight-feature regression used 87 decisive pairs from 256 source goals, with equal task weight. Its parameters were committed before the held-out runs. [Frozen protocol](PATH_E_PROTOCOL.md) · [Fit](../reports/icml27/path_e/fit.json)

| Held-out panel | Retrieval success | World-model success | Decisive retrieval wins / world-model wins | Diagnostic AUROC, 95% CI | Adjusted permutation p |
|---|---:|---:|---:|---:|---:|
| Push-T, DINO-WM | 7/96 | 18/96 | 10 / 47 | 0.630 [0.423, 0.818] | 0.205 |
| Wall, DINO-WM | 48/96 | 29/96 | 20 / 1 | 0.250 [0.100, 0.400] | 0.553 |

The Wall interval comes from resampling a panel with a single decisive world-model win. It describes ranking against that sampled case and should carry little weight as evidence of inverse prediction. The Push-T curve is uncertain and the state-novelty-only comparator had a higher point estimate of 0.649. Predicting at the reset imposed a fixed information set. The task-specific ranking problem may be different for a diagnostic that sees intermediate feedback.

An aggregate reversal is clear for the tested policies. Retrieval changed success by −11.46 percentage points [−19.79, −4.17] on Push-T and +19.79 points [+11.46, +28.13] on Wall. On the 48 far Wall goals, retrieval solved 10 and the world model solved zero. A planner's aggregate advantage therefore depends on the task in this comparison. That aggregate evidence does not identify which individual goals benefit from retrieval.

The representation shifted along with the policy outcomes. The source standardization clipped the initial goal-distance feature in every DINO-WM goal. Both Wall planners also agreed on the first action in every sampled start, leaving the initial cross-policy support features constant. These are observed distribution shifts. The experiment did not manipulate either feature to determine causation. The Wall test changes environment and encoder family jointly. The Push-T transfer holds the task distribution fixed. Both use categorical one-step planners and simulated reference data, including 128 unlabeled reference states for each held-out checkpoint. [Transfer estimates](../reports/icml27/path_e/transfer.csv) · [Paired policy outcomes](../reports/icml27/path_e/paired_policy_success.csv) · [Feature shift](../reports/icml27/path_e/feature_shift.csv)

**Research decision. Close path E for a generalizable predictive claim on this evidence.** A paper could report this specific transfer failure as a bounded result. The experiments leave a main-track contribution based on predicting relative planner performance unsupported. Keep the complete negative results and keep the original held-out split separate from any future development.

The audit replayed all 896 policy trajectories and verified 7,058 commands. Both held-out panels also passed a two-goal recomputation of the initial features and decisions. Eleven existing regression tests passed. The local reference-bank arrays retain FP16 visual successor features and FP32 search keys. The code regenerates them from the recorded seed sets. Checkpoints and bank arrays are tracked by local files outside the committed outputs. [Output directory](../reports/icml27/path_e/)
