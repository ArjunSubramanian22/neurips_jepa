# Learned reachability improves closed-loop planning on two tasks

The reachability cost cleared the frozen development criterion on 192 fresh goals. Both learned heads were frozen before the assessment. All planners used the same held-out resets within each task. [Protocol](PATH_C_PROTOCOL.md) · [Paired results](../reports/icml27/path_c/paired.csv)

| Planner | TwoRoom detours | Hard Push-T |
|---|---:|---:|
| Tuned latent world model | 4/96 | 7/96 |
| Tuned empirical rollout | 6/96 | 4/96 |
| Direct retrieval | 19/96 | 3/96 |
| Previously tuned elapsed-time control | 30/96 | 3/96 |
| Frozen absolute-cost scorer | 24/96 | 10/96 |
| Same-data temporal-distance scorer | 74/96 | 31/96 |
| Learned reachability cost | **83/96** | **32/96** |

## Effect estimates

Against the frozen absolute-cost scorer, reachability gained **61.46 percentage points** in TwoRoom (paired 95% interval [51.04, 71.88]) and **22.92 points** in hard Push-T [14.58, 32.29]. Against the best previously tuned fixed comparator in each task, gains were 55.21 points [43.75, 65.63] and 26.04 points [15.63, 36.46]. All four primary comparisons passed the five-point and positive-interval rule. Holm-adjusted exact McNemar p-values were below 0.000011. Mean physical error fell by 46.95 px versus absolute scoring in TwoRoom and by 26.30 px in Push-T.

The matched scalar temporal head also beat both legacy comparators in both tasks. The reachability distribution scored 9 more TwoRoom successes and one more Push-T success than the temporal head. The paired intervals for those secondary gains are [−2.08, 20.83] and [−7.29, 10.42] percentage points. These results support training the goal cost from offline successful continuations. They leave the incremental benefit of learning the full distribution unresolved. [Temporal control](../reports/icml27/path_c/temporal_control.csv)

In TwoRoom the reachability and temporal policies crossed the wall plane on 92 and 89 goals, versus 54 for absolute scoring. Their final goal successes were 83 and 74. This suggests improvements along the route and at the final goal stage in this setup. Wall-plane crossings are descriptive and do not isolate a causal mechanism. [Crossing counts](../reports/icml27/path_c/crossings.csv)

## Scope and audit

The offline collection used 128 source goals per task, including feasible witness paths, one-edit variations and recorded fixed-policy runs. Across tasks it produced 32,941 observed hits and 93,047 censored state-goal pairs. Observed and imagined versions gave 251,976 training rows. The collection ledger counts 27,807 executed five-step commands including replays. These are dependent examples. Inference resamples held-out goals. The absolute-cost scorer used a different dataset and geometry labels. The two new goal costs share the same recorded trajectories, feature representation, score locations and update count. One learned head per objective was fit in each task. This study provides within-task evidence with LeWM and fixed action libraries. It uses successful offline trajectories, including privileged witness generation. It does not establish gains without that experience.

All 1,344 policy trajectories were simulator-replayed, covering 14,108 commands. Both learned heads reproduced their saved actions on four spot-checked goals. The audited baseline code also matched five archived policies on one older goal per task. The 11 existing tests passed. Small learned head weights and data ledgers are committed. Offline state trees, pretrained weights and reference banks are local.

**Decision. Path C qualifies for a separate confirmation study.** The evidence is strongest for replacing the current goal cost with one learned from offline temporal outcomes. Temporal-distance scoring has close prior work. A distinct main-track claim for the reachability distribution needs an advantage over matched temporal scoring and published baselines, with a separate protocol, additional benchmarks and encoder families. The current test is development evidence on two custom tasks. [Prior-work audit](NOVELTY.md)

Use `python -m icml27.path_c_results` in the configured simulator environment to regenerate the summary tables from per-goal traces. Add `--replay` to repeat physical verification.
