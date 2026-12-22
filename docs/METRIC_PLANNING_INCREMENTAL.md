# Does directional cosine add planning-regret information?

On the v2 validation goals, directional cosine does not improve out-of-sample prediction of physical planning regret once normalized vector error, norm-ratio distance, rollout error, task, horizon, and model family are already available. The goal-clustered change in absolute error is −0.00008, with a 95% interval [−0.00061, 0.00036]. That interval includes zero, and the change is below the predeclared reporting floor of 0.001. This is an association on 16 goals and 15 checkpoints. It is not a claim that cosine causes planning success or failure.

## What was paired

Each learned planning row in `experiments/runs/planning_benchmark_v2/learned_validation/episodes.jsonl` is joined to one open-loop force reversal at the same start state. The factual action prefix is the script that built the goal, truncated to the planning horizon (2, 4, or 6). The contrast negates the force channels. The planner’s own executed actions are not the intervention. Every model therefore sees the same physical pair. Particle displacement and raster visibility are stored on the row and are the same for every checkpoint at a given goal and horizon.

The records are `experiments/runs/planning_benchmark_v2/audit_pairs/pairs.jsonl` (960 rows: 4 families, seeds 42–46, 16 goals, 3 horizons). Regret matches the planning file on every row. `features_passed_to_planner` is false. The planning episodes were already written before this audit, and the CEM cost does not read these columns.

JEPA rows use the same encoders as planning: the online encoder on the current frame, an open-loop predictor rollout, and the EMA target encoder on the two future frames. RSSM rows use the stochastic mean of an open-loop prior against the stochastic mean of the filtered posterior along the true branch. That posterior sees the branch frames and the branch actions. It is an audit target, not the image-goal score used by the planner, and it is not the JEPA target-encoder geometry. The column `cosine_space` records which one was used.

Cosine stays null when either displacement is at or below the decomposition norm floor. It is not filled with zero. Normalized vector error and the norm ratio stay defined when the target displacement clears the floor, including when the prediction does not move. `directional_contrast` can still mark the target contrast as valid in that case, because its status follows the target. Both statuses are stored.

## What the regression was allowed to see

The outcome is `regret_vs_oracle` (final task distance minus the oracle’s final distance on the same goal and horizon). The baseline predictors are normalized vector error, absolute log distance of the response ratio from 1, open-loop rollout MSE, horizon, task, and family. The comparison model adds cosine. Particle `rms_pos`, raster agreement, and visibility MSE are not in the design matrix. A unit test checks that changing those stored fields does not change the fit.

Both models are fit on the rows where cosine is defined, so the comparison uses the same episodes. Undefined cosine is counted and dropped, not imputed. Scaling and category levels are taken from the training fold only. The linear fit uses a ridge penalty of 1e-4 as a numerical stabilizer. It was not chosen from these planning outcomes. A larger penalty would make a duplicated column look helpful by splitting its shrinkage.

The primary split is leave-one-goal-out over the 16 `(task, goal_seed)` goals. Seeds and horizons stay inside the goal. Uncertainty is a bootstrap of those 16 goals (4000 draws, seed 0) applied to the stored out-of-sample absolute errors. The bootstrap does not refit the model. Within-family fits use the same goal holdout. Across-family fits train on the other families with family indicators removed, then score the held-out family. A reduction is marked as helpful only if the interval lies above zero and the mean reduction is at least 0.001.

## Defined and undefined rows

| Family | Rows | Cosine status | Median cosine | Median normalized vector error | Median regret |
| --- | ---: | --- | ---: | ---: | ---: |
| VICReg + action | 240 | defined | 0.691 | 0.934 | 0.0005 |
| MSE + action | 240 | defined | 0.906 | 0.184 | −0.0001 |
| RSSM | 240 | defined | 0.909 | 0.219 | 0.0280 |
| VICReg no-action | 240 | undefined | — | 1 | 0.0114 |

No target displacement was near zero. All 240 undefined cosines are the no-action checkpoints: the open-loop prediction is the same on both branches, parallel gain is 0, and normalized vector error is 1. Direction is undefined there because the predictor did not move, not because the simulator failed to move. Those 240 rows are out of both regression models. The incremental fit therefore uses 720 rows and 15 checkpoints.

These medians pool horizons 2, 4, and 6 on the validation planning goals. They are not the published horizon-10 test-set cosines.

## Held-out goals, families included

Goal-clustered mean absolute error of regret:

| Predictor set | MAE | Out-of-sample R² |
| --- | ---: | ---: |
| Mean of the other goals | 0.0250 | — |
| Baseline, no cosine | 0.0214 | 0.323 |
| Baseline plus cosine | 0.0215 | 0.324 |

MAE reduction from adding cosine: −0.00008, interval [−0.00061, 0.00036].

Quantiles of the cosine model’s out-of-sample predictions:

| Bin | n | Mean predicted | Mean actual |
| ---: | ---: | ---: | ---: |
| 1 | 180 | −0.0114 | −0.00005 |
| 2 | 180 | −0.0032 | 0.0011 |
| 3 | 180 | 0.0296 | 0.0132 |
| 4 | 180 | 0.0557 | 0.0572 |

The baseline quantiles are almost the same. The lowest bin predicts negative regret where the outcomes average about zero. Separately, 26 RSSM rows have regret above 0.15 (maximum 0.354). The cosine model’s prediction at that maximum is 0.077. Cosine does not repair that tail. The scatter is `figures/metric_planning/cosine_incremental_mae.png`.

The same fit on the predeclared headline horizon, horizon 6 only, uses 240 defined rows and excludes 80 undefined rows. MAE is 0.0178 without cosine and 0.0178 with cosine. The reduction is −0.00004, interval [−0.00016, 0.00007].

## Within a family

| Family | MAE without cosine | MAE with cosine | Reduction | 95% interval | R² without / with |
| --- | ---: | ---: | ---: | --- | --- |
| VICReg + action | 0.0062 | 0.0062 | 0.00001 | [−0.00004, 0.00005] | 0.039 / 0.035 |
| MSE + action | 0.0039 | 0.0040 | −0.00009 | [−0.00023, −0.000004] | −0.116 / −0.136 |
| RSSM | 0.0338 | 0.0342 | −0.00041 | [−0.00322, 0.00207] | 0.326 / 0.350 |
| VICReg no-action | not fit | not fit | — | — | — |

Inside VICReg and MSE, regret barely moves across goals (standard deviations 0.012 and 0.007). Correlations of cosine, normalized vector error, ratio distance, and rollout MSE with regret are all under 0.10 in absolute value. The MSE interval lies below zero, but the change is far under the 0.001 floor. RSSM’s R² rises slightly while absolute error does not; the interval on the MAE change includes zero. No within-family result clears the reporting rule.

## Held-out family

Family labels are removed, so this asks whether the other families’ feature slopes transfer. They mostly do not: the predictions miss the held-out family’s regret level.

| Held-out family | Actual mean regret | Predicted, no cosine | Predicted, with cosine | MAE without | MAE with | Reduction interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| VICReg + action | 0.0033 | −0.1150 | −0.0569 | 0.1187 | 0.0716 | [0.0396, 0.0549] |
| MSE + action | 0.0009 | 0.0423 | 0.0431 | 0.0415 | 0.0422 | [−0.00145, −0.00001] |
| RSSM | 0.0494 | 0.0029 | 0.0018 | 0.0484 | 0.0491 | [−0.00105, −0.00043] |
| VICReg no-action | — | — | — | not fit | not fit | — |

The VICReg transfer is the one interval that clears the floor, and the drop appears on all 16 goals. It should be read with the levels. Cosine moves a large negative prediction toward zero. The prediction is still −0.057 against an actual mean of 0.003, so the held-out forecast stays on the wrong side of the oracle and several times larger than the within-VICReg error (0.006). Within VICReg, cosine is almost uncorrelated with regret. The transfer improvement is a smaller bias, not evidence that cosine ranks planning quality among VICReg checkpoints.

The MSE and RSSM intervals exclude zero on the side of a slightly worse error, but both mean changes are smaller than 0.001. Neither is a gain for cosine. RSSM’s actual mean regret is 0.049; both models predict about zero.

## What this does not say

The fit does not show that raising directional cosine would reduce planning regret. Family, horizon, and task already account for most of the predictable regret in the pooled model, and inside a family the audit metrics have little to do with the remaining regret. The no-action result is narrower: those checkpoints have no defined direction on this intervention, so cosine cannot be a predictor for them. The 720 rows are repeated measurements on 16 goals and 15 checkpoints. The goal bootstrap respects the goal cluster; it does not create a larger sample of models.

Final seeds 120–123 were not scored. The high-excitation test split was not read. CEM was not retuned.

## Reproduce

```bash
python3.13 scripts/collect_planning_audit_pairs.py
python3.13 analysis/metric_planning_relationship.py --v2
python3.13 -m unittest tests.test_metric_planning_incremental tests.test_metric_planning_relationship
```

The collector refuses to overwrite `audit_pairs/pairs.jsonl`. Figures are `figures/metric_planning/cosine_incremental_mae.png` and `figures/metric_planning/cosine_incremental_by_family.png`. The fit, including out-of-sample predictions, is `analysis/metric_planning_v2_incremental.json`.
