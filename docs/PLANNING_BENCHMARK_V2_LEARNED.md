# Learned controllers on planning benchmark v2

This evaluation uses the CEM budget frozen from oracle development (`search_v1`: population 24, 3 iterations). It does not change `experiments/runs/planning_benchmark_v2/cem_freeze.json` and it does not score final seeds 120–123.

The reported goals are the predeclared validation seeds 110–113 and the four tasks. All 16 goals were above the motion floor, so every goal is scored. Training seeds are the checkpoints that exist for 42–46. `jepa_s42_smoke1` and `rssm_s46_interrupted` are not used. All 20 scored checkpoints are epoch 200, `fresh_pool_v2`, `normalize_actions: true`, and `outputs/physics_mpm_high`.

## Matched information

Every learned controller receives the current image, the goal image, and candidate action sequences in the training z-score (episodes `0:1440`). None receives the script that built the goal. The physical start, goal, action box, population, iteration count, and six executed steps are the same for every controller.

JEPA, including the no-action VICReg, encodes the current frame with the online encoder and the goal with the EMA target encoder. That is the training comparison.

RSSM has an image-goal interface, so it is included. It does not get the goal action or the goal trajectory. `encode` of the goal image is the t=0 posterior from the learned initial state, and the score uses only the stochastic mean. The deterministic state of that encoding is the initial state, so it is left out of the MSE. This is not the filtered `[h, z]` target from `paired_open_loop`, and it is not the same latent geometry as the JEPA target encoder. `scripts/run_mpm_high_planning.py`, which feeds the goal action into the RSSM posterior, is not used.

Oracle CEM sees the true simulator and the particle goal. The heuristic sees particle positions. Random and the training-mean action see neither image. The scripted replay is a reachability check: it hits final distance 0 on all 16 goals. Those controllers are controls, not matched-information planners.

Horizon is lookahead. The execution budget stays six steps, so the goal does not change with horizon. Horizon 6 is the frozen task horizon and the headline. Horizons 2 and 4 were declared before this run and are secondary. The horizon with the higher success rate is not substituted for the headline.

## Headline, horizon 6

Means average training seeds inside each goal, then average the 16 goals. Brackets are goal-resampled 95% intervals (4000 draws, seed 0).

| Controller | Success | Normalized progress | Final distance | Cumulative cost | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scripted replay | 1.00 | 1.00 | 0 | 0.058 | ~0 |
| Oracle CEM | 0.062 | 0.594 [0.545, 0.644] | 0.0068 | 0.067 | 21.9 |
| MSE + action | 0.400 | 0.614 [0.520, 0.688] | 0.0065 | 0.067 | 0.14 |
| VICReg + action | 0.425 | 0.459 [0.280, 0.615] | 0.0066 | 0.063 | 0.15 |
| Heuristic | 0.375 | 0.032 [-0.541, 0.460] | 0.0147 | 0.086 | ~0 |
| Mean action | 0 | 0.009 [-0.005, 0.021] | 0.0172 | 0.104 | ~0 |
| VICReg no-action | 0.062 | -0.705 [-1.446, -0.136] | 0.0211 | 0.107 | 0.12 |
| RSSM | 0.138 | -2.165 [-2.819, -1.511] | 0.0459 | 0.159 | 0.11 |
| Random | 0.062 | -0.525 [-0.942, -0.119] | 0.0218 | 0.113 | ~0 |

The predeclared highlight rule ranks success, then progress. It names `vicreg_action` and sets `highlight_clears_success` because that rate is above zero. It does not mean the tasks are solved. MSE has the higher progress point estimate. The paired progress difference VICReg minus MSE is -0.155 with interval [-0.336, 0.034], which includes zero. Final-distance regret against the oracle is about a thousandth for both action-conditioned JEPA families.

Paired progress differences at horizon 6, same 16 goals:

| Contrast | Mean difference | 95% interval |
| --- | ---: | --- |
| VICReg action − no-action | 1.16 | [0.72, 1.73] |
| MSE action − no-action | 1.32 | [0.75, 2.03] |
| VICReg action − oracle | -0.14 | [-0.31, 0.019] |
| MSE action − oracle | 0.020 | [-0.098, 0.099] |
| RSSM − oracle | -2.76 | [-3.37, -2.14] |
| RSSM − no-action | -1.46 | [-1.92, -1.00] |
| VICReg action − RSSM | 2.62 | [2.11, 3.12] |

Action conditioning is visible: both JEPA action models beat the no-action control, and those intervals exclude zero. MSE progress is not separated from the oracle. VICReg progress is lower than the oracle’s point estimate, and that interval still reaches slightly above zero. RSSM, under this image-goal score, moves away from the goal on average. Its goal-averaged progress is negative on every validation goal (median -2.40, worst goal mean -4.70). Individual RSSM seeds still succeed on a minority of goals; the failures are large, so the mean is not a typical success. This is evidence about this goal interface, not a claim that no RSSM goal encoding can plan.

The five no-action checkpoints produce the same horizon-6 trajectory. The CEM noise is shared across models, and a predictor that ignores the action assigns the same cost to every sample, so the selected action does not depend on the checkpoint. The no-action row is one control trajectory, not five independent trials.

Per-seed horizon-6 success for VICReg action runs from 0.375 to 0.562. MSE action runs from 0.250 to 0.562. RSSM runs from 0.062 to 0.188. No seed is an outlier that carries the family.

## Other horizons

Same goals, same population and iteration count, shorter lookahead.

| Family | Horizon 2 success / progress | Horizon 4 | Horizon 6 |
| --- | ---: | ---: | ---: |
| Oracle | 1.00 / 0.863 | 0.938 / 0.800 | 0.062 / 0.594 |
| MSE + action | 0.912 / 0.764 | 0.688 / 0.698 | 0.400 / 0.614 |
| VICReg + action | 0.587 / 0.524 | 0.562 / 0.534 | 0.425 / 0.459 |
| RSSM | 0.087 / -2.83 | 0.112 / -2.64 | 0.138 / -2.17 |
| VICReg no-action | 0 / -1.32 | 0.125 / -0.54 | 0.062 / -0.71 |

Shorter lookahead is easier for the oracle and for both action-conditioned JEPA models. Horizon 6 remains the headline because that was the frozen task horizon. The heuristic, mean action, and scripted replay do not use the CEM horizon, so their repeats across columns are the same policy.

The development oracle at horizon 6 also failed almost everywhere (0/13 scored). Validation oracle success is 1/16. The learned JEPA models are not failing alone. On this horizon the true-dynamics CEM also stops near 60% progress. At horizon 2 the same oracle succeeds on all 16 validation goals, and MSE succeeds on about 91%.

## Qualitative episode

The first ready goal in the predeclared order is `center_target`, seed 110. The distance trace uses training seed 42, not the seed with the best score. On that one episode the script ends at distance 0, VICReg action seed 42 finishes near 0.001, and RSSM seed 42 turns away after step 4. One episode is an illustration. The table is the result.

Figures:

- `experiments/runs/planning_benchmark_v2/learned_validation/figures/progress_by_horizon.png`
- `experiments/runs/planning_benchmark_v2/learned_validation/figures/progress_by_horizon_zoom.png`
- `experiments/runs/planning_benchmark_v2/learned_validation/figures/qualitative_distance.png`

Raw rows, the checkpoint manifest, and `analysis.json` are in the same directory. 1200 rows, all `split_role: validation`.

## What this does not say

Final seeds were not scored. The CEM population and iteration count were not changed after seeing learned scores. Development goals were not reused to pick the highlighted family. Horizon 2 is not a new selected planner. RSSM’s negative progress is tied to the t=0 stochastic goal score described above.
