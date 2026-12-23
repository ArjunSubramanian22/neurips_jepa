# Stage 1 baseline audit

## Released setting

Re-evaluate the public TwoRoom LeWM checkpoint on 50 rows sampled with the authors' seed-42 procedure from the full original dataset, with the goal image 25 simulator steps later. Match the released continuous CEM configuration, including five latent steps, five independently parameterized two-dimensional controls per latent step, 300 candidates per iteration, 30 elites, 30 iterations, terminal latent squared distance, and replanning after 25 physical steps for a total budget of 50. Start from the recorded pixels and physical state, use the recorded goal image and state, and use full-data action standardization. Normalize RGB with ImageNet mean and variance. Preserve the original simulator termination threshold of 16 pixels. Initial context is one observed frame, with up to three latent frames in subsequent prediction calls. Verify the optimized rollout against the upstream implementation. The CPU evaluator initializes a deterministic per-episode generator. The release advances its GPU generator across solves. This prevents a bit-for-bit reproduction of candidate draws. [Paper Figure 6](https://arxiv.org/pdf/2603.19312) · [Release code](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) · [Data](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4)

The earlier 1/128 baseline used an adapted predictor, one-step categorical search, duplicate current observations, approximate action normalization, and hand-constructed detours with images outside the 25-action evaluation regime. These are changes in both task distribution and planning budget. This audit checks the release in its intended setting and separately budgets optimized categorical baselines for the development setting. It does not identify an implementation bug as the cause of the earlier low success.

## Balanced development sweep

Evaluate horizons one, two and three for both latent-model and nearest-transition empirical search. Use 24 paired development seeds per simulator, identical deterministic candidate libraries capped at 24 per decision, and the same number of hyperparameter configurations. At each decision, guarantee coverage of each available first action and share the sampled sequences across scorers at identical histories. Use the true physical success criterion only for evaluation. Select the higher success rate, then lower mean endpoint error, then shorter horizon to resolve ties. These variants use the same discrete action sets and bank as the pilot and allow sandboxed branching for subsequent diagnostics. They are not continuous-action leaderboard baselines. Search scoring is cached jointly, so wall-clock times during the sweep are bookkeeping and do not isolate a single scorer's runtime.

[Status of the earlier gate pilots](../icml27/decision_calibration.md). The Stage 5 confirmation protocol was not in place for those experiments, so their goals are development data.

## Completed baseline results

The released-setting reproduction solved **43/50 goals (86%, Wilson 95% interval 73.8–93.0%)**, consistent with the published TwoRoom result of 87%. The run scored 540,000 candidate sequences. The upstream rollout and optimized scorer differed by at most 0.0000611 in squared cost on the parity batch. Initial frames agreed with the simulator to a mean absolute difference of 0.000063 on the 0–255 scale. Full-data action mean was (0.00309, −0.05298) and population SD was (0.86748, 0.86777). The earlier TwoRoom approximation used zero mean and 0.867 on both axes. Evaluation used all finite action rows in the released collection. [Reproduction summary](../reports/icml27/stage1/official_summary.csv) · [Published result](https://arxiv.org/pdf/2603.19312)

| Task | Scorer | Chosen horizon | Success on 24 development starts | Mean endpoint error |
|---|---|---:|---:|---:|
| TwoRoom detour | World model | 2 | 1/24 | 135.35 px |
| TwoRoom detour | Empirical | 3 | 1/24 | 121.43 px |
| Push-T | World model | 3 | 2/24 | 62.80 px |
| Push-T | Empirical | 2 | 2/24 | 93.22 px |

All horizons saw the same per-decision candidate budget across scorers within each task. Selecting different horizons induces different compute at deployment, especially in Push-T where the short library exhausts all sequences in fewer calls. Tuning leaves both TwoRoom direct scoring controls near the success floor. The release baseline does not support a general failure claim. The next diagnostic compares candidate generation and scoring on identical histories to find when each fails.

From the earlier local simulator environment run `python -m icml27.staged_report` to regenerate the baseline summary and any completed diagnosis summaries from per-goal rows. Official rollouts require the local full HDF5 data and released checkpoint only when generating new per-goal files.
