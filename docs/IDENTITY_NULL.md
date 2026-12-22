# Zero-continuation null for paired repairs

Status: exploratory diagnostic, not a paper claim. The earlier H10 analysis compares a center-versus-contrast repair gap to an energy-matched random split. That cosine gap can exist before the continuation dynamics act.

At H5 let e = truth - prediction, c be its branch mean repeated across the pair, and t = e - c. The null scores prediction plus c or t directly against the online-encoder H5 truth, without a rollout. The random split preserves c+t, both component norms and orthogonality. Equal-length variants scale each component to the smaller norm. Branch cosine uses the difference between the two branches; MSE averages both latent branch errors.

Algebraically, branch_difference(prediction+c) equals branch_difference(prediction), while branch_difference(prediction+t) equals branch_difference(truth). Thus a full contrast repair fixes the measured branch difference immediately; a center repair does not change it. This is built into the intervention and metric, not proof of action-conditioned propagation. The random split is not restricted to the symmetric and antisymmetric subspaces. Nonlinear cosine means its numerical excess need not be positive on every episode.

## Exploratory results
Ten historical checkpoints, jepa and mse seeds 42-46, used the same 128 previously analysed episodes and eight random draws (seed 20261221). Draws are averaged within episode. Ranges below are across five checkpoint means, not confidence intervals.

| Objective | Lengths | H5 fixed-minus-random cosine gap |
| --- | --- | --- |
| JEPA | original | 0.439350 to 0.472998 |
| JEPA | equal | 0.427787 to 0.458707 |
| MSE | original | 0.093170 to 0.111810 |
| MSE | equal | 0.093007 to 0.111688 |

All 128 episodes were valid in these summaries. Mean MSE excess rounded to zero at six decimals for every checkpoint and length. With orthogonal matched splits, corresponding residual squared norms agree in this identity null; the synthetic test verifies this and the branch identities.

Do not subtract H5 values from H10 and call the result propagation: H5 scores against the online H5 encoding; H10 scores against the target H10 encoding and has a different target and horizon. The episodes were reused and the checkpoint ranges are descriptive, not independent confirmation. This null does not establish that H10 dynamics have no effect.

## Reproduction and next step
Inputs: outputs/mpm_high_runs/{jepa,mse}_s{42..46}/last.pt and outputs/icml27/reset_fresh.npz. Code: icml27/identity_null.py and icml27/summarize_random_control.py. Raw tables: reports/icml27/identity_null/; summary: reports/icml27/identity_null_summary.csv. Run python3.13 -m unittest -v icml27.test_identity_null icml27.test_random_control icml27.test_random_summary. Outputs are exclusive-create.

A candidate follow-up is a difference-in-differences response with the same latent and perturbation under two action sequences, with same-action and norm-matched random-direction controls. It still needs synthetic and real-data validation, physical/planning relevance, independent starts and a primary-source novelty audit. Min et al. arXiv:2610.05550 already studies intermediate residual interventions and energy-matched random decompositions; neither continuation nor that control should be claimed as first.
