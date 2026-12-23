# Closed-loop test of a scorer trained on action-cost differences

The difference-trained head missed the development criterion. It solved fewer goals than the label-matched absolute-cost head in both tasks. Both heads were frozen before evaluating 192 fresh goals. [Protocol](PATH_B_PROTOCOL.md) · [Paired results](../reports/icml27/path_b/paired.csv)

## Closed-loop success

| Planner | TwoRoom detours | Hard Push-T |
|---|---:|---:|
| Tuned latent world model | 4/96 | 13/96 |
| Tuned empirical rollout | 4/96 | 5/96 |
| Direct retrieval | 21/96 | 9/96 |
| Previously tuned elapsed-time control | **29/96** | 9/96 |
| Learned absolute-cost scorer | 26/96 | **15/96** |
| Learned action-cost difference scorer | 15/96 | 11/96 |

In TwoRoom, the difference scorer improved on direct latent MPC by 11.46 percentage points and trailed the strongest fixed control by 14.58 points. Its difference versus the absolute-cost head was −11.46 points with a paired 95% interval of [−19.79, −4.17]. In Push-T, the paired difference was −4.17 points [−11.46, 3.13] versus the absolute-cost head and −2.08 [−9.38, 5.21] versus the tuned world model. The four primary success comparisons used Holm adjustment. Endpoint estimates and all other comparisons are in the linked table.

## Candidate ranking and search budget

At the initial TwoRoom decision, the difference scorer agreed with 98.7% of the distinct measured geometric-cost comparisons over 24 plans, compared with 97.9% for the absolute-cost head and 51.6% for latent scoring. Its selected-plan regret was close to zero at the initial decision. During closed-loop evaluation it crossed the wall plane to the goal side on 35/96 goals, versus 53/96 for the absolute-cost head. The estimated crossing difference was −18.75 points [−27.08, −10.42]. The two heads diverged by a median of two decisions. These are descriptive checks. They locate the gap after the initial ranking test and leave the cause unresolved.

Both heads selected lower-cost initial Push-T candidates when the shortlist expanded from eight to 24. Ideal achievable costs improved even faster, so the difference scorer's regret rose by 0.44 units [0.24, 0.66] on the scale of the success threshold. In TwoRoom, its regret changed by −0.004 threshold units [−0.012, 0.003]. The comparison holds each measured future fixed. The evidence supports strong local ranking in TwoRoom under measured geometric costs and a continued obstacle to choosing a full closed-loop trajectory. [Ranking](../reports/icml27/path_b/rank_summary.csv) · [Search budget](../reports/icml27/path_b/budget_effects.csv) · [Trajectory checks](../reports/icml27/path_b/trajectory_diagnostics.csv)

## Audit and interpretation

The fit used 128 training goals per task, 902 state groups in total, and 20,708 measured candidate outcomes. Collection required 130,800 five-step commands including resets' roll-ins and replays. The fixed policies retain their earlier lower-data recipes. The comparison between learned heads matches labels, features, network and optimizer. Both use privileged physical supervision during training, including doorway geometry for TwoRoom. Deploying either scorer requires current and goal images, the frozen visual world model, and its reference bank. This is a test of two controlled tasks with one fit per arm.

Simulator replay verified 1,152 closed-loop episodes and 12,088 commands. The fixed baselines also reproduced their archived endpoints on four development goals. All 11 existing tests passed. The committed artifacts include the small trained heads and scaling statistics. The large training arrays and pretrained world-model checkpoints remain local.

**Research decision. Close this Path B iteration.** Better ranking at reset and improvement over direct latent scoring in TwoRoom give a useful diagnostic distinction. The absolute-cost control and the strongest fixed baseline remain ahead on success. The completed study does not support a main-track planning method claim.

Run `python -m icml27.path_b_results` in the configured simulator environment to regenerate the tables from raw per-goal traces. Use `--replay` for the physical audit. The original per-goal evaluation can be generated with `python -m icml27.path_b assess room` and `python -m icml27.path_b assess push` given the local checkpoint and bank dependencies.
