# ICML 2027 research status

## Harder Push-T and TwoRoom, 23 December 2026

All harder planning runs and simulator checks finished. First-step prediction MSE increased in all four checkpoint comparisons. Planning-error effects varied. The exploratory TwoRoom improvement was unresolved on fresh detours. [Protocol and estimates](../icml27/hard.md#results-23-december-2026)

## Closed-loop variance test, 23 December 2026

All released-model runs complete. Unit-weight variance regularization raised held-out one- and two-step MSE after predictor tuning. It changed one of 256 plans per tuned model, in opposite directions for physical error. [Protocol and estimates](../icml27/released.md#results-23-december-2026)

**22 December 2026. All 15 runs finished and all 90 milestones passed CPU verification.** [Research registry](EXPERIMENT_REGISTRY.md) · [Current training queue](../reports/icml27/queue.json) · [Verification counts](../reports/icml27/learning/status.json) · [Readiness](ICML_READINESS_AUDIT.md)

The clearest finding is a cancellation effect. Shared prediction error can suppress excess action response magnitude. Correcting that error at step five raised terminal normalized squared response error on every one of 128 new particle starts in each of five historical VICReg seeds. It gave a small mean improvement for MSE. A signed decomposition identifies where the difference enters. The [closest paper](NOVELTY_AUDIT.md) already analyzes intermediate perturbations, cancellation, matched controls and candidate rankings. The case for novelty rests on exact temporal accounting and evidence of its limits.

| Question | Outcome |
|---|---|
| [Does the effect come from geometry alone?](MECHANISM_ANALYSIS.md) | Midpoint translation has zero immediate effect by construction. Later harm was +.327 [.289,.372], predominately magnitude. A random shift of equal norm reduced mean error. |
| [Does the temporal test transfer?](EXTERNAL_VALIDATION.md) | Command switches increased the directional contribution in both particle families. A 90-degree turn gave a small decrease on DINO-WM. At equal radius, aiming at the block nearly doubled visual response error. |
| [Does the decomposition select better interventions?](../reports/icml27/timing/estimates.csv) | On fresh starts, the signed timing rule beat a midpoint probe on Pendulum and lost on Push-T. Direct open calibration beat it in both. |
| [Does changing error change goal selection?](PLANNING_VALIDATION.md) | Midpoint correction increased candidate response error in two fresh studies. Improved physical regret failed confirmation against matched controls. |
| [Does the planner generalize?](PLANNING_VALIDATION.md) | The revised oracle solved 77/77 eligible new goals versus 5/77 fixed, over 20 resets. Learned MSE 77.7%, VICReg 56.6%. Validation 16/16 excluded. |
| [Are there 70 independent replications?](STATISTICAL_ANALYSIS.md) | No. Two fixed simulators, seven recipes per environment, five initializations per recipe and shared training banks. |
| [What happened in prior work here?](../paper/icml27/previous/main.tex) | Original workshop and legacy CVPR materials remain separate. Historical particle and arm checks and visibility failures are retained in the manuscript and registry. |

## Training

The [full grid](../reports/icml27/learning/status.csv) covers 3,000 epochs. In [matched training](MECHANISM_ANALYSIS.md) the variance penalty raises average repair harm by .294 [.246,.348] at epoch 200. The three paired seed estimates are .251, .304 and .327. The covariance effect is unresolved. The strongest early transient subsides at epoch 25. Full VICReg harm rises consistently from 50 onward. Of 3,000 training-time validation values 123 were nonfinite. [CPU rescoring](../reports/icml27/learning/cpu_validation.csv) was finite at every milestone.

## Decision reliability

The [WMHS adaptation](SELECTIVE_ACTION_RANKING.md) covers particle plans and two additional visual environments. Disagreement selects lower average regret on both particle families. On Pendulum the entire clean gain comes from selecting easier tasks. The learned spread constraint failed. Ensemble fallback showed no benefit over always using the ensemble. The primary evaluation contribution remains conditional error propagation. These findings do not establish acceptance readiness.

[Git-only replay](../icml27/verify_results.py) · [Stored outputs](../reports/icml27/) · [Training charts](../reports/icml27/trajectories.png) · [Reliability charts](../reports/icml27/reliability/coverage.png)

## Audit scope

The historical scan read and hashed files across the research tree and extracted metadata from 62 checkpoint configurations. Targeted review covered the active paper, historical claims, design notes, protocol split restrictions, training and inference paths, previous research audits, corrected branch tables, negative experiments, and planning records. A byte inventory is not a line-by-line scientific review of every file or independent retraining of every result. Historic high-excitation test metrics were recomputed from existing measurements, without unsealing more tests. The previous CVPR split was a protocol and the workshop draft used a different presentation. Neither establishes main-track readiness.

## Frozen predictor crossover, completed

[Protocol and results](../icml27/cross.md) · [Factorial](../reports/icml27/cross/factorial.csv) · [Penalty controls](../reports/icml27/cross/terms.csv) · [Physical outcomes](../reports/icml27/cross/policy.csv). All 30 refits finished. Changing predictor loss induced harmful midpoint correction on both frozen representations. The diagnostic had mixed transfer and the non-oracle policy failed to outperform the ensemble. Mechanistic evidence is stronger. Practical superiority and independent architecture transfer remain unresolved.

## Variance transfer and physical selection

[Completed transfer study](../icml27/variance_transfer.md). The predicted direction of oracle correction harm failed to generalize. A fixed unit floor at equal weight to MSE worsened physical choices in all six primary visual settings on a fresh panel. Standardization attenuated the difference, and weaker penalties gave inconclusive effects. This is a conditional sensitivity finding. No closed-loop gain was demonstrated.
