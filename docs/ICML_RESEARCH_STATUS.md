# ICML 2027 research status

**22 December UTC.** [Research registry](EXPERIMENT_REGISTRY.md) · [Current training queue](../reports/icml27/queue.json) · [Verification counts](../reports/icml27/learning/status.json) · [Readiness](ICML_READINESS_AUDIT.md)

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

Read [monitored state](../reports/icml27/learning/status.csv) for completed, incomplete and queued jobs. Three of fifteen had completed at 05:55 UTC. Intermittent mixed-precision validation NaNs require independent CPU evaluation. The study uses all six scheduled checkpoints rather than selecting by validation loss. [Trajectory protocol](../icml27/trajectory.md) · [CPU evidence](../reports/icml27/learning/cpu_validation.csv).

## Audit scope

The historical scan read and hashed files across the research tree and extracted metadata from 62 checkpoint configurations. Targeted review covered the active paper, historical claims, design notes, protocol split restrictions, training and inference paths, previous research audits, corrected branch tables, negative experiments, and planning records. A byte inventory is not a line-by-line scientific review of every file or independent retraining of every result. Historic high-excitation test metrics were recomputed from existing measurements, without unsealing more tests. The previous CVPR split was a protocol and the workshop draft used a different presentation. Neither establishes main-track readiness.
