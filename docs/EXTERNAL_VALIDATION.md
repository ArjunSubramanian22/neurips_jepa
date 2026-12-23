# External validation

## Harder Push-T and TwoRoom, 23 December 2026

The LeWM Push-T and TwoRoom checkpoints add a jointly trained ViT-Tiny family. On 64 shared harder Push-T goals the penalty changed 25 LeWM sequences, 7 DINO-WM sequences and 2 JEPA-WM sequences. The design does not isolate encoder identity. [Protocol and estimates](../icml27/hard.md#results-23-december-2026)

## Closed-loop variance test, 23 December 2026

DINO-WM and JEPA-WM share DINOv2 and the same Push-T resets. They provide two checkpoint comparisons. The 768 goals per model form 96 clusters. Both primary paired intervals contain zero. [Protocol and estimates](../icml27/released.md#results-23-december-2026)

## Released Push-T model

The [adapter](../icml27/dino.py) loads the epoch-50 DINO-WM baseline from Meta's [JEPA-WMs](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0) and frozen DINOv2 ViT-S/14. The upstream simulator uses relative commands. We supply RGB at 224², position and velocity, normalization from its registry, and two context observations separated by five zero-control steps. Each branch repeats a random unit vector or its negative at a specified radius for three blocks of five commands. We predict visual patches and proprioceptive embeddings, feed back both and score visual patches alone. The simulator uses Gymnasium as a compatibility shim for gym. This is a custom intervention evaluation with the released predictor, not a reproduction of the paper's planning numbers. No image decoder was loaded.

Six pilot resets preceded [the frozen comparison](../icml27/dino_protocol.md). The same 128 fresh resets generated both radii. Parentheses below count defined directions. Median patch results use all defined pairs.

| Radius | Block 1 cosine / ratio | Block 3 cosine / ratio | Mean paired cosine change, 95% interval |
|---|---|---|---|
| .2 | .955 / .956 (128) | .933 / .970 (128) | −.019 [−.028, −.011] |
| .6 | .948 / .958 (128) | .859 / .968 (85) | −.123 [−.170, −.081] |

Neither met the specified .2 median decline. All 43 undefined final stress pairs had identical RGB frames. Only 3 of 85 defined stress pairs jointly met the size band and poor-direction criterion. Conditioning on visible pairs changes the population. At .2 the two-way retrieval score was perfect, yet only 31/128 final pairs differed in T-block position by more than 1e−6. Their median cosine was .906 compared with .938 for the remaining 97. At .6 these counts were 43 and 85 before conditioning. The moving block analysis is exploratory. Global feature agreement may reflect the pusher. The action stress is not a formal test of distribution membership. See [full table](../reports/icml27/dino_summary.csv).

## Controlled visual models

Gymnasium Push-T uses absolute targets, and Pendulum uses torque. Both use 24² RGB, no privileged features, and disjoint reset sets of 4,096 training, 64 pilot and 512 evaluation episodes each. The pilot used two models with seed 7. Two opposite pairs per evaluation reset supply four fixed-action candidate futures. We disabled the torque arrow and discarded the original Pendulum renders from analysis. Push-T uses pixel observations without the action marker. No termination occurred in these panels.

The [training code](../icml27/visual.py) fits a train-only PCA basis and predicts residuals. Across five seeds, seven variants share data and 30 epochs of 16 updates. Controls cover linear versus two-hidden-layer MLPs, 96 versus 256 units, 16 versus 48 dimensions, whitening, action scaling by .1, and one-step versus six-step supervision. The latter uses the same six transitions with autoregressive inputs. Results include training milestones in logs, final checkpoints and predictions. No configuration matched the particle signature. Pendulum has unobserved initial velocity from one image. At step 6 its linear predictor beat image persistence on .936 of pairs (median over seeds) with median latent cosine −.029 and ratio .066. The Push-T MLP achieved only .169 cosine and .568 ratio. These weak models test diagnostic limits. Neither estimates the performance of modern visual planners.

See [Push-T](../reports/icml27/push_summary.csv) and [Pendulum](../reports/icml27/pend_clean_summary.csv). Each includes teacher forcing, reconstruction floor, pixel and latent errors, Jacobian norm, normalized vector error, null rates, and selection results. Candidate identity is distinct from physical error. Push-T measures block translation only, Pendulum uses unit-circle chord distance.

## Where DINO-WM loses accuracy

The independent [temporal panel](../reports/icml27/account/dino/summary.csv) uses 128 new starts at .2, both visual and proprioceptive features in interventions, and visual features in the score. The signed accounting closes to maximum relative splice discrepancy 1.14e−6. Center, length and direction contributions are .0305, .0017 and .1308. The direction contribution dominates even though the predeclared particle-like decline did not replicate. Block-one center repair reduces block-three error by .0158 [.0114,.0207]. It harms 15.6% of starts. It is helpful on average here. This reverses the large VICReg particle effect.

In the new [object protocol](../icml27/object.md), we held start and radius .2 fixed and paired opposing actions along the initial pusher-to-block vector with its orthogonal rotation. All 128 pairs had defined terminal responses. Mean block displacement between branches was 27.87 versus 2.19. Terminal response loss increased from .133 to .256, a paired +.122 [.089,.159]. Mean cosine fell by .062 [.045,.081], while the ratio difference −.010 [−.028,.009] was unresolved. The mean within-rollout cosine decline was .050 along the axis and .005 orthogonal. Even the aligned condition does not reproduce a large typical particle decline. Direction of action relative to the object is measurable before rollout. Splitting initial distance at 200 gives similar excess loss (.125 near, .120 far). Changing the axis also changes pusher motion and proximity to boundaries. Contact alone is not identified.

For each pair, re-render the four crossed combinations of observed pusher position and block pose without advancing time. Verify the original two images byte for byte. Average the pusher changes across block poses to obtain P and the block changes across pusher positions to obtain B. The diagonal embedding change D=P+B exactly. For predicted change Y and the block residual R perpendicular to P, compare (Y·P)/(D·P) to (Y·R)/(R·R). Both equal one for a perfect prediction. In the 54 aligned cases with block translation above one and residual energy at least 1% of total, recovery was .885 versus .740, gap .145 [.094,.204]. Mean residual energy fraction was .661. The crossed render is an image intervention. Geometry can overlap, features can be global, and this is neither a segmented object score nor a decoded position. [Data](../reports/icml27/object_test.csv) and [intervals](../reports/icml27/object_effects.csv) refer to one released model.

## Replication and decision utility

The first temporal panel used 1,024/1,024 complete Push-T and 940/1,024 Pendulum pairs per setting and seed. Shared affine controls had absolute mean center allocation below 1e−7. Five of six nonlinear Push-T variants had negative mean center contribution. Weak action input gave a small positive contribution. All six nonlinear Pendulum variants were positive. The whitened Pendulum midpoint repair increased error at step 3 even though total center attribution was positive. These are fixed ablations on two shared data sources. Environment, command semantics, representation, training and predictor all change between the small Push-T models and released DINO-WM.

A [frozen timing test](../icml27/replication.md) used new resets 40000–40511 per environment. It kept 1,024/1,024 pairs on Push-T and 954/1,024 from 509 resets on Pendulum. Each tested initialization used calibration scores from the other four on earlier starts. The signed rule selects the largest positive center allocation at steps 1–5 or skips. The cheap comparator only corrects at step 3 if its calibration gain was positive. Test-time replacement uses true intermediate observations. The primary score is the open-prefix reduction in final normalized squared response loss relative to that comparator.

| Fixed nonlinear mean | Push-T | Pendulum |
|---|---:|---:|
| Signed budget over midpoint probe, 97.5% intervals | −.079 [−.124,−.043] | +.055 [.037,.072] |
| Signed budget over best calibrated local single correction | −.009 | .000 |
| Signed budget over direct open calibration | −.079 | −.029 |
| Signed budget over midpoint probe, power weighted | +.009 | +.057 |
| Local one-step sign rule over never, 95% intervals | +.018 [.015,.022] | +.021 [.016,.027] |
| Local one-step sign rule over always at step 3 | +.117 [.089,.150] | +.004 [.003,.005] |

[All settings and intervals](../reports/icml27/timing/estimates.csv) and [coverage](../reports/icml27/timing/coverage.csv). The 16-dimensional variant accounts for most of the Push-T loss (−.404). Moving from equal relative errors to weighting by target energy reverses the pooled sign. The timing rule is unreliable. A short lookahead with privileged truth sometimes helps on these nonlinear settings, but ties the best fixed option on fresh particle VICReg and loses slightly on DINO-WM. The complete decomposition is useful for diagnosis and lacks an established selection advantage.

## Command rotation on the released predictor

A [new matched test](../icml27/dino_switch.md) used 128 previously unused resets with a fixed radius of .2, identical history through the first action block, and a 90-degree rotation at block two versus holding the action. All 128 had complete chords. The directional allocation from the changed block to block-three error decreased from .0291 to .0182, paired difference −.0109 [−.0216,−.0018]. Using common mean target energy, the effect is −.0151 [−.0324,−.0023]. Immediate block-two error barely moves (+.00016 [−.0128,.0118]). Final open error changes by −.0111 [−.0346,.0126]. Earlier and later stage contributions partly cancel. See [all contrasts](../reports/icml27/dino_switch/differences.csv).

This rejects uniform transfer of the command-disruption hypothesis to the released model. The difference is small in raw score units. The initial particle protocol changed command position, direction and magnitude, whereas this one rotates a fixed-length relative command. Temporal scales and encoders differ. There is no model-family randomization.

We then applied a [fixed-length right-angle turn](../icml27/turn.py) at step nine of the particle schedule while retaining the contact point. This exploratory control reuses the 128 particle switch starts and identical hold observations. Rotation direction alternates by episode. The step-nine directional term rises by .1598 [.1438,.1775] for VICReg and .0612 [.0539,.0686] for MSE, with seed means .150–.170 and .052–.066 respectively. With common energy these shifts are .1487 and .0597. The immediate NVE changes are +.0599 and +.0377. As on DINO-WM there is one prediction unit after the turn. The units, observation coordinates and task physics remain different. Changing force length or position is unnecessary for the particle effect. The [paired table](../reports/icml27/switch/turn_estimates.csv) also gives the single direction repair effects, which are almost identical to the directional allocations.

## Reliability under partial observation

[New transfer study](SELECTIVE_ACTION_RANKING.md). The same five standard MLPs per environment scored 256 additional reset groups each, with four possible targets per group. Agreement selects lower tip error on clean Pendulum entirely by task composition. With the central half of the input masked it accepts 2.9%. The same selected plans give different evidence for pusher and block position. The paired difference in proportional gains remains inconclusive. These results extend the evaluation to new states with known models.

## Variance transfer and physical selection

[Completed transfer study](../icml27/variance_transfer.md). The predicted direction of oracle correction harm failed to generalize. A fixed unit floor at equal weight to MSE worsened physical choices in all six primary visual settings on a fresh panel. Standardization attenuated the difference, and weaker penalties gave inconclusive effects. This is a conditional sensitivity finding. No closed-loop gain was demonstrated.
