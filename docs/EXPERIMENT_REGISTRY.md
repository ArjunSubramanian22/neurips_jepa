# ICML experiment registry

## Component-level diversity, Phase 0 (in progress)

Native LeWM TwoRoom reproduced at 162/200 on fresh rows. Privileged ceilings passed on all three new environments (E1 91/91, E2 25/25, E3 55/60). Single-layout M1 planning passed on E2 (52/64) but missed the G0 targets on E1 (121/192 against 70%) and E3 at 64 px (13/96 against 50%). The DINO-WM Wall reproduction and the 96-pixel E3 pilot are running. PLDM awaits download approval. [Protocol](ICML_DIVERSITY_PHASE0_PROTOCOL.md) · [Results](ICML_DIVERSITY_PHASE0_RESULTS.md) · [Novelty notes](ICML_DIVERSITY_NOVELTY.md) · [Claims](ICML_DIVERSITY_CLAIMS.md)

## Push-T held-out geometry and contact dynamics

On 640 fresh goals across five released Push-T simulator conditions (nominal T, L block, wide T, shifted center of gravity, damping), image-derived geometry with the nominal contact rule solved 240/512 shifted goals against 96/512 for the locked pose-plus-anytime scorer (+28.13 points, 95% CI [23.63, 32.62]). Adding frozen anytime scoring to geometry lowered success from 332/640 to 290/640 (−6.56 points, 95% CI [−9.69, −3.44]). Learned one-step forecast error rose from 13.0 px on nominal to 57.7 px on the L block; geometric error stayed at or below 6.6 px. A privileged oracle solved 466/640. All 5,120 policy episodes replayed exactly. [Protocol](ICML_CONTACT_SHIFT_PROTOCOL.md) · [Results](ICML_CONTACT_SHIFT_RESULTS.md)

## Harder unseen maze scoring

Across 240 goals on 12 fresh contact-sensitive layouts, point routing solved 84 and its anytime hybrid solved 89 (paired +2.08 points, 95% CI [−1.67, +5.83]). Clearance-aware routing and its anytime hybrid both solved the same 117 goals. Image-based routing with the known substep collision rule solved all 240. All 1,440 policy episodes replayed exactly. [Protocol](ICML_MAZE_SCORING_PROTOCOL.md) · [Results](ICML_MAZE_SCORING_RESULTS.md)


## Large Reacher confirmation and visual layout repair

Precision-only solved 263/512 fresh Reacher goals versus 245/512 for Graph Anchors. The paired difference was +3.52 points (95% CI [−0.78, +7.62], p = .120). On new doorway layouts, an image-derived free-space route restored success from 16/128 with frozen anytime to 128/128. Geometry-only matched the geometry-plus-anytime controller on success and mean steps. The matched near-crossing probe found 3/24 route-aligned decisions with model forecasts and 13/24 with simulator continuations. All 1,920 policy episodes replayed exactly. [Reacher results](ICML_REACHER_CONFIRMATION_RESULTS.md) · [Layout diagnosis and repair](ICML_LAYOUT_DIAGNOSIS_RESULTS.md)


## Pose forecasting on fresh control goals

The locked pose-plus-anytime repair solved 62/128 Push-T goals against 51/128 for the earlier precision-regularized scorer. The paired interval included zero. It solved 60/128 Reacher goals against Graph Anchors' 68/128. All 2,048 episodes replayed exactly. [Protocol](ICML_PRECISION_CONTROL_PROTOCOL.md) · [Results](ICML_PRECISION_CONTROL_RESULTS.md)


## Held-out doorway layouts

The frozen anytime scorer solved 1/96 TwoRoom and 3/96 Wall goals across eight geometries withheld from the planner banks. The gains measured on fresh goals in fixed layouts did not transfer. All 960 policy episodes replayed exactly. [Protocol](ICML_HELDOUT_LAYOUTS_PROTOCOL.md) · [Results](ICML_HELDOUT_LAYOUTS_RESULTS.md)


## Navigation and Reacher follow-up

The frozen anytime reachability repair improved pooled success by 4.69 points on 512 new goals. It tied the strongest navigation references at 128/128 in each panel and cut TwoRoom execution from 10.05 to 7.41 moves relative to retrieval. Graph Anchors still led the primary repair in Reacher. All 6,144 policy episodes replayed exactly. [Diagnostic and results](ICML_STAGE5_FOLLOWUP_RESULTS.md) · [Frozen protocol](ICML_STAGE5_FOLLOWUP_PROTOCOL.md) · [Raw outputs](../reports/icml27/stage5_followup/)


## Stage 5 reachability confirmation

One locked test covered 1,280 fresh goals across TwoRoom, Push-T, Wall and Reacher with LeWM and DINO-WM. Reachability beat matched scalar temporal distance by 8.28 points overall (simultaneous 95% CI [5.39, 11.25]). Navigation produced most of the gain. Simpler policies led on both navigation panels and Graph Anchors led on Reacher. Independent simulator replay verified all 11,520 episodes. [Protocol](ICML_STAGE5_PROTOCOL.md) · [Results](ICML_STAGE5_RESULTS.md) · [Raw outputs](../reports/icml27/stage5/)


## Learned reachability on fresh goals

On 192 fresh goals, learned reachability solved 83/96 TwoRoom detours and 32/96 hard Push-T goals, versus 24/96 and 10/96 for the frozen absolute scorer. The development criterion passed. The same-data temporal scorer achieved 74/96 and 31/96. All 1,344 live trajectories were verified. [Protocol and results](PATH_C_RESULTS.md)

## Matched scoring objectives on fresh goals

Path B tested two data-matched cost heads against tuned planners on 192 new goals. The difference head ranked initial TwoRoom candidates well and solved fewer goals than both the absolute-cost control and the best fixed policy. Simulator replay verified all 1,152 live policy episodes. [Protocol and results](PATH_B_RESULTS.md)

## Held-out retrieval diagnostic

The path E diagnostic was fit on TwoRoom and LeWM Push-T and tested on 192 unseen goals across DINO-WM Push-T and Wall. Both transfer checks missed the fixed criterion. All 896 policy trajectories were replayed. [Protocol and results](PATH_E_RESULTS.md)

## Single-switch development decision, 23 December 2026

One frozen iteration completed on 192 development goals. The gate beat fixed TwoRoom retrieval and fell one goal behind the elapsed trigger. It tied tuned model search in Push-T. Confirmation did not advance. [Protocol and results](SINGLE_SWITCH_DEVELOPMENT.md)

## Planning baseline and decision study, 23 December 2026

Reproduced 43/50 released LeWM TwoRoom successes, audited the calibrated planning pilots, and completed the crossed proposal and scoring diagnosis on 64 paired development goals. The one-switch oracle identifies headroom in both tasks. The learned pilot improved TwoRoom and did not improve on the best Push-T policy. [Decision memo](DECISION.md) · [Reproduce tables](../icml27/staged_report.py)

## Harder Push-T and TwoRoom, 23 December 2026

Completed and replayed 576 learned Push-T episodes, 384 paired TwoRoom episodes and 128 fresh detour follow-ups. Added LeWM with its learned ViT-Tiny encoder. [Raw arrays and analyses](../reports/icml27/hard/). [Protocol and estimates](../icml27/hard.md#results-23-december-2026)

## Closed-loop variance test, 23 December 2026

Completed both released predictors, 48 training starts, 96 held-out starts each, four 24-update predictor fits and paired hidden-pusher controls on 32 overlapping starts. All decisions replayed. See [scores and outputs](../reports/icml27/released/) and [integrity checks](../reports/icml27/released_integrity.log). [Protocol and estimates](../icml27/released.md#results-23-december-2026)

## Final run status, 22 December 2026

**Completed.** All 15 matched runs, 3,000 epochs and 90 verified checkpoints. No training, analysis or monitoring jobs remain queued. Earlier running labels below describe prior snapshots. [Trajectory contrasts](../reports/icml27/learning/paired_effects.csv) · [CPU verification](../reports/icml27/learning/cpu_validation.csv) · [Integrity manifest](../reports/icml27/final_manifest.json).

**Decision tests.** The [spread constraint](../reports/icml27/transport/screen.csv) failed. [WMHS-based ranking](SELECTIVE_ACTION_RANKING.md) used 240 eligible particle tasks and 256 more resets per visual environment. [Unit and integration results](../reports/icml27/release_tests.log) cover 59 checks. Replay from the repository with `python3.13 -m icml27.verify_results`.

**Limitations.** The saved validation history includes 123 nonfinite entries. All scheduled CPU scores were finite. The Git checkout supports numerical replay. Original model and simulator caches are local under existing ignore rules. No separate human review has occurred.

## Original inventory

The [manifest](../reports/icml27/manifest.json) records base revision, code hashes, versions, local hardware, downloaded files and checkpoint hashes. The worktree already differed from HEAD. The [historical inventory](../reports/icml27/inventory.csv) is a byte-level snapshot excluding Git internals, caches and this study. [Stored configs](../reports/icml27/historical_configs.json) cover 62 historical final and smoke checkpoints. The older workshop artifacts and final split locks were left in place.

## Completed

| Run | Evidence | Status |
|---|---|---|
| Historical reconstruction | [Audit log](../reports/icml27/audit2.log), [arm](../reports/icml27/arm.csv) | Recomputed 324,000 corrected particle rows and 14,400 arm rows, matched particle test weight digests |
| Gymnasium pilot and evaluation | [Pilot](../reports/icml27/pushpilot.log), [Pendulum](../reports/icml27/pilot.log), [evaluation](../reports/icml27/evaluation.log) | 70 trained checkpoints, 430,080 evaluation rows, exploratory |
| Released DINO-WM | [Pilot](../reports/icml27/dino.log), [comparison](../reports/icml27/dino_summary.csv) | Six pilot starts, then 128 paired starts with two action radii |
| Oracle and learned control | [Search log](../reports/icml27/oracle.log), [learned log](../reports/icml27/control.log) | 80 oracle and 240 learned replays, validation only |
| Particle repair | [Screen](../reports/icml27/mechanism.log), [fresh](../reports/icml27/confirm.log), [geometry](../reports/icml27/geometry.log) | 64 validation and 128 fresh starts, 10 historical models |
| External repair | [Center](../reports/icml27/transfer.log), [geometry](../reports/icml27/transfer_geometry.log) | 64 distinct starts each, one released checkpoint |
| Statistical checks | [Results](../reports/icml27/effects_all.csv), [tests](../reports/icml27/verification.log) | 34 tests passed |

## Historical launch state

[Live status](../reports/icml27/queue.json), [training](../reports/icml27/matched.log), [monitor](../reports/icml27/monitor.log). Local MPS runs one 200-epoch model at a time. First run removes variance at seed 42. In seed order 42,43,44 the queue covers no variance, no covariance, weighted invariance, full VICReg and unweighted MSE. An absent run in the live file is queued. Only complete=true marks completion. The monitor samples every 45 seconds and scores 8/25/50/100/150/200 on the validation screen, never the test. It reports a stall after 30 minutes without a step update. The launch depends on the local host staying awake and the processes remaining alive. It is not a hosted job.

## Failed, excluded or blocked

The first sandbox dependency fetch failed on DNS. An approved public download succeeded. An early Pendulum dataset contained an action arrow. Files beginning with pend_ other than pend_clean_ are quarantined by name and never enter the results. Duplicate SDL library warnings appeared during headless rendering. The runs completed and paired initial images matched. The first sandbox TeX run lacked cache access and succeeded on retry. No paid compute or private upload was used. Fresh full-budget results remain constrained by local wall time. No remote training host was configured in the checked SSH location.

## Proposed

Independent closed-loop goals with richer control tasks, a frozen-encoder predictor swap, contact-targeted intervention sampling, and more released model families. These are not part of the running queue. See [reproduction instructions](../icml27/README.md).

## Continuation study, begun 21 December 2026

| State at launch of the object study | Design | Artifact |
|---|---|---|
| Complete | 192 new particle starts, 10 predictors, 10 insertions, all suffixes. 191 complete starts. Eight factorial states plus three reflections | [Protocol](../icml27/propagation.md), [estimates](../reports/icml27/account/particles.csv) |
| Complete | Same temporal method on all 70 existing RGB models without gradient updates | [14 panels](../reports/icml27/account/visual.csv), [decision rule](../reports/icml27/visual_rule.csv) |
| Complete | 3141 step-five negative controls, then 3182 fresh 128-start replication with identical interventions | [Screen](../reports/icml27/cancellation_jepa_effects.csv), [protocol](../icml27/sign.md), [VICReg](../reports/icml27/sign_jepa_effects.csv), [MSE](../reports/icml27/sign_mse_effects.csv), [rule](../reports/icml27/sign_rule.csv) |
| Complete | 880 learned attempts including frozen exclusions across 80 fresh task/reset combinations | [Log](../reports/icml27/holdout_learned.log) |
| Running | 160 paired oracle attempts on same goals, DINO-WM three-block accounting and object probe | [Lock](../reports/icml27/test_goals/freeze.json), [planning](../reports/icml27/holdout.log), [temporal](../reports/icml27/temporal_dino.log), [object protocol](../icml27/object.md), [object log](../reports/icml27/object_replay.log) |
| Running and queued | Original training process unchanged. Added a read-only validation scorer for each of 90 snapshots | [Log](../reports/icml27/learning.log), [medians](../reports/icml27/learning/trajectory.csv) |
| Failed check | Initial object render reconstruction failed byte comparison when setting a rotated body pose. Replay of the first branch replaces pose assignment. Require byte equality at both endpoints before scoring | [Failure](../reports/icml27/object.log) |

The earlier proposed independent test goals and targeted object sampling have now been opened under fixed protocols. Neither is available for further tuning and independent testing.

## Results reconciled on 22 December UTC

Completed runs are recorded below. The earlier status table is a launch record. The historical benchmark's final-role command is still locked. The new independent holdout evaluator has now used the reserved seeds, which must never be called untouched again.

| Completed | Artifacts | Interpretation |
|---|---|---|
| 160 oracle and 880 learned holdout combinations | [Summary](../reports/icml27/planning_estimates.csv), [results](PLANNING_VALIDATION.md) | 77 eligible task/reset pairs. The repaired true-dynamics oracle solves all 77. |
| 128 DINO-WM fresh temporal starts | [Accounting](../reports/icml27/account/dino/summary.csv), [rule](../reports/icml27/dino_rule.csv) | Positive contribution from shared errors |
| 128 new paired object-axis tests | [Intervals](../reports/icml27/object_effects.csv), [data](../reports/icml27/object_test.csv) | Direction differs with axis. Motion-conditional recovery differs between pusher and object. |
| 512 additional starts per Gymnasium environment, all existing weights | [Protocol](../icml27/replication.md), [effects](../reports/icml27/timing/estimates.csv) | Comparing schedules on new starts does not support a universal timing rule. |
| New CEM proposal bank, 64 resets | [Protocol](../icml27/pool.md), [estimates](../reports/icml27/candidate_test/estimates.csv) | 238 ready tasks, 24 common proposals, ten fixed predictors |
| Supplemental shortcut and geometry audits in this worktree | [Identity](IDENTITY_NULL.md), [order](ORDER_SENSITIVITY.md), [time weights](TIMEWEIGHTED_BASELINE.md), [action effects](ACTION_RESPONSE.md), [matching](MATCH_COMPARISONS.md) | Shared starts, same simulator, exploratory only. No duplicate training. |

**Running at 05:31 UTC.** [Candidate confirmation](../icml27/decision.md), [switch-time test](../icml27/switch.md), [training queue](../reports/icml27/queue.json), [read-only CPU audit](../reports/icml27/learning/cpu_validation.csv) and two pre-existing monitors. Two complete training runs. The third worker resumed at epoch 128 according to its log. No finished run was relaunched. The [trajectory analysis](../icml27/trajectory.md) distinguishes exploratory thresholds from the original joint criterion.

**Recovered failures.** A boolean subtraction in the object summary and a pandas method lookup in a test were fixed without rerunning simulations. [Candidate worker](../reports/icml27/decision.log) stopped on a transient temporary file during a directory scan after writing 54 groups. The [resumed worker](../reports/icml27/decision_resume.log) checks the directory timestamp and skips stored groups. Intermittent MPS validation NaNs are tracked separately. No nonfinite loss is imputed. See [CPU checks](../reports/icml27/cpu_validation.log).

### Subsequent outcomes

* The [decision replication](../reports/icml27/decision/estimates.csv) completed on 128 resets and 472 eligible tasks. The three primary contrasts all include zero. Regret benefit failed the specificity criterion. The [initial and replication interpretations](PLANNING_VALIDATION.md) retain both outcomes.
* [Particle switches](../reports/icml27/switch/estimates.csv) completed on 128 fresh starts and all ten checkpoints across six schedules. Switching increases the mean directional contribution in both families. The [transfer protocol](../icml27/dino_switch.md) specifies another 128 paired starts on the released predictor. See [worker](../reports/icml27/dino_switch.log).
* [Unit and integration checks](../reports/icml27/switch_tests.log) passed all 51 cases including equal-radius selection invariance and command factorization. The [trajectory snapshot](../reports/icml27/learning/status.json) is written by python3.13 -m icml27.progress. Use the live monitor for newer epochs.

* [DINO-WM turn](../reports/icml27/dino_switch/differences.csv) and [matched-length particle turn](../reports/icml27/switch/turn_estimates.csv) completed. The small negative released-model effect differs from both positive particle shifts. The particle rotation arm was added after viewing DINO-WM and reused previous hold outcomes.
* The [analysis monitor](../reports/icml27/analysis_monitor.log) snapshots status every four minutes and checks that all 90 CPU evaluations are present before computing paired training contrasts. The only model updates in this phase belong to the original queue.

## Cursor snapshot

[Commit and run audit](CURSOR_RUN_AUDIT.md). Verified the 7046fcc snapshot against the earlier inventory, reconstructed 1,140 estimates and intervals, checked 29 module tests, and ran the contact-advection comparator on both panels. The larger contact test gives predicted-H5 MSE credit .927 versus .821 for the comparator, with the VICReg margin unresolved. No training was repeated.

## Frozen predictor crossover, completed

[Protocol and results](../icml27/cross.md) · [Factorial](../reports/icml27/cross/factorial.csv) · [Penalty controls](../reports/icml27/cross/terms.csv) · [Physical outcomes](../reports/icml27/cross/policy.csv). All 30 refits finished. Changing predictor loss induced harmful midpoint correction on both frozen representations. The diagnostic had mixed transfer and the non-oracle policy failed to outperform the ensemble. Mechanistic evidence is stronger. Practical superiority and independent architecture transfer remain unresolved.

## Variance transfer and physical selection

[Completed transfer study](../icml27/variance_transfer.md). The predicted direction of oracle correction harm failed to generalize. A fixed unit floor at equal weight to MSE worsened physical choices in all six primary visual settings on a fresh panel. Standardization attenuated the difference, and weaker penalties gave inconclusive effects. This is a conditional sensitivity finding. No closed-loop gain was demonstrated.
