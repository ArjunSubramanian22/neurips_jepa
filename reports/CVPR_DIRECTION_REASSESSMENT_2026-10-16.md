# Research direction reassessment — 16 October 2026

## Decision

The best remaining **bounded research bet** is a benchmark of **task-equivalent goal images and their effect on physical action regret**. Test whether changing a goal image without changing the requested physical outcome changes the planner's choice. Separate errors in the visual goal cost from errors in learned dynamics by also ranking *real simulated candidate futures*. This is a proposal, not an established novel finding or a claim that the project is CVPR-ready.

The broad concepts behind it are established: task relevance, goal-conditioned abstraction, distractor rejection, and failures of latent planning costs all have close predecessors. The potential contribution must be the controlled evaluation, consequential failures across strong existing systems, and an effective response that survives relevant baselines. Renaming a mask or reporting another two-seed toy failure will not suffice.

## What was inspected

A repository inventory covered src, scripts, configs, benchmark, docs, research_ops, paper, tests, analysis, evaluation, stats, anonymous_release, results, and experiments. It indexed 702 text files and extracted Python definitions without parse errors. The inventory is in `research_notes/CVPR research direction reassessment/repository_inventory.json`. Counts include historical and duplicated release material; this is not a claim that every file was manually read. Core simulator, renderer, training, masking, planning, intervention, and evaluation implementations received targeted inspection, together with current decision reports and the three pilot worktrees. Binary checkpoints were not exhaustively inspected, and models were not retrained for this reassessment.

The literature search checked primary papers and author project pages, including recent September–October 2026 work. An unsuccessful search for an identical experiment does not establish priority.

## Repository findings that change the decision

1. **The main MPM observations are physical sensor rasters.** `scripts/generate_trajectories.py:335` implements density, horizontal velocity, and vertical velocity, despite the function name `render_rgb`. `src/rgb_render.py` implements separate appearance RGB; `docs/RGB_OBSERVATIONS.md` reports a visibility pilot, not a trained appearance-RGB comparison. High MSE planning accuracy cannot establish equivalent performance from ordinary camera images. This is a reporting distinction and a useful transfer control, not by itself a novel paper.
2. **The arm already separates object motion from robot motion.** `src/envs/mujoco_arm.py` tracks object positions and joint control state separately; tasks include push_object, fold_clear, and cover_post. Exact simulator state restoration and rendering make controlled visual-goal interventions feasible. The arm model is simplified: collision properties and camera visibility must be audited before presenting it as realistic manipulation.
3. **A basic intervention mask already exists.** `src/target_mask.py` computes observation differences between counterfactual futures; `src/models/patch_targets.py` and training support patch-based targets. Motion masks can emphasize robot motion that is genuinely action-dependent yet irrelevant to a particular object goal. Adding another difference mask would neither be new to this repository nor new to the literature.
4. **The benchmarking infrastructure is the reusable asset.** Fork replay, physical/raster checks, model adapters, physical regret, and explicit null controls are more valuable than another architecture sweep. `src/envs/mujoco_box_push.py` provides a simpler existing manipulation environment for feasibility checks. Its presence does not establish independent replication of a new claim.
5. **Some existing reports are historical.** In particular, older confirmation matrices and manuscript text must not overrule the newer completed-run records. Preserve old freezes as history and identify which report governs each claim.

## What the three no-go results actually rule out

**Decision-prediction pilot:** Extra decomposition features failed their frozen incremental-R² rule. The reported −0.032 interval crosses zero; family membership already explains much of the apparent checkpoint association. Do not claim that the decomposition predicts regret independently of simpler metrics. The 12 unique holdout episodes also limit broad conclusions. Source: sibling worktree `neurips_jepa_action_prediction/experiments/ACTION_DECISION_PREDICTION.md`.

**RSSM goal-context pilot:** Changing posterior context did not consistently improve generating-action top-1 across both seeds. Correction to the earlier conversation: its positive RMS gaps mean *lower* physical error, not higher error. The frozen combined gate still failed. The decoder's exploratory 5/8 result does not reopen that gate, but it means the study did not prove every readout useless. Source: `neurips_jepa_goal_context/experiments/GOAL_CODE_CONTEXT_DECISION.md`.

**Arm variance-placement pilot:** The intervention changed encoder/predictor scale without reliable downstream improvement. Moving the hinge is a known design choice. Raw latent MSE across drastically changed representation scales is not a common physical-quality metric. The failed joint probe, including weak readouts from comparison encoders, motivates checking the measurement ceiling before concluding that all relevant information is absent. It does not justify a five-seed repetition of this fix. Source: `neurips_jepa_arm_ratio/experiments/ARM_RATIO_MECHANISM.md`.

These are specific negative decisions, not mathematical impossibility results about future research. They also do not justify searching thresholds until a positive result appears.

## Closest literature and what it already occupies

- [Terver et al., What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497): prediction/unrolling quality and planning performance need not agree. The broad mismatch is established.
- [ActSWM](https://arxiv.org/abs/2607.26712), [Delta-JEPA](https://arxiv.org/abs/2606.31232), and [Do-JEPA](https://arxiv.org/abs/2609.37378): action sensitivity and learning intervention effects are already active method directions. Another latent displacement term needs a specific advantage over these approaches.
- [What Can Latent World Models Know?](https://arxiv.org/abs/2607.27017), revised September 26: PokeWorld compares physical information in raw observations, representations, inputs, targets, and forecasts, with real-data corroboration. A generic stiffness-observability or multimodal-probe paper would face substantial overlap.
- [On the Identifiability of Controlled World Models](https://arxiv.org/abs/2607.22430): controlled-model identifiability and action excitation already have theoretical treatment. The repository could provide empirical cases, but excitation alone is not an unoccupied claim.
- [WorldSimProbe](https://evophys.com/WorldSimProbe/): explicitly traces action realization into robot motion and environment interaction, including contact grounding and action calibration. This is a particularly close benchmark competitor. Simply scaling the existing causal-chain audit is insufficient differentiation.
- [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235), September 30: evaluates several frozen visual backbones and shows limitations persisting with perfect simulator predictions when goals exceed the planning horizon. A new pilot must keep goals within the supported horizon and distinguish goal-equivalence failures from this known mismatch.
- [Dueling World Models](https://arxiv.org/abs/2608.06706): action-centering removes common action-independent variation, with action-correlated distractors a stated boundary. It is relevant prior art, not a reason to claim the controllability/task-relevance distinction was newly discovered.
- [Policy-shaped prediction](https://arxiv.org/abs/2412.05766), [ReOI](https://arxiv.org/abs/2506.16565), and [Mask World Model](https://arxiv.org/abs/2604.19683): task-aware prediction, observation interventions, and semantic masks already address distractions. Simple cropping/masking must be a baseline.
- [Goal-conditioned bisimulation](https://proceedings.mlr.press/v162/hansen-estruch22a.html): functional goal equivalence and abstraction precede this proposal. Do not present goal equivalence itself as a new mathematical concept.
- [Predicted Futures Are Not Enough](https://arxiv.org/abs/2610.09309), October 7: learns an object-pose goal readout for execution. A generic object-centric goal head would have close current competition.

## Proposed decisive pilot

**Question:** Under an explicit fixed task, can equivalent visual descriptions of the same physical goal induce materially different physical regret? Does the error remain when the dynamics prediction is replaced by real simulator futures?

**Example:** The task is to move the green object to a target position. Several goal images show that same object position with different final robot poses. A valid planner need not reproduce the robot pose unless the task explicitly requires it. Include a second task where robot pose *does* matter; otherwise permanently hiding the robot may look sufficient by construction.

**Task specification:** Every compared method receives the same goal image and the same task identity or task-region annotation. A goal image alone can be ambiguous about what must match. Do not score a full-scene imitation system as wrong for lacking an unprovided object-only instruction. Distinguish unmodified generic systems from systems adapted to this explicit contract.

**Construction:** Begin with 32 fresh development initial states, two existing model seeds, 16 candidate sequences, and four equivalent goal images per state. These are proposed design values, not results. Generate valid, reachable terminal configurations using simulation; match object position/orientation and relevant velocities within declared tolerances. Keep camera, object visibility, and horizon fixed. Do not teleport objects into impossible contacts. If equivalent images cannot be obtained without changing task-relevant variables, stop and report that feasibility failure. Reserve new replication seeds/states before inspecting pilot outcomes; already-used arm or MPM tests are not new confirmation sets.

**Three ranking levels, same candidate library:**

1. A physical oracle ranks actual candidate endpoints under the declared task distance.
2. The model's visual goal cost ranks actual rendered candidate endpoints. This removes learned dynamics error. For RSSM, declare equal-information history/context handling; do not sneak goal-generating actions into the encoder.
3. The planner ranks predicted endpoints. Compare its errors with level 2, without assuming an additive decomposition.

**Primary measurement:** Paired change in physical regret across equivalent goal images, averaged within each independent initial state. Regret is task distance of the selected candidate minus the smallest candidate task distance. Report its units. A changed action is not a failure if the new action achieves an equivalent outcome.

**Secondary measurements:** Worst-equivalent-goal regret, task success, selection disagreement, and the candidate oracle margin. Use episode-cluster uncertainty; seeds, candidates, and alternate goal images are not independent episodes. Predeclare ties and near-equivalence tolerances from simulator replay precision and task tolerances, not from favorable performance. Keep exact generating-action recovery secondary.

**Controls:** Identity re-rendering; genuinely changed object goals; task switches making robot pose relevant; physical-oracle invariance; shuffled task/goal; matched visibility; equal planning horizon; easy/medium/hard candidate margins. Check that every task has physically distinct feasible outcomes and that simple state or image baselines can solve it.

**Strong baselines:** Full-image pixel cost; existing MSE/VICReg visual costs; object/robot crops chosen from the common task annotation; task-aware patch pooling; an oracle segmentation ceiling clearly marked privileged; a suitable frozen public visual encoder if its resource footprint fits. Action-centering is an explanatory comparator, not necessarily a complete goal cost. Any learned repair must be compared with simple task-conditioned masks and use no test-time simulator outcomes.

**Progression rules:** Engineering validity first. Then look for a reproducible, physically meaningful regret increase under equivalent goals in more than one competent representation, including a baseline outside the broken arm VICReg family. Require an independent development replication with the same analysis. If all effects are near-ties, invisible-image artifacts, horizon mismatch, or a single collapsed checkpoint, stop this direction. If simple task masks solve everything, the result may be useful evaluation evidence, but is not a new masking method.

A positive pilot supports building a benchmark, not declaring a method-paper win. A stronger paper would need a public standard manipulation task, strong external baselines, held-out goal variations, and an improvement beyond simple masks or a broadly consequential benchmark finding. Only then decide whether a learned relevance score, task-conditioned goal cost, or robust aggregation across equivalent goals warrants development. None is asserted novel here.

## Resource and submission implications

The campaign recorded an M1 with 8 GB memory. This session measured only about 5.5 GiB free disk. Reuse checkpoints and stream endpoint images; avoid copying datasets or creating another full checkout. First measure runtime on four states, including goal construction, replay checks, and model encoding. Project runtime/storage from those measurements before expanding to 32. No runtime for this proposed pilot has yet been measured.

Do not retrain the mature MPM models. Do not reinterpret their density/velocity results as camera-RGB results. A later appearance-RGB replication would be a separate experiment with new analysis choices, not a silent correction.

For CVPR, this is the most defensible next experiment I found given the repository, not an acceptance forecast. The existing work still needs stronger external generality and clear separation from close benchmark papers. For STS, the existing completed work and honest negative pilots remain substantive evidence of research judgment; a new speculative branch should not delay preparing an accurate application or fabricate independent contributions.

**Current status:** repository/literature reassessment complete; new goal-equivalence pilot proposed but not run; no new model, benchmark result, or CVPR-readiness claim established.
