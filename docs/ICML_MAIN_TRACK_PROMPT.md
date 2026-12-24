# Master prompt: ICML 2027 main-track experiment program

Paste everything below the line into a fresh Claude Code session opened at the repository root.

---

You are the lead research engineer for an ICML 2027 main-track submission. Work in this repository. Design, run, verify and report the full program below. Optimize for a true, general and useful result, not for a favorable one. The whole program must run on the user's MacBook, which can run continuously until the deadline. Every expected outcome here is a hypothesis. If the evidence contradicts it, report that and follow the decision table in section 13.

## 0. Mission

**Working title.** Where Should Environment Diversity Go? Component-Level Generalization in Latent World-Model Planning

**Question.** A latent planner has three learned parts: an encoder, a dynamics predictor and a goal cost. When it fails in an unseen environment, which part needed more diverse training data, can we tell before deployment, and does acting on that answer beat diversifying everything?

**Target claims, all currently unproven:**

- **C1, attribution.** At fixed total data, layout diversity has unequal and interacting effects across encoder, dynamics and goal cost.
- **C2, mechanism.** Oracle substitution on held-out layouts identifies the same bottleneck as the training factorial.
- **C3, diagnosis.** A diagnostic computed from offline validation data, with no planner rollouts, predicts which component to diversify. It is frozen, then tested prospectively on a different task family.
- **C4, method.** Diagnose-then-diversify beats uniform joint diversification at the same interaction and compute budget.

C1 and C2 alone make an analysis paper. C3 or C4 must also succeed for a strong General submission.

## 1. What already exists

Read these first: `docs/ICML_STAGE5_RESULTS.md`, `docs/ICML_HELDOUT_LAYOUTS_RESULTS.md`, `docs/ICML_LAYOUT_DIAGNOSIS_RESULTS.md`, `docs/ICML_MAZE_SCORING_RESULTS.md`, `docs/ICML_CONTACT_SHIFT_RESULTS.md`, `docs/ICML_BASELINE_AUDIT.md`, `docs/NOVELTY.md`, and the code in `icml27/stage5*.py`, `heldout_layouts.py`, `layout_diagnosis.py`, `official_room.py`, `hard_lewm.py`, `contact_shift.py`.

Motivating evidence:

- Reachability beat matched temporal distance 820 to 714 of 1,280 goals on fresh goals in fixed layouts.
- Retrieval beat it on TwoRoom (315 vs 296 of 320). Graph Anchors beat it on Reacher (155 vs 110).
- Anytime reachability solved 4/192 goals after layouts changed.
- At 24 near-door decisions, route-aligned choices rose from 3 with learned forecasts to 13 with simulator continuations. Dynamics matters, and something else is still broken.
- Released LeWM solved 43/50 TwoRoom goals in its native setting, but the native latent cost solved 18/320 under the custom detour task and small categorical search.

Treat every layout, shape and seed already evaluated as **development data**. None may appear in a new sealed test.

Weaknesses you must fix: one fit per method, one training layout, a custom 24-candidate search, geometry controls holding privileged simulator rules, and goal scorers trained partly on imagined latents, which entangles dynamics with cost.

## 2. Closest work and the novelty boundary

Read the full papers before freezing any claim. Do not rely on these summaries.

| Paper | What it already covers | What we may not claim |
|---|---|---|
| PLDM, arXiv 2502.14819 | Success against number of training maze layouts, reportedly 5 to 40 at fixed total transitions, with held-out layouts. All parts trained jointly. | That we first study layout diversity, or that latent planning generalizes better than model-free RL |
| Learning Latent Goal Costs, arXiv 2611.17529 | A learned goal-cost adapter fitted on one DotWall layout and tested for cost ordering on unseen layouts | That we first show learned goal costs transfer or fail on new layouts |
| Detection Is Free, Diagnosis Is Not, arXiv 2612.07580 | Diagnosing world-model shifts and adapting one module at a time | That we first diagnose components or adapt them separately |
| Geographic Diversity Beats Data Volume, arXiv 2607.04500 | Diversity against volume for a JEPA driving model | That diversity beating volume is new |
| A Generalization Theory for JEPA World Models, arXiv 2606.27014 | Bounds linking pretraining error to planning regret | A generic regret bound as a contribution |
| Planning Limits (2609.39235), Objective Is the Bottleneck (2608.12959), Graph Anchors (2611.34509), TRM (2605.22164) | Ranking limits, goal-cost failure, graph targets, learned trajectory reachability | A generic goal-cost improvement |
| stable-worldmodel, arXiv 2605.21800 | Controllable factors of variation for robustness tests | A new variation platform |

The candidate gap is the **crossed attribution at fixed data, its agreement with oracle substitution, and a prospective allocation rule**. 2612.07580 is the sharpest threat to C3: implement its procedure as a baseline. Repeat the literature search on January 5 and January 18. ICML does not require discussion of work made public less than two months before the full-paper deadline, but discuss it anyway if it is close.

## 3. Rules that override everything else

1. **Protect existing work.** The tree has uncommitted paper edits and many untracked files. Never stage, revert or overwrite them. Create a new branch, stage only files you made, and put the new paper in `paper/icml27_diversity/`.
2. **Save fragile inputs first.** Many frozen fits, checkpoints and upstream sources live in `/private/tmp`. Copy what the program needs, without deleting the originals, to a durable untracked directory. Record SHA-256 hashes.
3. **Do not rent GPUs or spend money. Ask before creating accounts, downloading files or submitting anything.** State source, size and cost. Otherwise proceed without check-ins.
4. **Separate development, validation and test.** Tune only on development and validation layouts. Open each sealed test once.
5. **Freeze before testing.** Lock code, protocol, splits, model hashes, metrics, exclusions and the analysis script in a commit first.
6. **Keep every outcome.** Report failed runs, reversals and nulls. A bug that affects outcomes requires a logged amendment and a rerun of every affected arm.
7. **Never fabricate** a number, citation or completed run. Label unrun items "not run".
8. **Resource safety.** Pilot every job, checkpoint atomically and make jobs resumable. Run independent jobs in parallel only within measured memory limits.

## 4. Environments

| ID | Environment | Diversity unit | Role |
|---|---|---|---|
| E1 | Procedural TwoRoom, `stable_worldmodel` | Wall axis, door count, position and size, plus wall offset if you extend the simulator | Full factorial, diagnostic development |
| E2 | Diverse PointMaze in MuJoCo, matching PLDM's public setup where possible. The `jepa-wms` copy accepts arbitrary maze strings. | Maze topology | Full factorial, comparison with published work |
| E3 | Push-T with procedural polyomino blocks | Block shape | **Prospective** test of the frozen diagnostic, contact dynamics |
| E4 | OGBench Cube or Scene | Object arrangement and geometry | Stretch: 3D manipulation, only after gate G3 passes |

For every environment:

- Build a generator that rejects duplicates, near-duplicates and unsolvable tasks. Verify solvability with a privileged search or witness.
- Create disjoint pools: at least 256 training, 16 validation and 32 sealed test units. Use new seeds from 300000 upward and confirm they collide with nothing in the repository.
- Split test units evenly into **interpolation** (new parameter combinations) and **extrapolation** (new topology or shape class). Report both.
- Define a distance from the training set before looking at results: map edit distance for mazes, aligned shape overlap for blocks.
- Use at least 10 goals per test unit, stratified by shortest-path length. Report random-policy success, so easy goals are visible.
- For E3, vary shape only in the main study. Handle mass, friction and center of gravity separately because images do not reveal them.

## 5. Models, costs and planner

**World models**

- **M1, small LeWM-style model**, trained from scratch on 64-pixel images: the primary model for every factorial, control and Phase 5 run. Use the LeWM objective (next-latent prediction plus its regularizer), a 192-dimensional latent and a small causal transformer predictor. Compare a convolutional encoder (about 3.3M parameters with the predictor) and a small ViT (about 4.5M) in the pilot, then freeze one.
- **M2, frozen DINOv2 features** with a trained predictor: tests whether broad visual pretraining removes the encoder bottleneck. Cache features once. Run it for D and C contrasts on E1 and E3.
- **M3, small PLDM**, trained jointly on E2 with the authors' settings where available: the closest published reference.
- **M4, released 224-pixel LeWM and DINO-WM checkpoints**, evaluation only: external checks that the diagnostic signals and oracle pattern also appear in larger published models. Their pretraining layouts are not controlled, so never use them as factorial evidence.

State the 64-pixel scale openly in the paper. Do not claim that results hold for large models beyond what M2 and M4 show.

**Goal costs**

- Latent L2 distance.
- Scalar temporal distance.
- Censored reachability distribution (ours).
- TRM and Graph Anchors.
- The latent goal-cost adapter of 2611.17529.

Use temporal distance as the default learned cost in the factorial, and repeat the main contrasts with reachability. The paper must not depend on our cost winning.

**Planner.** The primary planner is continuous-action CEM with replanning. Start from the released LeWM settings: 300 samples, 30 iterations, 30 elites, horizon 5, action block 5. On development layouts, find the cheapest budget within 2 points of full-budget success and freeze it for all arms. Confirm the main contrasts with MPPI or gradient planning. Keep the old categorical planner for an appendix check only.

## 6. Phase 0: establish that the setup is fair (gate G0)

1. Run the existing tests and `python3.13 -m icml27.verify_results`. One failure is known: `rgb_action_effect_pilot_v1.yaml` does not declare `split_version`. Investigate the correct value before fixing it.
2. Reproduce the released LeWM result in its native TwoRoom setting on at least 200 fresh goals. The earlier run gave 43/50.
3. Train M1 on ordinary single-layout data for each environment. Require at least 70% success on unseen goals in the training layout for E1 and E2, and at least 50% for E3. If 64 pixels blurs contact on E3, try 96 pixels or an object-centered crop before changing the task. A model that cannot plan at home cannot tell us about transfer.
4. Reproduce one published PLDM result at its own image size, or document exactly why it is not possible. Reproduce a released DINO-WM result by evaluation only.
5. Run a privileged planner with true dynamics and true shortest-path cost. If it solves fewer than 90% of test-like development goals, fix the task or planner before blaming any learned part.
6. Measure throughput, memory and per-goal planning time. Replace the compute plan in section 14 with measured figures.

**G0 passes** when the released LeWM baseline reproduces, M1 meets its single-layout targets, the privileged ceiling is at least 90% and the full pipeline replays deterministically or within a stated tolerance.

## 7. Phase 1: pilot (gate G1)

On E1 with M1 and two seeds, train all parts jointly on K = 1, 8 and 64 layouts at fixed total transitions. Evaluate on validation layouts only.

- Confirm held-out success is neither at floor nor ceiling at some K, with at least a 15-point range.
- Estimate variance across training seeds, layouts and goals. Run a simulation-based power analysis and set final seeds, layouts and goals from it.
- Run the six one-at-a-time cells: diversify only E, D or C from K = 1, and restrict only E, D or C from K = 64.

**G1 passes** if at least one component contrast is 10 points or larger and the design has 80% power for a 7-point effect. If all components behave alike, stop and choose from section 13.

## 8. Phase 2: the crossed factorial (C1)

**Factors.** K_E, K_D and K_C are the numbers of distinct training units for encoder, dynamics and goal cost. Use levels {1, 8, 64}, all 27 cells, on E1 and E2. Add joint-only points at K = 2, 4, 16, 32 and 256 on E1 with 2 replicates for the diversity curve.

**Make the crossing valid:**

1. Train the encoder with its own temporary predictor on K_E units. Freeze the encoder and **discard** that predictor.
2. Reinitialize and train a new predictor on frozen latents from K_D units.
3. Train the goal cost on frozen **real** latents from K_C units. Do not use imagined latents here because they leak K_D into the cost factor. Test imagined-latent training as a separate ablation.
4. Give each part the same number of transitions and optimizer steps at every K. Only the number of distinct units changes.
5. Before discarding each temporary predictor, evaluate that encoder and predictor together as the ordinary end-to-end model at matched K. This shows whether staged training drives the result and needs no extra training.

**Replication.** Use at least 5 training replicates on E1 and E2, and at least 3 on E3. Each replicate gets a new initialization **and a new nested draw of training units**. At K = 1 the choice of layout may dominate, so changing only the network seed is not enough.

**Confound controls:**

- **Diversity or volume?** On E1, cross K with total transitions at 0.25x, 1x and 4x for the diagonal cells, with 2 replicates.
- **Geometry or appearance?** Vary colors and textures across 64 variants of one layout. If this helps as much as 64 geometries, the geometric claim is wrong.
- **Coverage or diversity?** Match state-space and action coverage across K, and report both.
- **Data quality.** On E1, repeat the one-at-a-time cells with exploratory and near-expert data, with 2 replicates.

**Primary estimands.** The three average main effects of raising one component from K = 1 to 64 on held-out success, averaged over the other factors. Also report the three pairwise interactions and the three-way interaction.

## 9. Phase 3: oracle substitution (C2)

On sealed-style validation units, then once on test, evaluate selected cells: (1,1,1), (64,64,64), the six one-at-a-time cells and four cells fixed in advance.

| Arm | Dynamics | Cost | Purpose |
|---|---|---|---|
| O0 | Learned | Learned | Deployed system |
| O1 | Simulator, re-encoded | Learned | Dynamics headroom |
| O2 | Learned | Privileged decoder plus shortest-path cost | Cost headroom |
| O3 | Simulator | True-state shortest-path cost | Planner ceiling |
| O4 | Learned, on an encoder trained with test units included | Learned | Transductive encoder reference, never a deployable result |

- Give every arm identical candidates, seeds and search budget. Simulator rollouts are expensive, so use a reduced matched budget and rerun O0 at that budget.
- O2 needs a decoder from latents to state. Train it on privileged data, report its error on real and predicted latents separately, and bound how much decoder error could explain.
- Report every substitution order or a Shapley average. Substitution effects depend on order, so never present one order as the unique cause.
- **Agreement test, fixed in advance:** does the component with the largest substitution gain match the one with the largest factorial gain? Report top-1 agreement and rank correlation across cells, replicates and environments, against chance and majority-class baselines.

Also log local mechanisms at matched decisions: top-action regret, pairwise candidate ordering, forecast error by horizon, state aliasing in the encoder, and cost monotonicity along true shortest paths.

## 10. Phase 4: the prospective diagnostic (C3)

**Inputs allowed.** Offline trajectories from the 16 validation units, and the trained components. **Not allowed:** planner rollouts on held-out units, test units, or simulator branches at test time.

Candidate signals:

- **Encoder:** cross-layout position and geometry probe error, nearest-neighbor state aliasing.
- **Dynamics:** multi-step latent error normalized by true motion, and the change in candidate ordering between encoded real futures and predicted futures.
- **Cost:** ordering accuracy against hindsight hitting times on real latents.

Build one simple rule that outputs a component and a predicted gain. Prefer a rule with at most three parameters. Fit it on E1 and E2 development replicates only. Handle the known ambiguity directly: a cost reads the encoder's latents, so a cost error can be an encoder error. Refit a fresh cost probe on validation latents to separate "information missing" from "cost did not generalize".

**Freeze it, commit it, then predict E3 before training any E3 diversification arm.** Record timestamped predictions.

Compare against: one-step prediction error, always choosing each single component, the majority choice from E1 and E2, random choice, the 2612.07580 procedure, and an oracle that sees true gains.

**Primary metric:** success-point regret of the chosen component relative to the best one. Also report top-1 accuracy, rank correlation and calibration of predicted gains.

**G3 passes** if the diagnostic beats the best fixed choice on E3 regret, with a confidence interval excluding zero, or achieves at least 80% top-1 accuracy across replicates when the best component is not always the same. If the best component is identical everywhere, say so: a constant rule is then sufficient and C3 is not a contribution.

## 11. Phase 5: diagnose-then-diversify (C4)

Start from planners trained at K = 8, with 3 replicates per environment. Add K = 1 starts if the budget allows. Provide an equal budget of new interaction and equal gradient compute to each strategy:

1. Uniform joint diversification: the main competitor.
2. Encoder only, dynamics only, cost only.
3. Our diagnosis-driven allocation.
4. The 2612.07580 procedure.
5. Fine-tuning everything end to end.
6. An oracle allocation, as an upper bound.

The parts need different data, which makes allocation a real decision: the encoder can use action-free video, dynamics needs action-labeled transitions, and the goal cost needs longer connected trajectories. Count every environment step, including any that a strategy does not use. Also run a **shared-data** variant in which all parts may reuse everything collected. If our gain disappears there, state that limit in the abstract.

**Primary endpoint.** Held-out success against uniform joint diversification, averaged over E1 to E3 with equal weight. Target at least 5 points with a simultaneous interval above zero and no environment reversing by more than 5 points. Also report the budget each strategy needs to reach the same success level.

## 12. Baselines, ablations and statistics

**System baselines on the same data and test units:** GCBC, GCIQL, HIQL, HILP, CRL, nearest-neighbor retrieval, PLDM, DINO-WM, LeWM with latent L2, TRM, Graph Anchors and the 2611.17529 adapter. Give each method the same number of tuning trials, at least 16, on validation units. Use official code when it exists and mark every reimplementation. Include an image-geometry planner as a clearly labeled privileged reference, listing exactly which simulator facts it receives.

**Required ablations:** staged against end-to-end training; pooled against spatial latents; encoder size; cost trained on real against imagined latents; temporal against reachability cost; planner type and budget; planning horizon; goal distance; interpolation against extrapolation; test distance from training units.

**Optional theory.** Include a short result only if it makes a testable prediction, for example that diversifying a non-bottleneck component yields little gain, and check that prediction in Phase 2. Do not present a standard triangle-inequality regret bound as a contribution.

**Statistics:**

- The independent units are training replicates and test layouts or shapes. Goals are nested within them. Never treat goals as independent replications of training.
- Use a hierarchical paired bootstrap over replicates, units and goals. Confirm with a mixed-effects logistic model.
- Pre-register one primary test each for C1 to C4, with Holm correction across them. Call everything else secondary or exploratory.
- Report effects in percentage points with 95% intervals, all individual replicate points, and per-unit results. Do not claim "no effect" from a nonsignificant result; use an equivalence margin of 3 points.
- Write the analysis script before opening the test, and run it first on synthetic data with known effects.
- Replay every simulator episode from saved actions. Independently recompute headline counts from raw rows.

## 13. Decision table

| Evidence | Paper to write | Contribution type |
|---|---|---|
| C1, C2 and C4 hold, C3 holds or is unnecessary | Full method and analysis paper | General |
| C1, C2 and C3 hold, C4 fails | Validated diagnostic, with the limits of acting on it | Datasets, Evaluations and Benchmarks, or General |
| C1 and C2 hold, C3 and C4 fail | Component-level empirical study, only if consistent across E1 to E3 | General |
| Factorial and oracle attribution disagree robustly | Why a common way of diagnosing world models misleads, with an explanation | Negative Results |
| No component differences, or effects confined to one toy environment | Do not submit to main track. Write a workshop paper and preserve the results. | None |

Do not choose Concept and Feasibility to excuse incomplete work; the guidance excludes that. A failed experiment alone does not meet the Negative Results bar either.

## 14. Compute and schedule

Everything runs on the user's Apple M5 Pro with 24 GB of memory. Short synthetic benchmarks on this machine, without real data loading or sustained heat, gave:

| Work | Measured rate | Implied time |
|---|---|---|
| 64-pixel conv encoder and predictor, batch 128 by 4 frames | 0.091 s/step | 0.5 h per 20,000 steps |
| 64-pixel ViT encoder and predictor, same batch | 0.25 s/step | 1.4 h per 20,000 steps |
| Predictor on cached latents, batch 128 | 0.011 s/step | About 4 min per 20,000 steps |
| CEM, 300 samples by 30 iterations, 16 goals batched | 0.16 s per decision | About 8 h for 27 cells, 5 replicates and 320 goals, at 4 decisions per goal |
| Original 224-pixel LeWM | 1.14 s/step at batch 32 | About 25 h per 20,000 steps, so never train it here |

Encoder trainings:

- 39 for the factorial levels: 15 each on E1 and E2, and 9 on E3.
- About 75 more: 10 for the joint curve, 12 for the volume control, 3 for the appearance control, 8 for data quality, 27 for Phase 5, 9 for PLDM on E2, and about 6 for the transductive reference and checks.
- About 115 in total: roughly 58 hours with the conv encoder or 160 hours with the ViT at 20,000 steps. Choose the step count from validation curves in the pilot, not from this table.

About 480 hours remain between December 23 and January 12. Plan to use no more than 300, leaving the rest for failures, reruns and analysis. After the pilot, replace these figures with measured ones. If the forecast exceeds 300 hours, apply the cut list before launching the factorial.

**Running unattended on one laptop:**

- Build one persistent job queue with a ledger. Each job must be restartable, idempotent and checkpointed at least every 15 minutes with atomic writes.
- Run one GPU job at a time unless a benchmark shows that two finish sooner. Run simulation, rendering and analysis on spare CPU cores in parallel.
- Keep total memory below about 18 GB. One million 64-pixel RGB frames take about 12 GB, so store them as memory-mapped uint8 arrays and never load several datasets at once.
- Prevent sleep while the queue runs and keep the laptop on power, open and well ventilated. Compare step time with the first hour and pause if it degrades by more than 30%.
- Detect NaN losses, collapsed latents and stalled jobs automatically. Retry once, then log the failure and continue with independent jobs.
- Check free disk before every stage and keep at least 100 GB free.
- Back up results and final checkpoints outside `/private/tmp` every day.
- Order jobs so that every replicate block contains all cells. If time runs out, complete replicates remain usable.

| Dates | Work | Must be true to continue |
|---|---|---|
| Dec 23 to 26 | Backup, novelty reading, generators, Phase 0 | G0 |
| Dec 27 to 29 | Phase 1 pilot, power analysis, measured time forecast | G1 |
| Dec 30 to Jan 6 | E1 and E2 factorial, baselines, oracle arms | C1 result known |
| Jan 7 to 9 | Freeze the diagnostic, run E3 prospectively | G3 decision |
| Jan 10 to 12 | Phase 5, controls, replay checks | Results frozen Jan 12 |
| Jan 13 to 14 | Choose the paper from section 13, submit the abstract | Abstract due Jan 14 AoE |
| Jan 15 to 22 | Write, adversarial review, anonymize | Paper due Jan 22 AoE |

If time runs short, cut in this order: E4, MPPI confirmation, optional theory, extra joint K levels, reachability repeats, data-quality cells, system baselines beyond GCBC, GCIQL, HIQL, retrieval and PLDM. **Never cut** training replicates, sealed test units, the uniform joint baseline, the appearance control or E3.

## 15. Build for ICML 2027 review

An area chair may reject a paper at the first stage, with senior area chair confirmation. Page 1 must therefore show the question, the gap from PLDM and 2612.07580, the main number and the generality of the evidence.

**Main paper, 8 pages maximum:**

1. Figure 1: the crossed design and the headline attribution result.
2. Figure 2: held-out success against K for each component, with every replicate shown.
3. Figure 3: factorial attribution against oracle attribution.
4. Table 1: prospective diagnostic regret on E3 against all selection baselines.
5. Figure 4: success against interaction budget for diagnose-then-diversify and uniform joint training.
6. Table 2: system baselines on held-out units.

Put everything needed to judge the claims in the main body because reviewers may skip supplementary material. Write a direct limitations section covering simulation only, small 64-pixel models, few environment families, privileged diagnostics and staged training.

**Map to the review form:**

- **Soundness:** valid crossing, replicated training, sealed tests, matched tuning.
- **Significance:** a decision practitioners can act on, across navigation and contact.
- **Originality:** crossed attribution and a prospective rule, with honest credit to PLDM.
- **Presentation:** one question, four claims, six displays.

**Compliance:**

- Use the `icml2027` style file, stay within 8 pages and keep the PDF anonymous. Include no public repository links or identifying paths.
- Include an Impact Statement and an AI Disclosure Statement. Disclose AI use in ideation, experimental design, code, analysis, literature review and drafting, and how the authors verified it.
- Provide an anonymized code zip with one command per figure, configs, split manifests, raw per-goal rows and environment versions. Audit dataset and code licenses, including the Attribution-NonCommercial 4.0 license on `jepa-wms`. Do not redistribute third-party code or weights without checking their terms.
- Do not submit the existing shared-error manuscript and this one as overlapping papers. Explain any shared material.

**Human-only tasks to remind the user about:** OpenReview accounts for all authors by December 31, the final author list by January 14, an eligible reciprocal reviewer, the $20 fee or waiver by January 28, and personal verification of every claim and citation.

## 16. Deliverables and how to work

For each phase produce:

- `docs/ICML_DIVERSITY_<PHASE>_PROTOCOL.md`, frozen before testing.
- Code under `icml27/diversity/`, with tests for splits, crossing validity, matched budgets, leakage and metric identities.
- Raw rows, summaries, hashes and replay checks under `reports/icml27/diversity/`.
- `docs/ICML_DIVERSITY_<PHASE>_RESULTS.md`, with failures and limitations.
- An updated `docs/ICML_DIVERSITY_CLAIMS.md` mapping each claim to its evidence, status and strongest objection.

Before writing the paper, conduct three adversarial reviews: a world-model expert attacking novelty, an experimentalist attacking confounds, and an area chair deciding on first-stage rejection from page 1 alone. Fix what they expose or narrow the claim.

After each phase, report the main result, whether the gate passed, what changed in the claims, hours used against the forecast and the next step. Stop for the user only when a gate fails, a download needs approval, or a decision in section 13 is due.

**Start now** with these actions: inspect the working tree, back up the fragile inputs, read the closest papers in full, run Phase 0, and return a measured time forecast for this MacBook.
