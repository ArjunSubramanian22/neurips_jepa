# Novelty notes: component-level layout diversity

Search date: 23 December 2026. Repeat on 5 January and 18 January 2027.

These notes come from the arXiv abstract pages and HTML full texts. A fetch agent read the pages, and some long pages were read only in part. Items marked *(partial read)* rest on a model summary of text that was not read verbatim. Each one must be checked against the PDF before it is cited in the paper.

## Gap

None of the papers below varies training-layout diversity separately for the encoder, the dynamics and the goal cost at fixed total data. None tests an offline diagnostic that says which component to diversify before training. Several papers make adjacent claims. These include the following.

- One component is the bottleneck: the goal cost in 2608.12959, 2605.22164 and 2611.34509.
- Offline ranking tests predict closed-loop failure: 2609.39235, 2611.34509, 2608.12959 and 2612.07580.
- Layout diversity helps joint training: 2502.14819.

The paper must position itself against all of them.

## Closest papers

| arXiv | Paper | Layout diversity | Component attribution | Held-out layouts with planning | Offline diagnostic |
|---|---|---|---|---|---|
| 2502.14819 v4 | Sobal et al., PLDM | 5/10/20/40 PointMaze layouts, 1M transitions fixed *(partial read)* | None (joint training) | Yes, disjoint layouts, 3 seeds | None |
| 2612.07580 | Wasinger, Götz, Castro, *Detection Is Free, Diagnosis Is Not* | Test-time shifts only (color, square, cog) | Encoder-only, predictor-only and full fine-tuning after a shift | Shifted Push-T | Ranking test that needs the simulator at test time |
| 2608.12959 v1 | Singh, *The Objective Is the Bottleneck* | None (TwoRoom, four checkpoints) | Predictor vs encoder vs objective; the objective is the limit | No | Cost-geometry check with no planning |
| 2605.22164 v3 | Li et al., TRM | Pair coverage for the scoring head only, at matched counts | The terminal score is the limit; the encoder holds the information | Geodesic-head transfer only *(partial read)* | Shared-candidate ranking audit |
| 2611.34509 v2 | Sakib et al., Graph Anchors | None; graph-data fraction ablation | The latent goal cost (range and focus failures) | Stitched goals, not new layouts | Directional ranking ρ(h) and graph distance |
| 2609.39235 v1 | Alrasheed, Azam, Akhtar, *The Planning Limits of Latent World Models* | Task diversity (13 Meta-World tasks), not at fixed data | Encoder, predictor capacity, objective, rollout length | Held-out tasks, not layouts | Plannable range; predicted 7/8 extra tasks *(partial read)* |
| 2611.17529 | Mylonas and Spyropoulos | One DotWall layout for training | Adapter on a frozen I-JEPA | Ordering on 4 unseen layouts, no planning success | None |
| 2607.04500 v1 | Jaiswal | Geography mix at a fixed 63K | None | No planning (driving surprise score) | None |
| 2606.27014 v2 | Cui et al., JEPA generalization theory | None | Latent vs input prediction only | No | Theory bounds only |
| 2605.21800 v1 | Maes et al., stable-worldmodel | Reset-time factors of variation | None | None reported *(partial read)* | Prediction MSE correlates poorly with success *(partial read)* |
| 2512.24497 v4 | Terver et al., JEPA-WMs | None | Design choices of the planner and the model | No | None |

## Numbers to verify before citing

- PLDM's held-out-layout success rates appear only in the plot of Figure 2 (right). The text gives qualitative claims only. These claims include "PLDM generalizes best – even when trained on just 5 maps – while other methods fail."
- JEPA-WMs Table 2 DINO-WM Wall is 64.1 (4.6), Maze 81.6 (3.4) and Push-T 66.0 (4.7) *(partial read; Table 2 was not seen verbatim)*. This is the target for the Phase 0 DINO-WM reproduction.
- 2608.12959 reports latent L2 against true distance at Pearson r = 0.426. Offset-100 success rose from 26.0% to 98.0% with its cost replacement.
- 2605.22164 reports TRM raising LeWM from 7.0% to 96.7% and PLDM from 32.7% to 84.0%.
- 2611.34509 reports LeWM raised from 13% to 85% on PointMaze-Medium and from 8% to 87% on PointMaze-Large.

## Consequences for the design

- The goal-cost arm is not a straw man. Three papers already show that the cost, not the encoder, limits planning in a single layout. The new question is whether this holds when layouts vary. It also asks whether diversity should go to the cost head, rather than the encoder or the dynamics.
- 2612.07580 is the diagnosis baseline for Phase 4. Ours must be offline and must not need the simulator at test time.
- PLDM's 4×4 maze generator gives the reference protocol for E2. E2 follows it: interior 4×4, 50–75% of cells open and connected, start and goal at least three cells apart. Our step equals one D4RL step, so a 5-step action block is about one PLDM step with action repeat 4.

## Full readings (Stage 1, 23 December 2026)

A fetch agent read these papers in full from the arXiv HTML. Figures were not viewed. Numbers that appear only in figures are marked as such.

**2612.07580, Wasinger, Götz and Castro, *Detection Is Free, Diagnosis Is Not* (v1, 4 December 2026; InterpScience workshop at NeurIPS 2026).**
- Setup: one LeWM-style ViT-tiny model trained on 64-px Push-T, with three test-time shifts (agent color, a larger and slower square agent, a displaced center of mass).
- Step 2 of their procedure executes 300 fixed plans in the target simulator. It compares how the encoded realized outcome and the predicted outcome rank those plans against the true outcomes.
- Step 5 adapts one module at a time with K = 20, 100 or 1000 target episodes.
- Color shift: encoder-only adaptation recovers about as much as full fine-tuning (ratio 1.25, 1.38 and 1.10). Square shift: predictor-only adaptation recovers 0.78, 0.87 and 0.94 of full fine-tuning.
- Their diagnostic needs the target simulator. They state that their offline signals are "post hoc, untested beyond these shifts."
- They do not study training-time diversity allocation, prediction before collecting data, layouts or mazes, or a trained goal cost.
- **Still new for us:** varying diversity per component at training time, and predictions committed before training on a held-out family.

**2502.14819 v4, PLDM.**
- Training layouts: 5, 10, 20 or 40, at a fixed 1M transitions (Table 3: 2000, 1000, 500 or 250 episodes per layout).
- Test layouts: 40 disjoint layouts with 1 trial each, 3 seeds per the captions. Success rates against layout count appear only in Figure 2 (right).
- Takeaway in their words: "PLDM generalizes best – even when trained on just 5 maps – while other methods fail."
- There is no per-component attribution. Loss ablations were run only in the 5-map setting.
- The layout sweep is confounded with episodes per layout.
- **A reviewer will say** it is already known that a latent-dynamics planner generalizes to held-out layouts from few layouts. Success against layout count end to end is not new.
- **Still new:** which component needs the diversity, and prediction of that.

From the code at commit `1bd7e564`:
- Layouts are 4×4 interiors with 50–75% open cells, smoothed by a cellular automaton (open becomes wall if more than 6 of 8 neighbors are open), with longest BFS path under 8 cells. Our E2 has no smoothing and no path-length cap.
- OOD trials use a start–goal separation of at least 5 cells, while the paper says 3.
- PLDM gives velocity as an input (2 planes). Its training data are random actions with random initial speeds of norm at most 5. Action repeat is 4 and episodes are 100 steps.

**2611.17529, Mylonas and Spyropoulos.**
- Method: a residual adapter on frozen I-JEPA ViT-H embeddings, trained with a ranking loss from an expanding curriculum, on one DotWall layout.
- Planning: DotWall 27/50 to 49/50, PointMaze 41/50 to 48/50. These are single runs with no intervals.
- Unseen layouts: cost-ordering agreement of 71.9% to 85.8% on 16 cases (4 layouts × 4 goals). There are no planning results on unseen layouts.
- It has no diversity sweep, no oracle substitution and no predictive diagnostic.

**2610.05550, Min, Li, Xu and Du (v1, 4 October 2026).**
- Released checkpoints (LeWM, PLDM, PreJEPA, DreamerV3, DINO-WM) on Push-T, TwoRoom, Reacher and Cube.
- Latent MSE is split into a center term and a response term, with true-future oracle substitution, plus a predicted-against-encoded (P/E) ranking test.
- Center error dominates MSE in 14/16 cells, yet response-only repair is better for decisions in 6 cells.
- Their one preregistered replication gave mixed results: one prediction contradicted, two unresolved.
- Training data are never varied.
- **Closest on the component question at fixed checkpoints. Still new:** the effect of training diversity per component, and prediction made beforehand.

**2606.32026, AdaJEPA, Wang, Bounou, LeCun and Ren (v1, 30 June 2026).**
- Test-time adaptation by one gradient step per MPC step.
- Fixed-total shape-diversity sweep on PushObj: (K = 4 shapes, 4k trajectories each) against (K = 1, 16k). Unseen shapes: 36% against 29% frozen, 52% against 46% adapted. In their words: "Diversity matters more than the number of trajectories per shape."
- Module choice depends on the shift: shape shifts are handled by the predictor, while visual and layout shifts need the encoder (test-time fine-tuning subsets).
- 25 training mazes, fixed: unseen layouts 49–53% frozen, up to 70.7–78.7% adapted.
- It has no goal cost, no per-component training-diversity split and no prediction made beforehand.
- **This is the closest prior work.** End-to-end diversity at fixed total data is already shown, and the paper must say so. Only the per-component allocation and its prediction are new.

**Verdict.** No paper read makes our main claim. The novelty is narrower than "diversity matters" or "the cost is the bottleneck." It is now specifically per-component allocation of layout diversity at fixed data, including a trained goal cost, plus a diagnostic committed before data is collected.
