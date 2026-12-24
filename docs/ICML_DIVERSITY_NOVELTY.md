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
