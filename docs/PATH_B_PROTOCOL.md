# Path B development test of action-cost differences

Test whether a scorer trained to preserve differences between candidate costs improves closed-loop planning on fixed, fresh goal sets. All model-based arms use the MSE-adapted pretrained LeWM checkpoints and the existing relative-action, five-step feedback interface. Use TwoRoom detours and hard Push-T with the terminal pusher hidden. There is no learned switching policy.

## Training and controls

At up to four states per training goal, generate the same discrete candidate sequence library as the tuned world model. Use the start, an early state on model or retrieval roll-in, and two later states chosen along the feasible goal witness. Skip later states that have already met the task's success threshold. Simulation replays from the same state to measure each candidate's endpoint. The TwoRoom label is a geometric distance to the target through the doorway when the agent is on the opposite side of the wall. The Push-T label is mean landmark pose distance. These labels use simulator state on training branches only. Normalize cost by each task's success threshold. Use a purely visual scorer at test time.

Both learned scorers receive identical features and labels. Features include the observed and goal embeddings, predicted and retrieved endpoint displacement, costs to the goal and local anchor, action sequence and budget. The learned heads share architecture, initialization, number of updates, train-only standardization and optimizer schedule. The absolute-cost head regresses on individual measured costs. The difference head minimizes squared errors in within-state candidate cost differences. Compute it as the mean squared centered residual, which is proportional to the mean squared ordered-pair error when conditioned on the same state. Test both with the tuned model's horizon and the same candidate library, scoring 24 or fewer sequences per decision. Execute the first action and reobserve.

Compare against tuned latent world-model scoring, tuned empirical rollout scoring, direct retrieval and the frozen elapsed-time switch from Stage 4 as an additional control. The switch uses its earlier thresholds, with no fitting on this experiment. For the direct comparison to pointwise, the two heads see the same data, simulator labels and candidate counts. The fixed comparators retain their previous search horizons and budgets. Archive candidate counts and observed timing with shared caches.

## Split and assessment

| Environment | Calibration goals | Fresh evaluation goals |
|---|---:|---:|
| TwoRoom | 128, 110000–110127 | 96, 111000–111095 |
| Push-T | 128, 112000–112127 | 96, 113000–113095 |

Use the two immediately preceding seeds per split for mechanical checks and exclude them from the reported data. Train on one fixed schedule per task. Lock coefficients before scoring evaluation goals. Both heads receive identical state groups and each group has equal weight. Only fixed seeds, known test goal images, actual observations, the reference bank and candidate actions enter runtime scoring. Run two-way open-loop diagnostics at the initial state on the same measured candidate futures. Compare the smaller first-eight subset with all available candidates. Measure score concordance and selected-plan regret for latent, absolute and difference scores. This checks how ranking behaves as more opportunities to exploit the scorer enter the library. It is secondary to the closed-loop result.

The primary metric is paired goal success for the difference head against the best fixed comparator and the absolute-cost head in each task. Report paired 95% intervals and exact McNemar tests with Holm adjustment over the four comparisons. Resolve same-success fixed comparators by lower mean error, then lexical order. A development result favoring the proposed method requires at least five points over each primary reference in both environments and positive paired intervals. Report the complete result, including endpoint error, costs in simulator commands, and measured ranking. This study concerns two controlled LeWM tasks and one training schedule. It is a development test.
