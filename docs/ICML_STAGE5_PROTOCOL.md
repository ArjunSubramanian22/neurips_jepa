# Stage 5 confirmation protocol

## Question and decision rule

Does a distribution over offline demonstrated first-hit times help closed-loop planning compared with a matched scalar temporal-distance head and the closest published reachability and graph costs? The primary outcome is physical goal success at any executed macro-action endpoint within budget. The unit is a seeded goal paired across every method. A goal is a failure for a method if it reaches the budget without recording an endpoint strictly inside the threshold.

Three primary contrasts compare reachability with matched temporal distance, Li et al.'s trajectory reachability model (TRM), and Graph Anchors. Estimate the equal-weighted four-panel success difference in percentage points for each contrast. A broad superiority result requires a positive effect, Holm-adjusted two-sided p below .05 and a positive simultaneous lower bound for all three comparisons. The target effect for planning the experiment is 5 points. A positive pooled effect with a reversed panel warrants a narrower claim. Keep null effects, reversals, failed episodes, and ablations visible.

## Panels and independent goals

| Panel | Frozen dynamics and encoder | Train seeds (inclusive) | Test seeds (inclusive) | Steps / search depth | Success at executed endpoint |
|---|---|---|---|---|---|
| TwoRoom detours | LeWM ViT-Tiny and existing tuned MSE predictor | 120000–120127 | 124000–124319 | 14 / 2 | Agent Euclidean error <16 pixels |
| Hidden-pusher Push-T | LeWM ViT-Tiny and existing tuned MSE predictor | 121000–121127 | 125000–125319 | 8 / 3 | Mean object-landmark error <10 pixels |
| Wall doorway navigation | Released Meta DINO-WM with DINOv2 ViT-S/14 | 122000–122127 | 126000–126319 | 7 near or 13 far / 1 | Agent Euclidean error <4.5 native units |
| DM Control Reacher qpos matching | Released Reacher LeWM ViT-Tiny | 123000–123127 | 127000–127319 | 10 / 2 | Both joint errors <0.05 radians |

TwoRoom and Push-T extend earlier development protocols to separate seeds. Wall balances near and far starts, alternating travel direction. Reacher uses the published RGB environment and the default joint tolerance with fixed visual settings and witness-generated joint-pose goals, with start-to-target maximum joint displacement between 0.50 and 4.0 radians. The environment uses two physics repeats and each commanded action is held for five wrapper steps. The action normalizer uses zero mean and standard deviation 1/√3, the population values for the published uniformly distributed random action collection. Exact release-dataset moments were unavailable. These benchmarks are fixed closed-loop adaptations. Published success rates use their original continuous controllers and task pipelines. Wall is the sole DINO panel, so encoder family and environment are confounded. Head configurations are shared but heads are trained per panel. Inference for this sample covers the four tested model–task pairs.

Smoke tests use only the two seeds immediately preceding each training and assessment range. Their artifacts stay outside confirmation. Goals come from deterministic generators and witness trajectories, with no exclusions after sampling. If the simulator cannot render, the generator cannot produce a valid goal, or replay fails, the runner records the error and stops the affected shard for investigation. Reruns can resume missing cases with the same sealed code, fits and seed. A bug affecting outcomes requires a logged protocol amendment and rerun of every affected arm, with both versions retained.

## Shared data, model and budget

The eight source rollouts per training start are a feasible witness, four random single-command witness edits, one raw latent MPC roll-in, and two random command sequences of witness length. The original goal and unique terminal hindsight goals generate paired targets. Push-T goal renders hide the pusher. Prefixes with identical action history share one state. Label each state–goal pair with its earliest demonstrated hit in the suffix tree, including time zero. Treat a pair with no demonstrated hit by the longest observed suffix as right-censored. This estimates reachability through the recorded continuation support and includes no claim about minimal time under arbitrary control. Real encoder outputs and forecasted versions of those same states receive identical labels. Forecasts use up to the panel search depth of recorded actions from an observed ancestor.

All MPC arms use the same seeded permutation of at most 24 candidate sequences, covering every first action, and the same measured-state reset with common learned dynamics and horizon. Wall evaluates all four menu actions. Replan after one macro-action and shorten the search near the budget. Each method receives the same goal image. Native squared latent distance uses the full representation. On Wall, data-driven scoring methods use a common frozen 2×2 spatial pooling of the DINOv2 patch embedding and seeded Gaussian projection to 192 dimensions, omitting the model's proprioceptive channels from their scorer inputs. Native raw latent cost retains the released predictor's representation including proprioception. Candidate forecast counts match at any equal-length episode. Direct retrieval and behavior cloning use zero forecast calls and the same length cap.

| Arm | Scoring rule |
|---|---|
| Reachability | Stage C post-forecast CDF head with censoring likelihood, including a tail class. At each terminal forecast, minimize expected time capped at one plus the remaining macro-action budget. |
| Temporal distance | Same observed and imagined rows, same normalized input, same trunk and optimizer. Predict log first-hit time with a one-sided censoring penalty. |
| TRM | Li et al.'s pair features, two 256-wide SiLU layers and positive output, with smooth L1 over 100,000 sampled observed-trajectory pairs. Navigation and Reacher use temporal separation in wrapper steps divided by 224. Push-T uses the paper's pusher/block/angle state distance and the standardized, equal-weight native/learned cost hybrid. Push-T training pairs contain observed states while evaluation goal images omit the pusher. |
| Graph Anchors | Published fixed anchor search and closest-approach objective using author code. Use directed logged temporal edges, ten nearest neighbors filtered by the median single-macro-action distance, span six and switch cost one on navigation/Reacher, span two and switch cost three on Push-T. Use the shared categorical feedback controller. |
| Native latent (raw) | Raw terminal MSE MPC with stage-matched search. TwoRoom and Push-T use the prior fitted predictor. Wall and Reacher use released predictors. |
| Goal-conditioned BC | Classify the first recorded action on a shortest finite continuation, from the same observed states and hindsight goals. |
| Retrieval | Inverse-distance weighted vote among five nearest goal-conditioned BC records, with the same state-goal features. |
| Observed only | Reachability with simulated latent augmentation removed. |
| Uncensored only | Reachability with censored rows removed. |

Head fits use 2,560 AdamW updates, batch 256, fixed seed 27122027, learning rate .001, gradient clipping 5, weight decay .01 (.0001 for TRM). TRM uses equal update and minibatch budgets instead of the longer published schedule. Its Push-T hybrid standardizes each score across the current candidate set. BC uses the same optimizer budget. All data-based methods share the same collected trajectories, with labels and subsets determined by the method. Fit/graph/input and code checksums lock before the first full test. Graph Anchors uses the authors' [official source](https://github.com/syed-nazmus-sakib/graph-anchors/tree/82dc1f2fe40c0e2a4226d366de66dbf86a979a29), with CPU device placement. [Li et al., TRM](https://arxiv.org/html/2605.22164v3) is implemented from the paper. [Graph Anchors paper](https://arxiv.org/html/2611.34509v2). [Published Reacher checkpoint](https://huggingface.co/quentinll/lewm-reacher).

## Execution detail recorded before confirmation

All source collection and all fitted heads use CPU. To use CPU and Metal concurrently, Wall assessment assigns blocks of four seeds to alternating backends by integer division of the seed by four. Odd blocks use Metal and even blocks use CPU. The assignment balances near/far goals and travel direction on both devices. Every arm for a goal uses the same native DINO model and backend. Graph and learned heads use CPU. Both Wall smoke seeds followed identical action sequences across all nine arms on CPU and Metal. The small mechanical comparison did not enter the confirmation sample. All other panel inference uses CPU.

## Power and reporting

Use 320 test goals in each panel, for 1,280 paired goals. For a 5-point difference and paired discordance 0.30, a normal approximation using the conservative two-sided α = .05/3 requires about 1,257 pairs at 80% power, via `(z_(1−α/2) + z_.8)^2 × .30 / .05^2`. The discordance assumption comes from the Path C TwoRoom reachability–temporal pilot (29/96). For discordance .50, power with 1,280 pairs drops to about 55%. Panel estimates and higher-discordance contrasts have lower power. The study has one fit per arm and panel, so uncertainty is over new tasks conditional on the fitted policies.

Use 20,000 paired bootstrap resamples, stratified by panel for the pooled contrast, with fixed seed. Report 95% intervals and Bonferroni simultaneous intervals for the three pooled primary and twelve panel primary comparisons in their own families. Use exact McNemar/binomial tests with Holm adjustment within those two families. Secondary comparisons against the simple baselines and ablations are descriptive. Record individual goals, arms, executed actions, native error, success, candidate counts, timing and simulator replay. Report full study elapsed wall time, fit time and per-decision planning time separately. Per-method online timings amortize a shared cache, with arm order rotated by seed. They describe these runs and do not measure isolated deployment latency. Describe failed goals with final error and properties computed from actual traces.

Regenerate the aggregate, paired, failure, and timing tables from the committed CSVs with `python3.13 -m icml27.stage5_report tables`.

## Pretest simulator repair

Wall source collection exposed a native collision error on exactly vertical moves crossing its horizontal outer boundary. The slope-based calculation produced an undefined horizontal intersection coordinate. The Stage 5 adapter uses the segment's constant x only when the native output is nonfinite in this case, then applies the native tangential offset and boundary margins. Other nonfinite transitions raise an error. Finite native transitions pass through unchanged. The 31 affected source records were retained separately and regenerated on their original seeds. No held-out goal was run before this repair. The test split, outcome, budget, planner rules and other panels' fits are unchanged.
