# Stage 5 follow-up protocol

## Diagnostic questions

Use the completed Stage 5 trajectories to measure witness first-action agreement and errors for the strongest policies. This is retrospective evidence. Use Stage 5 seeds at offsets 32–63 in each panel for development. On the first eight of these goals, compare plan ranking at the root with predicted states and with states obtained by executing the same candidate sequences in the simulator. Keep the current observation, candidates, depth and scoring function fixed. Record whether Graph Anchors selected a waypoint, whether the winning action changed, and whether each winning action agreed with the witness. A witness action is a reference for route agreement and can differ from another feasible action.

On all 32 development goals per panel, compare Graph Anchors to minimum latent distance to the final goal over the candidate rollout. This removes the waypoint while preserving closest-approach aggregation. Compare to final forecast distance to remove intermediate scoring as well. Include the original reachability cost, goal-conditioned BC and retrieval.

## Repair and selection

The anytime score minimizes forecast-step index plus expected capped first-hit time over all intermediate forecasts. It reduces the effect of committing to a fixed terminal step. The policy prior subtracts three times squared peak BC probability times the proposed first action's BC probability from the range-normalized anytime cost. The graph blend assigns 75% weight to range-normalized Graph Anchors cost and 25% to the anytime cost. Evaluate it with and without the same BC prior.

A precision head predicts `log(1 + physical goal error / success threshold)` from the same pair features as reachability. Its labels use the original and hindsight targets and source states already in the Stage 5 bank. Push-T reconstructs the original target from the same seed and uses the original landmark error. Train on observed and imagined latents from those same four source splits, with the fixed Stage 5 head architecture, normalization, seed and 2,560-update schedule. At test time every score uses latent features, with physical error reserved for success and replay. The precision score takes minimum predicted error along a proposed sequence. A direct combination subtracts the BC prior from range-normalized precision cost. The precision blend interpolates range-normalized anytime and precision costs using the exponential of negative best predicted log error as precision weight. The prior version downweights the BC penalty by the same remaining weight.

Select one fixed cross-panel repair by highest total development successes across the anytime, policy prior, graph blend with and without prior, precision-only, direct precision with prior, and precision blend with and without prior. Ties prefer choices in that order, with the graph blend without prior ordered before the version with prior. No arm selection or tuning uses new test outcomes. Run all eight repair variants and all four original baselines on the same new goals. Retain the graph blend without prior as a secondary Reacher control even when a different variant wins development. Only the selected repair enters the primary comparisons. This is a single follow-up using existing world models, source records and controller budgets.

## Sealed test and interpretation

| Panel | Fresh inclusive seeds | Encoder and backend | Strongest prior reference |
|---|---|---|---|
| TwoRoom | 134000–134127 | LeWM ViT-Tiny, CPU | Retrieval |
| Push-T | 135000–135127 | LeWM ViT-Tiny, CPU | Reachability |
| Wall | 136000–136127 | DINOv2 ViT-S/14, Metal | Goal-conditioned BC |
| Reacher | 137000–137127 | LeWM ViT-Tiny, CPU | Graph Anchors |

Use the original task generators, success thresholds, seed-specific budgets and model inputs. Keep the first action coverage, common proposal set and original closed-loop evaluation. Record all goals with zero planned exclusions. Replay every executed action independently. Seal the selected arm, seeds, original inputs, code and precision weights before any fresh goal is evaluated.

The primary pooled contrast is selected repair versus original reachability on 512 goals with equal panel weights. Assess positive improvement with a two-sided paired exact McNemar test and a paired 95% bootstrap interval stratified by panel. Report all panel effects against their strongest prior references. For a stronger result, require a simultaneous lower bound above −5 percentage points in both navigation panels and Push-T, and positive superiority over Graph Anchors on Reacher. Use conservative one-sided Clopper–Pearson bounds for the paired win and loss rates, split over the two rates and four panel decisions. Use 20,000 paired resamples with a fixed seed for descriptive intervals. The 128 goals per panel are a follow-up screen for sizeable effects, with limited power for a new five-point effect. A positive pooled result with a panel reversal warrants a narrower claim. This experiment measures new goals with fixed geometry and one set of fitted models per panel.
