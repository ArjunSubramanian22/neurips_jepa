# Decision calibration for closed-loop planning

## Protocol fixed before running

Use the MSE-adapted pretrained LeWorldModel checkpoints for TwoRoom and Push-T. Compare three controllers with identical goals, action candidates, horizons and data. All run one-step visual goal scoring with fresh observations after each five-step command. The world-model controller ranks predictions. The retrieval controller uses the recorded action on the shortest latent graph path in TwoRoom and inverse-distance weighting of observed outcomes from four nearby states in Push-T. TwoRoom provides the same local goal to the world model and the switcher. Push-T uses the final goal image with the pusher hidden. The world model receives two copies of the current embedding with a zero previous command to match the TwoRoom waypoint control. Each task preserves its previous action set and success threshold. The existing public-weight adapter and approximate normalization are unchanged.

Use the existing 256-state TwoRoom graph and 2,048 observed transitions. For Push-T create 160 reference states with all three actions measured after a random roll-in of zero to three actions. Retrieve using visual distances and distance between the rotated action banks. Draw reference seeds 98100–98259. In both tasks, calibration and test share the same bank.

For each calibration goal, follow retrieval and sample up to four decisions at steps 0, 2, 4 and 6. At each disagreement, try the model action in a separate simulator replay and follow retrieval for the rest of that episode. The target is the terminal return difference between these two futures, with successful completion receiving one point and a bounded distance term contributing up to one further point. Fit ridge regression with an unpenalized intercept and standardized features using only calibration goals. Features include the margin between proposed actions, the local empirical advantage, the local variability of action cost differences, neighbor distance and distance to the scoring target. Normalize scalar features within each decision where possible. Use the model action when its predicted advantage is positive and retrieval otherwise. No test-time counterfactual queries, fitted weight updates or privileged state inputs to the decision. Success and physical distance are measured by the evaluator.

Calibration uses 64 goals per environment, seeds 97400–97463 in TwoRoom and 98600–98663 in Push-T. Test uses seeds 97500–97595 and 98700–98795, respectively. Test policies run on identical deterministic resets. Primary is success against each baseline in each environment, with exact paired tests and Holm correction across four comparisons. Report paired endpoint distance, switches, empirical regret diagnostics and paired percentile intervals. Record policy timings and data budgets. The calibration adds simulator transitions, so a gain over fixed policies would require an additional budget-matched learned control to establish efficiency.

## Development status under the staged research protocol

The gate and its holdout were already underway when the staged protocol was set. Treat all of these goals as development data. Each of the two environment-specific regressions uses only its 64 disjoint calibration goals. The test used the same seed for the three policies per environment.

| Environment | Calibrated | Always model | Always retrieval |
|---|---:|---:|---:|
| TwoRoom detour | 39/96 | 16/96 | 20/96 |
| Push-T with goal pusher hidden | 6/96 | 7/96 | 3/96 |

TwoRoom improved by 19.79 points over the stronger fixed baseline, with a descriptive paired interval of 9.38 to 30.21 points. In Push-T it lost one success relative to always using the model. The gate was fit separately for each environment and only tested with LeWM. World-model and retrieval proposals are compared conditionally on their own live paths. The audit replayed all policy commands and checked success and regression decisions. The first Push-T pilot stopped when removing a fully invisible pusher left pixels unchanged. The recovered pipeline verifies shape removal while allowing identical pixels in that case. Pilot and evaluation seed sets are disjoint. Per-goal candidate traces and calibration budget are in [outputs](../reports/icml27/decision_calibration/).

The CEM and matched-search baseline audit is separate. One-step candidate scoring is a deliberately small development baseline. Published methods, an additional encoder family and more benchmark environments are required before any general claim.
