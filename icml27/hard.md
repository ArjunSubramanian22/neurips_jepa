# Harder closed-loop Push-T evaluation

Fixed before evaluation. Use the final matched MSE and unit-penalty predictor fits from the [previous study](released.md). Train the LeWM comparison on the same 192 edges with frozen encoder, visual projector and action embedder, fitting predictor and prediction projection. Use two frames of context for all, two-step model predictive control enumerating 3 by 3 commands, then one-step scoring at the last decision. Execute one five-step command then reobserve. Fixed action frame at initial block orientation. No oracle labels enter scoring. Use a single random policy per seed as a paired control. No tuning on these goals.

Evaluate 32 independent starts per task, 96400–96431 (six decisions, visible goal, oblique and straight pushes) and 96500–96531 (eight decisions, lateral redirection and forward push, terminal pusher hidden). Sample a reachable goal from the same command set with at least two switches and at least 40 px mean landmark displacement. Use first qualifying path in deterministic order. Pilot 96300/96301 excluded. No selection by planner performance. Shared tasks and resets across checkpoints. Primary outcome is mean terminal distance of three T landmarks in simulator pixels, averaged equally across tasks. Paired unit minus MSE, 5,000 bootstrap resamples of starts within task, 98.33% marginal percentile intervals for three models. Secondary measures include position, angle, fraction under 10 px landmark error, action changes and prediction error on identical histories. One fit per arm. No claims across training seeds. This is a custom stress test in one simulator.

## Additional navigation test

Use a separate LeWM TwoRoom checkpoint. For each of 32 paired layouts (96700–96731) compare a straight crossing aligned with the doorway against the same horizontal start and goal shifted down by two to four 25-pixel moves. Both directions are represented. Verify a feasible path using at most 14 blocks. Evaluate the released model and two matched 24-update adaptations on 192 new simulated transitions. Use eight compass moves, five steps per move, and three-block planning over 64 sequences (first direction followed by a second direction held twice). Shorten the horizon near the end. Replan after each move and stop within 16 pixels at block boundaries or after 14 moves. Report paired terminal distance and success, with exploratory 95% intervals over matched layouts. The planner sees rendered images and actions only. LeWM uses ImageNet image normalization. For Push-T use the shared Meta relative-action statistics. For TwoRoom use a zero mean and 0.867 shared scale estimated from the first 4,000 actions in the released training file (axis SDs 0.862 and 0.872). These are approximations to the reference full-data scalers.

Additional descriptive baseline after launching the primary comparisons. Run each original Push-T release on the identical harder starts. Keep all comparisons with untouched weights separate from the matched unit versus MSE contrasts.

Exploratory horizon control after observing repeated backtracking in early navigation runs. Reuse the 32 paired layouts and all three weight sets, score the eight individual actions at horizon one, and otherwise retain identical feedback, stopping and evaluation. Measure exact two-move returns within 0.01 px as a diagnostic. No new independent starts.

## Fresh detour follow-up

After observing frequent two-move returns, freeze 32 additional detours, 96800–96831. Cross MSE versus unit with the usual three-step planner versus blocking only the exact opposite of the previously executed move at the next decision. No privileged position or doorway information enters action selection. All candidate costs are computed before masking and all other settings stay fixed. Compare endpoint distance, success and two-move returns by matched seed. Analyze these as a separate exploratory test of planner sensitivity on new goals. Do not pool with discovery layouts.

## Implementation and interpretation

- [DINO-WM and JEPA-WM sources](released.md#provenance-and-output-guide) and the original matched tuned weights are unchanged. They share a frozen DINOv2 ViT-S/14 and receive proprioception.
- [LeWM Push-T](https://huggingface.co/quentinll/lewm-pusht) and [LeWM TwoRoom](https://huggingface.co/quentinll/lewm-tworooms) use separate released weights with a jointly learned ViT-Tiny/14 and a projected 192-dimensional CLS token. The adapter constructs the [authors' architecture](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) and loads the entire state dictionary strictly. LeWM receives pixels and actions. It uses two context frames here for matching, versus support for up to three. Predictors were in eval mode during optimization, so dropout and batch normalization statistics stayed fixed. ImageNet normalization for LeWM. The shared Push-T simulator uses Meta's rendering. Its fixed green marker is background, with the desired state supplied by a separate goal image.
- The unit hinge is on standard deviation with a 0.0001 variance ridge. Each update has eight examples. LeWM has one vector per image while the DINOv2 models pool over 256 tokens per image. Encoder, predictor, representation scale, proprioception and variance estimator sample counts differ. Cross-model differences cannot be attributed to encoder identity alone.
- Push-T uses three block-local landmarks at (−55,15), (55,15), (0,115). The old position-only endpoint and new pose metric have different success definitions. The planner uses visual latent MSE. No witness action or true state enters scoring. Commands repeat five simulator steps. The shared action bank is defined in the initial block frame, so this is a structured action proposal. TwoRoom uses axis components in {−1,0,1} except (0,0) and a 25-pixel stride on each active axis in free space. These are controlled tasks, not official leaderboard evaluations.
- Paired prediction MSE uses the same first action for both trained predictors on a given reset. The reference is the MSE action on Push-T and the released action on TwoRoom. Later predictions on different paths are excluded from this comparison. Costs for the final step have NaN padding. Shared-history analysis stops at the first changed action. A path is certified stable only if the gap between the two best distinct first-action costs exceeds the range of candidate cost changes at every decision. This is a post-hoc sufficient condition.
- [TwoRoom parity](../reports/icml27/hard/parity.log) compares the simulator with the first 99 frames in the [released training data](https://huggingface.co/datasets/quentinll/lewm-tworooms). Mean absolute RGB difference was 0.000065 on the 0–255 scale. Position checks exclude episode boundaries. Statistics for [Push-T](https://huggingface.co/datasets/quentinll/lewm-pusht) and TwoRoom use only complete action chunks from 16 MiB archive prefixes. The check uses local partial HDF5 files. These are independent of the simulated test starts.

## Local inputs and commands

Use Python 3.13 with the earlier simulation environment, transformers 4.57.6, the spaces and TwoRoom environment modules of stable-worldmodel 0.1.1 and loguru. Only the optional training-data check requires h5py and hdf5plugin. The local LeWM source folder is /private/tmp/icml27ref/le-wm-main. The Hugging Face weights.pt and config.json for each model are /private/tmp/icml-lewm.{pt,json} and /private/tmp/icml-room.{pt,json}. Input and fitted predictor hashes are in [the manifest](../reports/icml27/hard/weights.sha256). No model weights, upstream code archives or training data are redistributed. The earlier tuned Push-T predictor files are required for the DINOv2 comparisons.

```sh
python -m icml27.hard_lewm
for name in dino jepa lewm; do
  python -m icml27.hard "$name"
  python -m icml27.hard "$name" released
done
python -m icml27.hard_room
python -m icml27.hard_room greedy
python -m icml27.hard_detour
python -m icml27.hard_replay
python -m icml27.hard_results
python -m icml27.hard_horizon
```

The last two commands need only the committed arrays, NumPy and pandas. Each NPZ contains command choices, per-step candidate scores and physical states. The fresh detour script verifies its own simulations and writes fresh_summary.csv. The other replay checks all policies against the simulator and reuses identical paths. The two excluded pilot starts only verified mechanics and predate the first-step paired-error field.

## Results, 23 December 2026

All 1,088 learned-policy episodes completed and replayed. Push-T includes 64 starts × three checkpoints × three weight sets. TwoRoom includes 32 paired layouts × two goal types × three weight sets × two horizons, plus 32 fresh detours × four conditions. The 64 random Push-T controls are shared across checkpoints. The 1,088 episodes are dependent comparisons, not independent replications.

### Hard Push-T

The penalty increased one-step visual prediction MSE for every checkpoint. It changed substantially more action sequences with LeWM. All three primary physical-error intervals include zero. Positive pixel differences indicate worse performance. [Per-start data](../reports/icml27/hard/episodes.csv) and [summary](../reports/icml27/hard/summary.csv).

| Checkpoint | Released px | MSE px | Unit px | Unit − MSE, 98.33% CI | Success MSE → unit | Changed paths |
|---|---:|---:|---:|---:|---:|---:|
| DINO-WM | 31.31 | 31.24 | 29.59 | −1.64 [−6.19, 1.33] | 19/64 → 20/64 | 7/64 |
| JEPA-WM | 30.29 | 29.29 | 29.37 | +0.08 [0.00, 0.31] | 14/64 → 14/64 | 2/64 |
| LeWM | 38.84 | 38.34 | 43.20 | +4.86 [−4.38, 16.42] | 8/64 → 7/64 | 25/64 |

Random mean error was 80.58 px. One-step paired MSE increased by 1.17%, 0.74% and 80.36%, respectively. MSE units differ across representations. Only one JEPA-WM switch altered terminal pose, so its bootstrap endpoint at zero provides little evidence about rare changes. For LeWM, seven switches improved the endpoint, twelve worsened it and six left it unchanged. [Paired switch rates](../reports/icml27/hard/switches.csv) were 28.1 percentage points higher for LeWM than DINO-WM (descriptive 95% CI 14.1 to 40.6) and 35.9 points higher than JEPA-WM (23.4 to 48.4). The [margin condition](released.md#why-do-decisions-persist) certified 26, 47 and 1 of 64 full paths respectively. Failure to certify does not imply a switch.

### TwoRoom

With the same mean initial distance of 117.97 px, the MSE planner solved 12/32 straight crossings and 0/32 detours. Its [detour cost](../reports/icml27/hard/difficulty.csv) was +84.44 px [61.95, 106.76]. The unit planner solved 12/32 and 3/32. Over both conditions, prediction MSE rose 8.82%, while terminal distance changed by −9.24 px [−21.03, 2.05]. The direction of the physical estimate differs from LeWM Push-T. [One-step feedback](../reports/icml27/hard/horizon.csv) raised mean endpoint error by 20.69 px [8.95, 32.80] for MSE and 24.12 px [10.35, 37.88] for unit relative to three-step feedback. The longer lookahead helped mainly with straight crossings.

The exploratory detour-only estimate of −17.42 px [−34.10, −2.95] weakened to −5.55 [−17.92, 2.82] on [32 fresh detours](../reports/icml27/hard/fresh_summary.csv). Only one fresh goal was solved by unit and none by MSE. Blocking immediate reversal reduced two-move position returns by 10.8 and 12.7 percentage points, respectively for MSE and unit. Both masked policies solved zero goals. Wall collisions can produce returns even without opposite commands. The intervention did not resolve navigation.

### Claim boundary

The strongest finding is model-dependent sensitivity of the selected action sequence to the variance penalty, alongside consistent prediction degradation in these fitted models. The experiments do not establish universal harm to control, a causal effect of the encoder alone, equivalence of the policies, or a successful navigation repair. All intervals condition on a single fitted model per arm. The sparse detour successes limit inference about successful navigation.
