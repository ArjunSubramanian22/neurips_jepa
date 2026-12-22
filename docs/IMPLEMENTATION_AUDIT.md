# Implementation audit

Audit date: 2026-10-18. Repository: `ArjunSubramanian22/neurips_jepa`, branch `main` at `fe31120`, plus the existing uncommitted working tree. This pass inspected the training, evaluation, planning, and analysis code named below. It did not retrain models, did not retune on any held-out split, and did not rewrite saved run directories.

Python for the checks was `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13` (NumPy 2.5.2, PyTorch 2.12.1). The system `python3` is 3.7 and segfaults on current NumPy in this environment.

## What was inspected

- `src/train.py`, `src/losses.py`, `src/dataset.py`, `src/eval.py`, `src/config.py`, `src/splits.py`, `src/environments.py`
- `src/models/ac_jepa.py`, `src/models/rssm.py`
- `src/planning.py`, `src/planning_tasks.py`, `src/mpc.py`, `src/metrics/planning_benchmark.py`
- `scripts/run_planning_benchmark.py`, `scripts/run_matched_planning.py`, `scripts/run_mpm_high_planning.py`, `scripts/run_intervention_decomposition.py`, `scripts/evaluate_final.py`
- `analysis/metric_planning_relationship.py`
- `configs/experiments/`, `configs/environments/mpm_legacy.yaml`, `configs/environments/mpm_high_excitation.yaml`, `configs/workshop_vicreg.yaml`
- Saved runs under `experiments/runs/` and checkpoints under `outputs/`

## 1. Pipeline map

### Training

`python3.13 src/train.py --config <yaml> --mode train` loads an `ExperimentConfig`, then `apply_dataset_path` copies channel count, action dimension, episode count, and episode length from the dump. `ACJEPATrainer` builds `DeformablePhysicsDataset`.

For an AC-JEPA step the dataset yields normalized actions. `ACJEPA.forward` encodes `x_t` with the online encoder, predicts with `predictor(z_t, a_t)`, and encodes `x_{t+1}` with the stop-gradient EMA target encoder. `prediction_objective` in `src/losses.py` trains that pair:

| `loss_type` | Gradient |
| --- | --- |
| `vicreg` | invariance + variance hinge + covariance, weights 25 / 25 / 1 |
| `vicreg_no_cov` | invariance + variance |
| `mse` | invariance only |
| `rssm` | reconstruction plus balanced KL, separate window loader |

`best.pt` is the lowest validation loss. Reported headline checkpoints are `last.pt` at epoch 200. Action moments are the train-split mean and population standard deviation (`unbiased=False`), floored at `1e-6`. The model does not normalize actions a second time.

Split rules live in `src/splits.py` and `src/dataset.py`:

| Version | Pool | Train | Validation | Test |
| --- | --- | --- | --- | --- |
| `legacy_v1` | `outputs/physics_mpm`, 2000 episodes | `0:1800` | `1800:2000` | none |
| `cvpr_v1` | same dump, ids in `configs/protocols/cvpr_v1_episode_ids.json` | 1440 ids inside `0:1800` | 180 ids | 180 ids; `1800:2000` excluded |
| `fresh_pool_v2` | `outputs/physics_mpm_high`, 1800 episodes | `0:1440` | `1440:1620` | `1620:1800` |
| `arm_campaign_v1` | `outputs/mujoco_arm_campaign` | prefix from `metadata.json` | middle block | sealed suffix |

`split="all"` on `fresh_pool_v2` and `arm_campaign_v1` drops the test suffix before the loader returns. `cvpr_v1` rejects `split="all"`.

### Evaluation

`src/eval.py:rollout_predictions` is the training-consistent open-loop probe: online encode of the current frame, `model.rollout` on normalized actions, EMA encode of the future frames. `scripts/evaluate_final.py` is the canonical legacy table. It normalizes with episodes `0:1800`, reports rollout MSE on `1800:2000`, and fits linear probes on the training episodes. `scripts/run_heldout_reproduction.py` reruns that script into `experiments/runs/heldout_reproduction_v1` and compares with `results/final_checkpoint_results.csv` at absolute tolerance `0.001`.

Counterfactual and ranking scripts (`scripts/run_horizon_audit.py`, `scripts/run_counterfactual_direction.py`, `scripts/run_future_ranking.py`) use the same online/target split. They are separate from the closed-loop planner.

### Planning

Two planners, two environments.

**Closed-loop CEM** (`scripts/run_planning_benchmark.py`, `src/planning.py`, `src/mpc.py`). Fresh goals from `make_reachable_goal` on `MPMConfig()` (legacy gain 55, damping 0.08). One predeclared CEM config in `configs/experiments/planning_benchmark_v1.yaml` is applied to random, mean-force, heuristic, oracle, and every learned checkpoint in `PRINCIPAL_CHECKPOINTS`. Those checkpoints are the legacy no-crop VICReg and MSE runs, not the high-excitation runs. Actions are sampled in raw simulator coordinates. `latent_plan_cost` z-scores them with the legacy train moments before `model.rollout`. The oracle rolls a cloned simulator and restores it. The heuristic reads particle positions. Highlight selection uses validation seeds `{0, 1}` only. Report seeds are `{2, 3}`.

**Finite-candidate, matched information** (`scripts/run_matched_planning.py`). High-excitation validation episodes, library actions from training episodes `(0, 80, 160, 240, 320, 400, 480, 560)`. JEPA scores `rollout(online(x_0), a)` against `target_encoder(goal image)`. RSSM is not given the goal action or the goal trajectory. An older script, `scripts/run_mpm_high_planning.py`, still feeds the goal action into the RSSM posterior.

### Intervention analysis

`scripts/run_intervention_decomposition.py` replays a high-excitation episode, replaces the force (scale 0.5, zero, reverse, or rotate 90 degrees), and resimulates from the saved particle state. Open-loop and teacher-forced latent deltas are compared with `src/metrics/response_decomposition.py`. Dump seed 0 is restricted to validation episodes `1440:1620`. Episodes `1620:1800` are refused.

### Metric-to-planning analysis

`analysis/metric_planning_relationship.py` joins three saved sources, one row per checkpoint:

- conventional metrics from `experiments/runs/heldout_reproduction_v1/evaluation/*.json` (legacy validation)
- open-loop persistent-reversal metrics at horizon 10 from `experiments/runs/horizon_audit_v1/queries.csv` (`environment=mpm_legacy`)
- closed-loop means on report seeds from `experiments/runs/planning_benchmark_v1/episodes.json`

It fits univariate Spearman correlations only. It refuses a horizon-audit row marked as a test set.

## 2. Completed experiments versus configured but unrun

Completed, with saved artifacts:

| Run | Evidence |
| --- | --- |
| Legacy VICReg / no-action / MSE, seeds 42–45 | `outputs/vicreg_nocrop/last.pt` and the paths in `PRINCIPAL_CHECKPOINTS`; epoch 200 |
| Legacy held-out table | `experiments/runs/heldout_reproduction_v1/` |
| Closed-loop planning v1 | `experiments/runs/planning_benchmark_v1/aggregation.json`, `episodes.json` |
| High-excitation JEPA, MSE, no-action, RSSM, seeds 42–46 | `outputs/mpm_high_runs/*/history.json`, epoch 200 |
| Leaky RSSM planning report | `experiments/runs/mpm_high_planning/report.md` |
| Matched planning | `experiments/runs/mpm_high_planning_matched/protocol.json` (24 validation episodes, 5 seeds, both libraries) |
| Intervention dev / replication / holdout | `experiments/runs/intervention_decomposition_{dev,rep,holdout}/summary.json` |
| Metric–planning headline | `analysis/metric_planning_headline.json` |
| Horizon audit, counterfactual direction, future ranking v2, excitation calibration, visibility sensitivity, action alignment, inverse aux, target mask, cascade smoke, oracle sanity | matching directories under `experiments/runs/` |
| Arm campaign checkpoints | `outputs/mujoco_arm_campaign_runs/*/last.pt` (20 epochs) |
| High-excitation test, already opened once | `experiments/runs/mpm_high_test_final/TEST_EVALUATED.lock` |

Configured, and the saved status says untrained or the run directory is absent:

| Config | Status |
| --- | --- |
| `configs/experiments/rssm_v1.yaml` | `experiments/runs/rssm_v1/evaluation_status.json` says `trained: false`. This is the legacy split. High-excitation RSSM checkpoints are a different campaign. |
| `configs/experiments/latent_transformer_v1.yaml` | `evaluation_status.json` says `trained: false` |
| `configs/experiments/obs_pred_v1.yaml` | `evaluation_status.json` says `trained: false` |
| `capacity_{small,base,large,sweep}_v1.yaml` | no `experiments/runs/<id>/` directory |
| `action_conditioning_v1.yaml`, `inverse_aux_probe_v1.yaml` | no run directory |
| `queue_example.yaml` | example only |

`configs/experiments/mpm_high_jepa_v1.yaml` and the arm yamls have no `experiment_id`, so they do not get a same-named run directory. The high-excitation and arm checkpoints above are the runs those yamls describe.

## 3. Scientific checks

### Simulator and dataset

`outputs/physics_mpm/metadata.json` is 2000 episodes, length 16, 64×64 uint8, action dim 4. `actions.npy` is `(2000, 15, 4)` float32, so the loader does not drop a trailing action. `outputs/physics_mpm_high/metadata.json` records `environment_id: mpm_high_excitation`, `command_hold: 8`, `split_version: fresh_pool_v2`, 1800 episodes. `actions.npy` there is `(1800, 15, 4)`.

`MPMConfig()` matches `configs/environments/mpm_legacy.yaml` (gain 55, damping 0.08, hold 3). High excitation is gain 3200, damping 0.01, hold 8.

Replay against the dump, one episode each:

- Legacy episode 0, `hold=3`, `MPMConfig()`: frames match `observations.npy` exactly.
- High-excitation episode 1440, `hold=8`, `mpm_high_excitation.yaml`: frames match exactly.

`run_intervention_decomposition.py` and `run_matched_planning.py` call `replay_episode` with that high-excitation config and hold. The closed-loop benchmark uses `MPMConfig()`, which is the environment the legacy checkpoints were trained on. It does not mix in the gain-3200 dump.

This was one episode per dump, not a hash of all 2000 or 1800.

### Action normalization

Legacy planning moments in `experiments/runs/planning_benchmark_v1/aggregation.json` match `actions.npy[:1800]` recomputed here:

- mean `[0.50382787, 0.42931041, 0.00684839, -0.00676880]`
- population std `[0.08210279, 0.05712604, 0.40156627, 0.39795325]`

`scripts/evaluate_final.py` uses the same prefix and `std(unbiased=False)`. No second normalization inside `ACJEPA.rollout` or `CompactRSSM.imagine`. Matched planning and the intervention script take moments from `DeformablePhysicsDataset(..., split_version="fresh_pool_v2", split="train")`, which is episodes `0:1440`. An independent NumPy population calculation on that prefix is mean `[0.502558, 0.428874, 0.012822, -0.013005]` and std `[0.081836, 0.058878, 0.396675, 0.386017]`.

`outputs/mpm_high_runs/jepa_s42/last.pt` and `rssm_s42/last.pt` store `normalize_actions: true`, `split_version: fresh_pool_v2`, `dataset_path: outputs/physics_mpm_high`. `outputs/vicreg_nocrop/last.pt` stores `normalize_actions: true` and `dataset_path: outputs/physics_mpm`. Its `split_version` field is null because that checkpoint predates the field; `val_fraction` 0.1 on 2000 episodes is the legacy tail.

### Encoder / target

Training and `rollout_predictions` compare the predictor output with the EMA target encoder. `run_matched_planning.py` does that for JEPA (`target=False` on the current frame, `target=True` on the goal). Before this audit, `run_planning_benchmark.py` called `model.encode` with the default `target=False` for both frames. That is the bug fixed below.

On `outputs/vicreg_nocrop/last.pt`, validation frame `observations[1800, 0]`, the online and target encodings differ by L2 `0.0538` against a target norm of `9.069` (relative L2 `0.0059`). The encoders are close after EMA, so this bug is unlikely to be the whole reason the closed-loop runs failed. The saved benchmark still used the online encoder. It was not regenerated.

RSSM `encode(..., target=True)` ignores the flag and returns the t=0 posterior from the learned initial state. `paired_open_loop` is the training-consistent multi-step target, and it needs the real future frames and actions. The matched planner is not allowed those. It compares only the stochastic mean of the imagined prior with the stochastic mean of that t=0 goal posterior (`scripts/run_matched_planning.py`, `_score_rssm_goal_image`). JEPA latent top-1 and RSSM latent top-1 are different scores. Physical endpoint RMS is the comparable number. `src/models/rssm.py` already says raw latent MSE is not comparable across architectures.

### Modality

`render_rgb` returns uint8 `(3, H, W)`: normalized density, and `tanh` of mass-weighted velocity. Training dumps are uint8 in that layout. Planners divide by 255 once. That part matches.

The closed-loop success metric does not match what a 4-step legacy goal looks like. `make_reachable_goal` applies one scripted force of magnitude 0.8 for `max_env_steps=4` on `MPMConfig()`. From `episodes.json`, heuristic rows:

| Task | Episodes | Initial distance, median | Unscored because the images match |
| --- | ---: | ---: | ---: |
| `center_target` | 4 | `9.21e-5` | 1 |
| `region_target` | 4 | `9.23e-5` | 1 |
| `configuration` | 4 | `6.57e-5` | 1 |
| `bar_orientation` | 4 | `5.38e-7` rad | 0 |

A direct resimulation of `center_target` seed 0 reproduced initial distance `9.21e-5`. The start and goal images differ in 5.2% of pixels, maximum absolute difference 22. Most of that is velocity tint. The centroid barely moves. Success requires the final distance to fall to 25% of that already tiny initial distance.

Scored episodes in the saved benchmark (13 of 16 per controller; 3 are observationally identical and left unscored):

| Controller | Successes | Final distance worse than the start |
| --- | ---: | ---: |
| heuristic (reads particles) | 13 | 0 |
| mean action (zero force) | 0 | 0 |
| oracle CEM on the true simulator | 1 | 3 |
| `vicreg_action_s42` | 0 | 10 |
| `vicreg_noaction_s42` | 0 | 10 |
| `mse_action_s42` | 0 | 13 |
| random | 0 | 11 |

Validation highlight in `aggregation.json` is `vicreg_action_s44` with success rate 0 and mean final distance `1.55e-4`. Every learned checkpoint in that file has success rate 0. The oracle, which has the true dynamics, also fails 12 of 13 scored episodes under the predeclared CEM budget (population 24, 3 iterations, horizon 4). These success rates are not evidence about latent prediction quality. The position goal is below a meaningful motion scale for the legacy integrator, while the image goal carries velocity. The high-excitation dump exists because this regime does not move the body.

`physical_oracle_top1` in the matched-planning CSV is 1.0 on the rows inspected. The designated candidate is simulated to produce the goal, so its endpoint RMS to itself is 0. The column asks whether any other candidate lands on that same point. It is not an oracle planner score. `latent_top1` is candidate identity. `mean_chosen_rms` is the physical error of the chosen candidate. The protocol note in `protocol.json` already separates those.

On the matched run, horizon-5 constant library, mean latent top-1 across seeds 42–46: VICReg action `0.917`, MSE action `0.992`, no-action `0.125` (chance for 8 candidates), RSSM `0.150`. The no-action floor is the right negative control for JEPA. The RSSM number is the stochastic-only score above, not a JEPA latent MSE.

### Evaluation leakage

Legacy episodes `1800:2000` were the validation tail for `best.pt` and are the episodes in the revised-paper rollout table. `evaluate_final.py` labels them `legacy_validation` and `is_test_set: false`. `docs/DATA_SPLITS.md` says the same. `metric_planning_relationship.py` repeats that label. Do not call those numbers a test set.

`cvpr_v1` keeps that tail out of train, validation, and test. Models trained on `legacy_v1` saw the `cvpr_v1` test ids, and `assert_checkpoint_eval_pairing` refuses to score them as `cvpr_v1`.

High-excitation test episodes `1620:1799` are guarded in the intervention script and in `assert_high_validation_episodes`. `scripts/eval_mpm_high_test_once.py` refuses to run unless the freeze files exist, an acknowledgment flag is set, and `TEST_EVALUATED.lock` is absent. The lock is present. This audit did not open `branch_rows.csv` and did not use those episodes for any decision.

Intervention roles that were actually scored:

| Directory | Role | Episodes | Dump seed | Seeds |
| --- | --- | --- | --- | --- |
| `intervention_decomposition_dev` | development | `1440:1456` | not recorded in the older summary; the index range is the dump-seed-0 validation block | 42 |
| `intervention_decomposition_rep` | replication | `1456:1472` | 0 | 42, 43 |
| `intervention_decomposition_holdout` | holdout | `0:24` | 1 | 42, 43 |

The holdout is a new simulator seed, not episodes `1620:1799`. Compared rows at the script's horizon-10 rule: development 0 material traps out of 8 compared pairs (4 disagreements); replication 6 traps and 7 disagreements out of 16; holdout 6 traps and 6 disagreements out of 16. Identity interventions are `too_few_defined_cosines`, which is the expected zero-vector case. The development file uses a singular `seed` field; the current script writes `seeds`. The saved development file is older than the current writer.

`scripts/run_mpm_high_planning.py` builds the RSSM target by calling `observe` on the goal frames with the goal actions. JEPA in that same file sees only the final image. `experiments/runs/mpm_high_planning/report.md` is that protocol. `experiments/runs/mpm_high_planning_matched/protocol.json` records `rssm_receives_goal_actions: false` and `goal_information: final_image`. Cite the matched directory for a shared-information comparison. The test in `tests/test_matched_planning.py` locks the "no goal action" behavior.

Closed-loop highlight does not read report seeds. `qualitative.seed` is 2, which is a report seed, and the aggregation records `selection_uses_this_seed: false`.

`apply_dataset_path` used to force `augment=True` and `normalize_actions=True` after the yaml was loaded. `configs/experiments/arm_campaign_jepa_v1.yaml` says augmentation stays off. `outputs/mujoco_arm_campaign_runs/vicreg_s42/last.pt` stores `augment: true`. The trainer saves the config it actually trained, and `src/train.py` `main` runs `apply_dataset_path` before constructing the trainer. Those arm checkpoints were trained with augmentation on. This audit did not retrain them. The packaged copies `paper/revised/reproduction/src/train.py` and `anonymous_release/src/train.py` still force the flag; they were left as archived snapshots.

## 4. Provenance of the numbers people might quote

| Claim source | What it actually is |
| --- | --- |
| `results/final_checkpoint_results.csv` and `heldout_reproduction_v1` | Legacy validation `1800:2000`, `last.pt`, epoch 200, no-crop. Reproduced by `scripts/evaluate_final.py`. |
| `planning_benchmark_v1/aggregation.json` | Fresh legacy-simulator goals, predeclared CEM, success rate 0 for every learned checkpoint. Goals encoded with the online encoder. Oracle success 1/13 scored. |
| `analysis/metric_planning_headline.json` | 10 checkpoints. MPC success is identical, so that correlation is undefined. One Spearman interval against final distance excludes zero (`magnitude_response_ratio`, positive 0.83) and it does not match the predeclared "better planning" direction. Leaving out `vicreg_noaction` drops that Spearman from 0.83 to 0.26. |
| `mpm_high_planning/report.md` | Validation `1440:1463`, eight constant actions. RSSM saw the goal actions. |
| `mpm_high_planning_matched/` | Same environment, final-image goals, no goal actions. 24 episodes, seeds 42–46. Timestamp `2026-10-15T08:29:13+00:00`. |
| `intervention_decomposition_*` | Validation or dump-seed-1 episodes. Test episodes were not read (`test_episodes_read: false`). |
| `mpm_high_test_final/` | The sealed high-excitation test has already been scored once. Leave it sealed. |

`outputs/vicreg_nocrop/last.pt` is epoch 200, loss `vicreg`, seed 42, augment on, actions normalized, 64×64, action dim 4, EMA 0.996.

## 5. Tests and smoke checks

Passed after the fixes:

```bash
python3.13 -m pytest -q \
  tests/test_planning_benchmark.py \
  tests/test_apply_dataset_path.py \
  tests/test_model.py \
  tests/test_matched_planning.py \
  tests/test_planning_oracle.py \
  tests/test_oracle_planner.py \
  tests/test_plan_ablations.py \
  tests/scientific/test_planning.py \
  tests/test_metric_planning_relationship.py \
  tests/test_planning_figures.py \
  tests/test_mpm_high_protocol.py
```

55 passed on the first full run. The new single-sample variance assertion was then narrowed so it does not call `backward` on a constant zero, and the focused rerun passed 9 tests.

Smoke, without training or a planning sweep:

- `scripts.run_planning_benchmark.main` raises `SystemExit` because `experiments/runs/planning_benchmark_v1/episodes.json` exists. The file was still on disk afterward.
- Legacy episode 0 and high-excitation episode 1440 replay equal the dump frames.
- `variance_loss` on a batch of one row was NaN before the fix and is 0 after it. A batch of two is unchanged (`0.99` on a constant pair, which is `ReLU(1 - sqrt(eps))`).

Not run: any `src/train.py` fit, `run_planning_benchmark` past the overwrite guard, `run_matched_planning`, `run_intervention_decomposition`, or `eval_mpm_high_test_once.py`.

## 6. Functionality to reuse

Use these instead of new copies:

| Need | Use |
| --- | --- |
| Train / load a checkpoint | `ACJEPATrainer`, `load_model_from_checkpoint` |
| Train-split action moments | `DeformablePhysicsDataset` with the checkpoint's `split_version` |
| Open-loop JEPA score | `src.eval.rollout_predictions` (online context, EMA target) |
| CEM over action sequences | `src.planning.cem_plan_sequence`, `src.mpc.learned_propose`, `latent_plan_cost` |
| Closed-loop bookkeeping | `src.mpc.run_closed_loop`, `src.metrics.planning_benchmark.aggregate_controller` |
| Refuse test episodes | `assert_high_validation_episodes`, `eval_mpm_high_test_once.py` lock |
| Environment | `environment_from_dict` on the yaml that matches the checkpoint |
| Dump replay | `replay_episode(..., mpm=spec.mpm, hold=spec.command_hold)` |
| Response ratios | `src.metrics.response_decomposition` |
| Univariate checkpoint correlations | `analysis/metric_planning_relationship.py` |
| Legacy table | `scripts/evaluate_final.py` via `scripts/run_heldout_reproduction.py` |

Do not reuse `scripts/run_mpm_high_planning.py` for a JEPA-versus-RSSM claim. Do not reuse `paper/revised/reproduction/src/train.py` for a new arm run until it preserves `augment`.

## 7. Fixes made in this pass

Historical JSON, CSV, and checkpoints were not rewritten.

1. **Goal encoder** (`scripts/run_planning_benchmark.py`). The current frame uses `target=False`. The goal image uses `target=True`. Regression: `tests/test_planning_benchmark.py::PlanningBenchmarkTests::test_goal_encoding_uses_the_target_encoder`.

2. **Protocol success threshold.** The runner reads `success_fraction_of_initial` from `configs/experiments/planning_benchmark_v1.yaml` (currently 0.25, same as `SUCCESS_FRACTION`). Regression: `test_success_threshold_comes_from_the_protocol`.

3. **Overwrite guard.** `main` refuses to replace `experiments/runs/planning_benchmark_v1` unless `PLANNING_BENCHMARK_OVERWRITE=1`. The saved online-encoder run stays in place.

4. **Augmentation flag** (`src/train.py`, `apply_dataset_path`). `augment` and `normalize_actions` are copied from the config. `pin_memory` is still forced on. Regression: `tests/test_apply_dataset_path.py`. Existing arm checkpoints still contain `augment: true`; the fix applies to the next launch.

5. **Single-sample variance** (`src/losses.py`). Batch size 1 used to emit NaN from the unbiased standard deviation and can poison a loss. It now returns 0, matching `covariance_loss`. Batches of size 2 and up are unchanged. Regression: `tests/test_model.py::VICRegLossTests::test_variance_hinge_is_zero_for_a_single_sample`. The workshop batch is 128, and 27000 training transitions leave a final batch of 120, so the finished legacy runs did not hit this.

## 8. Prioritized remaining work

Do these as new, predeclared runs. Do not edit the saved files in place, and do not open `1620:1799` or the `cvpr_v1` test ids to choose the protocol.

1. **New closed-loop protocol on `mpm_high_excitation`.** Predeclare horizon, CEM budget, and a position-success threshold on validation only. The current benchmark's goals move by about `1e-4` and the true-dynamics oracle already fails. Keep the legacy directory as a negative example of an under-excited task.

2. **RSSM goal representation.** Decide, on validation, whether the matched score stays "stochastic prior versus t=0 posterior" or moves to a goal encoding that can be stated next to `paired_open_loop`. Report physical RMS either way. Keep JEPA on the EMA target.

3. **Arm augmentation.** The saved arm campaign does not match `augment: false`. A clean arm comparison needs a new output directory after the `apply_dataset_path` fix. The old checkpoints remain the augmented run.

4. **Stop citing `mpm_high_planning/report.md` as matched.** Point readers at `mpm_high_planning_matched/`.

5. **Optional:** preserve `pin_memory` the same way as `augment`, and give `run_matched_planning.py` a goal index that does not depend on the order of `--episodes`.

## 9. Uncertainties

- The online-versus-target gap was measured on one validation frame of one checkpoint. Other seeds could differ more.
- Replay equality was checked for one episode per dump.
- High-excitation dataset moments were recomputed from `actions.npy[:1440]` with NumPy. The training loader uses the same reduction in PyTorch. A full `DeformablePhysicsDataset` construction was not opened, because it reads the 354 MB observation tensor.
- The arm launch command was not recovered from a shell log. The saved checkpoint config and the `main` path agree that augmentation was forced on.
- `intervention_decomposition_dev/summary.json` has no `dump_seed` field. The episode numbers are only legal for dump seed 0 under the current guard.
- Archived trees `paper/revised/reproduction/` and `anonymous_release/` still contain the old `apply_dataset_path`.
- This pass did not read the opened high-excitation test tables, so it does not confirm or contradict whatever those files contain.

## Reproduction steps

```bash
# Shapes, no full array decode
python3.13 - << 'PY'
import struct
from pathlib import Path
p = Path("outputs/physics_mpm/actions.npy")
print(p.stat().st_size)
PY

# Legacy action moments versus the saved planning file
python3.13 - << 'PY'
import json
from pathlib import Path
import numpy as np
root = Path(".")
act = np.load(root / "outputs/physics_mpm/actions.npy")
flat = act[:1800].reshape(-1, 4).astype(np.float64)
saved = json.loads((root / "experiments/runs/planning_benchmark_v1/aggregation.json").read_text())
print(np.max(np.abs(flat.mean(0) - saved["action_moments"]["mean"])))
print(np.max(np.abs(flat.std(0) - saved["action_moments"]["std"])))
PY

# Replay identity and one goal's pixel change
python3.13 - << 'PY'
import sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, ".")
from scripts.generate_trajectories import replay_episode, MPMConfig
from src.environments import environment_from_dict
from src.planning_tasks import make_reachable_goal
root = Path(".")
spec = environment_from_dict(yaml.safe_load((root / "configs/environments/mpm_high_excitation.yaml").read_text()))
high = np.load(root / "outputs/physics_mpm_high/observations.npy", mmap_mode="r")
rep = replay_episode(1440, dump_seed=0, episode_length=16, mpm=spec.mpm, hold=int(spec.command_hold))
print("high", np.array_equal(rep["frames"], high[1440]))
leg = np.load(root / "outputs/physics_mpm/observations.npy", mmap_mode="r")
rep0 = replay_episode(0, dump_seed=0, episode_length=16, mpm=MPMConfig(), hold=3)
print("legacy", np.array_equal(rep0["frames"], leg[0]))
goal = make_reachable_goal("center_target", seed=0, scripted_steps=4)
diff = np.abs(goal["start_frame"].astype(np.int16) - goal["goal_frame"].astype(np.int16))
print(goal["initial_distance"], float((diff > 0).mean()), int(diff.max()))
PY
```

Tests:

```bash
python3.13 -m pytest -q tests/test_planning_benchmark.py tests/test_apply_dataset_path.py tests/test_model.py
```

A corrected closed-loop run, only after the historical directory is copied aside:

```bash
PLANNING_BENCHMARK_OVERWRITE=1 python3.13 scripts/run_planning_benchmark.py
```

That command is intentionally not part of this audit. It executes every learned checkpoint on 16 fresh episodes.
