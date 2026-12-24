# Stage 2 pilot protocol (gate G1)

Frozen before any pilot model is trained. Code: `icml27/diversity/pilot.py`, `icml27/diversity/pilot_analysis.py`, `icml27/diversity/pools.py`.

## Question

Which component of an M1 latent planner (encoder E, dynamics D or goal cost C) needs layout diversity for held-out-layout planning success, at fixed total data?

## Environments

The environments that pass G0. Expected: E1 (TwoRoom), E2 (PointMaze 4×4) and E3b (polyomino push at Push-T proportions). An environment that fails G0 is dropped; if fewer than two pass, stop and ask.

## Data

- **Fixed total:** every training set D_K has 10,000 episodes × 100 steps (1M transitions) from the environment's logging policy, split evenly over K layouts.
- **Levels:** K ∈ {1, 8, 64}.
- **Replicates:** each training replicate s ∈ {0, 1} has its own nested pool (`pools.splits(env)["train_s{s}"]`). K = 1 is the first unit of the K = 8 pool, which is the first 8 of the K = 64 pool. The two replicates' pools are disjoint, so a replicate changes both the initialization and the layouts drawn.

## Staged training (what each part sees)

1. **Encoder E_K:** M1 trained jointly with a temporary predictor on D_K, 20k steps, batch 128, seed s. The temporary predictor is kept only for the joint reference J_K.
2. **Dynamics:** a fresh predictor trained on frozen E_{K_E} latents of D_{K_D}, 20k steps, the same optimizer and seed s. Latents are cached; this matches the uncached loss to float16 precision.
3. **Goal cost:** a temporal head in the F2 configuration, trained on frozen real E_{K_E} latents of D_{K_C}: all training episodes, 18k steps, uniform separations, linear target.
4. **Same budget at every K:** each part gets the same transitions and optimizer steps; only the number of distinct layouts changes.
5. **Dependencies are retrained:** dynamics and cost are retrained for every encoder they sit on, because both read the encoder's latents.

**Sanity check, already run:** a staged predictor on the frozen E1 home encoder scores 129/192 against 121/192 for the joint model on development goals. Staged training does not degrade the planner.

## Cells

| Cell (K_E, K_D, K_C) | Isolates |
|---|---|
| (1, 1, 1) | Floor: nothing diverse |
| (64, 64, 64) | Ceiling: everything diverse |
| (8, 8, 8) | Middle of the joint curve |
| (64, 1, 1), (1, 64, 1), (1, 1, 64) | Diversify only E, only D or only C, starting from the floor |
| (1, 64, 64), (64, 1, 64), (64, 64, 1) | Restrict only E, only D or only C, starting from the ceiling |
| J1, J8, J64 | Ordinary end-to-end model (encoder with its own joint predictor) with cost C_K. Shows whether staging drives the result. |

Cells that change the encoder also retrain dynamics and cost on that encoder. A contrast that diversifies E therefore measures "a more diverse representation, with D and C refit to it on their own data". It does not mean "E alone with frozen D and C", which would be ill-defined.

## Evaluation

- **Units:** the 16 validation units of each environment (`pools.splits(env)["val"]`).
- **Goals:** 6 goals per unit from the environment's goal sampler at a fixed seed (`pilot.GOAL_SEED`), identical for every cell. E2 mazes without a long stratum yield fewer goals. No test unit is opened.
- **Planner:** CEM 300/10/30 (the reduced planner, per the budget decision), horizon 5, context 2, CEM seed `pilot.CEM_SEED`, the environment's budget.
- **Metric:** success per goal, plus random-action success on the same goals as a floor.

## Estimands

- Cell success S(cell) is averaged over goals within units, then over units, then over replicates.
- For component X ∈ {E, D, C}:
  - Floor contrast Δ↑_X = S(only X at 64) − S(1, 1, 1).
  - Ceiling contrast Δ↓_X = S(64, 64, 64) − S(only X at 1).
  - Component effect Δ_X = (Δ↑_X + Δ↓_X) / 2.
- **Uncertainty:** a hierarchical paired bootstrap (10,000 draws) that resamples replicates, then units within a replicate, then goals within a unit. Cells are paired on goals. With 2 replicates the replicate level is coarse, so per-replicate values are always shown.
- **Variance components and power:** a simulation-based power analysis using the pilot's between-replicate, between-unit and goal-level variance. It finds the replicates × units × goals needed for 80% power to detect a 7-point component effect at α = 0.05 (two-sided, Holm across the three components).

## G1 rule (fixed now)

- **GO** if all of the following hold:
  1. **Diversity matters:** S(64, 64, 64) − S(1, 1, 1) ≥ 15 points in at least two environments.
  2. **A large component effect:** some component has Δ_X ≥ 10 points in at least two environments, with the same sign in both replicates of each.
  3. **Components differ:** in at least two environments, max_X Δ_X − min_X Δ_X ≥ 7 points.
  4. **Feasible:** the power analysis gives a Stage 3 design within the compute forecast (at most 300 machine-hours in total).
- **STOP** if criterion 1 fails in every environment: held-out success does not depend on diversity at this scale.
- **PIVOT** otherwise, choosing one story from the master prompt's decision table (section 13) and recording the reasons.
  - If criterion 1 holds but 2 or 3 fails, the components behave alike.
  - If 4 fails, scope is cut.
- **Area-chair judgment, recorded with the decision:**
  - Is the effect large?
  - Is it consistent across environments?
  - Is it obvious from PLDM (2502.14819)? PLDM shows that joint diversity helps; a pattern that says only "more diverse data helps" adds nothing to PLDM.

## Order and compute

- **Job order:** replicate 0 of every environment first, all cells, then replicate 1, so every completed replicate block is usable.
- **Measured rates:**
  - Encoder training: 0.17 s/step alone, about 0.3 s/step shared.
  - Cached-latent predictor training: minutes per run.
  - Reduced-planner evaluation: 384 E1 goals in 57 minutes on the shared GPU.
- **Forecast:** about 16–22 GPU-hours per environment for both replicates, all cells and the joint references.

## Exclusions

None planned. A run that fails (non-finite loss, or collapsed latents after one retry) is reported and rerun once with the same seed; if it fails again, the cell is reported as missing. No cell, unit or goal is dropped on the basis of results.
