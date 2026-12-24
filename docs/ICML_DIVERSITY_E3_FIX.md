# E3 fix: diagnosis, pre-listed fixes, selection rule

Written 24 December 2026, about 01:10 CST, before any E3b model was trained.

## Starting point

On the 96 E3 development home goals (seed 342000, CEM 300/30/30, context 2), against a target of 50%:

| Model | Latent L2 cost | Temporal cost |
|---|---|---|
| 64 px | 12/96 | 13/96 |
| 96 px | 14/96 | 11/96 |

Raising the resolution did not help.

## Diagnosis

Probes on the 96-px model's latents, with 400 training and 40 validation episodes:

| Probe | Block x | Block y | cos θ | sin θ |
|---|---:|---:|---:|---:|
| Ridge (linear) | 0.89 | 0.90 | −0.04 | −0.08 |
| kNN (k = 10) | 0.88 | 0.89 | −0.17 | −0.22 |
| MLP (2 × 512) | 0.90 | 0.91 | −0.09 | −0.04 |

- **Orientation is absent from the latent**, not merely non-linear.
- **The data does rotate the block:** the angle's standard deviation is 107°, and the median rotation within an episode is 100°.
- **The nominal T pentomino has no rotational symmetry**, so the angle is identifiable from the image.
- **Rendering is correct:** re-rendering stored states matches the stored frames exactly, and 90° rotations change the image.
- **Position is not precise enough either:** with R² 0.9, the residual error is close to the 20 px tolerance.
- **Cause, provisionally:** the block is too small in the frame. It spans 72 px (3 cells of 24) of the 512 px arena, so about 9 px at 64-px resolution and 13 px at 96 px.
- **Push-T for comparison:** a T about 120 px across in a 512 px arena, with pusher radius 15.

A tighter camera window is not viable: the block leaves the central [96, 416] window in 24% of training frames.

A swap diagnosis on v1 (arms LL, TL, LP, TP on 32 failed goals) is queued for the record. Its LP arm reads state through a probe that cannot see orientation, so LP is not interpretable for E3 v1.

## The fix: E3b, Push-T proportions

**What changes:** the cell side is 40 px, not 24, and nothing else.
- The T pentomino spans 120 px, as Push-T's T does.
- Pusher radius (15), physics, action scale, data policy, tolerances (20 px, 20°) and budget (50) are unchanged.
- This changes the task's geometry, so E3b is reported as a separate environment, and the E3 v1 results remain reported.

**Privileged ceiling:** 56/60 (93%; strata 0.95 / 0.90 / 0.95), from true dynamics and true pose cost on the 20 development shapes × 3 goals used for v1 (v1: 55/60). This passes the 90% requirement.

## Pre-listed configurations (no others)

| Id | Change |
|---|---|
| H1 | E3b at 64 px, M1 conv, 20k steps |
| H2 | E3b at 96 px. Run only if H1 is below 50% on development goals. |

- **Costs:** each configuration is evaluated with latent L2 and with the temporal head. The head uses the configuration chosen for E1 (`docs/ICML_DIVERSITY_E1_FIX.md`), or the original head if E1 chooses none.
- **Diagnostic:** the orientation probe (ridge, cos θ and sin θ) is reported for each configuration.

## Selection and retest

- **Development goals:** 96 E3b home goals at seed 342500, new because the geometry changed.
- **Choice:** the first configuration, in the order H1 then H2, whose better cost reaches at least 50% on the development goals.
- **Freeze, then retest once** on 192 fresh goals at seed 343500. Pass: at least 50% (96/192), reported with its Wilson 95% interval.
- **If neither configuration reaches 50% on development goals:** E3b fails G0. The options are then a labelled simplification (decided and frozen before any further evaluation) or replacing the environment; the choice is recorded with reasons. If fewer than two environments pass G0, stop and ask the user.

## Amendment to the diagnosis (24 December, 04:50 CST, after E3b development results)

The global orientation probe is not a valid test. On E3b, which plans rotations well, it also gives near-zero R² for cos θ and sin θ:
- Dataset frames: kNN −0.41/−0.48, MLP −0.18/−0.15.
- Synthetic renders with independent random angles: ridge 0.01/0.02, MLP 0.13–0.29.
- Angle harmonics (2θ, 4θ) give no better.

A planning cost compares a predicted latent with the goal latent, so the relevant quantity is local sensitivity. `python3.13 -m icml27.diversity.sensitivity_e3` measures the median latent change for a perturbation of 200 dataset states, relative to the median distance between unrelated frames:

| Model | 5° | 10° | 20° | 45° | 5 px | 10 px | 20 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1, 64 px | 0.003 | 0.005 | 0.008 | 0.012 | 0.147 | 0.322 | 0.603 |
| v1, 96 px | 0.003 | 0.006 | 0.010 | 0.015 | 0.151 | 0.305 | 0.595 |
| E3b, 64 px | 0.029 | 0.059 | 0.115 | 0.194 | 0.083 | 0.164 | 0.323 |

In both v1 models, a rotation of the full tolerance (20°) changes the latent about 60–75 times less than a 20 px shift. In E3b the gap is about 3 times.

The corrected diagnosis is that the v1 latents are nearly insensitive to block rotation, not that orientation is absent. The global probe numbers above are kept for the record but are not evidence.

## Results

**Development, H1 (E3b, 64 px), 96 goals at seed 342500:**

| Cost | Success | Short / medium / long |
|---|---|---|
| Latent L2 | 70/96 (72.9%) | 0.91 / 0.81 / 0.47 |
| Temporal head (original configuration) | 86/96 (89.6%) | 0.88 / 0.97 / 0.84 |

- Random actions: 0/96.
- Of the 51 goals needing more than 20° of rotation, 84% succeed with the temporal head.
- H1 reaches 50%, so H2 is not run.
- The temporal head in the E1-chosen configuration is evaluated once E1's choice is final. The retest then uses the better cost on development goals.

## Frozen retest rule for E3b (24 December, 05:00 CST, before the F2 head exists)

- **Head:** `e3b_home_temporal_F2` is trained in the E1-chosen configuration and evaluated on the same 96 development goals.
- **Cost for the retest:** whichever of latent L2 (70/96) and the F2 head scores higher on development goals. Ties go to F2.
- **Retest:** 192 fresh goals at seed 343500, CEM 300/30/30. Pass: at least 50%.
- **Reported on the same goals:**
  - The other cost.
  - The chosen cost with the reduced planner 300/10/30.

## E3 v1 swap record (32 failed development goals, 96-px model, temporal cost)

| Arm | LL | TL | LP | TP |
|---|---|---|---|---|
| Success | 4/32 | 7/32 | 4/32 | queued (job 090) |

- **TL:** true dynamics adds only 3 goals.
- **LP:** not interpretable, as stated in advance. Its probe gives R² < 0 on orientation, so the "privileged" cost cannot see rotation either.
- **Overall:** this fits an encoder bottleneck. Even with true rollouts, the encoded final frames hardly distinguish rotations, matching the 60–75× lower rotation sensitivity measured above.

## E3b cost choice and frozen retest (24 December, 06:25 CST)

- **F2 head on development goals:** 82/96 (85.4%; strata 0.84 / 0.81 / 0.91), against 70/96 for latent L2. The retest therefore uses the F2 head.
- **Model:** e3b_home_conv_s0 (sha256 prefix 2b980ee685f82ce2).
- **Cost:** e3b_home_temporal_F2 (sha256 prefix 7a5c47e64d84107a).
- **Goals:** 192 fresh goals at seed 343500. CEM 300/30/30, horizon 5, context 2.
- **Pass:** at least 96/192.
- **Reported on the same goals:** latent L2 at 300/30/30, and F2 at 300/10/30.

## Retest result (24 December, 06:55 CST): E3b PASSES G0

- **Primary** (F2 head, 300/30/30, 192 fresh goals at seed 343500): **169/192 = 88.0%**, Wilson 95% interval [82.7, 91.9].
  - By stratum: 0.91 / 0.91 / 0.83. Random actions: 0.5%.
- **Secondary arms** (latent L2; F2 at 300/10/30) are reported when they finish.
- **E3 v1** (cell 24) remains reported as a G0 failure at 64 and 96 px.
