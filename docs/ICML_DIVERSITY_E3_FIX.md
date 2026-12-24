# E3 fix: diagnosis, pre-listed fixes, selection rule

Written 24 December 2026, about 01:40 CST, before any E3b model was trained.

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

## Results

Not run yet.
