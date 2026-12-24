# Pilot result and G1 verdict (24 December 2026)

The pilot ran unchanged under `docs/ICML_DIVERSITY_PILOT_PROTOCOL.md`. Replicate 1 finished at 16:09 CST.

- **Analysis:** `python3.13 -m icml27.diversity.pilot_analysis` (10,000 draws), output in `reports/icml27/diversity/pilot/analysis.json`.
- **Goals:** 76 E2 and 96 E3b validation goals per cell and replicate.

## G1 verdict: **STOP**

The G1 rule was applied exactly as written.

| Criterion | Requirement | E2 | E3b | Met? |
|---|---|---|---|---|
| 1. Diversity matters | S(64,64,64) − S(1,1,1) ≥ 15 points in ≥ 2 environments | −6.2 [−20.8, +7.8] | +5.2 [−6.2, +18.8] | **no** (0 environments) |
| 2. Large component effect | Δ_X ≥ 10, same sign in both replicates, in ≥ 2 environments | none | Δ_D = +12.0 | no (1 environment) |
| 3. Components differ | max − min Δ_X ≥ 7 in ≥ 2 environments | 22.9 | 20.6 | yes |
| 4. Feasible | forecast ≤ 300 h | not evaluated | not evaluated | not needed |

Criterion 1 fails in every environment, so the rule returns **STOP**: held-out success does not depend on diversity at this scale. The staged-diversity study as pre-registered does not go to Stage 3.

### Each replicate separately (points)

| Contrast | E2 r0 | E2 r1 | E3b r0 | E3b r1 |
|---|---|---|---|---|
| S(64,64,64) − S(1,1,1) | +1.0 | −13.5 | +10.4 | 0.0 |
| Δ_E | −7.0 | −22.1 | −6.2 | −10.9 |
| Δ_D | +6.8 | +9.9 | +16.1 | +7.8 |
| Δ_C | +2.1 | +3.1 | +6.2 | +6.8 |

These are unit-weighted means, as in the analysis script.

### Cell success rates (raw counts)

| Cell | E2 r0 | E2 r1 | E3b r0 | E3b r1 |
|---|---|---|---|---|
| E1_D1_C1 | 6.6 | 21.1 | 74.0 | 85.4 |
| E1_D64_C1 | 15.8 | 35.5 | 77.1 | 84.4 |
| E1_D1_C64 | 6.6 | 25.0 | 78.1 | 80.2 |
| E1_D64_C64 | 18.4 | 31.6 | 77.1 | 85.4 |
| E64_D1_C1 | 3.9 | 2.6 | 54.2 | 63.5 |
| E64_D1_C64 | 3.9 | 5.3 | 55.2 | 68.8 |
| E64_D64_C1 | 3.9 | 5.3 | 76.0 | 66.7 |
| E64_D64_C64 | 7.9 | 6.6 | 84.4 | 85.4 |
| E8_D8_C8 | 23.7 | 21.1 | 78.1 | 79.2 |
| J1 | 6.6 | 15.8 | 80.2 | 81.2 |
| J8 | 40.8 | 25.0 | 78.1 | 78.1 |
| J64 | 13.2 | 6.6 | 84.4 | 82.3 |

### Area-chair judgment

- **The joint diversity effect is not large in either environment.** The E2 cells are mostly near the random-action floor (9.9%).
- **What does replicate consistently:** a diverse encoder with narrow downstream training (E64_D1_·) is worse than a narrow encoder, in both environments and both replicates. In E2 every K = 64 encoder fails.
- **The one same-sign component effect ≥ 10 points (Δ_D in E3b) does not repeat in a second environment.**

### Exclusions and deviations

- **No run failed** under the protocol's definitions (non-finite loss, or collapsed latents), and nothing was rerun or dropped.
- **Flag: the E2 K = 64 encoders collapse within each layout.**
  - Latents carry layout identity but almost no agent position: within-episode variance share is 3e-5 on validation layouts.
  - The overall latent standard deviation is ≈ 1, so the frozen "collapsed latents" check (overall std < 1e-3) did not fire.
  - We did not apply the exclusion after the fact. A rerun with the same seed would be identical, and changing the definition now would mean editing a frozen rule after seeing results.
  - This collapse is the known failure in Sobal et al. (2022) and PLDM. It is why the E2 diversity contrasts are uninformative, and why the exploratory E2 repair exists (`docs/ICML_DIVERSITY_E2_REPAIR.md`).

## Exploratory, not confirmatory: the encoder–dynamics mismatch in E3b

Paired over the same 96 goals; percentage points; per-replicate 95% CI from a units-then-goals bootstrap.

| Contrast | r0 | r1 | Pooled (units, goals) |
|---|---|---|---|
| **E64_D1_C1 − E1_D1_C1** (harm) | −19.8 [−34.4, −5.2] | **−21.9 [−36.5, −8.3]** | −20.8 [−31.3, −10.9] |
| E64_D64_C64 − E64_D1_C64 (rescue at C64) | +29.2 [+13.5, +44.8] | +16.7 [+5.2, +29.2] | +22.9 [+13.5, +33.3] |
| E64_D64_C1 − E64_D1_C1 (rescue at C1) | +21.9 [+6.2, +37.5] | +3.1 [−9.4, +15.6] | +12.5 [+2.6, +22.4] |
| E1_D64_C1 − E1_D1_C1 | +3.1 [−6.2, +12.5] | −1.0 [−10.4, +7.3] | +1.0 [−5.7, +7.3] |

- **The harm repeats in replicate 1 at the same size.** Goal-level discordance is 6 vs 27 (r1) and 10 vs 29 (r0).
- **Rescue at C64 repeats; rescue at C1 does not** (r1 CI includes 0).
- **The pooled interval ignores the replicate level.** With two replicates it understates seed variance.
- **E2 for comparison:** E64_D1_C1 − E1_D1_C1 is −3.1 (r0) and −18.2 (r1). But every E2 K = 64 cell is near the floor because of the collapse, so E2 does not yet test the mismatch.
