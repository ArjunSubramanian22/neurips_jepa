> **Working claim, updated 24 December 2026 (a hypothesis formed AFTER the pilot, not a pre-registered one):** "Diversifying only the encoder can hurt unless the downstream parts are diversified too."
> - **H3 must be revised before freezing.** Its dynamics-only mechanism (H3b: true dynamics remove the harm) held in development seed 0 but not seed 1, where true dynamics closed 38% of the harm (`docs/ICML_DIVERSITY_THEORY.md` §5).
> - **The linear coverage theorem is out of the main-paper plan.** Its negative test stays on record (`docs/ICML_DIVERSITY_THEORY.md` §6–8).
> - **Prior work on the claim:** `docs/ICML_DIVERSITY_PRIOR_CLAIM.md`.

> **DRAFT — NOT FROZEN, NOT LAUNCHED.** Copied from the scratchpad on 24 Dec 2026 per instruction. Superseded as the lead track by the E2 encoder-collapse investigation; it will be revised and frozen only after the user replies.

# Confirmatory protocol M: encoder–dynamics diversity mismatch

Status: DRAFT, written on 24 December 2026 before pilot replicate 1 was read. It is frozen only once committed, and it is used only if the exploratory check (docs/ICML_DIVERSITY_PILOT_EXPLORATORY.md) shows that the replicate-0 mismatch repeats in replicate 1. The pilot is not confirmation; none of its models, layouts, goals or seeds is reused here.

## Question

In a staged latent world-model planner (encoder E, dynamics D, goal cost C), does training the encoder on more diverse layouts than the dynamics model hurt planning on unseen layouts? Is that harm carried by the dynamics model's rollout error on unseen layouts?

## Fixed from the pilot (no tuning)

- **Model and training:** M1, staged training and the F2 cost exactly as in `docs/ICML_DIVERSITY_PILOT_PROTOCOL.md`.
- **Data:** fixed total 10,000 episodes × 100 steps.
- **Planner:** CEM 300/10/30, horizon 5, context 2.
- **Code:** `icml27/diversity/{pilot,explore,swap,train,cost}.py` at the freezing commit.

## Fresh material

- **Training seeds:** 10, 11, 12. These set both the initialization and the pool draw.
- **Fresh layout pools**, one per seed, each disjoint from every existing split, from every development unit and from the other new pools:
  - E3b: 64 shapes per seed, drawn from the 257 shapes that appear in no existing split.
  - E1: fresh TwoRoom layouts.
- **Sealed test:** 32 fresh units per environment, never used before, opened once by the analysis script. The test set gets 6 goals per unit (192 goals), drawn at a new goal seed, plus probe episodes on the same units for dynamics error.
- **Exclusion:** none of the pilot's validation units, exploratory training units or sealed `test_interp`/`test_extrap` units is used. The pilot's sealed test stays sealed.

## Environments

- **E3b** (primary).
- **E1 TwoRoom** (second).
  - E1 passes the single-layout gate with the program's reduced planner (144/192). It failed the pre-registered G0 primary with the full planner, and that failure stays reported.
  - Before any E1 result is read, E1 must pass the working gate W below on the new seeds. If it fails W, it is reported as not working, and every claim is restricted to E3b.
- **E2** is excluded. Its K = 64 encoder drops the ball in both pilot replicates (within-episode latent variance ≈ 0), so E2 tests encoder collapse, not the mismatch. That finding is reported separately as exploratory.

**Working gate W** (per environment, from the new runs, computed before any primary contrast):
1. The K = 64 encoder keeps the controllable state: within-episode share of latent variance ≥ 0.2 on test-unit probe episodes, in every seed.
2. The floor cell (1, 1, 1) succeeds on ≥ 50% of goals on its own training layout (48 goals per seed), in every seed.
3. The ceiling cell (64, 64, 64) beats the random-action floor on test goals by ≥ 10 points, pooled over seeds.

## Cells (per environment and seed)

| Cell (K_E, K_D, K_C) | Role |
|---|---|
| (1, 1, 1) | Narrow baseline |
| (64, 1, 1) | Diverse encoder, narrow dynamics: the mismatch |
| (1, 64, 1) | Narrow encoder, diverse dynamics |
| (64, 64, 1) | Diverse encoder and dynamics |
| (64, 1, 64) | Mismatch with a diverse cost |
| (64, 64, 64) | All diverse |

Training: encoders K1 and K64; dynamics (1,1), (1,64), (64,1) and (64,64); costs (1,1), (64,1) and (64,64). Swaps: TL with true dynamics for (E1, C1) and (E64, C1).

## Hypotheses and pass criteria (fixed now)

S is success on the sealed test goals: averaged over goals within units, then over units, then over seeds. The 95% CIs come from a hierarchical paired bootstrap (10,000 draws) that resamples seeds, then units, then goals. Holm correction applies across H1–H3 within each environment.

- **H1, mismatch harm.** Δ_mis = S(64, 1, 1) − S(1, 1, 1).
  - PASS if Δ_mis ≤ −7 points, the CI upper bound < 0, and Δ_mis < 0 in at least 2 of 3 seeds.
- **H2, interaction.** I = [S(64, 64, 1) − S(1, 64, 1)] − [S(64, 1, 1) − S(1, 1, 1)].
  - PASS if the CI lower bound > 0.
- **H3, mechanism.** Both parts are required.
  - H3a, extrapolation error: the relative 5-block rollout error of (E64, D1) on test-unit probes is at least 1.25× that of (E1, D1) in every seed. On D1's own training layout, the ratio is below 1.25 in every seed.
  - H3b, true dynamics removes the harm: the TL gap TL(E64, C1) − TL(E1, C1) exceeds the learned-dynamics gap Δ_mis by at least half of |Δ_mis|, with the CI of (TL gap − Δ_mis) above 0.
- **H4, secondary, no correction.** Rescue with a diverse cost: S(64, 64, 64) − S(64, 1, 64) > 0, with the CI lower bound > 0.

**Claim rule.**
- The mismatch claim needs H1 and H2 in E3b plus H1 in E1, with E1 passing W.
- With E3b alone it is stated as single-environment.
- The mechanism claim needs H3 in the same environments.
- Every failure is reported.

## Compute forecast

About 21 GPU-hours of training and evaluation, plus about 18 hours (mostly CPU) of TL swaps. With 3 queue slots this is about 2 days of wall time. Disk: 12 new 12 GB datasets (144 GB), leaving at least 170 GB free.
