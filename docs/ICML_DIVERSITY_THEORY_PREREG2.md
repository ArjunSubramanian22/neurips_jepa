# Theory track, steps 2–3: rules frozen before computing (24 December 2026)

This file fixes the formulas and decision rules for the seed-1 swap verdict (step 2) and the error decomposition (step 3). It was committed before either was computed.
- Step 3 code: `icml27/diversity/theory_decomp.py`, committed with this file.
- Step 2 code: `icml27/diversity/theory_swaps.py`, committed earlier and used unchanged for seed 0.
- Nothing here changes any frozen rule of the pilot, G1, U1–U3, step 4 or `docs/ICML_DIVERSITY_THEORY_PREREG.md`.

## What was visible when this was written

- **Seed-1 swaps (jobs 081, three jobs):** still running.
  - The three LL (learned-dynamics) files exist.
  - **One seed-1 number has been seen:** a log line for E64_D1_C1 LL, 57/96 successes.
  - No other seed-1 LL count and **no seed-1 TL result** had been seen.
- **Seed-0 swaps:** fully known (`docs/ICML_DIVERSITY_THEORY.md` §5).
- **Already known:**
  - pilot success rates;
  - held-out rollout errors at 5 blocks (both seeds);
  - U for the ten E3b pairs.
- **Step-3 quantities:** none computed on any E3b checkpoint. The code was smoke-tested once on one E2 checkpoint (E1_D1, seed 0), which is outside this analysis.

## Step 2: seed-1 swap verdict

**Integrity checks.**
- Each of the six seed-1 files (E1_D1_C1, E64_D1_C1 and E64_D1_C64; arms LL and TL) must have 96 goals with the same goal indices.
- A failed job is diagnosed, rerun once with the same settings, and reported.

**Estimates.**
- Computed with `theory_swaps.analyse(1, rich)`, the same bootstrap as seed 0: 10,000 draws over units, then goals within units, paired on goals, rng seed 0.
- Contrasts:
  - **Learned-dynamics gap:** gap_L = S(E64, LL) − S(E1, LL).
  - **True-dynamics gap:** gap_T = S(E64, TL) − S(E1, TL).
  - **Change in the gap:** Δ = gap_T − gap_L.
  - **Harm:** H = −gap_L.

**Verdict for seed 1** (rich = E64_D1_C1, narrow = E1_D1_C1):
- **REPEATS:** Δ ≥ H/2 and the 95% CI of Δ lies entirely above 0.
- **FAILS:** Δ < H/4.
- **UNCLEAR:** anything else.
- If H ≤ 0 in the swap's LL arm, there is no harm to explain. That is reported as such and counts as UNCLEAR.

**The C64 cell** (rich = E64_D1_C64) is reported separately with the same quantities and the same three labels. It does not enter the verdict.

**If the verdict is not REPEATS:**
- Revise the explanation in the theory doc.
- Check whether the cost model accounts for the remaining harm. Use gap_T: the harm left with true dynamics and the same C1 cost.
- Report it with its CI.

## Step 3 (EXPLORATORY): does the theorem explain the size of the harm?

This step is labelled exploratory. Its result can strengthen or weaken the theory doc, but it changes no frozen rule.

**(a) Decomposition of one-step error on held-out layouts.**
- **Scope:** the ten E3b pilot pairs, (E, D) ∈ {(1,1), (1,64), (64,1), (64,64), (8,8)} × seeds {0, 1}.
- **Covered/uncovered split:** μ, Σ_D, λ and R = λ(Σ_D + λI)⁻¹ exactly as in `coverage.py` (ρ = 0.01, the same training-latent sample).
- **Transitions:** every validation-probe episode. History frames t, t+5, t+10 and target t+15, for t = 0, 5, …, 85; 18 per episode, 2,304 in all.
- **Error:** e = ‖f(history, a) − target‖² / v, where v is the encoder's held-out latent variance.
- **Three conditions:**
  - **full:** unchanged inputs and target.
  - **proj:** the uncovered component R(z − μ) is removed from every history latent and from the target.
  - **rand (control):** the same removal through c_q Q R Qᵀ, for 20 Haar-random rotations Q (numpy seeds 7–26). Each c_q is chosen so the mean removed energy on held-out frames equals that of R. e_rand is the mean over the 20.
- **Error attributable to the uncovered component, net of the unfamiliar-input effect:** A = e_rand − e_proj.

**(b) Fraction of the extra error explained, per seed.**
- F = [A(64,1) − A(1,1)] / [e_full(64,1) − e_full(1,1)], with each term the mean over the 16 validation units (layouts) of the per-unit mean.
- The 95% interval comes from 10,000 bootstrap draws of units, with the same draw for both pairs.
- Classification by the point estimate of F:
  - **EXPLAINS:** F ≥ 0.5 in both seeds.
  - **DOES NOT EXPLAIN:** F < 0.2 in both seeds.
  - **PARTIAL:** anything else.
- If the extra error is ≤ 0 in a seed, F is undefined. That seed counts as < 0.2, because there is no extra one-step error for the mechanism to explain.

**(c) The main alternative: unfamiliar positions within covered directions.**
- Measured on the last history frame z of each transition:
  - **uncovered energy:** u = (z − μ)ᵀ R (z − μ).
  - **novelty:** n = the mean Euclidean distance to the 10 nearest training latents of the same pair. Both the held-out frame and the training latents are mapped by (Σ_D + λI)^(−1/2)(I − R)(· − μ), the covered part, whitened.
- Within each of the ten checkpoints, compute the Spearman correlation of u with e_full and of n with e_full, over all held-out transitions.
- A measure **wins** a checkpoint if its correlation is higher.
  - **NOVELTY BETTER:** novelty wins at least 8 of 10.
  - **UNCOVERED BETTER:** uncovered energy wins at least 8 of 10.
  - **NEITHER DOMINATES:** anything else.
- The (E64, D1) checkpoints are also shown on their own.

**(d) Statement fixed now.**
- T1 and T2 (`docs/ICML_DIVERSITY_THEORY_PREREG.md`) passed by small margins.
- They rest on five pairs per seed that share encoders, so they are not independent tests.
- U is near its floor, λ/(1 + λ) ≈ 0.005, for every pair.
- They are not strong confirmation and will not be called that.

**No metric search.** No new metric is tried until one of the above passes. If the theorem explains little, the report says what the evidence supports instead.
