# Theory prediction: pre-registration (frozen 24 December 2026, before any checkpoint was measured)

Exploratory. This file fixes the measured quantity, its regularisation and its pass/fail rules before the quantity is computed on any checkpoint. The theory it tests is in `docs/ICML_DIVERSITY_THEORY.md`. The code that computes it is `icml27/diversity/coverage.py`, committed with this file.

## What was already known when this was written

- **All pilot success rates, both replicates** (`docs/ICML_DIVERSITY_PILOT_RESULT.md`). The E3b pattern is:
  - E64_D1_C1 < E1_D1_C1 in both replicates;
  - E64_D64_C64 > E64_D1_C64 in both;
  - E1_D64 ≈ E1_D1.
  - Test T1 below is therefore a check of consistency with known results, not a prediction.
- **Replicate-0 held-out rollout error** (`rel` at 5 blocks, val): E1_D1 0.124, E1_D64 0.070, E8_D8 0.062, E64_D1 0.201, E64_D64 0.061.
- **Replicate-1 rollout error has been computed but not read.** Job 079 finished about 17:00 and wrote `reports/icml27/diversity/explore/dynerr_e3b.json`. Before freezing, only the file's key structure was printed, with every number masked.
- **Not yet known:**
  - whether step 4 has run;
  - any success rate, rollout error or U for the repaired-loss models;
  - U for any checkpoint.

## The quantity

**Uncovered-energy share U(E, D)**, computed as in `coverage.py`:
- **Training latents Z_D:** encoder E's latents on the training episodes of the dataset the dynamics model was trained on. These are the cached latents the predictor saw: every 5th frame of 2000 training episodes, drawn with numpy seed 0.
- **Test latents Z_T:** encoder E's latents on every frame of the `val` probe set. These are held-out layouts, the same validation units the pilot planned on.
- **Formula:**
  - μ and Σ_D are the mean and covariance of Z_D.
  - λ = 0.01 · tr(Σ_D) / 192.
  - R = λ (Σ_D + λI)⁻¹.
  - S_T = mean over Z_T of (z − μ)(z − μ)ᵀ.
  - **U = tr(R S_T) / tr(S_T).**
- **Sensitivity** at ρ = 0.001 and 0.1 is reported and used by no rule.

The theory's reading of U: the share of held-out latent energy in directions the dynamics data barely cover. A predictor's behaviour there is not fixed by its training data (Propositions 1–2). Larger U means more room for the error that Proposition 3 attributes to a rich encoder.

## Pre-registered tests

**T1. Consistency with the known E3b pattern.**
- Pairs: (E, D) ∈ {(1,1), (1,64), (64,1), (64,64), (8,8)} × replicates {0, 1}.
- Passes only if all of the following hold in both replicates:
  - **T1a:** U(64,1) > U(1,1).
  - **T1b:** U(64,64) < U(64,1).
  - **T1c:** |U(1,64) − U(1,1)| < U(64,1) − U(64,64). Diverse dynamics data close more of the gap for the rich encoder than for the narrow one.
- If T1 fails, the theory's explanation of the E3b pattern is reported as failed.

**T2. Rank agreement with held-out rollout error.**
- Spearman correlation between U and `rel` at 5 blocks (val probe), using the dynamics runs of the pairs above.
- Passes if ρ ≥ 0.6 over all 10 points and ρ ≥ 0.6 over the 5 replicate-1 points.
- Replicate-0 rollout errors were known. Replicate-1 rollout errors were not read before this commit.

**T3. Step-4 predictions** (repaired loss, development seed 0; outcomes unknown).
- **Threshold:** τ = 0.5 · min over pilot replicates of [U(64,1) − U(1,1)] in E3b.
  - If that minimum is ≤ 0 (T1a failed), the theory makes no step-4 prediction and is recorded as failed.
- **Gap:** for each environment (E2, E3b) and the chosen repaired setting, with narrow level N (1, or 8 if the E2 floor rule switches to N = 8), compute ΔU = U(E64, D_N) − U(E_N, D_N) on the repaired encoders.
- **Harm prediction:**
  - Predict **HARM** if ΔU ≥ τ and **NO HARM** otherwise.
  - Scoring against the committed step-4 classification (`docs/ICML_DIVERSITY_E2_REPAIR.md`):
    - HARM with SURVIVES is a hit; NO HARM with VANISHES is a hit; the opposite pairings are misses.
    - INCONCLUSIVE and "untestable for harm" are not scored until resolved by the committed second-seed rule.
- **Rescue prediction:** predict a positive rescue S(E64, D64, C1) − S(E64, D_N, C1) if U(E64, D64) < U(E64, D_N), and none otherwise. It is scored by the sign of the point estimate and reported with its CI.
- **Timing:** U for each step-4 pair is computed and committed as soon as the repaired encoder and its dynamics-data latents exist, and before that cell's planning output is opened.

## Not allowed

- No change to ρ, the frame sampling, the probe set or the thresholds after any U is seen.
- U is not used to select, exclude or tune any model.
- Nothing here changes the pilot, G1, the U1–U3 cutoffs or the step-4 rules.
