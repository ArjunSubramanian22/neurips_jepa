# Theory track: when a more diverse encoder hurts a narrowly trained dynamics model

**Status:** exploratory, started 24 December 2026.

Every statement is labelled:
- **PROVED** (proof here, algebra checked numerically by `icml27/diversity/theory_check.py`, 20/20 checks, `reports/icml27/diversity/theory/checks.json`);
- **CONJECTURE**;
- **FALSE** (counterexample given).

The measured quantity was pre-registered in `docs/ICML_DIVERSITY_THEORY_PREREG.md` (commit e17bd9e) before it was computed on any checkpoint.

## 1. Prior work, and what would be new

Searched on 24 December for:
- covariate shift in latent or linear dynamics and regression;
- coverage in offline RL;
- staged or frozen representations;
- exogenous information;
- model error and planning regret.

The closest results:

| Result | What it already shows | Relation to us |
|---|---|---|
| Kumar et al. 2022, *Fine-tuning can distort pretrained features* ([2202.10054](https://arxiv.org/abs/2202.10054)) | In two-layer linear networks under gradient descent, parameters change only along the span of the training inputs. Out-of-distribution behaviour along the orthogonal directions is set by what was there before. | **Same mechanism as our Proposition 2**, for a classifier head rather than a dynamics model |
| Covariate shift in linear and ridge regression: Lei, Hu & Lee 2021; Mallinar et al. 2024 ([2404.00522](https://arxiv.org/abs/2404.00522)); Pathak, Ma & Wainwright 2022 | Test risk depends on how target-covariance energy sits relative to the source covariance. Directions the source does not cover are unidentified. | **Proposition 1 is textbook**. I have read only secondary descriptions of Lei, Hu & Lee; verify before citing |
| Offline RL coverage: Uehara & Sun 2021 ([2107.06226](https://arxiv.org/abs/2107.06226)); Chang et al. 2022, BCRL ([2207.05837](https://arxiv.org/abs/2207.05837)); pessimism with ‖φ‖ in the Λ⁻¹ norm (Jin, Yang & Wang 2021, cited from memory, not opened) | Guarantees need the data's feature covariance to cover the target policy's features. Coverage is a property of the representation. | Our coverage condition is the same object. They do not compare two encoders on the same data |
| Wang, Wu, Salakhutdinov & Kakade 2021 ([2103.04947](https://arxiv.org/abs/2103.04947)) | With pre-trained features, offline RL errors amplify except under very mild distribution shift | Empirical and close in spirit; no encoder-diversity comparison |
| Efroni et al. 2022, EX-BMDP ([2110.08847](https://arxiv.org/abs/2110.08847)) | Representations that discard exogenous state have sample complexity independent of it | Supports "encode less". Their exogenous state does not affect dynamics; our layout does (coupling C) |
| Simulation lemma (Kearns & Singh 2002); tight version Lobel & Parr 2024 ([2406.16249](https://arxiv.org/abs/2406.16249)) | Value error bounded by model error, compounding with horizon | Our Proposition 4 is the finite-candidate, argmin version: folklore |
| Empirical world-model work: Schneider et al. 2411.10175, Fang et al. 2612.06637, PLDM 2502.14819 | Effects of data diversity and frozen encoders | No theory; none crosses encoder and dynamics diversity (`docs/ICML_DIVERSITY_PRIOR_MISMATCH.md`) |

**Verdict on novelty.**
- **The mechanism is known.** Directions the downstream data do not cover are unidentified, and gradient descent leaves them where initialisation put them.
- **No source found states the comparative result.** With the dynamics data held fixed and narrow:
  - an encoder that represents more held-out variation can do worse than one that ignores it;
  - this needs a fitter that responds in the uncovered directions (it is false for ridge);
  - diverse dynamics data remove the rich encoder's excess but not the blind encoder's coupling error;
  - narrow cost data can block that rescue.
- I therefore did not stop. The new part is a corollary-level application, not a new mechanism.

## 2. Setting

- **State:** pose s ∈ ℝᵖ (agent or object), layout ℓ ∈ ℝ^q (walls, object shape), action a ∈ ℝᵖ.
- **True dynamics:** s' = s + B a + C ℓ and ℓ' = ℓ, with B invertible. **C is the coupling: how the layout changes motion.**
- **Encoders, fixed after stage 1:**
  - *rich* z = (s, Gℓ), with G injective. This stands in for an encoder trained on many layouts.
  - *blind* z = s, which stands in for an encoder trained on one layout.
  - *aliasing* z = s + Hℓ: the narrow encoder's response to unseen layouts leaks into pose directions.
- **Dynamics data:**
  - D_narrow has one layout, ℓ ≡ ℓ₀ (taken as ℓ₀ = 0 after centring).
  - D_diverse has ℓ random with full-rank covariance, independent of (s, a).
  - In both, (s, a) has full-rank covariance.
- **Test:** new layouts, ℓ = ℓ₀ + δ.
- **Predictor:** ŷ = W u + b on u = (z, a), with inputs centred at the training mean.
- **Fitters:**
  - *ridge*, the population limit λ → 0⁺;
  - *GD*, gradient descent to convergence from W₀ with independent mean-zero entries of variance σ₀², independent of the data.
- **Uncovered subspace:** S_⊥ is the orthogonal complement of the span of the centred training inputs, and P_⊥ is the projector onto it.

## 3. Results

### Proposition 1 (PROVED; textbook). Ridge sets the uncovered directions to zero.

For any λ > 0, Ŵ P_⊥ = 0. If the target is realizable, y = M u + c, then as λ → 0⁺ the test error is exactly

e(u) = M P_⊥ (u − μ),

so σ_min(M|S_⊥)² E‖P_⊥(u − μ)‖² ≤ E‖e‖² ≤ ‖M‖² E‖P_⊥(u − μ)‖².

*Proof.*
- For v ∈ S_⊥, U_c v = 0, so (U_cᵀU_c + λI) v = λ v.
- Hence Ŵ v = Y_cᵀ U_c v / λ = 0.
- On span S the ridge solution tends to M (full-rank covariance on S).
- So Ŵ → M P_S, and e = M(u − μ) − M P_S (u − μ) = M P_⊥ (u − μ). ∎

*Checks P1a–c.* In float64 the leftover is round-off divided by λ: 2.9 × 10⁻¹¹/λ at λ = 10⁻⁴, 10⁻² and 10. The test therefore uses the tolerance 10⁻⁹/λ.

### Proposition 2 (PROVED for GD/SGD; FALSE for Adam in general). Gradient descent leaves the uncovered block where it started.

**(a)** For any loss that depends on W only through W u_i (u_i the raw training inputs), gradient descent or SGD from W₀ gives W_t P_⊥ = W₀ P_⊥. Here P_⊥ projects onto the complement of span{u_i}.

**(b)** With decoupled weight decay at rate η·wd, W_t P_⊥ = W₀ P_⊥ (1 − η·wd)^t.

*Proof.* The gradient is Σ g_i u_iᵀ, whose rows lie in span{u_i}, so ∇W P_⊥ = 0. The update is W ← (1 − η·wd) W − η∇W. ∎

**(c) FALSE for Adam when S_⊥ is not aligned with the coordinate axes.** Adam rescales each coordinate separately, which rotates the update out of the span. Check P2c: the uncovered block moves by 1.73 in Frobenius norm.

**(d) PROVED for Adam when the inputs are exactly zero on uncovered coordinates.** Check P2d: movement is exactly 0.

**(e)** At the pilot's AdamW settings (lr 3 × 10⁻⁴, wd 0.01, 20,000 steps), weight decay alone keeps 94% of any untouched block.

**Caveat (CONJECTURE).** Our predictor feeds the latent into a residual stream with LayerNorm and AdaLN blocks, trained with AdamW. Proposition 2 applies to a first linear layer acting directly on the latent, which this predictor does not have. That the real predictor's response in weakly covered directions is set mainly by initialisation and architecture is a conjecture.

### Proposition 3 (PROVED, in the setting of section 2). Main statement.

Let e be the pose prediction error s' − ŝ' on test layouts.

**(i) Narrow dynamics data, ridge: no harm.** e_rich = e_blind = Cδ.

**(ii) Narrow dynamics data, GD:**
- e_blind = Cδ;
- e_rich = Cδ − W₀,sℓ Gδ, where W₀,sℓ is the initial block mapping latent layout to predicted pose.
- Averaging over initialisations: E_W₀ E_δ ‖e_rich‖² − E_δ ‖e_blind‖² = σ₀² p · E‖Gδ‖² = σ₀² p · E‖P_⊥(z_rich − μ)‖².

**The expected excess error is proportional to the rich encoder's uncovered held-out energy.**

**(iii) Diverse dynamics data, either fitter:**
- e_rich = 0, because the rich latent is realizable and fully covered.
- e_blind = C(ℓ − E ℓ) stays, because no predictor that sees only s can recover ℓ.

**Diverse dynamics data rescue the rich encoder and not the blind one.**

**(iv) FALSE that harm holds for every initialisation.** If W₀,sℓ = C G⁺, then e_rich = 0 < e_blind (check P3d). Harm holds in expectation over initialisation, not seed by seed.

**(v) Aliasing narrow encoder, with persistent pose:** e_alias = Cδ, the same as blind (check P3e). With pose decay A ≠ I it gains a term (I − A)Hδ, and then the narrow encoder is harmed too.

*Proof.*
- (i) The covered block is {s, a} and the uncovered block is the ℓ-coordinates. By Proposition 1, Ŵ maps (s, a) to s + Ba and ignores Gδ. The blind predictor has no ℓ input. Both miss Cδ and nothing else.
- (ii) By Proposition 2, W_∞ equals the least-squares solution on the covered block plus W₀ P_⊥. The prediction gains W₀,sℓ Gδ. Expand ‖Cδ − W₀Gδ‖². The cross term has zero mean because W₀ has mean zero and is independent of δ. E‖W₀ v‖² = σ₀² p ‖v‖².
- (iii) With ℓ varying, the rich latent's next state is a linear function of (z, a) with full-rank input covariance, so least squares recovers it. The blind predictor's best linear fit leaves the part of Cℓ not explained by (s, a), which is all of it by independence.
- (v) The aliasing latent's next value is s + Ba + Cδ + Hδ. The narrow fit predicts (s + Hδ) + Ba. The difference is Cδ. ∎

*Checks P3a–e:*
- **(i):** 0.2016 and 0.2070 against ‖C‖² = 0.2026.
- **(ii):** mean over 20 initialisations 0.513, against the predicted 0.536 (range 0.201–0.784).
- **(iii):** 3 × 10⁻¹⁹ and 0.207.

**Conditions, from Proposition 3:**
- **Harm** needs all three:
  1. held-out latent energy outside the dynamics data's coverage;
  2. a fitter that responds there (not ridge);
  3. that response landing in directions the cost reads (section 3.4).
- **No harm** if any of those three fails.
- **Diverse dynamics remove the harm** if they cover the rich encoder's held-out variation and the rich latent is realizable.
- **Diverse dynamics do not help a blind encoder**, whose error is the unobserved coupling Cδ.

### 3.4 Cost model and planning regret

**Proposition 4 (PROVED).**
- **(a)** Take a finite candidate set Π, true cost J, model cost Ĵ, and the chosen plan π̂ = argmin Ĵ. Then J(π̂) − min_Π J ≤ 2 inf_κ sup_Π |Ĵ − J − κ|.
- **(b) FALSE that large model error implies regret.** A constant error of 10⁶ gives zero regret. Only plan-dependent error matters (check P4b).
- **(c)** For a quadratic cost ‖Q(ẑ − z_g)‖², a constant prediction offset g is the same as planning to the goal z_g − g (check P4c).
- **(d)** For deterministic dynamics, a predictor with Lipschitz constant L_f, and a cost with Lipschitz constant L_c, |Ĵ − J| ≤ Σ_h [L_c ‖ẑ_h − z_h‖ + |ĉ − c|(ẑ_h)], with ‖ẑ_h − z_h‖ ≤ Σ_{k<h} L_f^{h−1−k} ε_k. This is standard (telescoping); not separately checked.

*Proof of (a).* Let π* = argmin J. Then J(π̂) − J(π*) = [J − Ĵ + κ](π̂) + [Ĵ(π̂) − Ĵ(π*)] + [Ĵ − κ − J](π*). The middle term is ≤ 0 and each outer term is ≤ sup |Ĵ − J − κ|. ∎

**Corollary 5 (PROVED, toy closed loop).** Assumptions:
- one-step greedy MPC with exact minimisation and unconstrained actions;
- a model that predicts ŝ' = s + Ba + β, where β is a constant bias for the layout;
- a learned cost embedding φ(z, g) that reads the layout through a constant shift γ, so the cost is ‖ŝ' − s_g + γ‖².

Then after one step the pose sits at s_g − γ − β + Cδ and stays there. **The episode succeeds if and only if ‖Cδ − β − γ‖ ≤ r.**

*Proof.* a_t = B⁻¹(s_g − γ − s_t − β), so s_{t+1} = s_t + B a_t + Cδ = s_g − γ − β + Cδ for every t. ∎

**What this means for the cells:**
- **Blind encoder, any D or C:** β = γ = 0, so success iff ‖Cδ‖ ≤ r.
- **Rich encoder:**
  - **D_narrow, C_narrow:** β = W₀,sℓ Gδ and γ = K₀ Gδ, with K₀ the cost head's untouched layout block.
  - **D_narrow, C_diverse:** γ = 0 but β stays, so **diverse cost data alone do not rescue**.
  - **D_diverse, C_narrow:** β = Cδ exactly, so the error is ‖γ‖. **Rescue depends on the cost head's initialisation, seed by seed.**
  - **D_diverse, C_diverse:** error 0.

Check C5 reproduces this sign pattern over four initialisations. The toy was built to do so: it is an illustration, not evidence.

### 3.5 Assumptions and a counterexample for each

| Needed for harm | Counterexample, where it fails | Check |
|---|---|---|
| A1. The rich latent is realizable (Markov, linear) on diverse data | Any missing state variable leaves residual error, so diverse dynamics only partly rescue | not run (immediate) |
| A2. The fitter keeps a nonzero response on uncovered directions | Ridge or min-norm: zero response, zero harm | P1a, P3a |
| A2'. Proposition 2's invariance | Adam with a rotated uncovered subspace moves the block | P2c |
| A3. Initialisation independent of the coupling | W₀ = C G⁺ makes the rich encoder better | P3d |
| A4. The error lands in directions the cost reads | A cost that reads only the layout block, or only directions without dynamics error | by construction |
| A5. Exact argmin over a fixed candidate set | CEM samples, so regret can be positive with a perfect model (our TP arms are below 100%) | P4a assumes it |
| A6. The narrow encoder ignores the layout (or aliases with A = I) | Aliasing with A ≠ I: the narrow encoder is harmed too | P3e (A = I case) |
| A7. Linear encoder and predictor, hard null space | Our latents are SIGReg-regularised and fill all 192 directions on training data, so there is no exact null space. See section 4 | measured |

**False statements to avoid in the paper:**
- **"A coverage gap implies harm."** False under ridge.
- **"Larger rollout error implies larger regret."** False (P4b).
- **"Adam keeps the uncovered block at initialisation."** False in general (P2c).

## 4. The measured quantity on E3b pilot checkpoints (pre-registered)

**U(E, D) = tr(R S_T) / tr(S_T)**, with R = λ(Σ_D + λI)⁻¹ and λ = 0.01 · tr(Σ_D)/192. It is computed on the encoder's cached latents of the dynamics model's own training data and on the held-out `val` probe set.
- **Pilot success rates were known when it was frozen.**
- **Replicate-0 rollout errors were known.** Replicate-1 rollout errors were computed but not read until after commit e17bd9e.
- Values: `reports/icml27/diversity/theory/coverage_pilot_e3b.json`. Tests: `tests_pilot_e3b.json`.

| Encoder, dynamics data | U r0 | U r1 | rel₅ r0 | rel₅ r1 |
|---|---|---|---|---|
| E1, D1 | 0.00505 | 0.00486 | 0.124 | 0.087 |
| E1, D64 | 0.00502 | 0.00487 | 0.070 | 0.060 |
| E64, D1 | **0.00714** | **0.00577** | **0.201** | **0.095** |
| E64, D64 | 0.00489 | 0.00474 | 0.061 | 0.057 |
| E8, D8 | 0.00492 | 0.00485 | 0.062 | 0.065 |

**Pre-registered tests:**
- **T1 PASS.** In both replicates:
  - U(64,1) > U(1,1);
  - U(64,64) < U(64,1);
  - |U(1,64) − U(1,1)| < U(64,1) − U(64,64).
- **T2 PASS.** Spearman correlation of U with held-out rollout error is 0.76 over all 10 points and 0.70 over the 5 replicate-1 points (bar: 0.6 each).

**How to read it:**
- **The match is weak in size.**
  - U is near its floor everywhere. When training latents are near-isotropic with unit variance, U ≈ λ/(1 + λ) ≈ 0.005.
  - The E64/D1 pair is 0.0021 (r0) and 0.0009 (r1) above the others.
- **No direction is literally uncovered.** SIGReg spreads the training latents over all 192 directions. The diverse encoder's held-out latents put somewhat more energy into directions where the narrow data vary little. The data support a soft, low-variance version of the mechanism, not a hard null space.
- **What U misses:**
  - **The narrow encoder's rollout-error drop from D1 to D64.** That is 0.124 → 0.070 in r0, while U changes by 0.6%. That error is probably coupling (Proposition 3(iii)), which U does not measure by design.
  - **Size.** In r1 the E64/D1 rollout error is only 10% above E1/D1 (0.095 against 0.087), yet the success harm (−21.9) is as large as in r0. Rollout error in latent space does not explain the size of the r1 harm. See the swaps in section 5.
- **Ranking:** the Spearman pass rests largely on E64/D1 being the top point in both replicates.
- **Sensitivity** at ρ = 0.001 and 0.1 gives the same ordering (in the JSON); it is not used by any rule.

**Step-4 threshold.** τ = 0.5 · min over replicates of [U(64,1) − U(1,1)] = **0.00045**.

## 5. Swaps: does true dynamics remove the harm?

Arms: LL (learned dynamics, learned cost) and TL (true simulator, same learned cost). There are 96 validation goals per seed, paired. The 95% CI comes from a bootstrap over units, then goals (10,000 draws; `icml27/diversity/theory_swaps.py`). Values are in points.

| Seed 0 | Estimate [95% CI] |
|---|---|
| E1_D1_C1: LL / TL | 77.1 / 76.0 |
| E64_D1_C1: LL / TL | 56.2 / 83.3 |
| Gap with learned dynamics (E64 − E1, LL) | −20.8 [−35.4, −6.2] |
| Gap with true dynamics (E64 − E1, TL) | +7.3 [−7.3, +20.8] |
| **Change in the gap (TL − LL)** | **+28.1 [+10.4, +45.8]** |
| E64_D1_C64 in place of E64_D1_C1: gap LL / TL / change | −19.8 / +14.6 / +34.4 [+14.6, +55.2] |

- **Seed 0:** true dynamics remove the harm entirely, and the diverse encoder then leads by 7 points (CI includes 0). The narrow encoder gains nothing from true dynamics (−1.0). Its failures are not dynamics failures.
- **The LL arm reruns the pilot cell** through the swap code path. Its rates (77.1, 56.2) differ from the pilot's (74.0, 54.2) by a few goals.

**Seed 1:** pending (jobs 081). Filled in below when they finish.

## 6. Step-4 predictions (pre-registered T3)

Pending. U for the repaired encoders is computed when each step-4 encoder and its dynamics-data latents exist, and committed before that cell's planning output is opened.

## 7. Verdict so far

- **Strongest statement proved:** Proposition 3. In a two-part linear model with narrow dynamics data:
  - a richer encoder has expected excess pose error equal to σ₀² p times its uncovered held-out energy, if the fitter leaves uncovered weights at a random initialisation (gradient descent);
  - the excess is zero under ridge;
  - diverse dynamics data remove the excess for the rich encoder but not the blind encoder's coupling error;
  - with Proposition 4 and Corollary 5, narrow cost data can block that rescue in a way that depends on initialisation.
- **Matched against E3b:**
  - The direction matches (T1, T2 pass), but the effect is small.
  - The seed-0 swap matches the theory's central claim that the harm sits in the dynamics model.
- **Main paper or appendix: appendix.**
  - The mechanism is known (Kumar et al. 2022; covariate-shift regression).
  - Our model is linear with a hard null space, while the real latents have none.
  - Proposition 2 does not apply to AdamW with LayerNorm.
  - The measured quantity separates the cells by about 0.001–0.002 in absolute U.
  - At most one paragraph in the main text: "a linear model shows why, and when diverse dynamics should and should not rescue", pointing to the appendix.
  - Upgrading it would need step-4 predictions (T3) that come true.
