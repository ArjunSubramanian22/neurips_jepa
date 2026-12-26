# SIGReg layout-identity price: what is proved, what is not (item B, work in progress)

Started 25 December 2026. This replaces the earlier wording "collapse is the global minimiser iff λ(S_c − S_h) < P_h − P_c". **That statement is not proved and is withdrawn.**

It compares two particular solutions, the exact layout code and one healthy encoder, and ignores mixed encoders that carry both layout and state. From here on it is called the **two-solution comparison**. The kill test used it as a prediction rule, nothing more.

## Setting

- The SIGReg statistic is the vendored LeWM one.
- For a batch of latents z_1..z_N (one time index), a unit projection u and knots t_k with weights w_k (trapezoid × e^{−t²/2} on 17 knots in [0, 3]):

  S_u = N · Σ_k w_k |φ̂_u(t_k) − g_k|², with φ̂_u(t) = (1/N) Σ_n e^{i t u·z_n} and g_k = e^{−t_k²/2}.

- SIGReg averages S_u over 1024 projections and over the T time indices.
- c := Σ_k w_k (1 − g_k²) = 1.05246.

## Proved (elementary; numerical checks in `reports/icml27/diversity/sigreg/`)

**Lemma 1 (exact expectation, i.i.d. batches).** If z_1..z_N are i.i.d. with projected characteristic function φ_u, then

E S_u = Σ_k w_k [ (1 − |φ_u(t_k)|²) + N |φ_u(t_k) − g_k|² ].

*Proof:* expand E|φ̂ − g|² = Var φ̂ + |Eφ̂ − g|², with Var φ̂ = (1 − |φ|²)/N. ∎

**Proposition 1 (layout codes with Gaussian atoms).** Let each layout v have an atom a_v ~ N(0, I) i.i.d., and let every frame of layout v map to a_v.
- **(a) Random batches**, N layouts drawn uniformly with replacement from K: E S = c (1 − 1/K + N/K).
- **(b) Block batches**, G of K layouts without replacement, N/G frames each: E S = (N/G) · c, for every K ≥ G.

*Proof of (b):* the batch's empirical characteristic function is the mean of G atoms drawn without replacement from K i.i.d. atoms. Averaged over the atoms, E|φ̂ − g|² = (1 − g²)/K + (1 − g²)(K − G)/(GK) = (1 − g²)/G. ∎

Numerical checks:
- (a) was checked earlier (`atoms.json`, iid_sim against iid_theory).
- (b), one draw of 64 atoms: 17.08 / 8.40 / 4.10 against 16.84 / 8.42 / 4.21 for G = 8 / 16 / 32. Single-draw deviations are expected; the formula holds in expectation over atoms.
- The collapsed pilot code e2_enc_K64_s0 has a cached-latent SIGReg of 16.40 under 8 × 16, close to (b)'s 16.84.

So **the number of episodes per layout in a batch, N/G, sets the price of an exact layout code; K drops out.** With random batches, the expected number of distinct layouts plays the role of G.

**Lemma 2 (a lower bound for any i.i.d. batch).** For N ≥ 2 and every distribution of z:

E S_u ≥ S_lb(N) := Σ_k w_k m_N(g_k), with m_N(g) = 1 − N g²/(N − 1) if g ≤ (N − 1)/N, else N(1 − g)².

*Proof:* by Lemma 1, minimise h(φ) = 1 − |φ|² + N|φ − g|² over the unit disk. The minimiser is real, at x* = Ng/(N − 1) if x* ≤ 1 and otherwise at the boundary x = 1. ∎

S_lb = 0.922 / 0.981 / 1.014 / 1.043 for N = 8 / 16 / 32 / 128.

**Proposition 2 (what Lemma 2 gives, conditionally).**
- Let H be any class of encoders, for example within-layout share ≥ ρ, and let P_H := inf_{f∈H} P(f).
- If an exact layout code C has L(C) = P(C) + λ S(C) < P_H + λ S_lb(N), then no encoder in H is a global minimiser.
- This holds when the batch statistic is computed on i.i.d. samples (see the caveat).
- It covers mixed encoders, because H can contain them.

*Proof:* L(f) ≥ P(f) + λ S_lb(N) ≥ P_H + λ S_lb(N) > L(C). ∎

**Proposition 3 (converse, unconditional).** If any encoder f has L(f) < L(C), then C is not a global minimiser. This follows from the definition. Measured healthy runs supply such an f, up to Monte Carlo error in the loss estimate.

## Not proved (open)

1. **P_H has no positive lower bound yet.** The loss leaves the scale of the state component free, and E2's dynamics are close to deterministic given the actions. So a state-carrying encoder could in principle make P arbitrarily small. Proposition 2 is therefore conditional. A useful bound needs either irreducible noise in the dynamics, or a variance floor that SIGReg itself forces on the state component. That second route is the next target.
2. **The caveat: BatchNorm breaks Lemma 2.**
   - The model's projector is MLP(192, 512, 192) with BatchNorm1d in train mode. Each output depends on the whole batch, so the samples are not i.i.d.
   - Numerically, the optimised BatchNorm-projector price for K16 N8 is **0.72, below S_lb(8) = 0.92.** The same holds for K16 N16: 0.97 against S_lb(16) = 0.98.
   - So the lower bound does not hold for the model as trained. Any theorem about the real model must handle batch-dependent normalisation, for example by conditioning on batch statistics, or with a bound for per-batch-standardised samples.
3. **Training dynamics** (collapse, then escape, and escape time) are a separate empirical claim. Nothing here addresses them.

## Next steps (while the runs go)

- A lower bound for batch-standardised samples, the BatchNorm case: Lemma 1 with φ̂ computed on standardised z.
- A variance floor: under SIGReg, latents with within-layout share ρ carry at least a fixed amount of within-layout variance per projection, turning Proposition 2 into an explicit inequality in ρ.
- An exact block-batch formula for optimised (not Gaussian) atoms, matching the price script's 8.77 at G = 8.

---

# Part 2 (26 December 2026): when is the collapsed code unstable, and how do episodes per context set the escape rate?

Desk work. Checks are post hoc on existing runs: `icml27/diversity/escape_theory.py` writes `reports/icml27/diversity/sigreg/escape_theory.json`. Nothing was trained. **Summary:** the model gets the form of the batch dependence right. It fails on λ, it cannot produce the E3b block result, and its fitted constant is not plausible as a physical quantity. It is a heuristic model with exact algebra, not a theory of the trained network.

## Model and assumptions

**A1, a linear mixed code.** Along any unit projection u, the latent of episode i at a fixed time index is

  z_i = √(1 − s) · a_{g(i)} + √s · e_i.

- a_g ~ N(0, 1) i.i.d. over contexts g: the context code.
- e_i ~ N(0, 1) i.i.d. over episodes and independent of the context: the state feature, at a time index with random starts.
- s ∈ [0, 1] is the state share of the variance.
- s = 0 is the exact layout (background) code of Part 1. s = 1 carries no context at all.

**A2.** The batch statistic is the vendored LeWM SIGReg, **without BatchNorm** (Part 1, open item 2, still applies).

**A3.** The prediction loss is linear in s: P(s) = q · s, with one constant q ≥ 0 per environment. q is the prediction cost per unit of state variance; context is free to predict because it is constant within an episode.

**A4.** Every projection has the same s (isotropy).

**A5.** The dynamics are gradient flow on the loss. Training actually uses AdamW, which this does not model.

Write r := Σ_g n_g² / N, the size-biased number of episodes per context in a batch: the expected number of batch-mates sharing your context, counting yourself.
- Block batches: r = N/G.
- Random batches over K contexts: E r = 1 + (N − 1)/K.

This is **not** the frozen EPL formula N / (K(1 − (1 − 1/K)^N)), which is the mean count over contexts present. For example, random K = 32 at N = 128 gives r = 4.97 against EPL 4.07. Both are monotone in K at fixed N.

## Results (exact under A1–A4)

**Proposition 4 (SIGReg along the mixing path).**

  E S(s) = Σ_k w_k [ 1 + (r − 1) e^{−s t_k²} − r e^{−t_k²} ].

It recovers Part 1 at both ends: c · r at s = 0 (Proposition 1, (a) and (b)) and c at s = 1 (Lemma 1).

*Proof:*
- E φ̂ = g, because z is marginally N(0, 1).
- E|φ̂|² = N⁻²[N + (Q − N) e^{−s t²} + (N² − Q) e^{−t²}] with Q = Σ n_g². Same-context pairs differ only through the state parts, with variance 2s; pairs from different contexts differ with variance 2.
- Multiply E|φ̂|² − g² by N, then sum with the weights.
- For random batches, take the expectation over the draw, E Q = N + N(N − 1)/K. ∎

Simulation check: 16 settings (r = 1, 4, 8, 16; s = 0, 0.05, 0.3, 1; 20,000 batches each). All agree within 3 standard errors.

**Corollary 1 (stability of the collapsed code, and partial solutions).**
- E S is convex and decreasing in s, with slope −(r − 1) κ at s = 0.
  - κ = Σ w_k t_k² = 2.432.
  - At s = 1 the slope is −(r − 1) κ₁, with κ₁ = Σ w_k t_k² e^{−t_k²} = 0.482.
- So L(s) = q s + λ E S(s) is convex, with a unique minimiser s*:
  - **s* = 0 (collapse is stable) iff λ (r − 1) κ ≤ q**, that is, r ≤ r_c = 1 + q / (λκ);
  - s* = 1 iff r ≥ 1 + q / (λκ₁);
  - otherwise s* is partial, the root of λ(r − 1) Σ w t² e^{−s t²} = q, and rises continuously with r.
- Since κ/κ₁ ≈ 5, the partial window spans a factor of about 5 in r − 1.

**Corollary 2 (escape rate).**
- Near s = 0, write the state weight as ε with s ∝ ε².
- Gradient flow gives ε(t) = ε₀ exp(2η [λκ(r − 1) − q] t).
- So the collapsed point escapes at a rate **linear in λ(r − 1) above threshold**. The escape time is about log(s₁/s₀) / (4η[λκ(r − 1) − q]).
- Episodes per context enter only through r − 1, and K enters only through r. **With random batches, more contexts mean r → 1: the pull out of collapse vanishes, whatever q > 0 is.** With block batches, r = N/G is fixed whatever K is.

## Against the measurements (post hoc)

| Check | Result |
|---|---|
| Escape order, frozen convention (38 sweep runs; never-healthy ranked last; bootstrap over cells) | Model predictor λ(r − 1): **τ_b = 0.75 [0.57, 0.86]**. Price pressure, same bootstrap: 0.79 [0.62, 0.90]. Paired difference CI [−0.15, +0.05]: no evidence either is better. |
| Timing only: the 17 runs that became healthy by 5,000 steps (9 cells) | λ(r − 1): τ_b = 0.76 [0.46, 0.95]. Price pressure: 0.85 [0.52, 1.00]. The direction is right; the CIs are wide. |
| E2, λ = 0.09, one fitted q = 0.74 (post hoc) | Classes right except S6 seed 1, which escaped at 5,000 with predicted s* = 0. S12 and S15 get predicted shares of 0.06 against an observed 0.00. The shares are under-predicted at r = 8 (0.33 against 0.46–0.59) and over-predicted at r ≥ 16 (0.88–1.0 against 0.67–0.77). The measured shares level off near 0.77, and the model has no term that keeps context variance. |
| **E2 λ cells, predicted with the same q (not fitted)** | **Fails.** S17 (λ = 0.27, random K = 64): predicted 0.24, observed 0.00. S18 (λ = 0.03, G8): predicted 0.16, observed 0.55. In the data the switch tracks r almost alone: r = 2.98 collapses at every λ and r = 16 is healthy at every λ. The model says λ and r − 1 trade one for one. **No single q fits all E2 runs: 13 collapsed–healthy pairs are misordered.** |
| E3b, one fitted q = 0.27 | Ordered right for the random cells. B256 is under-predicted (0 against 0.05–0.06) and B16 over-predicted (1.0 against 0.70). **The block cell is misordered:** B1024G32 (r = 4) has share 0.60 > B32 (r = 4.97) at 0.51, and no function of r alone can do that. |
| Size of q | **Not plausible as a physical constant.** A healthy E2 model has P_h ≈ 0.055 at a within-layout share of about 0.7, so its cost per unit state variance is about 0.08. The fit needs 0.74, about 9× more. The E2 dynamics are near-deterministic given actions (Part 1, open item 1). q is a fitted effective constant, not derived. If the BatchNorm projector halves the slope as it halves the price (row below), the fit becomes about 0.37, still about 5× too large. |
| Measured S_c against c · r (24 E2 cells, random and block, N = 8–256) | S_c (optimised atoms through the BatchNorm projector) is **proportional to r**: S_c / (c · r) lies between 0.47 and 0.53 in every cell. So r, not K or N separately, sets the collapse price, which supports r as the batch variable. But the constant is about **half** the Gaussian-atom value c (for example 1.49 against 3.14 at r = 2.98). Optimisation through the BatchNorm projector halves the price; this is unexplained and is the same gap as Part 1's open item (8.77 against 16.84 at G = 8). |

## What can be claimed, and what cannot

- **Can:** in a linear-Gaussian model of SIGReg, the only property of the batch that sets the pull out of the collapsed code is r, the size-biased number of episodes per context. The collapsed code is stable iff λκ(r − 1) ≤ q, the pull grows linearly in r − 1, and with random batches more environments drive r → 1. That is a derivation of why block batching works with no change to the loss: it holds r = N/G fixed as K grows.
- Its escape-order predictor does about as well as the price pressure: τ_b 0.75 against 0.79, CIs overlapping.
- **Cannot:**
  - a quantitative threshold, since q is fitted and not plausible as a physical constant;
  - the λ dependence, which the model gets wrong in both directions;
  - E2's abrupt switch against E3b's gradual one. The model's partial window is about 5× in r − 1; E3b's spans more than 15×. In E2 the abruptness may just be that no K between 16 and 32 was run;
  - the E3b block-versus-random ordering at equal r;
  - anything about BatchNorm (A2) or AdamW (A5).
- **Unrealistic assumptions to state in the paper:** A1 (Gaussian, independent context and state, linear mixing), A3 (a constant prediction cost per unit state variance), no BatchNorm, gradient flow. H-JEPA App. L has the mechanism and the qualitative dependence on the number of scenes; this adds only the batch-composition variable r and the local stability algebra.
