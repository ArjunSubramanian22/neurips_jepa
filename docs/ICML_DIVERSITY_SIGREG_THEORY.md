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
