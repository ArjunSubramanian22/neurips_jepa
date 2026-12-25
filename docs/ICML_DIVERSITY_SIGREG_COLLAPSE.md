# SIGReg layout-identity collapse: formula check and prior work (exploratory; 25 December 2026)

**Status:** step 1 of the user's 25 December plan. Steps 1a (formula check) and 1b (prior work) are done.
- **Stopped before step 1c** (committing predictions) and step 2 (the kill test). The prior-work check found the qualitative K-dependence already published (H-JEPA, below). The user's instruction is "If the K-dependence or threshold is already published, stop and tell me."
- **No training run has been started for this direction.**

**Hypothesis (user, formed after the pilot):**
- SIGReg pooled over many layouts can be satisfied by layout identity alone, at near-zero prediction loss.
- The excess SIGReg of that solution is about 0.5·N/K. Collapse wins for K > K* ≈ 0.5·λ·N / (P_h − λ(S_h − 1.05)).
- Motivating facts: E2 K = 8 is healthy, E2 K = 64 collapsed, and E3b K = 64 is healthy.

Code: `icml27/diversity/sigreg_atoms.py`. Numbers: `reports/icml27/diversity/sigreg/atoms.json`.

## 1a. Formula check

**SIGReg as implemented** (vendored LeWM `SIGReg`):
- 1024 random unit directions per call; 17 knots tₖ on [0, 3].
- Weights wₖ: trapezoid × e^{−tₖ²/2}.
- The Epps–Pulley error |φ_N(t) − e^{−t²/2}|² is computed over the batch at each time step and multiplied by the batch size N, then averaged over projections and time.
- The model applies it to z.transpose(0, 1), shape (T, N, D), so the batch axis is the sample axis and time is the group axis.

**(i) Healthy reference.** For N iid N(0, I) points, E[SIGReg] = c with c = Σₖ wₖ(1 − e^{−tₖ²}) = **1.0525**, independent of N. Simulation: 1.050 ± 0.002. This is the "1.05" in the hypothesis.

**(ii) Exact result for iid atoms.** The encoder maps layout j to an atom a_j, with K atoms iid N(0, I). Each sample's layout is uniform and independent, as when episodes are drawn uniformly from a pool with equal episodes per layout. Then

  E[SIGReg] = c · (1 − 1/K + N/K), so the excess over healthy is c·(N − 1)/K ≈ 1.05·N/K.

- **Proof sketch.** Given the counts m_j, the ECF is Σ p_j e^{i t a_j·u} with p_j = m_j / N. Independent atoms give E|·−φ|² = (1 − φ²) Σ p_j². For a multinomial, E Σ m_j² = N(1 − 1/K) + N²/K. Multiply by N and sum over knots.
- **Simulation matches** for every (K, N) tested, with atoms redrawn each repetition. For example, K = 64, N = 128 gives 3.146 ± 0.019 against 3.141.
- The committed script draws one atom set per row, so its `iid_sim` scatters around the formula at small K (16.8 against 17.8 at K = 8).
- **So for random atoms the hypothesis's 0.5 factor is about 2.1× too small.**

**(iii) Optimized atoms** (atoms trained directly to minimize E[SIGReg]): the excess is ≈ 0.50·c·(N − 1)/K, about half the iid value.

| K, N = 128 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| E[SIGReg] | 9.47 | 5.26 | 3.14 | 2.06 | 1.55 | 1.29 |

- At N = 32: 2.99 / 2.05 / 1.55 / 1.31 / 1.17 / 1.12.
- **With optimal atoms the hypothesis's "≈ 0.5·N/K" is right to about 5% (0.53·N/K).** This is an upper bound on the true minimum, since it is found by gradient search, not proved.

**(iv) Atoms through the real projector.** The projector is MLP(192, 512, 192, BatchNorm1d), and the training-time SIGReg sees it in train mode.

| K, N = 128 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| E[SIGReg] | 8.82 | 4.70 | 2.56 | **1.51** | 1.00 | 0.80 |

- At N = 32: 2.39 / 1.47 / 1.01 / 0.79 / 0.68 / 0.64.
- **The real collapsed E2 K = 64 runs log 1.44 and 1.49** (last 1,000 steps, λ = 0.09, N = 128). This matches the BatchNorm projector (1.51), **not** the closed forms (2.06 optimized, 3.14 iid).
- **Reason:** per-batch BatchNorm standardization re-centres and re-scales every batch, so it removes part of the mismatch. Values can fall below c.
- **Consequence:** the cost of collapse must be computed through the BatchNorm projector. The closed form overstates it by about 2× at K = 64.

**(v) Sign of the threshold.**
- Collapse has the lower total loss when P_c + λ·S_c(K, N) < P_h + λ·S_h, with P_c ≈ 0.001 observed.
- With S_c = c + α·c(N − 1)/K this gives

  K* = α·λ·c·(N − 1) / (P_h − P_c + λ(S_h − c)).

- **The denominator has + λ(S_h − c), not − λ(S_h − 1.05).** A non-Gaussian healthy encoder also pays SIGReg, which makes collapse more attractive, not less.
- **The usable form** compares λ·S_c^BN(K, N) with P_h + λ·S_h directly. With BatchNorm, S_c is not of the form c + α·c·N/K: it drops below c at large K.

**(vi) What the collapsed code is.** Cached training latents, 2,000 episodes, every 5th frame:

| Run | Within episode | Between episodes of a layout | Between layouts |
|---|---|---|---|
| E2 K64 seed 0 | 0.0000 | 0.0000 | **1.0000** |
| E2 K64 seed 1 | 0.0000 | 0.0000 | **1.0000** |
| E2 K8 seed 0 (healthy) | 0.53 | 0.27 | 0.20 |
| E3b K64 seed 0 (healthy) | 0.68 | 0.31 | 0.012 |

- **The E2 collapse is exact layout identity.**
- The E3b K = 64 encoder has almost no layout-specific variance (1.2%). This agrees with the outside check the user cited.

**(vii) Post-hoc loss comparison at the pilot settings** (λ = 0.09, N = 128; last-1,000-step means from the logs):

| Encoder | P | S | Total |
|---|---|---|---|
| E2 K64, collapsed (observed) | 0.0012 | 1.44 / 1.49 | 0.130 / 0.135 |
| E2 K8, healthy | 0.057 / 0.052 | 1.71 / 1.73 | 0.210 / 0.208 |
| E2 K1, healthy | 0.21 | 2.41 | 0.43 |
| E3b K64, healthy | 0.016 / 0.015 | 1.16 / 1.17 | 0.120 / 0.121 |
| E3b K8, healthy | 0.013 / 0.014 | 1.11 / 1.15 | 0.113 / 0.118 |

Layout-identity collapse priced with the BatchNorm atoms (P_c ≈ 0.001):
- **E2 K64:** 0.137, lower than the healthy E2 encoders' 0.21. Collapse is predicted, and it is observed.
- **E2 K8:** 0.80, far above 0.21. Healthy is predicted and observed.
- **E3b K64:** 0.137, above the healthy 0.120. Healthy is predicted and observed, **but the margin is only 0.017**.

All three pilot facts fit "collapse when it is the lower-loss solution". This was found after the pilot, so it is not a test.
- **E2's healthy prediction loss is 4–15× higher than E3b's.** The ball's dynamics are harder to predict than the E3b shape's, and that is what makes collapse cheap in E2.
- **Caveat:** P_h and S_h are those of the encoders gradient descent found at λ = 0.09 and N = 128. They are not the best healthy solution, and they would change with λ and N.

**(viii) The six proposed kill-test cells, priced with the same model.** These are preliminary, **not committed as predictions**.
- Cell 1 (E2 K64, N128, λ0.09): collapse 0.137 against healthy about 0.21, so **collapse**.
- Cell 2 (E2 K16, N128, λ0.09): 0.42 against 0.21, so **healthy**.
- Cell 3 (E2 K16, N32, λ0.09): 0.132 against about 0.13. Healthy S_h at N = 32 is extrapolated, so this is **a close call**. The setting would need moving, for example to N = 16.
- Cell 4 (E2 K64, N128, λ0.36): collapse 0.545 against healthy 0.33–0.67, depending on how far S_h falls at the larger λ. **Undetermined.**
  - At K = 64 the BatchNorm collapse (1.51) already beats E2's healthy SIGReg (1.71). A larger λ favours collapse unless the healthy S_h drops below 1.51.
  - H-JEPA's SIGReg ladder reports that larger λ delays collapse but does not prevent it.
- Cell 5 (E3b K64, N128, λ0.01): 0.016 against about 0.027, so **collapse**.
- Cell 6 (E3b K8, N128, λ0.01): 0.089 against 0.027, so **healthy**.

## 1b. Prior work

**Read in full:**
- H-JEPA, 2610.06805: §1–6 and App. H–L verbatim, including L.3–L.7 and Table 12. App. A–F were not read, and the PDF was not readable (size limit).
- Sobal et al., 2211.10831: verbatim through A.2. The rest of the appendix is from a summary only.
- 2610.03137 (Strohm et al.), including App. H: verbatim.
- MotionJEPA, 2609.23881: verbatim through §10.
- LeWM, 2603.19312: verbatim, including §6 Limitations.

**Searches:** two extended web searches on the number of environments or layouts against collapse.

### H-JEPA (Zhang, Terver, Rabbat, LeCun, Balestriero, 2026), Appendix L: closest

What it already states:
- **Slow-feature (scene-identity) collapse:**
  - Definition 1: z is constant within each episode and is a function of the episode background.
  - Prop. 1 (L.3): it reaches zero prediction loss together with zero value for *any* regularizer of the marginal law, SIGReg included, when the background law is atomless.
- **The finite-scene version** (L.3, verbatim): "A corpus of finitely many scenes makes law(b) atomic and law(z) supported on at most that many points, which a normality test on far fewer embeddings per group cannot distinguish from μ0; the construction fails outright only in the point-mass limit of a single scene."
- L.4: "a background identical in every episode makes law(b) a point mass, so Proposition 1 fails and SIGReg alone excludes the collapse."
- **Scene diversity as the cause, qualitatively:**
  - §4.3: "diverse scenes pull the encoder's capacity toward scene identity."
  - L.2 measures between-episode variance share: 75% on DROID against 28% on Cube. Cube "escapes it because its scene barely varies".
- **Batch size:**
  - K.3: on target data the statistic sits at a floor (1.04 to 1.37 over n = 32 to 2048).
  - On collapsed data "it grows linearly in n". "Collapsed data" is not defined.
- **λ:** the SIGReg ladder (L.5, Table 12; λ from 9.8e-6 to 1.6e-4, 3 seeds) shows larger λ collapsing *later* (epochs 7 → 48) "to the same endpoint".
- **Loss comparison:**
  - L.5: "a collapsed encoder need not score above a healthy one".
  - L.4: "Among zero-loss solutions the theorem does not select; the implicit bias of training does."
- **Fix:** an inverse-dynamics term, since the barrier must act on the joint law across time.

What it does **not** state (checked verbatim):
- the expected SIGReg of a K-atom solution as a function of K and N, such as c(1 − 1/K + N/K) or the optimized ≈ 0.5·c·N/K;
- the role of the BatchNorm projector;
- a threshold K*(λ, N, P_h, S_h);
- any total-loss comparison of collapsed against healthy;
- any experiment that varies the number of scenes.

Its λ range and grouping differ from ours. Its ladder runs flatten (N·T, D), which adds a temporal barrier our (T, N, D) grouping lacks.

### Others

- **Sobal et al. 2022 (2211.10831):**
  - The fixed-noise trivial solution has zero VICReg loss.
  - **No dependence on the number of backgrounds** in the verbatim text, and no batch-size or weight analysis.
- **Strohm et al. 2026 (2610.03137):**
  - LeWM collapses on multi-object pushing (SLIM) through a lack of action sensitivity, not environment identity.
  - App. H: "The SIGReg weight does not cause the collapse" (λ = 0.03 / 0.09 / 0.27 all collapse, one seed).
  - **No count dependence.**
- **MotionJEPA (2609.23881):**
  - LeWM's batch-axis SIGReg lets slow or static features suppress moving objects, and "the collapse is not visible in the training loss".
  - **No count dependence.**
- **LeWM (2603.19312):**
  - §6: "low data diversity weakens SIGReg in simple, low-dimensional environments". This is the opposite direction to the hypothesis.
  - **No count dependence, no batch-size analysis.** The λ sweep is on Push-T only.
- **Searches:** found nothing linking the number of environments to collapse, and no SIGReg threshold.

### Verdict

- **Published (H-JEPA App. L):**
  - The qualitative K-dependence: one scene excludes collapse; finitely many scenes, seen with far fewer samples per batch than scenes, cannot be told from a Gaussian.
  - The mechanism.
  - Diverse scenes as the cause, compared across environments.
  - Linear growth in batch size on collapsed data.
  - That larger λ delays but does not prevent collapse.
- **Not found:**
  - the quantitative excess as a function of K and N;
  - the BatchNorm effect;
  - a threshold K* depending on λ, N and the healthy losses;
  - a controlled test that varies K, N and λ.
- **Novelty would be the quantitative threshold and its test, not the phenomenon.** Partial support (iv–vii) also exists: the BatchNorm price reproduces the collapsed run's logged SIGReg, and the post-hoc loss comparison fits all three pilot facts.
- **Risk:**
  - H-JEPA's ladder result (larger λ only delays collapse) conflicts with the hypothesis's cell-4 expectation (λ = 0.36 → healthy).
  - Our own pricing leaves cell 4 undetermined.

Stopped here pending the user's decision.
