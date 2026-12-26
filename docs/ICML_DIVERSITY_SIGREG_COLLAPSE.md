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

---

## Decision (25 December 2026, the user): GO for one reduced kill test

- The old six cells, including λ = 0.36, are dropped.
- **Never claim** the mechanism or the qualitative K-dependence. H-JEPA App. L has both.
- The E1 swaps and second step-4 seeds stay on hold.
- If the verdict is FAIL or UNCLEAR, this direction stops.

## 2a. Verification (done before anything else)

Pilot logs (`runs/e2_enc_K8_s{0,1}/log.jsonl`, original loss, λ 0.09, N 128):

| Steps | E2 K8 seed 0 | E2 K8 seed 1 |
|---|---|---|
| 200–900 | pred 0.0076–0.0191, SIGReg 8.56–9.34 | pred 0.0056–0.0172, SIGReg 8.77–9.46 |
| 1000 | pred 0.089, SIGReg 6.23 | pred 0.156, SIGReg 6.76 |
| 1500 | pred 0.055, SIGReg 3.07 | pred 0.053, SIGReg 3.05 |
| 20000 | (healthy; last 1k P 0.057, S 1.71) | pred 0.055, SIGReg 1.55 |

- **Confirmed.** Steps 200–900 match the BatchNorm price for K = 8 collapse (8.82). This looks like collapse, then escape after about 900 steps.
- **E2 K64 never escapes.** pred falls steadily, from 0.0168 at step 500 to 0.0012 at 20k (seed 0) and from 0.0156 to 0.0011 (seed 1). The largest pred after step 500 is 0.013 and 0.014. SIGReg stays at 1.3–1.7 from step 1000 to the end.
- The pilot K8 runs have no checkpoints before 20k, so their within-layout share during steps 200–900 is inferred from losses only.

## 2b. Prior work for the new hypothesis (read before training)

The hypothesis: episodes per layout within a batch, not K alone, set the price of collapse; block batches make the layout-identity code expensive.

- **CRTR, Ziarko et al., NeurIPS 2025 (arXiv 2508.13113), read in full (HTML v2):**
  - Loss: InfoNCE, contrastive. Its sampler repeats each sampled trajectory R times per batch (Alg. 1, `np.repeat(traj_id[:batch_size // repetition_factor], …)`), so some negatives come from the same trajectory.
  - The motivation is ours in contrastive form: "the representations primarily encode the layout of the walls and not the temporal structure" (Sec. 4.1, Sokoban).
  - Not in the paper: any non-contrastive loss (SIGReg, VICReg, BYOL), collapse-then-escape, or the number of layouts per batch or in training as a variable.
- **Gulati & Nemenman, NeurIPS 2026 (arXiv 2606.07770), read in full (HTML v2):**
  - Loss: InfoNCE with within-trajectory negatives (WTN) against across-trajectory negatives. The failure is encoding a fixed, trajectory-level nuisance, i.e. trajectory identity.
  - Sec. 4 says: "our analysis is restricted to InfoNCE-style contrastive losses; whether the same restructuring helps non-contrastive predictive losses is an open question", and calls incorporating WTN into JEPA-style frameworks the "most direct next step".
  - Not in the paper: SIGReg or VICReg, batch composition for them, collapse-then-escape, or a threshold in N or K.
- **jackshuxu/wm-vit-sigreg (GitHub, 4 December 2026, a Stable World Models Challenge submission):**
  - It computes SIGReg separately per environment, with two environments (wall and maze), each weighted by its share of the batch. Batches stay mixed.
  - Its README states: "Computed over the mixed batch, the regularizer can be satisfied by the spread between environments … while one environment's agent collapses to a point; per-environment computation removes that option."
  - **This is the closest prior art for the within-group SIGReg fix.** It is a regularizer change, not block batches, and it has no K, N or price analysis and no collapse-then-escape result.
- **Liu et al. (arXiv 2607.26924), Temporally Centered SIGReg (LIBERO, multi-task LeWM):**
  - Raw LeWM puts more variance on task and trajectory identity. Their fix applies SIGReg to temporally centered residuals.
  - Not in the paper: batch composition, a K or N threshold, or escape dynamics.
- **De Melo Costa et al. (arXiv 2610.02344), Drive vs. Decay:** escape from the trivial fixed point of linearized EMA-JEPA (μ > 1). It has no group or environment structure and no batch composition.
- **sachin1705s/aq-mario:**
  - One level only.
  - It states that SIGReg's detection power scales with batch size.
  - A synthetic unit test says rank collapse "DOES ESCAPE, but only through the BN".
  - It reports no collapse-then-escape in training and has nothing on environment identity.
- **Searches**, on SIGReg or VICReg combined with batch composition, environments per batch, block or stratified batches, and collapse-then-escape: nothing else relevant found.

**Verdict: block-by-environment batches for a non-contrastive JEPA are not published. We do not stop.**
- Never claimed: the mechanism and the K-dependence (H-JEPA App. L); batch-wide SIGReg being satisfied by between-environment spread, and the per-environment SIGReg fix (wm-vit-sigreg README); within-trajectory or same-context negatives as a fix for contrastive losses (CRTR; Gulati & Nemenman).
- Open: the price as a function of episodes per layout in a batch; block batches as a fix for SIGReg; and the measured collapse-then-escape.

## 2c. Sampler and code (committed 6c64a31, 0f8ee9a)

- `Episodes.sample(…, layouts=G)` draws G layouts uniformly without replacement from those present, then N/G distinct episodes of each, uniformly without replacement. Start times are drawn as before.
- The default path is bit-identical: unit test `tests/test_block_sampler.py`, plus a 30-step CPU training run against HEAD in which all 100 tensors, the log and the config are equal.
- `train(layouts_per_batch, layout_subset, stop_at, ckpt_steps)`: all are off by default.
- Kill-test runner: `icml27/diversity/kill_test.py`. Follow-up: `icml27/diversity/kill_followup.py`. Prices: `icml27/diversity/sigreg_prices.py`.

## 2d. Prices (reproduced) and predictions, committed before training

**Collapse price S_c** (`reports/icml27/diversity/sigreg/prices.json`): BatchNorm-projector atoms, mean of two optimization seeds (seed spread ≤ 0.02).

| Batch rule | S_c | User's estimate |
|---|---|---|
| K64, N128, random | 1.49 | 1.51 |
| K64, N128, 32 layouts × 4 | 2.18 | 2.18 |
| K64, N128, 16 layouts × 8 | 4.46 | 4.43 |
| K64, N128, 8 layouts × 16 | 8.77 | 8.75 |
| K16, N128, random | 4.68 | |
| K16, N16, random | 0.97 | |
| K16, N8, random | 0.72 | |
| K8, N128, random | 8.84 | (8.82 earlier) |

All four of the user's estimates are reproduced.

**Healthy price shifts, from cached healthy latents (eval mode):**
- Block batches cost a healthy code according to how much layout content it carries:
  - e3b_enc_K64_s0 (1.2% between-layout variance): 1.61 random against 1.62 with 8 × 16.
  - e2_enc_K64_s0_tv3idm (44% between): 1.74 against 6.27.
- The collapsed pilot code e2_enc_K64_s0 goes from 2.15 to 16.4 under 8 × 16.
- Smaller N lowers the healthy price: e2_enc_K8_s0 gives 2.25 at N128, 1.18 at N16 and 1.13 at N8.

**Prediction rule:**
- m = λ(S_c − S_h) − (P_h − P_c), with λ = 0.09.
- Healthy if m > 0 under every S_h estimate, collapsed if m < 0 under every estimate.
- **This compares the total loss of the two solutions only. It is not a model of training dynamics.**
- References:
  - E2 healthy: e2_enc_K8 (P 0.055, S 1.72).
  - P_c: 0.0012.
  - E1 healthy: e1_home_conv_s0, which is K = 1 and the only E1 reference (P 0.0107, S 1.54).
- Close-call band: min |m| < 0.027, half of E2's healthy-minus-collapsed pred gap. A close E2 cell is moved now; a close E1 cell is labelled exploratory.

| Cell | Setting | S_c | S_h estimates | Margins | Prediction |
|---|---|---|---|---|---|
| 1 | E2 K64, N128, random (pilot runs) | 1.49 | 1.72 | −0.074 | collapsed (known reference, not a new prediction) |
| 2 | E2 K64, N128, 8 × 16, full pool | 8.77 | 1.73 / 6.25 | +0.58 / +0.17 | **healthy (decisive)** |
| 3 | E2 K16, N128, random | 4.68 | 1.72 / 2.25 | +0.21 / +0.17 | healthy |
| 4 | E2 K16, **N8** (moved from N16), random | 0.72 | 0.60 / 0.86 | −0.042 / −0.066 | collapsed |
| 5 | E1 K64, N128, random | 1.49 | 1.54 | −0.014 | collapsed, **exploratory** (close; K = 1 reference) |
| 6 | E1 K64, N128, 8 × 16 | 8.77 | 1.55 / 6.07 | +0.64 / +0.23 | healthy |

- **Changed before training:** cell 4 moved from N = 16 to N = 8. At N = 16 the additive-shift margin was −0.025, which is inside the band.
- Cell 4 still uses the same 16 layouts as cell 3.

**Disclosures:**
- Cells 3–4 use 16 of the 64 layouts, about 2,500 of the 10,000 episodes, so they have fewer total episodes than cells 1–2.
- Cell 4 at N = 8 sees 40,000 sequences in 5,000 steps, against 640,000 at N = 128.
- Cells 3–6 pause at 5,000 steps under the 20,000-step schedule, so the learning rate is still near its peak.
- The pilot K8 runs collapse before they escape. A correct price therefore need not mean the class is correct at 5,000 steps: cell 3's escape pressure, λ(S_c − S_h) ≈ 0.27, is less than half of K8's ≈ 0.64.
- Cell 1 has no early checkpoints.
- The layout subset is `default_rng(16000 + seed).choice(64, 16, replace=False)`.

## 2e. Runs, metrics and rules (frozen)

- **Training:**
  - Original loss (pred + 0.09 SIGReg, no time-variance term, no IDM), the 20,000-step cosine schedule, seeds 0 and 1, the existing K64 pools, no rendering.
  - Cell 2 runs to 20,000. Cells 3–6 pause at 5,000.
  - Checkpoints at 500, 1,000, 2,000 and 5,000, plus 20,000 for cell 2.
  - Cell 1 is the finished pilot runs e2_enc_K64_s{0,1}, measured at their final checkpoint.
- **Metrics,** per checkpoint (`kill_test.py`):
  - Held-out episodes: the 5% split, restricted to the run's layouts.
  - Variance split: within episode / between episodes of a layout / between layouts. The within-layout share is the sum of the first two.
  - Position R²: the pilot probe (ridge 1e-2 on raw latents), fit on every other held-out episode of each layout and scored on the rest. Minimum over the two coordinates.
  - pred, SIGReg and total training loss: mean of the logged rows over the last 500 steps.
- **Classes:**
  - collapsed: share < 0.05;
  - healthy: share ≥ 0.30 and R² ≥ 0.80;
  - otherwise partial. Partial counts as wrong.
- **Verdict** (`kill_test verdict`; the rule logic was checked on synthetic outcomes):
  - **PASS:** cell 2 healthy in both seeds at 20,000, and at least 3 of the 4 cell 3–4 runs correct at 5,000.
  - **FAIL:** cell 2 not healthy in seed 0 and not healthy in seed 1. This reading follows the user's earlier phrase "wrong in both seeds".
  - **UNCLEAR:** anything else.
  - E1 (cells 5–6) is reported separately and cannot rescue or sink the verdict. No extra cells, no tuning.
- **Collapse-then-escape:** reported descriptively from the 500, 1,000 and 2,000 checkpoints. It is not part of the verdict.
- **If FAIL or UNCLEAR:** this direction stops, and the outcome is reported plainly.

## 2f. Planning follow-up: comparisons frozen now, runs only if PASS (`kill_followup.py`)

All of this is exploratory: the validation goals are development data.

- **Encoders:**
  - Block-batch encoders: 8 layouts × 16 episodes, full K64 pool, original loss, 20,000 steps, seeds 0 and 1.
  - E2 uses the kill-test cell-2 runs.
  - E3b trains `kill_e3b_block_s{s}` on e3b_K64_s{s} with the same settings.
- **Downstream, the pilot way:**
  - D64: frozen-encoder dynamics on the K64 pool, 20,000 steps.
  - C64: temporal cost head on the K64 pool, with the pilot COST settings.
  - E64_D64_C64 is planned on the pilot validation goals: CEM 300/10/30, horizon 5, context 2, pilot CEM seed.
- **Comparison, per seed:** block minus pilot E64_D64_C64 for the same seed, paired on goals and unit-weighted. The 95% CI uses the step-4 bootstrap (units, then goals within units; 10,000 draws, rng 0).
- **Pilot references (already known):**

  | | Seed 0 | Seed 1 |
  |---|---|---|
  | E2 | 6/76 | 5/76 |
  | E3b | 81/96 | 82/96 |

- **Predictions:**
  - E2: block > pilot (difference > 0) in each seed.
  - E3b: block ≥ pilot − 10 points in each seed.
- **Afterwards, a plan only (not run):**
  - a sweep over K, N and layouts per batch;
  - a theorem on when collapse is the global optimum, kept separate from the training-dynamics claim;
  - VICReg;
  - a third environment;
  - the official LeWM code;
  - planning on unseen sealed layouts, against IDM, tv, time-axis SIGReg and within-episode batches;
  - hours per item, ending 14 January.

## 3. Kill test results (opened 25 December 2026 at 14:46 CST for cells 1–6 seed 0; cell 6 seed 1 at 15:09)

**Verdict: PASS.**
- Cell 2 is healthy in both seeds at 20,000 steps.
- All 4 cell 3–4 runs are correct at 5,000 steps.
- **Count of new predictions:** cells 2–6 give 10 runs, and **10 of 10 are correct.** That is 6 of 6 for E2 cells 2–4 and 4 of 4 for E1 cells 5–6, which stay labelled **exploratory.**
- Cell 1 was a known reference (the pilot runs), not a prediction, and is excluded from the count. *(The earlier "11 of 11" counted cell 1. That was wrong.)*

| Cell | Setting | Prediction | Seed 0 | Seed 1 | Logged pred / SIGReg / total | Collapse price |
|---|---|---|---|---|---|---|
| 1 | E2 K64 N128 random, pilot run at 20k (reference) | (collapsed) | collapsed: share 0.000, R² −0.06/−0.04 | collapsed: 0.000, −0.03/−0.04 | 0.0011/1.40/0.127; 0.0013/1.47/0.134 | 1.49 |
| 2 | E2 K64 N128, 8 × 16 blocks, at 20k | healthy | healthy: share 0.699, R² 0.994/0.996 | healthy: 0.698, 0.996/0.995 | 0.070/2.06/0.255; 0.065/1.99/0.244 | 8.77 |
| 3 | E2 K16 N128 random, at 5k | healthy | healthy: 0.525, 0.929/0.963 | healthy: 0.517, 0.931/0.934 | 0.030/1.81/0.193; 0.032/1.85/0.198 | 4.68 |
| 4 | E2 K16 **N8** random, at 5k | collapsed | collapsed: 0.000, −0.20/0.04 | collapsed: 0.000, −0.22/0.03 | 0.0024/0.74/0.069; 0.0024/0.73/0.068 | 0.72 |
| 5 | E1 K64 N128 random, at 5k (exploratory) | collapsed | collapsed: 0.000, 0.01/−0.04 | collapsed: 0.000, 0.08/0.07 | 0.0041/1.56/0.145; 0.0040/1.48/0.137 | 1.49 |
| 6 | E1 K64 N128, 8 × 16 blocks, at 5k (exploratory) | healthy | healthy: 0.818, 0.988/0.992 | healthy: 0.819, 0.987/0.981 | 0.020/1.73/0.175; 0.023/1.71/0.176 | 8.77 |

(Share: within-layout share. R²: position, x/y.)

- **The three-way variance split at the decisive checkpoint** (within episode / between episodes of a layout / between layouts):
  - cell 2: 0.46/0.24/0.30 (seed 0) and 0.47/0.23/0.30 (seed 1);
  - cell 3: 0.29/0.24/0.48 and 0.31/0.20/0.48;
  - cell 6: 0.70/0.12/0.18 and 0.71/0.11/0.18;
  - every collapsed run: 0.00/0.00/1.00.
- **Collapsed runs pay the computed price:** logged SIGReg against the price is 1.40–1.47 against 1.49 (cell 1), 0.73–0.74 against 0.72 (cell 4), and 1.48–1.56 against 1.49 (cell 5). Cell 3's collapsed phase reads 4.71–4.80 against 4.68.

**Collapse-then-escape (descriptive; step counts given):**
- **Cell 2 (blocks):** collapsed at step 500 in both seeds (share 0.003 and 0.002), healthy by step 1,000 (0.43 and 0.51).
- **Cell 3 (K16 random):** collapsed at steps 500, 1,000 and 2,000 (share 0.000; SIGReg about 4.7, at the price), healthy at step 5,000 in both seeds. The escape falls between steps 2,000 and 5,000.
- **Cell 6 (E1 blocks):** already healthy at step 500 (share 0.67 and 0.69), so no collapsed phase was seen at our checkpoints.
- **Never escaped within the steps run:**
  - cell 1 by 20,000 steps (pilot);
  - cell 4 by 5,000 steps;
  - cell 5 by 5,000 steps.
- **Mismatch, reported (cell 2's early collapsed phase):**
  - Its logged SIGReg window mean is about 11 (11.05 and 11.09), against a price of 8.77.
  - Most of the gap is the window: the 500-step mean covers steps 100–500 and includes the step-100 initialisation transient (14.5 and 13.9).
  - Over steps 300–500 it is 9.5–9.8 (seed 0) and 9.2–11.4 (seed 1), still 0.4–2.6 above the price.
  - Whether an unconverged code explains the rest is tested in `sigreg_mismatch.py`; results go in §3a.

**Not a theorem:** the prediction rule is a **two-solution comparison** of the exact layout code against one healthy encoder. It does not account for mixed encoders. What is proved and what is not is in `docs/ICML_DIVERSITY_SIGREG_THEORY.md`.

**Process:**
- Free RAM fell to 27–28% at 13:44, when the cell-5 seed-0 job started. I stopped it myself (exit 143; the runner has no RAM guard). The earlier note that the runner might have stopped it was wrong.
- It reran unchanged from step 0 after cell 2 finished.
- No setting changed.

### 3a. Cell-2 mismatch: tested (`sigreg_mismatch.py`, `reports/icml27/diversity/sigreg/mismatch_c2.json`)

Done at ckpt_500 of both cell-2 runs, on 8 × 16 block batches of training episodes with train-mode BatchNorm, 40 batches.

| | Seed 0 | Seed 1 |
|---|---|---|
| Actual code | 10.18 ± 0.08 | 10.12 ± 0.10 |
| Encoder output replaced by per-layout mean (exact layout code, model's own atoms and projector) | 10.16 ± 0.08 | 10.17 ± 0.10 |
| Same atoms and projector, re-optimised by the price procedure (3,000 steps): before → after | 10.10 → 9.04 | 10.27 → 9.05 |
| Price procedure from random atoms, 10,000 steps (convergence check of 8.77) | 8.80 ± 0.01 | 8.83 ± 0.01 |

- **Not residual state content:** removing all within-layout variation changes nothing (10.16 against 10.18).
- **Mostly an unconverged layout code:** re-optimising the same exact code lowers it by about 1.1, to 9.04–9.05. The step-500 code was not yet the price-optimal layout code.
- **A residual of about 0.25** remains between the re-optimised model code (9.05) and the random-initialisation optimum (8.80). This is consistent with a nearby, slightly worse basin. It is not tested further.
- **The 8.77 price is converged:** 10,000 steps give 8.80–8.83.
- **Summary of the "about 11" against 8.77:**
  - about 0.8 is the averaging window (the step-100 transient);
  - about 1.1 is unconverged atom geometry at step 500;
  - about 0.25 is unexplained (basin).

### 3b. Planning follow-up: all four runs (completed 25 December 2026; `kill_followup.json`, `kill_followup_pooled.json`)

Block-batch encoder (E3b trained with 8 × 16 blocks; E2 = kill-test cell 2), then frozen-encoder dynamics D64, temporal cost C64 and CEM planning on the pilot's validation goals.
- The E2 seed-1 chain was stopped once by the RAM guard during D64 (step 4,900) and resumed from its saved state. No setting changed.
- Successes are raw counts.
- **Per-seed CIs:** paired hierarchical bootstrap over layouts and goals within layouts (10,000 draws), in percentage points of the layout-mean success rate.
- **Two-seed mean:** the per-goal difference averaged over the two seeds (same goals), with the same bootstrap. With two seeds, seed uncertainty is shown by the per-seed spread and is not bootstrapped.

| Comparison | Seed 0 | Seed 1 | Two-seed mean | Frozen prediction |
|---|---|---|---|---|
| **E2 block − pilot E64_D64_C64** | 34 vs 6 /76; +36.5 [+20.8, +52.6] | 31 vs 5 /76; +35.4 [+17.7, +53.6] | +35.9 [+22.7, +49.5] | block > pilot: **holds** in both seeds |
| **E3b block − pilot E64_D64_C64** | 84 vs 81 /96; +3.1 [−8.3, +14.6] | 80 vs 82 /96; −2.1 [−13.5, +10.4] | +0.5 [−7.3, +8.3] | block ≥ pilot − 10: **holds** in both seeds |
| E2 block − pilot J8 (no prediction) | 34 vs 31; +1.0 [−20.8, +22.4] | 31 vs 19; +17.2 [+1.6, +33.3] | +9.1 [−4.4, +22.7] | — |
| E2 block − pilot E8_D8_C8 (no prediction) | 34 vs 18; +18.8 [−0.0, +38.5] | 31 vs 16; +20.3 [+6.2, +34.4] | +19.5 [+6.2, +33.1] | — |

- **E2:** block batches turn the collapsed 64-layout planner (6/76 and 5/76) into one at 31–34/76.
  - That is above E8_D8_C8: two-seed CI excludes 0, seed-0 CI touches 0.
  - It is not distinguishable from J8 (the pilot's best E2 cell): two-seed CI includes 0, seeds differ.
- **E3b:** block batches do not hurt; the difference is within ±8.3 (two-seed CI).
- The frozen rules use the point estimate (as committed in `kill_followup.py`); both hold. The J8 and E8_D8_C8 comparisons carry no prediction.

### 3c. Exploratory addition: E2 J64 with block batches (user request 25 December 2026; comparison committed before any output)

- **Recipe:** the J8 recipe exactly, through the same function (`pilot.evaluate`, via an `override` argument; the default path is unchanged).
  - Planner: the encoder run's own jointly trained predictor (`final.pt`) and the temporal cost fit with `pilot.COST` on the run's own K-layout data.
  - CEM 300 samples / 10 iterations / horizon 5, context 2, `CEM_SEED["e2"]`, the pilot's 76 validation goals (development goals).
- **Runs:** `kill_e2_c2_s{0,1}` (block encoder) with `kill_e2_c2_s{0,1}_C64` (already trained in the follow-up chain; same `pilot.COST` recipe as J8's `e2_cost_E8_C8`).
- **What differs from J8, by design only:**
  - block batches, 8 layouts × 16 episodes;
  - 64 training layouts instead of 8 (D64 for both encoder and cost head, as in J64).
  - Everything else in the config is identical: 20,000 steps, lr 3e-4, batch 128, the same seed, the same 9,500 / 500 episode split, cost head 18,000 steps, batch 4,096, τ 0.2, uniform pairs, linear target.
  - The block runs also saved intermediate checkpoints. This does not change training.
- **Comparison (`kill_followup.py compare_jblock` → `jblock_compare.json`):** Jblock64 − J8, per seed and as the two-seed mean, with the same hierarchical bootstrap as §3b. Context only: Jblock64 − pilot J64, and Jblock64 − block E64_D64_C64.
- **No prediction.** Exploratory.
- **Scheduling:** queued after the item 3 B16 reference and the E3b seed-2 build (`242_jblock64_s{0,1}`), so it fills the gap while item 3 predictions are prepared and does not delay items 1–3.

**Result (exploratory, development goals only, 76 per seed; S_unit mean %, hierarchical bootstrap 95% CI as §3b):**

| Comparison | Seed 0 | Seed 1 | Two-seed mean |
|---|---|---|---|
| **Jblock64 − J8** | 53.6 − 43.8 = +9.9 [−5.7, +26.6] | 45.3 − 26.0 = +19.3 [+1.6, +37.0] | **+14.6 [+2.3, +26.0]** |
| Jblock64 − J64 (context) | 53.6 − 14.1 = +39.6 | 45.3 − 6.2 = +39.1 | +39.3 [+26.3, +52.1] |
| Jblock64 − block E64_D64_C64 (context) | 53.6 − 44.8 = +8.9 | 45.3 − 43.2 = +2.1 | +5.5 [−7.3, +18.8] |

- Success counts: Jblock64 39 and 32 of 76; J8 31 and 19.
- **Exploratory, two seeds, development goals.** Not a confirmatory result; it was not predicted.
- The E3b J64-block plans (`243_jblock64_e3b_s{0,1}`) are an input to item F's recipe rule. They are not compared here.
