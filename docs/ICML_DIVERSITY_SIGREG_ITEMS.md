# SIGReg direction: approved items 1–6, one frozen protocol per item

Approved by the user on 25 December 2026, to start after the planning follow-up, in this order:
1. equal-data control;
2. sweep;
3. background test;
4. E1 replication;
5. VICReg;
6. official LeWM code.

Theorem work (item B) runs in parallel: `docs/ICML_DIVERSITY_SIGREG_THEORY.md`. Items F (sealed layouts, which stay unopened) and G (the encoder-harm question) are **on hold** until the user has read the planning result.

**Standing rules:**
- Every item's prices, predictions, metrics and pass rules are committed before its training starts.
- A failed prediction is reported and work continues. Nothing is tuned to rescue it.
- Close calls are kept, labelled before training, and reported separately.
- Free RAM stays above 30%; `ram_guard.py` enforces it, using fewer parallel jobs if needed.
- Stop conditions: a published-already result (searched again before item 2), an unclear licence or source for item 6, or a real error.

The class rule throughout is the kill test's:
- collapsed if within-layout share < 0.05;
- healthy if share ≥ 0.30 and min position R² ≥ 0.80;
- otherwise partial.

Metrics come from `kill_test.measure`: held-out episodes of the run's layouts, the pilot ridge probe, and logged pred, SIGReg and total loss.

---

## Item 1: equal-data control (FROZEN 25 December 2026, before training)

**Question:** is cell 4's collapse (E2 K16, N = 8) caused only by seeing fewer sequences than cell 3 (N = 128)?

**Run, cell 7 in `kill_test.py`:**
- E2 K16 with the same 16 layouts as cells 3–4 (`default_rng(16000 + seed)`), N = 8, random batches, original loss, λ = 0.09, seeds 0 and 1.
- 80,000 steps × 8 = **640,000 sequences**, the number cell 3 saw at 5,000 steps × 128.

**How the learning-rate schedule is matched: per sequence seen.**
- Cell 3 used a 500-step warmup and then a cosine over 20,000 steps of 128 sequences each.
- Cell 7 stretches both by 16×: warmup 8,000 steps, cosine over 320,000 steps, pause at 80,000.
- At every sequence count n, both cells use the same learning rate: lr(n) = 3e-4 · min(1, n/64,000) · ½(1 + cos(π n / 2,560,000)).
- At the pause both are at 0.854 × 3e-4.
- What differs: cell 7 takes 16× more optimizer steps on 16× smaller batches. Gradient noise per step is therefore higher; that is the point of the control, not a confound to remove.

**Checkpoints:** steps 8,000, 16,000, 32,000 and 80,000, the same sequence counts as cell 3's 500, 1,000, 2,000 and 5,000.

**Price, from `prices.json`, unchanged from cell 4:**
- S_c(K16, N8) = 0.72.
- Healthy estimates 0.60 and 0.86 give margins −0.042 and −0.066 (two-solution comparison).
- Not a close call.

**Prediction: collapsed at 80,000 steps in both seeds.**

**Scoring:**
- Correct per seed if the class at 80,000 is collapsed.
- The escape (if any) is reported with its step count.
- If either seed is healthy or partial, the prediction failed, and that is reported. It would mean cell 4's collapse at 5,000 steps was at least partly a data or step-count effect.

**Cost:** about 0.06 s/step at N = 8, so roughly 1.4 h per seed. Two seeds run in parallel.

### Item 1 result (25 December 2026; both runs verified done: 4/4 checkpoints each)

**Prediction correct in both seeds: collapsed at 80,000 steps.**

| Step (sequences) | Seed 0: class; within-layout share; min position R²; train pred / SIGReg | Seed 1 |
|---|---|---|
| 8,000 (64k) | collapsed; 2.7e-6; −0.21; 0.0028 / 0.71 | collapsed; 2.3e-6; −0.22; 0.0034 / 0.79 |
| 16,000 (128k) | collapsed; 8.6e-7; −0.23; 0.0015 / 0.76 | collapsed; 5.3e-7; −0.24; 0.0014 / 0.74 |
| 32,000 (256k) | collapsed; 2.0e-7; −0.23; 0.0010 / 0.70 | collapsed; 2.0e-7; −0.24; 0.0009 / 0.75 |
| 80,000 (640k) | **collapsed**; 8.7e-8; −0.23; 0.0008 / 0.69 | **collapsed**; 7.8e-8; −0.24; 0.0007 / 0.78 |

- **Never escapes by 80,000 steps** (640,000 sequences, the number at which cell 3 had escaped) in either seed. The within-layout share falls further with training.
- The train-mode SIGReg (0.69–0.79) sits at the collapse price S_c(K16, N8) = 0.72.
- **Reading:** cell 4's collapse is not explained by seeing fewer sequences. At an equal number of sequences and an equal learning rate per sequence, N = 8 stays collapsed while N = 128 (cell 3) escaped. This is consistent with the batch-size dependence of the price. It is not proof of the mechanism.

---

## Repeat prior-work search before item 2 (25 December 2026, 15:15–15:40 CST)

Searched for block-by-environment batches, K or N thresholds and collapse-then-escape in JEPAs. Read in full or nearly in full:
- **Kang et al. (arXiv 2609.37441), anisotropic representations.**
  - Finite-batch SIGReg for i.i.d. Gaussian slices only (App. B.2). It states "dependence among examples within a slice requires a different finite-sample calculation", and gives N ≥ 58 as a sufficient condition on the minimiser.
  - No clusters, K, G, batch composition or escape. App. F.2 onward was not read (tool truncation).
- **Das & Chaudhari (arXiv 2611.31216), LeJEPA features are not isotropic.**
  - The excess grows linearly in batch size b for rank-type deviations (Prop. B.1), and duplicated samples are covered in Remark B.2 (its two statements are internally inconsistent).
  - Collapses are blamed on step-size spikes, with no recovery reported.
  - No K, groups, environment identity or batch composition.
- **Tang et al. (arXiv 2612.39328), Beyond representation collapse:** none of these topics.
- **Searches also returned:** MotionJEPA (time-axis and flattened SIGReg variants; already known), Spectral-Target (a "lazy" SIGReg encoder that tracks the wrong ball) and NoGaussian (an inverse-dynamics alternative). None has block batches, a K or N threshold, or collapse-then-escape.
- **Result: still not published. Item 2 proceeds.**

---

## Item 2: sweep over K, N, G and λ (FROZEN 25 December 2026, before training)

Full predictions and rules: `reports/icml27/diversity/sigreg/sweep_predictions.json`. Runner: `icml27/diversity/sweep.py`. Prices: `sweep_prices.json` and `prices.json`.

**Runs:**
- E2, original loss, seeds 0 and 1, existing K64 pool (K < 64 uses layout subsets).
- 20,000-step schedule paused at 5,000.
- Checkpoints at 250, 500, 1,000, 2,000, 3,500 and 5,000.
- 19 new cells, 38 runs. The kill-test runs (cells 1–4) are used only to fit simple-rule thresholds and are not scored.

**Design: gradient noise is separated from price.**
- G at fixed N = 128.
- N at fixed G = 8 and at fixed G = 32.
- K at random N = 128.
- N at random K = 16.
- λ ∈ {0.03, 0.09, 0.27} at K64 N128, random and 8 × 16.

| Cell | K | N | G | λ | S_c | S_h estimates | Margins | Prediction | Close? | EPL |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | 64 | 128 | random | 0.09 | 1.49 | 1.72 / 2.25 | −0.074 / −0.122 | collapsed | | 2.31 |
| S2 | 64 | 128 | 64 | 0.09 | 1.01 | 1.71 / 1.37 | −0.117 / −0.086 | collapsed | | 2 |
| S3 | 64 | 128 | 32 | 0.09 | 2.18 | 1.70 / 2.07 | −0.010 / −0.044 | collapsed | **close** | 4 |
| S4 | 64 | 128 | 16 | 0.09 | 4.46 | 1.73 / 3.42 | +0.192 / +0.040 | healthy | | 8 |
| S5 | 64 | 128 | 4 | 0.09 | 16.65 | 1.80 / 11.89 | +1.283 / +0.374 | healthy | | 32 |
| S6 | 64 | 32 | 8 | 0.09 | 2.20 | 1.29 / 2.08 | +0.028 / −0.043 | collapsed | **close** | 4 |
| S7 | 64 | 64 | 8 | 0.09 | 4.38 | 1.45 / 3.44 | +0.210 / +0.031 | healthy | | 8 |
| S8 | 64 | 256 | 8 | 0.09 | 17.51 | 2.35 / 11.79 | +1.311 / +0.461 | healthy | | 32 |
| S9 | 64 | 64 | 32 | 0.09 | 1.09 | 1.44 / 1.38 | −0.085 / −0.080 | collapsed | | 2 |
| S10 | 64 | 256 | 32 | 0.09 | 4.35 | 2.27 / 3.43 | +0.133 / +0.030 | healthy | | 8 |
| S11 | 8 | 128 | random | 0.09 | 8.84 | 1.72 / 2.25 | +0.587 / +0.539 | healthy | | 16 |
| S12 | 32 | 128 | random | 0.09 | 2.55 | 1.72 / 2.25 | +0.021 / −0.026 | collapsed | **close** | 4.07 |
| S13 | 16 | 16 | random | 0.09 | 0.97 | 0.65 / 0.90 | −0.025 / −0.048 | collapsed | **close** | 1.55 |
| S14 | 16 | 32 | random | 0.09 | 1.46 | 0.83 / 1.04 | +0.003 / −0.016 | collapsed | **close** | 2.29 |
| S15 | 16 | 64 | random | 0.09 | 2.50 | 1.10 / 1.24 | +0.073 / +0.060 | healthy | | 4.07 |
| S16 | 64 | 128 | random | 0.03 | 1.49 | 1.72 / 2.25 | −0.061 / −0.076 | collapsed | | 2.31 |
| S17 | 64 | 128 | random | 0.27 | 1.49 | 1.72 / 2.25 | −0.115 / −0.258 | collapsed | | 2.31 |
| S18 | 64 | 128 | 8 | 0.03 | 8.77 | 1.73 / 6.25 | +0.157 / +0.022 | healthy | **close** | 16 |
| S19 | 64 | 128 | 8 | 0.27 | 8.77 | 1.73 / 6.25 | +1.845 / +0.625 | healthy | | 16 |

EPL = episodes per layout per batch.

- **Close calls (6):** S3, S6, S12, S13, S14, S18. They are kept and labelled now, and scored separately.
- **Primary runs:** 13 cells, 26 runs.
- **Simple rules,** with thresholds fitted only on the 8 kill-test runs:

  | Rule | Threshold | Fit balanced accuracy | Note |
  |---|---|---|---|
  | K | healthy if K ≤ 40 | 0.5 | No threshold separates the fit runs |
  | N | healthy if N ≥ 68 | 0.75 | |
  | N/K | healthy if N/K ≥ 1.25 | 0.75 | |
  | EPL | healthy if EPL ≥ 5.16 | 1.0 | |

- **Stated before training:** collapse prices track EPL closely (N/G = 2, 4, 8, 16, 32 gives S_c ≈ 1.0–1.1, 2.2, 4.4, 8.8, 16.6–17.5). **On the primary cells, the price rule and the EPL rule disagree only on S15** (K16, N64, random: price says healthy, EPL says collapsed). Among the close cells, they differ on S12 and S6 (via the healthy-side terms) and on S18 (EPL says healthy; the price is close).
  - The λ cells test what EPL ignores. The price rule predicts no class change from λ in either column. This is a weak test, since the healthy references are held at their λ = 0.09 values.
  - **The primary comparison may therefore end with "EPL does as well". If so, it is reported that way.**
- **Primary test:**
  - Balanced accuracy on the primary runs: the mean of recall on observed-healthy and observed-collapsed runs. Partial runs are reported separately and count as errors in raw accuracy.
  - The price rule passes if its BA ≥ 0.80.
  - The price rule beats a simple rule only if the paired-bootstrap 95% CI over cells of the BA difference excludes 0.
- **Escape order (scored separately):**
  - Predicted: a higher mean margin gives an earlier first-healthy checkpoint.
  - Scored by Kendall τ_b over all sweep runs, with a CI from a bootstrap over cells. The ordering is supported if the CI's lower bound is > 0.
- **Cost:**
  - about 38 runs × 25 min at 3 slots (N = 256 runs take about 2×, small-N runs much less);
  - plus 6 checkpoints × 38 runs of metrics at about 30 s each;
  - about 7–8 h of wall time in total.


**Item 2 result (scored as frozen at 5,000 steps; `sweep_score.json`).**
- 38 runs: 26 primary, 12 close calls, 0 partial.
- Balanced accuracy on primary runs:

| Rule | BA | Price − rule [95% CI] |
|---|---|---|
| Price | 0.92 | |
| EPL | 1.00 | −0.08 [−0.25, 0.00] |
| N | 0.60 | +0.32 [−0.06, +0.64] |
| N/K | 0.51 | +0.40 [+0.16, +0.64] |
| K | 0.49 | +0.43 [+0.25, +0.50] |

- The price rule passes its own bar (BA ≥ 0.80). It beats K and N/K, but not N or EPL. By the frozen test, **EPL does as well**; on point estimates EPL does better.
- **S15**, the only primary cell where the two rules disagree: price said healthy; both seeds were collapsed at 5,000 steps. **EPL beat the price rule on S15.** S15 is not called a success on any later evidence.
- Close calls: price BA 0.83, EPL 0.83. S6 seed 1 escaped at 5,000; both rules had said collapsed.
- Escape order: Kendall τ_b = 0.79 [0.61, 0.90]. Higher pressure → earlier escape; supported.

**Item 2 POST-HOC extension (user decision 26 December 2026; predictions committed before training: `sweep_ext_predictions.json`).**
- Resume S15, S12, S6, S3 and S9, both seeds, from their saved 5,000-step states to 20,000 steps on the original schedule. Each state is copied to a `_ext` run; the frozen runs are not written. Checkpoints 7,500 / 10,000 / 15,000 / 20,000.
- **Predictions:**
  - price rule: S15 ends healthy;
  - EPL rule: S15 stays collapsed;
  - S9 (control) stays collapsed under both rules;
  - S12, S6 and S3: both rules say collapsed (price close calls).
- **Post hoc.** It separates "not yet escaped" from "stays collapsed", and cannot change the sweep verdict above.

**Extension RESULT (26 December 2026; post hoc; `sweep_ext_score.json`, `sweep_ext_metrics.jsonl`).** All 10 runs verified done (4/4 checkpoints each).
- **S15:** collapsed at every checkpoint to 20,000 in both seeds (share ≤ 1e-5). The price rule (healthy) is wrong in both seeds; the EPL rule is right. S15 at 20k stays in the price failures.
- **S6:** escapes in both seeds. Seed 0 is healthy from 7,500 on; seed 1 was already healthy at 5,000. At 20,000: share 0.44 / 0.46, R²min 0.98 / 0.98. **Both rules predicted collapsed, so both are wrong on S6 in both seeds.** This is a new failure for the EPL cutoff as well as for the price rule.
- **S12, S3, S9:** collapsed at every checkpoint in both seeds, as both rules predicted.
- **Counts at 20,000:** price 6/10, EPL 8/10. Post hoc; the frozen 5,000-step sweep verdict is unchanged.
- **Reading:** "not yet escaped by 5,000" is real for S6, a block-batch cell (N 32, G 8, r = 4) that both rules called a close call. For the random-batch cells (S15, S12) and the other block cells (S3, S9), 5,000 steps already gave the 20,000-step class. Neither rule predicts the S6 escape.

---

## Item 3: background test, redesigned to separate the price rule from the EPL rule (DESIGN RULES, 25 December 2026, written before any item 3 training)

User decision (25 December 2026): before any prediction, or any training beyond the B16 reference, item 3 becomes the test that separates the two rules.
- **EPL rule:** one cutoff, 5.16, fitted on the E2 kill-test runs. It is frozen and never refitted for the primary test.
- **Price rule:** the cutoff moves with the healthy loss, so it should sit lower in E3b, where prediction loss is much smaller.

**Setup (unchanged):**
- E3b pools `e3b_K64_s{seed}` with K static backgrounds composited at load time (`backgrounds.py`): floor pixels only; agent, block and goal never covered.
- Backgrounds are crossed with shapes through a balanced assignment independent of shape. Total data is fixed at 10,000 episodes.
- Original loss, λ = 0.09, N = 128. 20,000-step schedule paused at 5,000; checkpoints at 500, 1,000, 2,000 and 5,000.
- Classes are computed with respect to background identity (`bg_test.py`), using the kill-test thresholds.

**Steps, in order:**
1. **B16 reference:** train `bg_e3b_B16_s{0,1}`; it carries no prediction. Its healthy reference values (P_h and S_h, over the last 500 logged steps before 5,000) are recorded first. If B16 is not healthy in both seeds, stop and tell the user.
2. **Collapse prices:** random batches at N = 128 for K ∈ {24, 32, 40, 48, 64, 96, 128, 256, 1024}, and 32 × 4 blocks at K = 1024 (`bg_prices.json`, `bg_prices_extra.json`), 2 optimisation seeds each, computed before B16 finishes.
3. **Cell choice:** uses only the prices and the B16 reference, with the margin, the S_h estimates and the close-call band (|m| < 0.027) as in the kill test. Required:
   - at least **two disagreement cells outside the close-call band** (price and EPL predict different classes);
   - at least **one cell where both rules say collapsed**.
   - If this is not possible, stop and tell the user before training.
   - Agreement cells where both rules say healthy may be added; they are reported but are not part of the primary test.
4. **Freeze** the cells, prices, margins and both rules' predictions in this file and in `bg_predictions.json`, commit, then train.

**Seeds:**
- Seeds 0 and 1 for every cell.
- Seed 2 for the disagreement cells. `e3b_K64_s2` is built by the existing pipeline (`pools.build("e3b", 2, 64)`) from `train_s2`, which `pools.splits` makes distinct from the sealed test shapes, the validation shapes and the development shapes. No sealed layout is opened.

**Primary test:**
- On the disagreement cells, which rule is right more often. Every run is listed with its observed class and both predictions.
- Partial runs count as wrong for both rules, and are listed.
- Uses the frozen E2 EPL cutoff of 5.16.

**Secondary results:**
- The best EPL cutoff fitted on the E3b runs, with its accuracy.
- The block cell (K = 1024, 32 × 4).
- Variance, and position R² with respect to background identity, for every run.
- Shape-identity split, as before.


**Item 3 FROZEN (26 December 2026, before any item 3 training beyond B16).** Full record: `reports/icml27/diversity/sigreg/bg_predictions.json`.

**B16 reference (step 1).** Healthy at every checkpoint in both seeds (5,000 steps: share 0.69 / 0.72, R² 0.93 / 0.90). Logged training steps 4,600–5,000:

| Seed | P_h | S_h |
|---|---|---|
| 0 | 0.0133 | 1.319 |
| 1 | 0.0132 | 1.265 |

P_c = 0.0012 (the E2 value, as in the kill test; no E3b collapsed reference exists). With P_c = 0, no prediction or close-call label changes. S_h is the B16 value for every K; how S_h moves with K is not estimated (a stated limitation).

**Candidates (N = 128, λ = 0.09; margin per B16 seed).**

| K | S_c | Margins | Close | Price | EPL | EPL rule |
|---|---|---|---|---|---|---|
| 24 | 3.27 | +0.163 / +0.168 | | healthy | 5.36 | healthy |
| **32** | 2.55 | +0.099 / +0.104 | | healthy | 4.07 | collapsed |
| 40 | 2.13 | +0.061 / +0.066 | | healthy | 3.33 | collapsed |
| **48** | 1.85 | +0.036 / +0.041 | | healthy | 2.86 | collapsed |
| 64 | 1.49 | +0.004 / +0.009 | close | healthy | 2.31 | collapsed |
| 96 | 1.15 | −0.027 / −0.022 | close | collapsed | 1.81 | collapsed |
| 128 | 1.00 | −0.041 / −0.036 | | collapsed | 1.58 | collapsed |
| **256** | 0.80 | −0.059 / −0.054 | | collapsed | 1.27 | collapsed |
| **1024** | 0.68 | −0.069 / −0.064 | | collapsed | 1.06 | collapsed |
| **1024, 32 × 4** | 2.37 | +0.082 / +0.087 | | healthy | 4.00 | collapsed |

**Cells chosen (rule met: two disagreement cells outside the band, plus a cell where both rules say collapsed):**
- **B32 and B48: disagreement cells (primary).** Price says healthy, EPL says collapsed. Seeds 0, 1 and 2.
- **B256: both rules say collapsed.** Seeds 0 and 1.
- **B1024: both rules say collapsed.** Seeds 0 and 1; random-batch partner of the block cell.
- **B1024G32: block cell (secondary).** The rules disagree here, but by the frozen design it is not in the primary test. Seeds 0 and 1.

**Primary test (frozen):**
- On the 6 disagreement runs (B32 and B48 × seeds 0–2), count the runs where each rule's prediction equals the class observed at 5,000 steps.
- Partial runs count as wrong for both rules.
- Every run is listed.
- The price rule **beats** the EPL rule only if its count is strictly greater. A tie or fewer means it does not.

**Stated in advance (user decision, 26 December 2026):** if the price rule does not beat the EPL rule on these cells, the price rule is dropped as a headline claim and EPL becomes the practical rule.

**Secondary:**
- the best EPL cutoff fitted on all item 3 runs, with its accuracy;
- the block cell;
- the both-collapsed cells (if any is not collapsed, both rules are wrong there, and that is reported);
- the background- and shape-identity splits and R² for every run.

No sealed layout is opened.




**Item 3 RESULT (scored exactly as frozen; `bg_score.json`; all 12 runs verified; class at 5,000 steps).**

| Cell | Seed | Class | Share | R²min | Price | EPL | Trajectory (500 / 1k / 2k / 5k) |
|---|---|---|---|---|---|---|---|
| B32 | 0 | partial | 0.504 | 0.737 | healthy ✗ | collapsed ✗ | H H H P |
| B32 | 1 | partial | 0.506 | 0.697 | healthy ✗ | collapsed ✗ | H H H P |
| B32 | 2 | partial | 0.507 | 0.651 | healthy ✗ | collapsed ✗ | P H H P |
| B48 | 0 | partial | 0.392 | 0.759 | healthy ✗ | collapsed ✗ | H P P P |
| B48 | 1 | partial | 0.377 | 0.7996 | healthy ✗ | collapsed ✗ | H P P P |
| B48 | 2 | partial | 0.388 | 0.717 | healthy ✗ | collapsed ✗ | P P P P |
| B256 | 0 | partial | 0.052 | 0.354 | collapsed ✗ | collapsed ✗ | P P P P |
| B256 | 1 | partial | 0.064 | 0.684 | collapsed ✗ | collapsed ✗ | P P P P |
| B1024 | 0 | collapsed | 0.008 | −3.14 | collapsed ✓ | collapsed ✓ | P P C C |
| B1024 | 1 | collapsed | 0.011 | −2.54 | collapsed ✓ | collapsed ✓ | P P C C |
| B1024G32 (block, secondary) | 0 | healthy | 0.593 | 0.920 | healthy ✓ | collapsed ✗ | H H H H |
| B1024G32 (block, secondary) | 1 | healthy | 0.607 | 0.915 | healthy ✓ | collapsed ✗ | H H H H |

- **Primary: price 0/6, EPL 0/6.** All 6 disagreement runs are partial. **The price rule does not beat EPL.** As stated in advance, it is **dropped as a headline claim**.
  - **Correction (user, 26 December 2026):** EPL is **not** called "the practical rule". Its frozen cutoff did not transfer (below). The advance statement that EPL would become the practical rule is kept above as written, and superseded here.
  - B48 seed 1 (R² 0.7996) is not reclassified; the 0.80 threshold is unchanged.
- **Both-collapsed cells:**
  - B1024 collapsed in both seeds; both rules right.
  - B256 was partial in both seeds, with shares of 0.052 and 0.064, just above the 0.05 cutoff. Both rules are wrong there.
- **The EPL cutoff did not transfer:**
  - B32 and B48 did not collapse;
  - the block cell B1024G32 (EPL 4.0) was healthy in both seeds at every checkpoint.
  - On all 14 item 3 runs (B16 included), the frozen cutoff 5.16 has accuracy 0.86. The best fitted cutoff (healthy if EPL ≥ 8.0) also has 0.86 (secondary; post hoc).
  - **This accuracy is binary:** it scores "healthy vs not healthy", so **partial counts as not healthy**. 8 of the 14 runs are partial (B32 ×3, B48 ×3, B256 ×2), and EPL predicted *collapsed* for all 8; those count as correct in the 0.86.
  - Scored three ways (predicted collapsed must be observed collapsed, predicted healthy must be observed healthy, partial is a miss for either), the frozen cutoff is right on 4 of 14 (B16 ×2, B1024 ×2).
- **Price rule on the secondary block cell:** right in both seeds. It is not part of the primary test.

**Item 3 POST-HOC probe analysis (analysis only, no training; no class is changed).** Output: `bg_probe.jsonl`; code: `bg_probe.py`.

**Question:** why did pooled linear position R² fall between 2,000 and 5,000 steps in B32 and B48, while the variance within backgrounds rose?

**Method:**
- Each run's held-out episodes, the same split as the metric.
- Probes are fit on even-indexed and tested on odd-indexed episodes; no episode is in both.
- The pooled probe reproduces bg_test's R² exactly.
- The per-background probe at K = 1024 is not interpretable (4–8 backgrounds, 2–3% of test frames), so only K ≤ 48 is read.

**Minimum R² over x and y:**

| Run | Pooled, 2k → 5k | Background mean removed | Per background | MLP |
|---|---|---|---|---|
| B32 s0 | 0.94 → 0.74 | 0.86 → 0.71 | 0.82 → 0.76 | 0.93 → 0.86 |
| B32 s1 | 0.89 → 0.70 | 0.81 → 0.68 | 0.80 → 0.79 | 0.94 → 0.82 |
| B32 s2 | 0.93 → 0.65 | 0.81 → 0.68 | 0.76 → 0.80 | 0.94 → 0.85 |
| B48 s0 | 0.90 → 0.76 | 0.73 → 0.62 | 0.69 → 0.73 | 0.94 → 0.80 |
| B48 s1 | 0.85 → 0.80 | 0.72 → 0.63 | 0.57 → 0.62 | 0.92 → 0.85 |
| B48 s2 | 0.88 → 0.72 | 0.72 → 0.62 | 0.78 → 0.76 | 0.94 → 0.75 |
| B16 s0 (reference) | 0.88 → 0.93 | 0.82 → 0.88 | 0.87 → 0.90 | 0.95 → 0.96 |
| B16 s1 (reference) | 0.95 → 0.90 | 0.90 → 0.86 | 0.95 → 0.93 | 0.97 → 0.96 |

**Variance split by background** (within episode / between episodes of a background / between backgrounds):
- B32: 0.17 / 0.17–0.22 / 0.61–0.66 at 2k, against 0.32–0.33 / 0.17–0.19 / 0.49–0.50 at 5k.
- B48: 0.10–0.11 / 0.15–0.17 / 0.73–0.75, against 0.18–0.21 / 0.18–0.20 / 0.61–0.62.
- Shape-identity variance stays at 0.02–0.03.

**Reading (post hoc):**
1. **The rise in within-background share is almost all within-episode (frame-to-frame) variance.**
   - It roughly doubles in every B32 and B48 run.
   - Between-episode variance within a background is flat, and shape variance is flat.
2. **The R² drop is not a background offset.**
   - Only 15–26% of the pooled probe's test error is between-background.
   - Removing each background's mean does not help: it is below pooled at every B32 and B48 checkpoint except one (B32 s2 at 5k, 0.68 against 0.65). This is partly noise, since the means come from about 5–8 fit episodes per background.
3. **Part of the drop is a background-dependent position map, in B32 only.**
   - At 5k the per-background linear probe beats pooled in all 3 B32 runs (+0.02, +0.09, +0.15).
   - In B48 it beats pooled in 1 of 3, with fewer episodes per background.
4. **Position information is still more available than the linear probe shows, but it also degrades.**
   - The MLP is above pooled at every checkpoint.
   - It still falls 0.07–0.19 from 2k to 5k, while B16 stays at 0.95 or above.
5. **Not tested:** what the new within-episode variance encodes; the pusher is one candidate. No class changes. All 6 disagreement runs stay partial under the frozen rule.

---

## B1024 planning on E3b (EXPLORATORY; user request 26 December 2026; committed before training)

Files: `icml27/diversity/b1024_plan.py`; `reports/icml27/diversity/sigreg/b1024plan/{goals.json, prediction.json}`.

- **Encoders:**
  - B1024 (random batches) and B1024G32 (32 backgrounds × 4 episodes), seeds 0 and 1.
  - Each resumes from item 3's saved 5,000-step state to 20,000 steps on the same schedule. The states are copied to `*_20k` runs; item 3's runs are untouched.
- **Joint recipe** (the item F rule chose joint):
  - planning uses the run's own predictor and a temporal cost head (`pilot.COST`) fit on the run's own data, `e3b_K64_s{seed}@bg1024`;
  - planner as in the pilot.
- **Goals:**
  - the 96 E3b pilot validation goals (development data; 16 shapes × 6);
  - each is planned twice: once on a **training background** (ids 0–1023, one per goal) and once on a **new background** never used in training (ids 1024–1119);
  - start and goal images share the background;
  - the same 96 (goal, background) pairs are used for every encoder and seed;
  - goals.json SHA-256 `e22c7276…`.
- **Prediction:** on training backgrounds, block is above random in seed 0 and in seed 1 (S_unit_mean, strict). It holds only if both seeds hold.
- **No prediction** for new backgrounds; reported.
- **Reported:** counts, S_unit_mean, block − random per seed and as a two-seed mean with hierarchical-bootstrap 95% CIs, and new − train for each encoder.
- **Hours:**
  - about 1.4 h per job, 4 jobs, about 5.6 job-hours;
  - about 2–2.5 h of wall time on 3 slots, longer if the RAM guard holds;
  - smoke test about 10 min.
- **Schedule:** after item F tuning.
- **Labeled exploratory.** No sealed data is used.

---

## Item 6: official LeWM model and loss (user decision 25 December 2026; files read, not run)

- **Decision:** NO install of stable-pretraining or stable-worldmodel. Use the official repository's model and loss files at the recorded commit inside our training loop, changing only the sampler. Call it **"official LeWM model and loss"**, never "official training code".
- **Source:**
  - github.com/lucas-maes/le-wm, MIT licence, commit `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` (22 May 2026).
  - Fetched through the GitHub API to `durable/untrusted/le-wm-8edfeb3/`: LICENSE, README, jepa.py, module.py, train.py, utils.py, eval.py, and three training configs (about 35 KB).
  - SHA-256: jepa.py `41bad7fd…`, module.py `0b258a9e…`.
- **Read:**
  - `module.py` is byte-identical to our vendored `icml27/diversity/lewm_module.py`, apart from its 3-line header.
  - `jepa.py` (JEPA class: encode, predict, rollout, cost) imports only torch and einops.
  - The loss lives in `train.py:lejepa_forward`: `pred_loss = (pred_emb - tgt_emb).pow(2).mean()`; `sigreg_loss = SIGReg(emb.transpose(0, 1))`; `loss = pred + 0.09 * sigreg`; with history 3, num_preds 1 and frameskip 5. It is copied verbatim as a function; train.py itself imports both packages and is not run.
- **Missing helpers, to reimplement and disclose:**
  - `stable_pretraining.backbone.utils.vit_hf(size="tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False)` → a HuggingFace `ViTModel`. The repo already has this reconstruction (`icml27/hard_lewm.py`; transformers 4.57.6, already installed), which loads the authors' released LeWM weights with `strict=True`. It is still to be checked line by line against the stable-pretraining source.
  - The image preprocessor (ImageNet normalisation, resize to 224).
  - LinearWarmupCosineAnnealingLR.
  - Config values to match: AdamW lr 5e-5, weight decay 1e-3, bf16, gradient clip 1.0, batch 128, projector and pred_proj MLP(192 → 2048 → 192) with BatchNorm1d, predictor depth 6, 16 heads, mlp 2048.
- **Protocol:** written and frozen before item 6 runs, after items 1–5.

**Item 6 helper check (25 December 2026; source read on GitHub, nothing installed).**
- The original is `stable_pretraining/backbone/utils.py:vit_hf` in galilai-group/stable-pretraining (MIT), read at its HEAD `616d38780c6c29ea5855543a42c56e34d2acbd71`. That is not necessarily the version LeWM pinned, which is a stated limitation.
- For `size="tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False` it builds `ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768, image_size=224, patch_size=14), add_pooling_layer=False, use_mask_token=False)`. It then sets `model.config.interpolate_pos_encoding = True`.
- Our reconstruction (`icml27/hard_lewm.py:setup`) passes the same config and constructor arguments, and also loads the authors' released weights with `strict=True`.
- **The one difference:** it does not set `config.interpolate_pos_encoding`. This has no effect through the official `jepa.py`, which calls `encoder(pixels, interpolate_pos_encoding=True)` explicitly. The item 6 code will still set it, to match.

## Post-hoc figure: within-context share and position R² against the number of contexts (26 December 2026; existing runs only)

**Files:**
- figure: `paper/icml27_diversity/figures/k_curve.{png,pdf}`;
- points: `reports/icml27/diversity/sigreg/k_curve_points.csv`;
- code: `icml27/diversity/fig_k_curve.py`.

**Data:** every seed at 5,000 steps, N = 128, λ = 0.09.
- **E2 (layouts):** random batches at K = 8, 16, 32, 64 (S11, kill cell 3, S12, S1). Block batches at K = 64 with G = 64, 32, 16, 8, 4 (S2, S3, S4, kill cell 2, S5).
- **E3b (backgrounds):** random batches at K = 16, 32, 48, 256, 1024. Block batches at K = 1024 with G = 32.
- Nothing new was trained or evaluated.

**Where the change is gradual and where it is abrupt.** This is post hoc, and the resolution is limited to the K values that were run.
- **E2 is abrupt.**
  - The within-layout share is 0.74 at K = 8 and 0.52 at K = 16. At K = 32 it is 0.00002, four orders of magnitude lower. No K between 16 and 32 was run, so the jump is located only to that interval.
  - Block batches at K = 64 show the same jump in G: G16 gives 0.51–0.54 and G32 gives 0.00003.
  - In both series the jump falls between EPL ≈ 8 (healthy) and EPL ≈ 4 (collapsed).
  - Position R² falls more gradually than the share: 0.89–0.97, then 0.93, then 0.27–0.41, then 0.01–0.03. At K = 32 the probe keeps some position information with almost no within-layout variance. A plausible reading, not tested, is that it is reading position from layout identity.
- **E3b is gradual over 16–256 backgrounds.**
  - The share is 0.69–0.72 at K = 16, 0.50–0.51 at 32, 0.38–0.39 at 48, 0.05–0.06 at 256 and 0.008–0.011 at 1,024. That is roughly linear in log K, with no jump at the sampled K.
  - R² is 0.90–0.93 at 16 and 0.65–0.80 at 32–48. At 256 the seeds disagree (0.35 and 0.68). At 1,024 R² is negative (−3.1 and −2.5).
  - The only abrupt step in E3b is in R² between 256 and 1,024, and only two K values bracket it.
- **Block batches in E3b at equal EPL:** B1024G32 (EPL 4) has a share of 0.59–0.61 and R² of 0.92. Random K = 32 (EPL ≈ 4.07) has a share of 0.50–0.51 and R² of 0.65–0.74. At the same EPL the block run is healthier, so EPL alone does not order the E3b runs. This is another way of seeing that the EPL cutoff did not transfer.

---

## Item 5: VICReg in place of SIGReg (FROZEN 26 December 2026, before any item 5 run; amendment V1 included)

**Question.** Does the random-batch loss of state information, and its prevention by block batches, appear when VICReg replaces SIGReg? If it does not, the paper's claim is limited to SIGReg.

**Loss** (`model.vicreg`, `reg_mode="vicreg"`):
- pred MSE + w · [variance hinge + ν · covariance].
- Variance hinge: mean_d relu(1 − sqrt(Var_batch z_d + 1e-4)).
- Covariance: Σ_{i≠j} Cov_batch(z)_{ij}² / D, with ν = 1/25. That is VICReg's default 25 : 1 ratio of variance to covariance (Bardes et al. 2022), normalised so that w = 1 is the default ratio.
- It is computed per frame over the batch, on the same tensor SIGReg used, then averaged over frames. The invariance term is the prediction loss.
- Everything else is M1 and our loop, as kill cells 1–2: E2, batch 128, AdamW 3e-4, the 20,000-step schedule paused at 5,000.

**Tuning (amendment V1, user instruction, before any run):**
- The weight w ∈ {0.25, 0.5, 1, 2, 4} is tuned on **E2 K = 8 random batches**, using kill_test's K = 8 subset, the same as sweep S11. Seed 0, class at 5,000 steps.
- K = 8 replaces the earlier K = 16 because S11 was healthy in both seeds with SIGReg. The tuning setting is therefore one where the regulariser is known to be able to work. It is development data.
- **Selection:** among healthy runs, the highest R²min; ties go to the weight closest to 1.
- **If no weight is healthy:** item 5 stops, reported as "inconclusive", and the main cells are **not run**. `302_vicreg_select` releases them only on SELECT_RUN_MAIN.
- Tuning budget: 5 weights × 1 seed. This is comparable to the cells block batching had in the sweep. No tuning happens on the main cells.

**Main cells** at the selected weight, seeds 0 and 1:
- VR: E2 K64 random batches;
- VB: E2 K64 block batches, G = 8.

**Prediction (one, both seeds): VR not healthy (partial or collapsed), and VB healthy.**
- `vicreg_test.score` sets `prediction_met` by exactly this rule.
- Whether VR is strictly collapsed is reported separately. Partial is never called collapsed.

**Change from the original plan** (`ICML_DIVERSITY_SIGREG_PLAN.md`, row C). That plan predicted that "a per-dimension std hinge is satisfiable by K ≥ 2 well-separated atoms, so layout identity is cheap at every K and block batches help less."
- **What it missed:** that argument considered only the variance hinge. The covariance term changes it.
  - A pure context code with n distinct contexts in a batch has covariance rank ≤ n − 1.
  - With unit variance in all D = 192 dimensions, the off-diagonal term is then at least ν(D/(n − 1) − 1) per unit weight.
- **The numbers:**

  | Batch | Distinct contexts n | Bound ν(D/(n − 1) − 1) |
  |---|---|---|
  | Random K64, N = 128 | about 55 | 0.10 |
  | Block G8 | 8 | 1.06 |
  | Random K8 | 8 | 1.06 |

  A healthy full-rank code costs 0.02 (rank-127 minimum) to 0.06 (Gaussian sample).
- **What follows:** a context code is cheap under random K64 batches and roughly 25× more expensive under G8. Under SIGReg, our measured price ratio between those two batch types is about 5×, from r ≈ 3 against 16.
- So we now predict that block batches help **at least as much** under VICReg as under SIGReg. We do **not** predict that they help less.
- This is a desk calculation, fixed before any VICReg run. Whether the low random-batch price leads to collapse at all is the uncertain part.

**Jobs:**
- `300_smoke_vicreg`, then `301_vicreg_tune_w{0.25,0.5,1,2,4}`;
- `302_vicreg_select`, which gates `303_vicreg_{VR,VB}_s{0,1}`;
- `304_vicreg_score`.
- About 9 runs × 25 min. They are released after SADL check 2.
