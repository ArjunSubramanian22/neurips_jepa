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
