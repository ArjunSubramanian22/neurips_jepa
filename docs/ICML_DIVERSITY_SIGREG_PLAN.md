# SIGReg layout-identity direction: plan after the kill test PASS (written, NOT run)

Written 25 December 2026, after the reduced kill test returned PASS (`docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md` §3). Nothing below runs without the user's approval. Each item gets its own frozen protocol before it starts: hypotheses, metrics, seeds, exclusions and pass rules.

## What is and is not claimable

- **Never claimed:**
  - the mechanism, or the qualitative dependence on K (H-JEPA App. L);
  - that a batch-wide SIGReg is satisfied by between-environment spread, and per-environment SIGReg as a fix (wm-vit-sigreg README);
  - same-context or within-trajectory negatives for contrastive losses (CRTR; Gulati & Nemenman).
- **Candidate contributions:**
  1. The collapse price is set by episodes per layout in a batch, not by K alone. There is a quantitative price and a sign rule. In the kill test it predicted all 11 scored runs, and the logged SIGReg of the collapsed phases matches the computed price.
  2. Block batches (G layouts × N/G episodes) as a no-new-loss fix for a non-contrastive JEPA, plus its effect on planning.
  3. Collapse-then-escape, measured: E2 K16 escapes between 2k and 5k steps; block batches escape between 500 and 1k; K64 random never escapes.
- **Global optimum vs dynamics:** the price rule is a statement about the global optimum. Escape timing is a separate, empirical claim and stays separate in the paper.

## Items

Hours are wall-clock on this MacBook at 3 GPU slots, estimated from the kill-test logs (0.30 s/step at 3 concurrent jobs; 5k steps ≈ 25 min, 20k steps ≈ 1.7 h).

| # | Item | What | Primary pass rule (to be frozen) | Hours |
|---|---|---|---|---|
| A | **Sweep over K, N and layouts per batch** | E2, original loss, 2 seeds, 5k steps (pause rule as in the kill test). K ∈ {8, 16, 32, 64}; N ∈ {8, 32, 128}; G ∈ {random, 32, 16, 8, 4} where G ≤ K and N/G ≥ 1. About 30 cells × 2 seeds. Prices computed and predictions committed first. Checkpoints at 500, 1k, 2k and 5k for escape timing. | Price sign predicts the 5k class in ≥ 90% of runs. Close-call cells (\|m\| < 0.027) are moved or excluded before training. | Prices 2 + training 13 + metrics 1 = **16** |
| B | **Theorem** | (i) Closed form of the SIGReg expectation for an exact layout code: random batches E = c(1 − 1/K + N/K) (done, exact); block batches with G layouts × N/G each. (ii) The global-optimum statement: collapse is the global minimiser iff λ(S_c − S_h) < P_h − P_c, with S_c bounded below by the discrete-atom result. (iii) The BatchNorm-projector price as an upper bound on the optimised-atom price. **Kept separate from any training-dynamics claim.** | Proof checked numerically against `sigreg_atoms.py` and `sigreg_prices.py` to within MC error. | **14** |
| C | **VICReg** | Same pipeline with VICReg variance and covariance terms in place of SIGReg (weights from the VICReg defaults, no tuning on our metrics). Predicted: a per-dimension std hinge is satisfiable by K ≥ 2 well-separated atoms, so layout identity is cheap at every K and block batches help less. Cells: E2 K64 random / 8 × 16 / K16 random, 2 seeds, 5k. | Pre-registered sign of the block-batch effect. Either outcome is reported. | Price derivation 3 + runs 5 = **8** |
| D | **Third environment** | E3b is healthy at K64 (1.2% between-layout variance), so it cannot test collapse. Proposal: E1 (walls/doors, already has pools), which collapsed in cell 5 and was healthy in cell 6. Promote E1 from exploratory with a frozen protocol: K ∈ {16, 64}, random vs 8 × 16, 2 new seeds. A genuinely new third environment would need rendering and a new protocol (about 2 days); not proposed before Jan 14. | Same class rule and sign rule. | **6** |
| E | **Official LeWM code** | Rerun cell 1 vs cell 2 (random vs 8 × 16) with the official LeWM training code (arXiv 2603.19312) on our E2 pools, its own model and SIGReg, only the sampler changed. **Needs a download (the official repository; size and licence to check). Ask the user before cloning.** | Same direction as with our M1 in both seeds. | Port 6 + runs 5 = **11** |
| F | **Closed-loop planning on unseen sealed layouts** | E2 and E3b sealed interpolation layouts (327000+ / 347000+; never opened; collision check first). Arms, each with the same tuning budget on development layouts only: (1) block batches 8 × 16; (2) IDM (tv3idm repair); (3) time-variance (tv1); (4) time-axis SIGReg (H-JEPA placement); (5) within-episode/per-layout SIGReg (wm-vit-sigreg-style baseline); (6) original loss. Cell E64_D64_C64 per arm, 3 new seeds, CEM 300/10/30. Hierarchical bootstrap over seeds, layouts and goals. | Pre-registered: block ≥ best baseline − 5 points with CI over seeds and layouts; harm and remedy rules as in step 4. | Tuning budget 8 + training 18 + planning 8 = **34** |
| G | Encoder-only harm question (original program) | The E3b original-loss backup (`docs/ICML_DIVERSITY_E3B_ORIGINAL_PROTOCOL_DRAFT.md`), and E2 under block batches if F shows it is usable. | As drafted. | 12–16 (already estimated) |
| H | Paper | `paper/icml27_diversity/`: method, theorem, sweep, planning, limitations, all failures reported. | — | **24** |

Total, A–F + H: about 113 h of wall clock, plus G at 12–16 h.

## Schedule to January 14 (the machine runs overnight; writing overlaps runs)

| Dates | Runs (queue) | Desk work |
|---|---|---|
| Dec 25–26 | Planning follow-up (running), then A prices and A runs | Freeze A's protocol; start B |
| Dec 27–28 | A runs, then A readout | B proofs and the numerical check |
| Dec 29–30 | C (VICReg), D (E1 promoted) | Freeze F's protocol; tuning budgets |
| Dec 31–Jan 2 | F tuning on development layouts, then F training | E (after approval for the download) |
| Jan 3–5 | F training and planning; the sealed test opens once | Paper draft: method, theorem |
| Jan 6–8 | G (E3b backup) if approved | Paper: results, failures, limitations |
| Jan 9–12 | Reruns only for logged bugs (amendment rule) | Full draft, hostile review, fixes |
| Jan 13–14 | — | Final checks; the user submits |

## Risks

- The price rule may fail in the sweep's close or intermediate cells: partial classes, or a lower within-layout share at G = 4.
- Block batches change the gradient-noise structure, not only the SIGReg price. The sweep must hold N fixed while varying G to separate the two.
- Planning gains may not follow from a healthy encoder. E2's diverse planning was weak even in its repaired settings.
- E is the only item needing a download; F depends on sealed layouts staying unopened until the frozen protocol says so.
