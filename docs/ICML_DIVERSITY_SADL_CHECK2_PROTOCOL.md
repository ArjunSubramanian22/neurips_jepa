# SADL check 2: LayerNorm in place of BatchNorm (FROZEN 26 December 2026, before any check 1 or check 2 output)

**Approval.** The user approved this on 26 December 2026: "E2 K64 random and block G8, seeds 0 AND 1, 5,000 steps, after item 6 and before VICReg. Commit predictions first. If block is not healthy under LayerNorm, call it inconclusive and propose the no-normalization variant; do not run it."

**Question.** Is our random-batch collapse the BatchNorm effect SADL describes? SADL §3.1: with a BatchNorm projector, "adding the same vector c to every row of H leaves Z unchanged", so no loss computed from Z acts on H's shared component.

**Change.** In M1's projector and pred_proj, `nn.BatchNorm1d` is replaced by `nn.LayerNorm`. LayerNorm is the default of the official `module.MLP`.
- The code path is `WorldModel(norm="layer")` through `train.train(norm="layer")`, and `kill_test.measure` reads `config["norm"]`.
- Under LayerNorm, the shift c·W of the hidden pre-activation is no longer removed for every sample. Z then depends on H's shared component, and SIGReg on Z can act on it.

**Unchanged:** E2 with 64 layouts, the original loss, λ = 0.09, batch 128, AdamW 3e-4, the 20,000-step schedule paused at 5,000, and checkpoints at 500, 1,000, 2,000 and 5,000.

**Cells, seeds 0 and 1:**

| Cell | Batches | BatchNorm reference (M1) |
|---|---|---|
| LR | random | sweep S1: collapsed in both seeds at 5k |
| LB | block G = 8 | kill cell 2: healthy in both seeds |

The M1 BatchNorm reference for block G8 at 5,000 steps is kill cell 2's 5k checkpoint.

**Metrics:**
- Classes come from `kill_test.measure` and are unchanged: collapsed if share < 0.05; healthy if share ≥ 0.30 and R²min ≥ 0.80; partial otherwise.
- SADL's statistics are added for H and Z: f, erank and cos (`sadl_metrics.py`), plus H's within-layout share and an H position probe (`sadl_check1.measure`). They are descriptive.

**Predictions:**
- **P1, predicted:** LR is not healthy (partial or collapsed) in both seeds, and LB is healthy in both seeds. Batch composition then drives the effect without BatchNorm.
  - Reasons, fixed before any H measurement:
    - The collapse is visible in Z itself as a context code, not as a regular-looking Z.
    - Its SIGReg cost scales with the episodes per context in a batch, r (S_c/(c·r) = 0.47–0.53 in 24 cells).
    - It is deterministic in K and G rather than seed-random.
    - Our conv/fp32 setup has none of SADL's triggers (Flash SDPA, BF16).
- **P2:** LR is healthy in both seeds. The collapse would then need BatchNorm.
- **P3:** mixed, meaning the LR seeds disagree.
- **Inconclusive:** LB is not healthy in either seed. Normalisation would then change more than SADL's null space, and the test cannot separate the two. In that case we propose the no-normalisation variant and do not run it.
- Whether LR is strictly collapsed is reported separately. Partial is never called collapsed.

**Caveat, stated in advance:** LayerNorm is not neutral. It rescales each sample across features, which changes the geometry SIGReg sees. A change in outcome is therefore evidence that the normalisation matters, not a clean attribution to BatchNorm's batch statistics.

**Order and jobs:**
- `298_smoke_sadl2`: the smoke test also checks that the LayerNorm projector has no `running_mean`.
- `299_sadl2_{LR,LB}_s{0,1}`, then `299z_sadl2_score`.
- These are released after item 6's score and before item 5.
- Cost is about 4 × 25 min.
