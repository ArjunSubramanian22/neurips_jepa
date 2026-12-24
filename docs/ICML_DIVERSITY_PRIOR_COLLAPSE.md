# Prior work: layout-identity collapse in JEPA world models (step 1, novelty first)

Checked 24 December 2026, before any collapse-track run. The verdict, per the user's rule "if our claim is taken, stop and tell me", is **taken in substance**. The collapse track was halted (`065_x_e2_longenc_K64_s0` moved to `queue/deferred/`) and the user was told.

## Our hypothesis

With many layouts, differences between layouts satisfy the anti-collapse regularizer. The encoder can therefore encode static layout identity and drop the moving state.

Observed in the pilot (exploratory; E2, K = 64):
- Within-episode share of latent variance: 3e-5.
- Prediction loss: 1e-4.
- On a single layout, total latent variance is 7e-4 (K = 1: 171).

## What is already known

1. **Sobal et al. 2022**, "Joint Embedding Predictive Architectures Focus on Slow Features", arXiv 2211.10831, §2–§3. Read verbatim through Appendix A.2.
   - Setting: a moving dot with background noise that is fixed within a sequence but changes between sequences.
   - Result: VICReg and SimCLR JEPAs "focus on background noise and ignore the dot".
   - Mechanism (§2.1): "When the slowest features in the input belong to fixed background noise, the representation will only contain the noise." The variance and covariance terms are satisfied because "the noise variables are independent across episodes". The trivial solution has total loss 0.
   - Remedies:
     - Inverse dynamics was tested, but it "only learns representations that capture the agent".
     - The authors propose, without testing, "an additional constraint that prevents the representations from being constant across time".
   - **This is our mechanism.** Their static content is resampled every sequence; ours is drawn from K reused layouts. That difference matters only for the dose–response in K.
2. **PLDM**, Sobal et al. 2025, arXiv 2502.14819. Main text read verbatim; appendices summary-only. The local code at `/Users/Arjun/icml27_durable/upstream/PLDM` was also read.
   - The objective adds a variance-across-time term (`std_coeff_t`; per sample, the standard deviation over time) to the batch VICReg terms. It also adds a temporal smoothness term and an inverse-dynamics term.
   - Their diverse-maze config (`pldm/configs/diverse_maze/icml/small_diverse_5maps.yaml`) sets `std_coeff_t` 2.92, `sim_coeff_t` 0.10 and IDM coefficient 5.40. Its `std_coeff` (35.0) and `cov_coeff` (11.9) are applied at the first time step only.
   - Appendix D.1.1, per the summary, motivates the variance term by citing Sobal et al. 2022: it should "capture information that changes, as opposed to information that stays fixed".
   - Ablation, Appendix D.1.2 (summary only, not verbatim):

     | Variant | Diverse maze, 5 layouts |
     |---|---|
     | Full objective | 98.7 ± 2.8 |
     | Variance coefficient 0 | 11.4 ± 6.5 |
     | Covariance coefficient 0 | 7.8 ± 4.1 |
     | IDM 0 | 75.5 ± 8.2 |

   - **So PLDM's loss already contains, and ablates, the fix.**
3. **LeJEPA / SIGReg** (2511.08544) and **LeWM** (2603.19312). Read verbatim through §3 and §4.3 respectively; the rest summary-only.
   - SIGReg is applied per time step across the batch: in LeWM, `SIGReg(emb.transpose(0, 1))`.
   - Neither paper discusses static or slow-feature shortcuts, or diversity-driven partial collapse.
   - LeWM's only diversity remark concerns the opposite case: low-diversity data that cannot fill the isotropic Gaussian.
4. **AdaJEPA** (2606.32026) and **JEPA-TTT** (2610.00722). Read partly.
   - Both freeze the encoder at test time, and neither discusses static-feature collapse.
   - AdaJEPA does report layout-shift failure, which it attributes to the representation.

## What is still new (narrow)

- SIGReg alone, the LeWM recipe, reintroduces the failure that PLDM's extra terms prevent once the training data spans many layouts.
- In the pilot there is a dose–response in the number of layouts: K = 1 is healthy, K = 8 partial, K = 64 total.
- The collapse is invisible to the usual checks: overall latent std stays ≈ 1 and the loss looks excellent.

This is a corollary of Sobal et al. 2022 applied to a 2026 recipe. It could support a short negative-results or workshop paper, not an ICML main-track claim. A reviewer would say: "known since 2022; PLDM's loss fixes it; you show LeWM lacks PLDM's terms."

## Must re-verify before any citation

- PLDM's Appendix D.1.2 table: VERIFIED from the PDF (arXiv 2502.14819v4, p. 20) on 24 Dec. The rows match the summary exactly: full objective 98.0/98.7; α = 0: 13.4/11.4; β = 0: 29.2/7.8; δ = 0: 71.0/95.6; ω = 0: 98.0/75.5 (Two-Rooms / Diverse Maze with 5 maps). Note (D.1.4): PLDM's Diverse PointMaze encoder is spatial (16×26×26) and appends velocity planes; it is a different architecture from ours.
- LeJEPA §4 onward.
- LeWM §4.3 onward.
- A keyword search of arXiv and OpenReview; the fetch agent had no search engine.
