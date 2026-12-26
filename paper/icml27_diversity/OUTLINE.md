# Paper outline (framing set by the user, 26 December 2026)

Numbers below are from committed result files; "pending" or "not run" items are labelled. Nothing here is final.

## Headline

**Adding environments can collapse a JEPA world model; batch composition controls this; and block batching
prevents it with no change to the loss.**

## Support (main text)

1. **E2 (64 mazes):**
   - Random batches give layout-identity collapse.
   - 8 × 16 block batches give a healthy encoder (kill-test cell 2).
   - Planning (follow-up, development goals): block minus the pilot staged K64 is +35.9 [+22.7, +49.5].
   - Block minus J8 is +9.1 [−4.4, +22.7].
2. **E1** (kill-test cells 5–6, exploratory, one K = 1 reference): the same random-versus-block result.
3. **E3b with K static backgrounds (item 3):**
   - K = 1024 random collapses (seed 0; seed 1 pending).
   - The 32 × 4 block cell at K = 1024 stays healthy in both seeds at 5,000 steps.
   - B32 and B48 are partial, not collapsed.
   - B256: pending.
4. **λ sweep (S16–S19):**
   - λ from 0.03 to 0.27 does not rescue random batches (S16 and S17 collapsed).
   - Block batches are healthy at both λ values (S18 and S19).
5. **Equal-data control (item 1):** K16 at N = 8 stays collapsed through 640,000 sequences, so the collapse is not explained by fewer sequences seen.
6. **Collapse-then-escape and its order:** runs collapse early and some escape later. Higher pressure escapes earlier (Kendall τ_b 0.79 [0.61, 0.90]).
7. **Planning:** E2 follow-up (above); E3b B1024 planning on training and new backgrounds (exploratory, not run yet).

## Secondary: the price theory, with its failures

- **What it is:** a two-solution comparison, m = λ(S_c − S_h) − (P_h − P_c). It is not a model of training dynamics.
- **Sweep:** it passes its own bar (primary BA 0.92) but does not beat the EPL rule (1.00). EPL does as well.
- **Failures, listed:**
  - **S15:** predicted healthy; collapsed in both seeds at 5,000 steps (the post-hoc 20k extension is reported separately and cannot change this).
  - **Item 3:** on B32 and B48 the price rule said healthy and all 6 runs were partial, so 0/6 correct. The price rule does not beat EPL and is **dropped as a headline claim**.
  - **Cell-2 mismatch:** the price was 8.77 against an observed 10.1. Mostly unconverged layout code, about 0.25 unexplained.
- **The EPL cutoff did not transfer either:**
  - Fitted on E2, the cutoff 5.16 predicted collapse for B32 and B48. Neither collapsed; all 6 runs were partial.
  - B1024G32 (EPL 4.0, predicted collapsed) was healthy in both seeds at 5,000 steps. Whether it stays healthy at 20,000 steps comes from the B1024 planning runs: pending.
- **Practical rule:** EPL, with the caveat that its cutoff is environment-specific.

## Prior work and credit (must appear)

- **H-JEPA** (Zhang, Terver, Rabbat, LeCun, Balestriero, 2026; arXiv 2610.06805, App. L) for the mechanism and the qualitative dependence on the number of scenes. We never claim either.
- **jackshuxu/wm-vit-sigreg** (GitHub, December 2026) for per-environment SIGReg.
  - It credits the observation that batch-wide SIGReg can be satisfied by between-environment spread.
  - Item F arm f is our reimplementation, on our block sampler.
- LeWM (official model and loss, item 6) for the base model.

## Planned or pending, not yet results

- Item 3: B256 (both seeds) and B1024 seed 1. Final score with every run listed.
- Item 3 post-hoc probe analysis: why R² fell from 2,000 to 5,000 steps in B32 and B48 (no class changes).
- Post-hoc sweep extension (S15, S12, S6, S3, S9 to 20,000 steps).
- Item F (fair baselines, sealed test): tuning, then review. Final runs not started.
- Items 4–6 (E1 replication, VICReg, official LeWM model and loss): not run.
