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
   - K = 1024 random collapses in both seeds.
   - The 32 × 4 block cell at K = 1024 is healthy in both seeds at every checkpoint to 5,000 steps.
   - B32, B48 and B256 are partial, not collapsed (B256 shares 0.05–0.06).
4. **λ sweep (S16–S19):**
   - λ from 0.03 to 0.27 does not rescue random batches (S16 and S17 collapsed).
   - Block batches are healthy at both λ values (S18 and S19).
5. **Equal-data control (item 1):** K16 at N = 8 stays collapsed through 640,000 sequences, so the collapse is not explained by fewer sequences seen.
6. **Collapse-then-escape and its order:** runs collapse early and some escape later. Higher pressure escapes earlier (Kendall τ_b 0.79 [0.61, 0.90]).
7. **Planning:** E2 follow-up (above); E3b B1024 planning on training and new backgrounds (exploratory, not run yet).

8. **Post-hoc K curve** (`figures/k_curve.pdf`; every seed at 5,000 steps; block runs marked separately).
   - In E2 the collapse is abrupt: share 0.52 at K = 16, 0.00002 at K = 32.
   - In E3b it is gradual over 16–256 backgrounds, roughly linear in log K, and R² drops sharply only between 256 and 1,024.

## Secondary: the price theory, with its failures

- **What it is:** a two-solution comparison, m = λ(S_c − S_h) − (P_h − P_c). It is not a model of training dynamics.
- **Sweep:** it passes its own bar (primary BA 0.92) but does not beat the EPL rule (1.00). EPL does as well.
- **Failures, listed:**
  - **S15:** predicted healthy; collapsed in both seeds at 5,000 steps (the post-hoc 20k extension is reported separately and cannot change this).
  - **Item 3:** on B32 and B48 the price rule said healthy and all 6 runs were partial, so 0/6 correct, the same as EPL. The price rule does not beat EPL and is **dropped as a headline claim**. On B256 both rules said collapsed; it was partial.
  - **S15 at 20,000 steps (post-hoc extension):** still collapsed in both seeds at 7,500, 10,000, 15,000 and 20,000 steps (share about 1e-5). The price rule's "healthy" call was not a slow escape.
  - **Cell-2 mismatch:** the price was 8.77 against an observed 10.1. Mostly unconverged layout code, about 0.25 unexplained.
- **The EPL cutoff did not transfer either:**
  - Fitted on E2, the cutoff 5.16 predicted collapse for B32 and B48. Neither collapsed; all 6 runs were partial.
  - B1024G32 (EPL 4.0, predicted collapsed) was healthy in both seeds at 5,000 steps. Whether it stays healthy at 20,000 steps comes from the B1024 planning runs: pending.
- **No rule is offered as "the practical rule".** EPL orders cells within E2, but its cutoff did not transfer to E3b.
  - Its 0.86 accuracy on the 14 item 3 runs is binary and counts partial as not healthy.
  - Scored three ways (partial is a miss), it is right on 4 of 14.

## Theory (appendix; heuristic model, not a claimed theorem)

- **Linear-Gaussian model** (`docs/ICML_DIVERSITY_SIGREG_THEORY.md`, Part 2):
  - SIGReg's pull out of the collapsed code depends on the batch only through r = Σn_g²/N.
  - Collapse is stable iff λκ(r − 1) ≤ q, and escape is linear in λ(r − 1).
  - Block batches fix r = N/G; with random batches r → 1 as K grows.
- **List its failures:** the λ cells, E3b block against random at equal r, and q fitted about 5–9× too large.
- **Measured collapse price:** S_c ∝ r across 24 cells (ratio 0.47–0.53 to c·r).

## Prior work and credit (must appear)

- **H-JEPA** (Zhang, Terver, Rabbat, LeCun, Balestriero, 2026; arXiv 2610.06805, App. L) for the mechanism and the qualitative dependence on the number of scenes. We never claim either.
- **jackshuxu/wm-vit-sigreg** (GitHub, December 2026) for per-environment SIGReg.
  - Also credited for the observation that batch-wide SIGReg can be satisfied by between-environment spread.
  - Item F arm f is our reimplementation, on our block sampler.
- LeWM (official model and loss, item 6) for the base model.
- **SADL** (arXiv 2611.21596, November 2026): collapse of LeWM's encoder output through a BatchNorm projector. Discussion: `docs/ICML_DIVERSITY_SADL_ASSESSMENT.md`.
  - Ours differs: it shows in Z, it is a context code, it is deterministic in K and G, and it has no Flash or BF16 trigger.
  - A partial role for BatchNorm is not ruled out.

## Planned or pending, not yet results

- Post-hoc sweep extension (S15, S12, S6, S3, S9 to 20,000 steps).
- Item F (fair baselines, sealed test): tuning, then review. Final runs not started.
- Items 4–6 (E1 replication, VICReg, official LeWM model and loss): not run.
