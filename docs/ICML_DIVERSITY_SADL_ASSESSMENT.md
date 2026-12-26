# Could our collapse be SADL's BatchNorm effect? (26 December 2026; desk work, no new run)

**Source:** SADL, arXiv 2611.21596v2 (Sun et al., v2 17 December 2026), read in the HTML version.
- Read verbatim: the abstract, §1–§3.2, and Appendix D.2–D.6 and E.1–E.3.
- **Not read verbatim:** §3.3–§5 and Appendices A–C and F–J. The HTML was truncated and the PDF did not decode. Anything below about those sections is marked unverified.
- Before the paper cites SADL, the rest must be read from the PDF.

## What SADL describes

- **What collapses:** the **encoder output H**. It becomes "dominated by a component shared by all inputs".
- **The mechanism** (§3.1, verbatim): with a BatchNorm projector, "adding the same vector c to every row of H leaves Z unchanged". So "neither the Demand Regularizer nor any loss computed from Z acts on the shared component of H".
- **The projector output Z looks regular.** Its effective rank is about 20, and "an apparently regular Z does not, on its own, certify that H retains sample variation".
- **Measure:** f_H, H's sample-variation share of its energy, uncentred. Collapsed means f_H < 0.05.
- **Trigger** (§D.2–D.3, Table 14): the Flash-SDPA backward in a ViT encoder, amplified by "shared four-task optimization, BF16, and a relatively large learning rate".
  - It is **seed-random at a fixed configuration**: 5 of 10 LeWM seeds collapse with Flash plus SIGReg, against 0 of 10 with the MATH backend.
- **No variation in the number of environments or in batch composition** appears in the parts I read. Neither does any statement that the collapsed H encodes task or scene identity.

## Comparison with our collapse

| | SADL | Ours (E2, E3b) |
|---|---|---|
| Where it shows | H. Z stays regular-looking | **Z itself**, the projector output that SIGReg, the predictor, the probes and the planner all use (`model.encode` returns Z). Within-context share about 1e-5, position R² about 0. |
| What remains | A component shared by all inputs, plus a concentrated spectrum | **A context code:** Z varies between layouts or backgrounds (between-context share about 1) and not within them. The measured collapse price follows the K-atom formula, S_c ∝ r, across 24 cells. |
| Control variable | Attention backend, precision, seed | **Number of contexts K and batch composition G**, at fixed data and code. Every seed of every non-close-call cell agrees (2/2). The only split cell is the close call S6. |
| Encoder and precision | ViT encoder, Flash SDPA, BF16 | Conv encoder with GroupNorm (no attention), fp32 on MPS. The only attention is in the predictor. |
| BatchNorm | Projector BatchNorm is the route | **Our projector and pred_proj also have BatchNorm1d**, as in LeWM. |

## Could it be the BatchNorm effect?

**Not as SADL describes it, but BatchNorm's role is not ruled out.**

**Existing evidence that separates the two:**
1. **Our loss of state information is in Z, not hidden behind it.** SADL's diagnostic point is that Z can look healthy while H has collapsed. Our runs fail on Z directly. They are a different observable, whatever H is doing.
2. **Ours is deterministic and graded; SADL's is seed-random.** In E2, 16 layouts are healthy and 32 collapsed in both seeds. Block G16 is healthy and G32 collapsed in both seeds. E3b is graded and monotone in K. SADL reports 5 of 10 seeds collapsing at one fixed configuration.
3. **The batch dependence follows a BatchNorm-free formula.** Without any BatchNorm, the SIGReg price of an exact context code is c · r, with r the size-biased number of episodes per context (theory Part 1, Proposition 1; Part 2, Proposition 4). That already predicts that more contexts with random batches make the code cheaper and that block batches make it expensive. SADL's shift-invariance argument has no K or G in it.
4. **SADL's trigger is absent:** no Flash SDPA in our encoder, no BF16, no multi-task optimiser.

**What the existing evidence does not exclude:**
- **BatchNorm's statistics depend on batch composition.** A block batch of G = 8 layouts normalises over 8 contexts and a random batch over about 55. So the block-batch effect could act partly through BatchNorm rather than only through SIGReg's statistic.
- **BatchNorm already changes the numbers.** The measured collapse price, with optimised atoms through the BatchNorm projector, is 0.47–0.53 × c · r in every cell, about half the BatchNorm-free value. BatchNorm makes the context code cheaper. Part 1 already found BatchNorm breaking its lower bound.
- **We have never measured H**, so we do not know whether our collapsed runs also show SADL's shared component (low f_H).

## Proposed checks (not run; for the user's decision)

**1. Analysis only, no training (about 15 min as a queue job).**
- **Checkpoints:** existing ones, collapsed against healthy. E2 kill cells 1 and 2; sweep S1 against S4; E3b B1024 against B1024G32 at 5,000 steps.
- **On the encoder output H:**
  - compute SADL's f_H, effective rank and mean inter-sample cosine;
  - compute our within/between-context shares;
  - fit a position probe.
- **Reading:**
  - If collapsed runs have high f_H and their H is a context code like Z, our collapse sits upstream of the projector and is not SADL's shared component.
  - If collapsed runs have f_H < 0.05, SADL's effect co-occurs, and check 2 becomes necessary.

**2. The smallest new run, if needed after check 1.**
- **Change:** replace BatchNorm1d with LayerNorm in the projector and pred_proj. Nothing else changes.
- **Cells:** E2 K64 random (collapses in every seed with BatchNorm) and E2 K64 block G8 (healthy in every seed).
- **Run:** seed 0, the 5,000-step paused schedule, kill-test metrics. That is 2 runs, about 1.2–1.5 job-hours.
- **Predictions, written before running:**
  - **SIGReg composition mechanism:** random still collapses and block stays healthy without BatchNorm.
  - **BatchNorm-driven:** random no longer collapses without BatchNorm.
  - **Mixed:** random becomes partial, or block loses its advantage.
- **Caveat:** LayerNorm is not neutral. It normalises each sample across features, which changes the scale SIGReg sees, so a change in the outcome is not a clean attribution to BatchNorm's batch statistics. A second variant with no normalisation would separate the two, at 2 more runs.
