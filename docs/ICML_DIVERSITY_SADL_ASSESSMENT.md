# Could our collapse be SADL's BatchNorm effect? (26 December 2026; desk work, no new run)

**Source:** SADL, arXiv 2611.21596v2 (Sun et al., v2 17 December 2026).
- First read in the HTML version (abstract, §1–§3.2, App. D.2–D.6, E.1–E.3).
- **Then read in full from the PDF on 26 December 2026,** all 49 pages except the reference list (pp. 11–14). The PDF is 4,722,424 bytes, SHA-256 `c826dca93b8e17ffa5c4a12ad80ebf8b3c62afe256724e0481bd83a522dc721a`, kept locally and not committed. Text was extracted with pypdf.
- See "Full-PDF read: corrections and additions" at the end. **One claim below was too strong and is corrected there:** that Z "stays regular-looking".

## What SADL describes

- **What collapses:** the **encoder output H**. It becomes "dominated by a component shared by all inputs".
- **The mechanism** (§3.1, verbatim): with a BatchNorm projector, "adding the same vector c to every row of H leaves Z unchanged". So "neither the Demand Regularizer nor any loss computed from Z acts on the shared component of H".
- **The projector output Z looks more regular than H** (corrected after the full read, see the end). It is degraded "in milder form": effective rank about 20, f_Z ≈ 0.34. "An apparently regular Z does not, on its own, certify that H retains sample variation".
- **Measure:** f_H, H's sample-variation share of its energy, uncentred. Collapsed means f_H < 0.05.
- **Trigger** (§D.2–D.3, Table 14): the Flash-SDPA backward in a ViT encoder, amplified by "shared four-task optimization, BF16, and a relatively large learning rate".
  - It is **seed-random at a fixed configuration**: 5 of 10 LeWM seeds collapse with Flash plus SIGReg, against 0 of 10 with the MATH backend.
- **No variation in the number of environments or in batch composition** appears in the parts I read. Neither does any statement that the collapsed H encodes task or scene identity.

## Comparison with our collapse

| | SADL | Ours (E2, E3b) |
|---|---|---|
| Where it shows | H first. Z is degraded in milder form, and low-rank in severe runs (corrected) | **Z itself**, the projector output that SIGReg, the predictor, the probes and the planner all use (`model.encode` returns Z). Within-context share about 1e-5, position R² about 0. |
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

## Full-PDF read: corrections and additions (26 December 2026)

**Correction.**
- SADL's Z is not simply "regular-looking". §1 says Z "inherits the degradation in milder form (effective rank about 20)". Table 1 gives f_Z = .343–.355 for D-only LeWM against f_H = .033–.039.
- In severe runs Z is low-rank as well: Table 11, all-Flash encoder, erank(Z) 7.65 and 14.86.
- D.1: "Across 37 runs, the cross-run correlation between effective ranks of H and Z is .993". In all 13 severe low-rank runs "the earliest abnormal boundary is already in the visual encoder".
- So argument 1 above ("ours is in Z, not hidden behind it") does **not** by itself separate the two effects. SADL's collapse also reaches Z.
- **What still differs is the form.** Ours is a centred split of Z's sample variance: almost all of it lies between contexts and almost none within them. SADL's f is an uncentred ratio, sample variance against the shared mean. The two measure different things. A representation could fail one test and pass the other.

**Definitions** (now implemented in `icml27/diversity/sadl_metrics.py`):
- f_U = tr(Σ_U)/(d_U e_U), where e_U = ‖U‖²_F/(N d_U) is the uncentred mean energy (App. A.1, Table 6). Classes are collapsed if f_H < 0.05 and degraded if 0.05 ≤ f_H < 0.5, judged at the end of training (§4.1, D.4).
- erank = exp(−Σ p_i log p_i), with p_i the centred covariance eigenvalues over their trace (Roy & Vetterli; App. G).
- cos = mean off-diagonal sample cosine, uncentred (it is .999 at initialisation).
- H = h_cls for the ViT (D.1).

**Facts relevant to us:**
- **Even MATH-backend D-only LeWM is "degraded" in every seed** (Table 14: epoch-2 f_H .093–.220 in 10 of 10 seeds). At initialisation f_H ≈ .0001 (Table 1).
  - So low f_H is SADL's normal state for a LeWM ViT, not only its failure state.
  - Item 6, which uses the official ViT, may show low f_H in every cell whatever the sampler. That is disclosed in the item 6 protocol as an expectation, not a prediction.
- **Collapse (f_H < .05) needs Flash attention:** 5 of 10 seeds with SIGReg, and 10 of 10 with no Demand Regularizer (Table 14). SADL's setup is BF16, a constant lr of 5e-4, batch 256 per task, and 8-frame clips (Table 8). Ours is fp32, lr 3e-4 cosine, batch 128, and 4 frames.
- **Batch composition in SADL's joint training is per task.** Each of four workers trains on one task's local batch.
  - "Capacity statistics are computed from each task's local batch" (C.1).
  - "Centering, covariance … use FP32 within each task's local minibatch before shared-parameter gradients are averaged across tasks" (§3.4).
  - "Training uses within-task covariance" (App. G).
  - The paper does not state explicitly that SIGReg is also computed per worker. With one task per worker, it would be, so this is our reading and is unverified.
  - SADL never varies the number of tasks or environments per batch, and never uses batch composition as a variable. Nothing in the 49 pages anticipates our K or G effect.
- **SADL's own limitation** (§5): "The null-space argument of Section 3.1 is specific to BN projectors; projectors with other normalizations have different invariances, which we have not analyzed."
  - Check 2 (LayerNorm) tests exactly this case. It is still not a clean attribution to batch statistics, as the caveat above says.
- **VICReg-type regularisers in SADL:**
  - "VIC moments" (variance hinge, squared off-diagonal covariance and squared mean; App. G.1) is one of their Demand Regularizers on Z. D-only LeWM with it reaches 24.6% macro success, the same as SIGReg's 27.4% (Table 37).
  - VCReg applied to H also prevents their collapse at well-chosen weights (I.3, Table 45).
  - This bears on item 5, which uses VICReg on Z in place of SIGReg. SADL gives no evidence on batch composition for it.
- **A direct H-side regulariser works in SADL** at the right weight (I.3). So "regularise H" would be a natural reviewer suggestion for us too. We have not run it.

**Credit for the paper:**
- SADL is cited for the BatchNorm null-space mechanism, f_H, and the finding that a Z-side regulariser does not certify H.
- **We do not claim that our collapse is distinct from SADL's until checks 1 and 2 are scored.** Until then the paper states the separating evidence above, with the correction.

## Check 1 RESULT (26 December 2026; `reports/icml27/diversity/sadl/check1_summary.json`, 12/12 rows)

Existing checkpoints only; no training. H is the encoder output (GroupNorm conv encoder, before the BatchNorm projector).

| Pair | Batch | f_H | erank(H) | H within-context share | erank(Z) | Z within share | Z R²min |
|---|---|---|---|---|---|---|---|
| E2 kill, 20k | random (collapsed) | .962 / .973 | 50.4 / 49.1 | 1.1e-5 / 1.1e-5 | 58.4 / 58.3 | 3e-6 / 3e-6 | −.06 / −.04 |
| E2 kill, 20k | block G8 (healthy) | .848 / .955 | 20.4 / 21.5 | .42 / .42 | 44.8 / 45.2 | .70 / .70 | .99 / .99 |
| E2 sweep, 5k | S1 random (collapsed) | .962 / .961 | 47.8 / 46.4 | 5e-5 / 5e-5 | 56.8 / 56.1 | 2e-5 / 2e-5 | .03 / .01 |
| E2 sweep, 5k | S4 block G16 (healthy) | .906 / .919 | 26.5 / 25.3 | .41 / .37 | 39.9 / 38.4 | .54 / .51 | .99 / .99 |
| E3b B1024, 5k | random (collapsed) | .920 / .916 | 37.6 / 36.4 | .008 / .012 | 54.4 / 53.5 | .008 / .011 | −3.1 / −2.5 |
| E3b B1024, 5k | block G32 (healthy) | .962 / .963 | 23.0 / 25.9 | .48 / .50 | 44.7 / 45.2 | .59 / .61 | .92 / .92 |

(seed 0 / seed 1.)

**Reading, by the rule fixed above before the run:** collapsed runs have high f_H (.92–.97, SADL class "not degraded") and their H is already a context code (within-context share 1e-5 in E2, ~.01 in E3b). So **our collapse sits upstream of the projector and is not SADL's shared component.**
- In all three pairs the collapsed run has the **higher** effective rank in both H and Z. A code over 64 or 1,024 contexts is high-rank. So f_H and erank do not detect our failure, and our within-context share does not detect theirs. The two diagnostics measure different failures. This now holds as data, not only as a difference in form.
- **What check 1 does not settle:** BatchNorm sits downstream of H, but its batch statistics enter the gradient that reaches the encoder. So the block-batch effect could still act partly through BatchNorm. Check 2 (LayerNorm, approved and frozen) tests that. It runs as scheduled, after item 6.
- **Credit:** we may now state that our collapsed runs are not collapsed or degraded by SADL's criterion. We still cite SADL for the BatchNorm null-space mechanism and f_H.
