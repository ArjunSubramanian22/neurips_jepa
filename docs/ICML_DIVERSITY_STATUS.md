# Diversity program status

This file is the resume point after any interruption. Update it at every decision.

## Current stage

### Latest (24 December 2026, 13:40 CST): resume here

**Pilot (frozen).**
- Replicate 0 is complete for E2 and E3b. Replicate 1 is running in the queue (jobs 061_*), with the last cells expected around 16:30.
- G1 has not been applied yet. When all 24 replicate-1 jsonl files exist, run `python3.13 -m icml27.diversity.pilot_analysis --forecast-hours H`, apply the rule in `docs/ICML_DIVERSITY_PILOT_PROTOCOL.md` exactly, and report each seed separately.
- Replicate 0 alone fails criterion 1 in both environments: ceiling minus floor is E2 +1.3 and E3b +10.4, against a bar of +15. That points to STOP.

**Exploratory work** (development data only), recorded in `docs/ICML_DIVERSITY_PILOT_EXPLORATORY.md`; code in `icml27/diversity/explore.py`.
- **E3b mismatch, replicate 0, paired 95% CIs:**
  - E64_D1_C1 − E1_D1_C1 = −19.8 [−34.4, −5.2].
  - E64_D64_C64 − E64_D1_C64 = +29.2 [+13.5, +44.8].
  - Dynamics error: (E64, D1) has rollout error equal to (E1, D1) on D1's own layout, but higher on unseen layouts (rel 0.20 vs 0.12).
  - Seed-1 checks are queued as jobs 080 and 081 (TL swaps), and dynerr runs once seed 1 exists.
- **E2:**
  - The K = 64 encoder collapses to layout identity in replicate 0: within-episode share 3e-5, val_pred 1e-4.
  - Replicate 1 is heading the same way: pred 0.0026 at step 9.8k.
  - The random-action floor is 9.9% on validation goals (E3b: 0%).
- **Collapse track halted (24 Dec, 13:40).** Novelty check: the mechanism is published (Sobal et al. 2022, arXiv 2211.10831), and PLDM's loss already includes and ablates the fix: a variance-across-time term plus IDM. See `docs/ICML_DIVERSITY_PRIOR_COLLAPSE.md`. Job 065 (3× longer K = 64) is deferred to `queue/deferred/`. Steps 2–5 of the collapse plan have not run; waiting for the user.
- **Mismatch protocol:** a draft is in `docs/ICML_DIVERSITY_MISMATCH_PROTOCOL_DRAFT.md`. It is NOT frozen and NOT launched. No confirmatory run starts until the user replies.
- **Queue order:** pilot 061, then E2 training-layout planning 067, then E3b TL swaps 080 and 081, then E2 swaps 088. Jobs 090 and 065 are deferred.


**Stage 2: pilot (due 31 December).** Stage 1 closed on 24 December at 07:00 CST. Last update: 24 December 2026, 07:00 CST.

**G0 outcome:**
- E1 fails its retest (127/192 against a bar of 134).
- E2 passes (137/192, 71.4%).
- E3b passes (169/192, 88.0%).
- E3 v1 fails.

The program continues with E2 and E3b.

## Infrastructure

- **Queue:** `python3.13 -m icml27.diversity.queue status`. Jobs live in `/Users/Arjun/icml27_durable/queue/{pending,running,done,failed}`, the event log is `queue.log`, and per-job logs are in `logs/`.
- **Restart the runner:** `cd repo; source /private/tmp/icml-stage5-env.sh; nohup python3.13 -m icml27.diversity.queue run > /Users/Arjun/icml27_durable/queue/runner.out 2>&1 &`
- **Data and checkpoints:** `/Users/Arjun/icml27_durable/{data,runs}`, untracked. Outputs: `reports/icml27/diversity/`.
- **Running outside the queue:** `e3_home96_conv_s0` training, started before the queue existed. It resumes from `state.pt` if restarted with the same command (see the Phase 0 results doc).
- **Paused:** DINO-WM Wall reproduction (1/96 episodes done). Resume with `python3.13 -m icml27.diversity.dinowm_wall`; it skips finished seeds. Gate work has GPU priority.
- **PLDM code:** `/Users/Arjun/icml27_durable/upstream/PLDM`, commit `1bd7e564ecd961205bc18b23067b19e9ca24ac90`. Its `.pt` and `.p` files are pickles and are never loaded.

## Stage 1 tasks

| Task | Status |
|---|---|
| Download PLDM code, record commit, read it | done (notes in the novelty doc) |
| Read 2612.07580, 2502.14819, 2611.17529 in full (+2610.05550, 2606.32026) | done. None makes our claim; AdaJEPA is closest |
| E1 swap diagnosis on 71 failed development goals (arms LL/TL/LP/TP) | done: LL 18, TL 30, LP 41, TP 57. Cost is the main bottleneck, on long goals |
| E1: pre-list at most 4 fixes, choose on development goals, freeze, retest on ≥192 fresh goals (seed 313000) | **FAIL.** Dev: F1 125, F2 138, F3 109, F4 55 (/192); F2 chosen. Fresh retest: 127/192 (66.1%, CI 59.2–72.5) against a bar of 134. E1 leaves the main program |
| E2: D4RL velocity clip added (bug fix); rebuild data, model and head, re-evaluate | **PASS.** Fresh retest with the F2 head: 137/192 (71.4%, CI 64.6–77.3) |
| E3: finish the 96-px run, evaluate both costs; swaps if still failing | **E3 v1 FAILS; E3b PASSES** (retest 169/192, 88.0%, CI 82.7–91.9). 96 px fails: latent 14/96, temporal 11/96. Probes show the latents lack block orientation (R² ≈ 0) because the block is tiny in the frame. Fix pre-registered as E3b (Push-T proportions, cell 40; ceiling 56/60) in `docs/ICML_DIVERSITY_E3_FIX.md`; job 013 is building and training it. v1 swaps queued for the record (job 045) |
| Reduced planner against 300/30/30 on the same goals (95% CI within 2 points) | **Use reduced (300/10/30).** Pooled +5.6 points, CI [+2.9, +8.3] |
| DINO-WM Wall reproduction | paused, 1/96 |
| PLDM reproduction on our E2 generator | port done (parameter counts match); data built; random baseline done; training infeasible at the released 10 epochs (≈5 s/step on a shared GPU, 14 s/step on CPU). See `docs/ICML_DIVERSITY_PLDM.md` |
| Stage 2 prep: layout pools and splits (`pools.py`), frozen-encoder staged training (`train.py --frozen-encoder`) | done, committed |

## Results so far

The single-layout G0 attempt is detailed in `docs/ICML_DIVERSITY_PHASE0_RESULTS.md`.

| Environment | Success | Target |
|---|---|---|
| E1 | 121/192 | 70% |
| E2 | 52/64 | 70% |
| E3 (64 px) | 13/96 | 50% |

## Decisions

- **24 Dec, 05:30:** E1 failed its G0 retest. Per the rule, the program continues with the environments that pass: E2 passed; E3b's dev evaluation and retest are pending. If E3b fails, fewer than two environments pass and the program stops to ask the user.
- **24 Dec, observation:** on E1, more CEM iterations hurt (63.0% at 30, 74.2% at 10). This is consistent with the planner exploiting errors in the learned cost. It goes in the paper as a planner-budget ablation, not a tuning choice; the frozen budget rule decides.
- **23 Dec:** E2 bug fix. D4RL clips qvel to ±5 before each frame-skip step, and our E2 did not. Pre-fix E2 outputs moved to `reports/.../phase0/obsolete_preclip/`; E2 is rebuilt and re-gated. A budget-protocol amendment was logged before any E2 budget result.
- **23 Dec:** finding. Under PLDM's released protocol (200 steps × action repeat 4), uniformly random actions reach the goal in 97.5–99.5% of held-out trials on our generator. PLDM's layout-generalization numbers therefore cannot separate methods at that budget, and we keep E2 at a 50-step D4RL budget with random success reported.
- **23 Dec:** the machine has 24 GB, and the GPU sits at 99% with 4 jobs. Parallel jobs share fixed GPU throughput. Measured: the E1 reduced planner (300/10/30) took 57 min for 384 goals while sharing the GPU with 3 other jobs.
- **23 Dec:** the 192 E1 home goals (seed 312000) and the 96 E3 home goals (seed 342000) are now development goals. Retests use fresh seeds: E1 313000, E2 323000, E3 343000.
- **23 Dec:** E2 stays on our generator, whose differences from PLDM are documented. E2 already passed, and changing the generator would reopen it.

## Next step

1. **Stage 2 pilot.** E2 and E3b chains are queued (jobs 060/061, one per encoder K and replicate), following `docs/ICML_DIVERSITY_PILOT_PROTOCOL.md`. When all 24 cell evaluations per environment exist, run `python3.13 -m icml27.diversity.pilot_analysis --forecast-hours H` and judge G1.
2. **Paper.** Write the intro, related work (drafted) and method (drafted) in `paper/icml27_diversity/`.
3. **Pending human decision:** install a TeX engine to compile the paper. This is a new download, so it needs approval.

## Time forecast

- **Pilot:** about 4–5 wall-clock hours per environment and replicate with 3 GPU slots, so it should finish around 25–26 December.
- **Stage 3 factorial:** sized by the pilot's power analysis. At most 300 machine-hours in total.
- **Remaining deadlines:** Jan 7 (main experiments), Jan 10 (prediction), Jan 14 (abstract), Jan 22 (paper).
