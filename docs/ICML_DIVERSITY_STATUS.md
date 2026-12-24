# Diversity program status

This file is the resume point after any interruption. Update it at every decision.

## Current stage

**Stage 1: close G0 (due 27 December).** Last update: 24 December 2026, 02:35 CST.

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
| E1: pre-list at most 4 fixes, choose on development goals, freeze, retest on ≥192 fresh goals (seed 313000) | fixes F1–F4 pre-listed and committed (`docs/ICML_DIVERSITY_E1_FIX.md`). Dev results: F1 125/192, F2 138/192 (71.9%); F3 and F4 running |
| E2: D4RL velocity clip added (bug fix); rebuild data, model and head, re-evaluate | rebuilt. Dev: latent 48/64, temporal 52/64 (81%). Budget arms running. Fresh-goal retest after the cost-fix choice |
| E3: finish the 96-px run, evaluate both costs; swaps if still failing | 96 px fails: latent 14/96, temporal 11/96. Probes show the latents lack block orientation (R² ≈ 0) because the block is tiny in the frame. Fix pre-registered as E3b (Push-T proportions, cell 40; ceiling 56/60) in `docs/ICML_DIVERSITY_E3_FIX.md`; job 013 is building and training it. v1 swaps queued for the record (job 045) |
| Reduced planner against 300/30/30 on the same goals (95% CI within 2 points) | E1: reduced 285/384 (74.2%) against full 242/384 (63.0%), so the reduced planner is 11 points better (paired CI pending E2). E2 arms wait for the rebuild |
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

- **24 Dec, observation:** on E1, more CEM iterations hurt (63.0% at 30, 74.2% at 10). This is consistent with the planner exploiting errors in the learned cost. It goes in the paper as a planner-budget ablation, not a tuning choice; the frozen budget rule decides.
- **23 Dec:** E2 bug fix. D4RL clips qvel to ±5 before each frame-skip step, and our E2 did not. Pre-fix E2 outputs moved to `reports/.../phase0/obsolete_preclip/`; E2 is rebuilt and re-gated. A budget-protocol amendment was logged before any E2 budget result.
- **23 Dec:** finding. Under PLDM's released protocol (200 steps × action repeat 4), uniformly random actions reach the goal in 97.5–99.5% of held-out trials on our generator. PLDM's layout-generalization numbers therefore cannot separate methods at that budget, and we keep E2 at a 50-step D4RL budget with random success reported.
- **23 Dec:** the machine has 24 GB, and the GPU sits at 99% with 4 jobs. Parallel jobs share fixed GPU throughput. Measured: the E1 reduced planner (300/10/30) took 57 min for 384 goals while sharing the GPU with 3 other jobs.
- **23 Dec:** the 192 E1 home goals (seed 312000) and the 96 E3 home goals (seed 342000) are now development goals. Retests use fresh seeds: E1 313000, E2 323000, E3 343000.
- **23 Dec:** E2 stays on our generator, whose differences from PLDM are documented. E2 already passed, and changing the generator would reopen it.

## Next step

1. When jobs 015–018 finish, apply the selection rule in the E1 fix doc and record the choice.
2. Freeze the choice and queue the E1 retest on seed 313000, with the baseline on the same goals.
3. Apply the chosen fix to E2 (rebuilt) and E3-96, then re-gate them.
4. Run the budget analysis once 020 and the E2 budget arms finish.

## Time forecast

See the Phase 0 results doc. About 5–8 machine-days if the reduced planner qualifies; 22 days remain until 14 January.
