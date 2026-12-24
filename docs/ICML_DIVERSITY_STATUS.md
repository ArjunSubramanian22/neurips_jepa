# Diversity program status

This file is the resume point after any interruption. Update it at every decision.

## Current stage

**Stage 1: close G0 (due 27 December).** Last update: 23 December 2026, 22:30 CST.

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
| E1 swap diagnosis on 71 failed development goals (arms LL/TL/LP/TP) | running |
| E1: pre-list at most 4 fixes, choose on development goals, freeze, retest on ≥192 fresh goals (seed 313000) | waiting on the swaps |
| E3: finish the 96-px run, evaluate both costs; swaps if still failing | training, step 9k/20k |
| Reduced planner against 300/30/30 on the same goals (95% CI within 2 points) | not started |
| DINO-WM Wall reproduction | paused, 1/96 |
| PLDM reproduction on our E2 generator | not started |

## Results so far

The single-layout G0 attempt is detailed in `docs/ICML_DIVERSITY_PHASE0_RESULTS.md`.

| Environment | Success | Target |
|---|---|---|
| E1 | 121/192 | 70% |
| E2 | 52/64 | 70% |
| E3 (64 px) | 13/96 | 50% |

## Decisions

- **23 Dec:** the 192 E1 home goals (seed 312000) and the 96 E3 home goals (seed 342000) are now development goals. Retests use fresh seeds: E1 313000, E2 323000, E3 343000.
- **23 Dec:** E2 stays on our generator, whose differences from PLDM are documented. E2 already passed, and changing the generator would reopen it.

## Next step

Read the swap results. Write `docs/ICML_DIVERSITY_E1_FIX.md` with the diagnosis and at most 4 fixes, then choose among them on development goals.

## Time forecast

See the Phase 0 results doc. About 5–8 machine-days if the reduced planner qualifies; 22 days remain until 14 January.
