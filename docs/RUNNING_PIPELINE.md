# Running ICML experiment workers

Three low-priority, single-thread computational workers were launched with nohup from the repository root. These are experiment pipelines, not autonomous AI research agents. Existing matched, monitor and learning processes are separate and must not be interrupted.

Workers: scale (half force), rotation (90 degrees) and zero force versus original suffix, with common-start MPM replay. Each worker tests the goal-choice and aggregation code, then generates two caches: exploratory seed 20261222 n=60 and new seed 20261224 n=120. For each cache it scores ten existing JEPA/MSE checkpoints (seeds 42--46), eight norm-matched random directions per episode, then writes paired summaries and episode-bootstrap intervals. This is 60 planned checkpoint/cache scoring jobs total, plus six replay jobs. A new seed is not a new environment or preregistration.

Files and logs are under reports/icml27/parallel_pairs_20261221/{scale,rotation,zero}/ and sibling .log files. icml27/run_parallel_pairs.sh records stages and stops a worker on error. The replay generator checks the original H10 frame and particle-position parity before writing; score/summary writers use exclusive outputs and validate grids. Directories are created exclusively, so do not blindly relaunch over partial output. Inspect a FAILED stage and partial outputs; use a new directory or deliberately resume only after validation. Do not delete training outputs.

Status: `tail -n 30 reports/icml27/parallel_pairs_20261221/{scale,rotation,zero}.log` and `ps -Ao pid,etime,command | grep run_parallel_pairs`. COMPLETE in each log indicates that worker finished its bounded plan; absence of FAILED is not by itself proof of completion. Workers ignore terminal hangup, but require the Mac to remain powered and awake. They do not autonomously interpret results or write a paper.

Once complete, audit visibility/physical gaps and per-checkpoint summaries and intervals before any claims. Scores use each model's own goal embedding, not a common independent metric; near-zero or pixel-identical goals and ceiling effects must be reported. Compare with simple non-model baselines, independent environments and architectures, and held-out protocols. See docs/COMMON_START_GOAL.md and prior audits for the present limitations and related-work overlap.

## Update: 2026-12-22 UTC
Medium and persistent scale-shift workers, matching, and paired audits completed. Both use the same simulator, not independent environments. Their 240 audit point estimates were independently recomputed from per-episode raw means; bootstrap intervals were not independently checked.

A temporal-order direction is running: original and reversed order of the same five full suffix actions from one H5 simulator snapshot. The four-episode pilot passed original replay, equal-integral, and force-centroid tie checks; it is only a software check.

Logs: `reports/icml27/parallel_pairs_20261221/time_reversal.log` and `match_logs/time_reversal.log`. The first worker plans n60 and n120 caches, model scores, summaries, and conditional intervals. The dependent worker waits for each summary, verifies the force tie, makes matching CSVs, and audits only after all 20 exist.

Inspect `COMPLETE` or `FAILED` and the logs before using outputs. Outputs are exclusive; do not blindly rerun over partial files. Keep the machine awake and preserve existing training. These are bounded computational workers, not autonomous agents.

Future analysis: verify all cache degeneracies and audit means, inspect seed-level variation and paired intervals, compare temporal-order results to simple order-sensitive baselines, and validate on independent environments and architectures. No novelty, causal mechanism, closed-loop improvement, or acceptance claim follows from these exploratory jobs.
