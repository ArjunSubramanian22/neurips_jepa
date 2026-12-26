# Diversity program status

This file is the resume point after any interruption. Update it at every decision.

## Current stage

### Latest (26 December 2026, 07:15 CST): resume here. Sweep extension and SADL check 1 scored (a21f2c8); item F tuning running

**Results:**
- **Sweep extension (post hoc, 10/10 runs verified):**
  - S15 is collapsed to 20k in both seeds: the price rule is wrong, the EPL rule right.
  - **S6 escapes in both seeds** (healthy from 7.5k / 5k; share .44/.46, R²min .98/.98). Both rules said collapsed, so this is a new failure for EPL as well as for price.
  - S12, S3 and S9 are collapsed throughout, as both rules said.
  - At 20k: price 6/10, EPL 8/10. The frozen 5k verdict is unchanged. Details are in `docs/ICML_DIVERSITY_SIGREG_ITEMS.md`.
- **SADL check 1 (12/12 rows):**
  - Collapsed runs have f_H .92–.97 ("not degraded" by SADL's rule). Their H is already a context code (within-context share 1e-5 in E2, ~.01 in E3b), and they have *higher* effective rank than the healthy runs.
  - By the pre-stated reading, our collapse is upstream of the projector and is not SADL's shared component.
  - Check 2 still runs as approved, because BatchNorm's batch statistics reach the encoder through the gradient. Details are in `docs/ICML_DIVERSITY_SADL_ASSESSMENT.md`.

**Queue:**
- Item F tuning is 3/34 done and 3 running, with 28 held by the RAM guard. Each job is about 1.6 h (20k steps at 0.27 s/step plus planning).
- **Forecast:** tuning ends around 00:00 on 27 December. Then `itemf select` → "ready for review" (STOP). After that, B1024 (auto, bjuddcl6d) → DCS (bzq3hgvg2) → item 6 → check 2 → item 5 (bm20lv2d6).
- **Waiter b2ebrm7c6:** fires when no 250_itemf_tune job is left. Then verify all 34 and run `python3.13 -m icml27.diversity.itemf select`.

### Earlier (26 December 2026, ~07:30 CST): resume here. Amendments frozen; item 6, SADL check 2 and item 5 queued behind the go/no-go

**User instruction, 26 December 2026, after the 05:54 connection drop.** All of it was applied before any affected run:
1. **Additive-edit check, then commit (40a6c60):**
   - the verify verdicts of all existing jobs are unchanged (HEAD vs the working copy);
   - initialisation and the batch/tc/group loss values are identical.
   - The check was repeated for the later shared-code edits (6ef8a52).
2. **DCS A1 (68ca87b):** the class R²min uses fingertip x and y only, as item 3 did. All six targets are reported, with an `angles_poorly_decoded` flag (angle R² < 0.80).
3. **Item 6 B1 (6ef8a52):**
   - If E2B is not healthy in both seeds at 5k, resume E2R and E2B (both seeds) to 10k; the 10k class is then final.
   - If E2B is still not healthy, run the K8 random control (seed 0, 10k). If that also fails, the test is inconclusive.
   - SADL's H statistics are recorded. If the extension costs more than 20 job-hours, ask first.
4. **Item 5 V1 (6ef8a52):**
   - Tune on E2 K8 random. If no weight is healthy, stop as inconclusive.
   - One prediction: VR not healthy and VB healthy. It differs from the plan's "block helps less" because the covariance term was missing from that argument.
5. **SADL:**
   - Check 1 is approved; `249c_smoke_sadl1` is in pending and on SMOKE_OK releases `249d_sadl_check1`.
   - Check 2 is frozen (`docs/ICML_DIVERSITY_SADL_CHECK2_PROTOCOL.md`): LayerNorm, LR and LB, seeds 0 and 1. It runs after item 6 and before item 5.
   - The PDF has been read in full (acd357c). One claim is corrected: SADL's Z is degraded too, and its H and Z effective ranks have r = .993.

**Order:** extension → tuning → item F "ready for review" (STOP) → B1024 planning → DCS → item 6 → SADL check 2 → VICReg → E1. Item F's final runs wait for the user.

**Release automation (scratchpad, background tasks):**
- RAM guard: bwhvn2v4z.
- B1024 release: bjuddcl6d.
- Extension waiter: bo2gc673m.
- DCS chain: bzq3hgvg2.
- **`release_chain2.sh` (bm20lv2d6):**
  1. waits for the DCS chain;
  2. item 6 smoke, which sets the per-job memory budget;
  3. 291 primary, then 292 secondary, but only if the smoke projects ≤ 20 h;
  4. 293 gate5k → 294 extension (if EXTEND and ≤ 20 h, else ASK USER) → 295 gate10k → 296 K8 control;
  5. 297 score;
  6. 298 smoke sadl2 → 299 LR/LB → 299z score;
  7. 300 smoke vicreg → 301 tune → 302 select (releases 303 only on RUN_MAIN) → 304 score.
- If the script is lost, release the jobs by hand in that order, checking with `verify`.
- The superseded `release_item6.sh` watcher (ba4qh55fm) was stopped.

### Earlier (26 December 2026, 06:30 CST): resume here. Benchmark approved and frozen; SADL read; order of the next items

**User approval (26 December 2026; one approval for all of it):**
- Downloads (done, SHA-256 in the protocol): the distracting-control 0.1.1rc3 wheel and the DAVIS 2017 zip.
- Go/no-go design fixes (applied):
  - frames evenly spaced within each video;
  - the 60-video limit disclosed;
  - variance shares grouped by frame (official) and by video;
  - GO requires R1024 NOT healthy;
  - S1 stops only on an R4 failure or R1024 healthy;
  - the 6-hour cap kept.
- **Order:**
  1. Extension and tuning, then STOP item F at "ready for review"; its final runs wait for the user.
  2. Then B1024 planning, the go/no-go, item 6 (official LeWM model), item 5 (VICReg), and item 4 (E1, last and first to cut).
  3. Freeze each protocol before its runs.
- **The theory stays in the appendix** as a heuristic model with its failures listed. No more time on it unless asked.

**DAVIS terms:**
- The archive's README says CC BY-NC 4.0 for DAVIS-owned sequences; its Credits line says CC BY. The third-party sources listed in SOURCES.md keep their own terms.
- Use is local and non-commercial. **Never commit, redistribute or show a DAVIS frame, or a frame rendered from one.** Rendered banks stay in `durable/dcs_local/`.

**DCS go/no-go FROZEN (54fd811):**
- Protocol: `docs/ICML_DIVERSITY_DCS_GONOGO_PROTOCOL.md`; predictions in `reports/icml27/diversity/dcs/predictions.json`.
- Jobs `279_smoke_dcs` and `280`–`285_dcs_*` sit in `queue/deferred`.
- **They are released stage by stage by the scratchpad script `release_dcs.sh`** (background task bzq3hgvg2). Its stages:
  1. the smoke test, after all tuning and B1024 jobs have started;
  2. similarity/S0;
  3. the builds;
  4. R4 and R1024;
  5. the gate (which releases B1024G32 or stops);
  6. score.
- If the script is lost, release the jobs by hand in that order, checking with `verify`.

**SADL:** read; assessment in `docs/ICML_DIVERSITY_SADL_ASSESSMENT.md`. It is not the same effect as ours, but BatchNorm's role is not excluded. Two checks are proposed and not run: an analysis of H on existing checkpoints, then a LayerNorm-projector pair.

**Extension:** S15 is still collapsed at 20,000 steps in both seeds, and is added to the price rule's failures. The remaining cells (S3, S6, S9) are running; score with `sweep_ext score` when they are verified (waiter bo2gc673m).

**Next desk work:** the item 6 protocol and code (official LeWM model and loss), then VICReg, ready before the go/no-go ends.

### Latest (26 December 2026, 05:30 CST): resume here. Desk work only (user); the queue runs on its own

**User message (26 December 2026, early morning), in force:**
- Do not disturb the queue. Desk work only until the user approves more.
- Tuning, B1024 planning and the stop at "ready for review" continue as planned.

**Desk results:**
- **A, wording and figures (cee13f1):**
  - EPL is no longer called "the practical rule".
  - Its 0.86 accuracy is binary: partial counts as not healthy. Scored three ways it is right on 4/14.
  - Post-hoc figure `paper/icml27_diversity/figures/k_curve.pdf`: E2 changes abruptly (K16 → K32); E3b changes gradually over 16–256 backgrounds.
- **B, public benchmark scoping** (`docs/ICML_DIVERSITY_BENCHMARK_SCOPING.md`):
  - Recommended: DCS Reacher with static backgrounds.
  - Downloads needing approval: the 0.03 MB DCS wheel and the 833 MB DAVIS zip (licence to be checked).
  - Procgen does not run natively here.
  - A draft ≤ 6 h go/no-go test is in the doc, not frozen.
  - No prior paper found showing the effect. SADL (arXiv 2611.21596, BatchNorm-projector collapse in LeWM) must be cited.
- **C, theory** (`docs/ICML_DIVERSITY_SIGREG_THEORY.md` Part 2; checks: `escape_theory.py`):
  - Proposition 4 is exact: SIGReg along the context/state mixing path depends on the batch only through r = Σn_g²/N. It is simulation-checked.
  - Collapse is stable iff λκ(r − 1) ≤ q, and the escape rate is linear in λ(r − 1).
  - Escape order τ_b 0.75 [0.57, 0.86], against price 0.79.
  - Fails on λ (S17, S18), on E3b block against random at equal r, and on the size of q. It is a heuristic model, not a claimed theorem.
- **D, schedule** (`docs/ICML_DIVERSITY_SCHEDULE.md`):
  - Writing protected 12–22 January.
  - No new experiment starts after 8 January.
  - About 100 queue-hours needed, against about 312 slot-hours available before 8 January.
  - Cut order: F weak arms, then E1, then the benchmark follow-up, then VICReg, then F seeds.

**Queue fix (no job touched):**
- `release_b1024.sh` checked only `deferred/` for tuning jobs. The RAM guard parks them in `held/`, so B1024 planning could have started ahead of the remaining tuning.
- The script now waits until no `250_itemf_tune` job is in deferred, held or pending. It was restarted as background task bjuddcl6d.

**Waiting on the user:** approval of the benchmark downloads and test; items 4–6 (approved earlier, but not queued while desk-only is in force); the item F review after tuning.

### Latest (26 December 2026, 03:00 CST): resume here. Item 3 finishing; price rule dropped as a headline; new framing

**Framing (user, 26 December 2026; outline: `paper/icml27_diversity/OUTLINE.md`):**
- **Headline:** adding environments can collapse a JEPA world model; batch composition controls this; block batching prevents it with no change to the loss.
- **Support:**
  - E2, E1 and E3b backgrounds;
  - the λ sweep;
  - the equal-data control;
  - collapse-then-escape and its order;
  - planning.
- **Price theory: secondary**, with its failures listed:
  - S15;
  - item 3 (B32 and B48: 0/6);
  - the cell-2 mismatch.
- **The EPL cutoff did not transfer either:**
  - B32 and B48 did not collapse (all partial);
  - B1024G32 was healthy at 5,000 steps (whether it stays healthy at 20,000 comes from the B1024 planning runs).
- **Credit:**
  - H-JEPA (mechanism and qualitative scene-count dependence);
  - wm-vit-sigreg (per-environment SIGReg).

**Item 3:**
- **Disagreement cells, read from the finished files:** all 6 runs are **partial** at 5,000 steps.
  - B48 seed 1 has R²min 0.7996 < 0.80. It is not reclassified; the threshold is unchanged.
  - Price 0/6, EPL 0/6. **The price rule does not beat EPL, so it is dropped as a headline claim.**
- **SCORED (all 12 verified):** B1024 collapsed in both seeds; B256 partial in both (both rules wrong); B1024G32 healthy in both. Result in ITEMS.md.
- **Probe analysis: done** (ITEMS.md).

**Post-hoc probe analysis** (`bg_probe.py`, job `249_analysis_bgprobe`, analysis only):
- Probes compared: pooled linear, background-mean removed, per-background, and a small MLP.
- Fit and test use separate held-out episodes. No class changes.

**B1024 planning (exploratory):**
- Committed before training in 705eb5d. The 20k class measurement was added before training.
- Smoke test `249b_smoke_b1024plan`. Then `270_b1024plan_*` (4 jobs) are released by the scratchpad script `release_b1024.sh` only after the smoke test passes AND every tuning job has left deferred.
- Then run `python3.13 -m icml27.diversity.b1024_plan compare`.

**Unchanged:** post-hoc sweep extension (247 smoke, then 248); tuning (250); stop at "ready for review".

### Latest (26 December 2026, 01:00 CST): resume here. Sweep scored; item 3 frozen and running; post-hoc extension and tuning staged

**User message (26 December 2026), in force:**
- Report the sweep exactly as frozen. EPL beat the price rule on S15; never call S15 a success on later evidence.
- **Item 3 is the decisive test.** If the price rule does not beat EPL on the disagreement cells, it is dropped as a headline claim and EPL becomes the practical rule.
- **Post-hoc extension:** S15, S12, S6, S3 and S9, to 20,000 steps. It cannot change the sweep verdict.
- Report J64-block against J8 as exploratory. Then tuning; stop at "ready for review".

**Done:**
- **Item 1:** collapsed at 80,000 steps in both seeds, as predicted (c402ada).
- **Item 2 scored as frozen** (89bcd9b; `sweep_score.json`).
  - Primary BA: price 0.92, EPL 1.00. Price − EPL = −0.08 [−0.25, 0.00], so **EPL does as well**.
  - EPL beat the price rule on S15.
  - Escape order: τ_b = 0.79 [0.61, 0.90].
- **J64-block (exploratory):** Jblock64 − J8 = +14.6 [+2.3, +26.0] (COLLAPSE.md §3c).
- **Item F recipe rule:** `recipe.json` = **joint** (mean +1.46). It ran only after all four jblock plan files were verified.

**Item 3 FROZEN (af4c719; scoring code 7af12db; `bg_predictions.json`):**
- B16 healthy in both seeds; P_h 0.0133 / 0.0132, S_h 1.32 / 1.26.
- Disagreement cells: B32 and B48 (price healthy, EPL collapsed), seeds 0–2.
- Both-collapsed cells: B256 and B1024. Block cell (secondary): B1024G32.
- Jobs: `245_bg_*`, `246_bg_*`. When all 12 are verified, run `python3.13 -m icml27.diversity.bg_test score` and report every run.

**Post-hoc extension (predictions committed in 89bcd9b; `sweep_ext.py` copies the saved states, so the frozen runs are never written):**
- Smoke test `247_smoke_sweep_ext`, then `248_sweep_ext_*` (10 jobs). Then `python3.13 -m icml27.diversity.sweep_ext score`.

**Release order** (scratchpad script `release_after_smoke.sh`, running in the background):
- After 247 is done with SMOKE_OK, move 248 to pending. If the smoke test fails, the extension is not released.
- Then move the 34 `250_itemf_tune_*` jobs to pending.
- If the script is lost after a reboot, do this by hand.

**After tuning:** `python3.13 -m icml27.diversity.itemf select`, commit, tell the user "ready for review", and STOP. No final run, no sealed layout.

**Queue forecast (3 slots; RAM guard holding at 24–34% free):**
- Item 3: about 2–3 h.
- Extension: about 4 h.
- Tuning: about 19 h.
- "Ready for review": about 27 December, evening.

### Latest (25 December 2026, 16:00 CST): resume here — kill test PASS; planning follow-up running; items 1–3 staged

**Kill test: PASS, accepted by the user.** 10/10 new predictions are correct (E2 6/6; E1 4/4, exploratory; cell 1 is a reference and is not counted). Details and corrections: `docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md` §3. Cell-2 mismatch: §3a (mostly unconverged layout code).

**Planning follow-up: COMPLETE (16:55; all four plan files verified at 76/76/96/96).** Results are in `docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md` §3b, and both frozen predictions hold. Items 1 and 2 were moved to `pending` at about 17:00 (filename order: item 1 first). Check them with `python3.13 -m icml27.diversity.verify all`.

**User message (25 December, evening), in force:**
- Follow-up accepted. Items 1–6 continue as approved.
- **Exploratory J64 with block batches** (E2, seeds 0 and 1, J8 recipe exactly; comparison against J8 committed in c5554fd before any output): `242_jblock64_s{0,1}`, then `python3.13 -m icml27.diversity.kill_followup compare_jblock`.
- **Item F: PREPARE only** (166334e). Protocol draft: `docs/ICML_DIVERSITY_ITEMF_PROTOCOL.md`. Runner: `itemf.py`.
  - Tests and smoke tests pass.
  - The recipe job `244_itemf_recipe` and 32 tuning jobs `250_itemf_tune_*` are in `queue/deferred`. **Release them only once item 3's runs are queued** (tuning goes after item 3).
  - After tuning: `python3.13 -m icml27.diversity.itemf select`, commit, then tell the user **"ready for review"** and STOP before any final run.
  - Never open sealed layouts.
  - The disk plan (deleting pools after each seed) needs the user's approval.
- **Do not leave the queue empty while approved work remains.**

**Queue now:** items 1–2 running; held jobs are released by the guard one at a time. Then `240_bg_B16`, `242_jblock64_s{0,1}` and `243_jblock64_e3b_s{0,1}` (input to item F's recipe rule). `241_build_e3b_K64_s2` is DONE.

**Item 3 next step:** when B16 is done, read its reference and choose the cells by the committed rules (ITEMS.md, item 3), then freeze, commit and queue them with seeds 0, 1 and 2.

**History of the follow-up (kept):**
- `211_follow_e2_s0`: DONE, 76/76 goals.
- `210_follow_e3b_s{0,1}`: RUNNING; block encoders at about 18,300/20,000 steps at 16:20, then D64, C64 and plan.
- `211_follow_e2_s1`: **NOT done.** The RAM guard stopped it at 15:54:16 (exit −15) during D64 training at step 4,900. It is in `queue/held` with `state.pt` and no DONE file, and there is no E2 s1 plan file.
  - **Correction:** at about 16:00 I told the user that E2 seed 1 was done. That was wrong: I inferred it from `queue/running` without checking `queue/done` or the plan file.
  - The guard releases it by itself once free RAM is ≥ 45%, at most one other job is running (it was stopped once), and no stop happened in the last 5 minutes. A second stop means it is never released automatically.
- **Done rule (user, 25 December 2026):** a job counts as done only if its script is in `queue/done` AND its output exists with the expected number of rows (`verify.py`).
  - `kill_followup compare` refuses to run unless all four plan files are complete (76 goals for each E2 seed, 96 for each E3b seed).
  - Item 1 is not released until then.
- Then run `python3.13 -m icml27.diversity.kill_followup compare` and **report all four runs together, first**: raw counts, differences with 95% CIs, E2 block against pilot E64_D64_C64, J8 and E8_D8_C8.

**RAM guard:** `python3.13 -m icml27.diversity.ram_guard` runs alongside the queue (log `queue/ram_guard.log`). Restart it after any reboot.

**Staged in `queue/deferred` (move to `pending` once the follow-up is done):**
- Item 1, frozen (d963d5e): `220_item1_c7_s{0,1}`.
- Item 2, frozen (870017b): `230_sweep_*` (38 jobs). Protocol in `docs/ICML_DIVERSITY_SIGREG_ITEMS.md`.

**Item 3 (background test), code committed (2099bc8):**
- Code: `backgrounds.py`, `bg_test.py`; dataset name `e3b_K64_s{seed}@bg{K}`.
- The block cell is 32 × 4 at K = 1024, because 8 × 16 is infeasible with 5–10 training episodes per background.
- Collapse prices are computing (`bg_prices.json`).
- Order: run B16 first and measure the healthy reference, then commit predictions for B64, B256, B1024 and B1024G32.

**Item 6:** official repo `lucas-maes/le-wm`, MIT, about 5.4 MB, HEAD 8edfeb3. It depends on stable-pretraining and stable-worldmodel; I asked the user whether those may be installed. Not downloaded.

**Theorem (item B):** `docs/ICML_DIVERSITY_SIGREG_THEORY.md`. Open: a BatchNorm-case bound and the P_H floor.

**On hold:** item F (sealed layouts unopened) and item G.

### Earlier (25 December 2026): SIGReg reduced kill test running

**User decisions:**
- E3b step 4 is closed as **untested** under both repaired losses.
- An E3b original-loss protocol is drafted as the backup, not run: `docs/ICML_DIVERSITY_E3B_ORIGINAL_PROTOCOL_DRAFT.md`.
- GO for one reduced SIGReg kill test. The E1 swaps and second step-4 seeds stay on hold.

**Frozen before training (62220de):** `docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md` §2a–2f.
- Prior work: block batches for a non-contrastive JEPA are not published. The per-environment SIGReg in wm-vit-sigreg is disclosed.
- Prices: the user's estimates are reproduced.
- Predictions: cell 4 moved to N = 8, which was a close call.
- Rules and the planning follow-up comparisons.

**Queue jobs:**
- `200_kill_c2_s{0,1}` (20k steps)
- `201_kill_c1_metrics`
- `202_kill_c{3,4,5,6}_s{0,1}` (pause at 5k)

**RAM stop (13:46):**
- Free RAM fell to 27–28% when `202_kill_c5_s0` started next to the two cell-2 runs.
- That job was stopped (exit 143) about 600 steps in, before its first state save. Its partial folder is in `durable/discarded/kill_e1_c5_s0_ram_stopped_1347`, unread.
- `202_kill_c5_s{0,1}` and `202_kill_c6_s{0,1}` are held in `queue/deferred`. They go back to `pending` unchanged once the cell-2 runs finish.
- No setting changed.

**Next:**
- When every job is DONE, run `python3.13 -m icml27.diversity.kill_test verdict`.
- If PASS, queue `kill_followup chain` for (e2, 0), (e2, 1), (e3b, 0) and (e3b, 1), then `kill_followup compare`, then write the plan only.
- If FAIL or UNCLEAR, stop this direction.

### Earlier (25 December 2026, 05:05 CST)

**E3b step 4 under tv1: INVALID too.**
- E1_D1_C1 27/96 (needs 62); E64_D64_C64 33/96 (needs 72).
- Both repaired losses are invalid on E3b, so the harm is untestable there. Results for both are in `docs/ICML_DIVERSITY_E2_REPAIR.md`, neither picked.
- E1's start condition is not met.

**The queue is empty. Nothing confirmatory is running.**

**Waiting on the user for:**
1. The SIGReg direction: stop it, or commit predictions and run the kill test.
2. What to do now that E3b is untestable under both repaired losses.

### Earlier (25 December 2026, 04:50 CST)

**tv1 E3b:** job `_a` is done; job `_b` (with the validity cell) is still planning. Next: when `_b` is DONE, run `step4_analysis --env e3b --N 1 --tag tv1`, then report tv1 next to tv3idm without picking one.

**T3 for tv1, committed before any tv1 output was opened (54fdca6):** NO HARM (ΔU = −2.2e-5, τ = 4.5e-4) and RESCUE. U values: E1_D1 0.005334, E64_D1 0.005311, E64_D64 0.005202.

**Bug fixed first (8abd4b4):** `t3.py` keyed finished pairs by (env, pair) only, so for tv1 it would have reused the tv3idm E3b rows. It now keys by (env, tag, seed, pair). `step4_analysis` also matches the prediction by seed. The fix came before any tv1 T3 row was written. No result was affected.

**Disclosure:** while checking whether job `_b` was alive, I saw one line of its log: `Rtv1_E64_D1_C1` on tr1, 15/48. That is a narrow-layout diagnostic, not a validity cell or the primary val harm. T3 comes from latents only, so seeing the line could not change it.

### Earlier (25 December 2026, 02:55 CST)

**E3b step 4 under tv3idm: INVALID.**
- E1_D1_C1 31/96 (needs 62); E64_D64_C64 29/96 (needs 72). The pilot had 71 and 81.
- The harm is not scored. All cells are reported in `docs/ICML_DIVERSITY_E2_REPAIR.md`.

**E2: untestable for harm (closed).**

**tv1 E3b jobs queued at 02:55:**
- `092_x_e3b_r4_tv1_N1_s0_a` and `_b`, the latter with the validity cell (64,64,64).
- Same validity check: E1_D1_C1 ≥ 62, E64_D64_C64 ≥ 72. Both settings will be reported, and neither picked.
- **T3 for the tv1 pairs is computed and committed before tv1 outputs are opened** (`t3 --env e3b --N 1 --tag tv1`).
- Expected: about 05:30–06:00.

**SIGReg collapse direction:** stopped after step 1 (`docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md`). H-JEPA App. L already has the qualitative K-dependence, so it waits for the user's decision. No kill-test job.

**E1 and second seeds:** held until the kill test, per the user's decision.

### Earlier (25 December 2026, 02:05 CST)

**E2 step 4 (tv3idm, N = 8): untestable for harm.** The floor fails: S(8,8,1) = 14/76 = 18.4%, against 24.9% needed.
- Reported anyway:
  - harm +3.1 [−10.9, +17.2];
  - rescue +16.1 [+0.5, +32.3];
  - the remedy recovers 32% of the gap, so it does not work.
- T3: the rescue is a hit; the harm is not scored.
- Details: `docs/ICML_DIVERSITY_E2_REPAIR.md`, "Step 4 results: E2".
- **E2 is out for the harm question.** That meets E1's E2 condition. E1 still needs E3b to be valid with its harm SURVIVING.
- **Running:**
  - E3b jobs 090_a and 090_b;
  - 091 (validity cell (64,64,64)), which waits by guard for the 090 E3b jobs.
- **Next:**
  1. Commit T3 for E3b (E1_D1, E64_D1, E64_D64).
  2. Run `step4_analysis --env e3b --N 1`.
  3. If valid and SURVIVES, start E1.
  4. If invalid, run tv1 on E3b.
  5. If INCONCLUSIVE, run seed 1.

### Earlier (25 December 2026, 00:45 CST)

**Amendment committed (341f75d) before any step-4 output was opened.** Details: `docs/ICML_DIVERSITY_E2_REPAIR.md`, "E3b validity check for tv3idm".
- **Validity check for tv3idm on E3b:** E1_D1_C1 ≥ 62/96 and E64_D64_C64 ≥ 72/96. If either fails, report "tv3idm invalid for E3b", then run tv1 for E3b and report both.
- **Validity job queued:** `091_x_e3b_validity_tv3idm_s0`, cell (64,64,64) val.
  - A find-based guard makes it wait until both 090 E3b jobs are gone. The first, ls-glob version of the guard would have exited at once under zsh's no-match rule; it was fixed before the job started.
- **E1 starts only if all hold:**
  - E3b is valid;
  - its harm SURVIVES;
  - E2 is untestable or INCONCLUSIVE, with E2's second seed first if INCONCLUSIVE.
- **Order when jobs finish:**
  1. T3 last values (e2 E8_D8; e3b E1_D1, E64_D1, E64_D64) are committed.
  2. Then the outputs are opened.
  3. Then floor and validity checks, then harm, rescue and remedy with CIs and raw counts, then T3 scoring.
- **Opened so far: none.** The 00:31 E2 rich job's outputs are still unopened.

### Earlier (24 December 2026, 23:45 CST)

**E2 repair decided: tv3idm passes U1–U3 and is the chosen setting.** It is the only setting that passes. tv1 failed U1; tv3 failed U1 and U3.

| Check | tv3idm | Cutoff |
|---|---|---|
| U1 | within-episode share 0.563, ball R² 0.969 / 0.973 | ≥ 0.30, and ≥ 0.80 on both |
| U2 | (1,1,1) tr1 = 24/32 = 75.0% | ≥ 60%, and ≤ 10 points below 71.9% |
| U3 | (64,64,64) val = 32/76 = 42.1%, Wilson lower bound 31.6% | ≥ 25%, and lower bound > 9.9% |

- **Branch:** the committed plan unchanged, for E2 and E3b ("IF tv3idm PASSES", amendment of 21:58).
  - The tv1 E3b branch, the validity check and the E1 plan do not run.
  - The E1 plan stays on file, not run.
- **E2 floor rule:** S(1,1,1) val = 5/76 = 6.6% < 24.9%, so E2 is "untestable for harm at N = 1" and the N = 8 fix applies.
- **Step 4 queued at 23:45 (priority 090):**
  - `090_x_e3b_r4_tv3idm_N1_s0_a`: cells (1,1,1) on val and tr1, (1,64,1) on val.
  - `090_x_e3b_r4_tv3idm_N1_s0_b`: (64,64,1); (64,1,1) on val and tr1; remedy (64,1p5,1).
  - `090_x_e2_r4_tv3idm_N8_s0_a`: (8,8,1) on val and tr8; (8,64,1).
  - `090_x_e2_r4_tv3idm_N8_s0_b`: (64,64,1); (64,8,1) on val and tr8; remedy (64,8p5,1).
  - The E2 rich job reuses the finished `e2_enc_K64_s0_tv3idm` and `e2_dyn_E64tv3idm_D64_s0`, since training skips runs marked DONE.
- **T3:** compute U for each pair (E_N, D_N), (E64, D_N) and (E64, D64) once its latents exist, and commit before any step-4 plan output is opened.
- **Expected:**
  - E3b results around 05:00–07:00 on 25 December: two new encoders plus dynamics, cost and plans, 3 slots for 4 jobs.
  - E2 results around 03:00–05:00.
- **Content log:** `reports/icml27/diversity/explore/content_repair_part3.log`.

### Earlier (24 December 2026, 23:00 CST)

**Overnight decision tree.** Committed in `docs/ICML_DIVERSITY_E2_REPAIR.md`, amendment of 21:58, before any tv3idm result was read.
- **tv3idm (`085_x_e2_repair_tv3idm_K{1,64}_s0`, training).** When both are done:
  - Apply U1 with `content_runs` on `e2_enc_K64_s0_tv3idm`.
  - Apply U2 on `plan_Rtv3idm_E1_D1_C1_tr1_s0` and U3 on `plan_Rtv3idm_E64_D64_C64_val_s0`.
  - Check the floor rule on `plan_Rtv3idm_E1_D1_C1_val_s0`.
- **If it passes:** follow the committed step 4 unchanged, for E2 and E3b, with tv3idm.
  - E2 uses N = 8 if S(1,1,1) val < 24.9%.
  - Queue with `step4_jobs.narrow / rich` at priority 090.
- **If it fails:**
  1. E2 is out.
  2. Queue E3b tv1 at priority 090: `narrow("e3b",0,"tv1",1)` and `rich("e3b",0,"tv1",1,validity=True)`.
  3. Apply the validity check: E1_D1_C1 ≥ 62/96 and E64_D64_C64 ≥ 72/96.
  4. Apply the SURVIVES / VANISHES / INCONCLUSIVE rule; if INCONCLUSIVE, run seed 1.
  5. **After tv1 is complete**, queue the same E3b cells with tv3idm by hand (not before).
  6. If tv1 is valid and the harm SURVIVES, start E1 per `docs/ICML_DIVERSITY_E1_EXPLORATORY.md`:
     - `e1_train(0)` at priority 130;
     - the random floor and the collapse check (`probe_diag --env e1`, CPU);
     - then `e1_eval(0)`.
- **T3:** compute U for each step-4 pair before opening its plan output.

**Done tonight:**
- **C64 four-way:** seed 0 DYNAMICS, seed 1 BOTH.
- **Probe diagnostic:** no code bug, so the frozen verdicts stand.
  - tv1 encodes the ball within a layout but in a layout-dependent way; tv3 encodes it weakly.
- **E1 plan committed**, not started.
- **New job types:** the E3b tv1 rich job with the validity cell and the E1 train/eval jobs. Smoke test (22:26): **all pass**, report `reports/icml27/diversity/smoke/report_2026-12-24b.json`.
  - E3b tv1 rich job with the validity cell: 5 plan files.
  - E1 train jobs, K1 and K64: 5 runs each.
  - E1 eval job: 4 plan files.
  - `random_floor e1`: 96 goals. `probe_diag --env e1`: ran.
  - Nothing was written to the real runs or results (checked). No smoke success rate was read.
- **pilot.py:** smoke-gated writes and a 2-goal cut. With the switch unset, behaviour is unchanged (checked: WRITE == OUT).

### Earlier (24 December 2026, 21:40 CST)

**E2 repair: tv1 and tv3 both fail. Committed fallback: tv3idm, run once (queued 21:40).**
- **tv3 against the cutoffs:**
  - U1 FAIL: within-episode share 0.372 (ok), but ball-probe R² is −4.8 and −14.7 (needs ≥ 0.80 on both).
  - U2 PASS: 78.1%.
  - U3 FAIL: (64,64,64) val is 13/76 = 17.1%, Wilson lower bound 10.3% (needs ≥ 25%).
- **Queued:**
  - 085_x_e2_repair_tv3idm_K1_s0: cell (1,1,1) on tr1 and val.
  - 085_x_e2_repair_tv3idm_K64_s0: cell (64,64,64) on val.
  - Both are fresh trainings; no speculative tv3idm run exists.
- **Discarded:** the speculative tv3 K = 8 run is not needed now. It was already moved, unread, to `/Users/Arjun/icml27_durable/discarded/e2_enc_K8_s0_tv3_spec_stopped` (config and 2 log rows only).
- **Waiting:** step 4 (E2 and E3b) is not queued. It needs "the chosen setting", which waits on tv3idm.
  - If tv3idm passes: step 4 uses tv3idm. E2 runs at N = 8, because S(1,1,1) val is below 24.9% under every setting so far; this is to be checked for tv3idm.
  - If tv3idm fails: E2 is unusable and the question rests on E3b. The committed docs do not fix which loss E3b's step 4 then uses, so **I will ask the user rather than choose**.
- **Content log:** `reports/icml27/diversity/explore/content_repair_part2.log`.
- **Expected:** tv3idm results at about 23:30 (two encoders in parallel, about 100 min, plus dynamics, cost and plans).

### Earlier (24 December 2026, 19:00–21:25 CST)

**C64 four-way follow-up: done (21:25).** Both jobs finished; every arm has 96 goals. Details: `docs/ICML_DIVERSITY_SWAP_C64_PLAN.md`, "Results".
- **Seed 0: DYNAMICS.** True dynamics alone remove the harm: +28.1 [+10.4, +45.8] of 20.8 points.
- **Seed 1: BOTH.**
  - Each change alone removes 8.3 points.
  - Together they remove +24.0 [+7.3, +40.6]; the remaining harm is −2.1 [−11.5, +6.2].
- **The seeds are not pooled.**

**Speculative starts (21:10–21:12).** Note: `docs/ICML_DIVERSITY_E2_REPAIR.md`, "Speculative starts"; monitor `icml27/diversity/spec_monitor.py`.
- **086_x_e2_spec_enc_tv3_K8_s0** was queued at 21:10, when RAM was 46% free. It was **stopped by the RAM rule** at 21:12, when free RAM fell to 29%.
  - It sits in `failed/` (exit 143) by design; it is not a bug.
  - Its partial directory (config and 2 log rows, no checkpoint) was moved to `/Users/Arjun/icml27_durable/discarded/e2_enc_K8_s0_tv3_spec_stopped`, so whichever job needs it trains from scratch with a clean log.
- **No further speculative starts:** the monitor makes none after a stop, and 087 (tv3idm K = 64) was never queued.
- **Nothing was read** from either run.

**E2 repair, partial (20:30).** Cutoffs were applied exactly as committed in `docs/ICML_DIVERSITY_E2_REPAIR.md`.
- **tv1:**
  - U1 FAIL: within-episode share 0.425 (≥ 0.30, ok), but the ball probe R² is 0.786 and −0.106 (needs ≥ 0.80 on both).
  - U2 PASS: 23/32 = 71.9%, equal to the baseline (job 067).
  - U3 PASS: 21/76 = 27.6%, Wilson lower bound 18.8%.
  - **tv1 fails.**
- **tv3:**
  - U2 PASS: 25/32 = 78.1%.
  - U1 and U3 wait for e2_enc_K64_s0_tv3 (about 23:00).
- **Floor rule at N = 1:** S(1,1,1) on val is 6.6% (tv1) and 9.2% (tv3), against the 24.9% needed. E2 is untestable for harm at N = 1 under either setting, so the committed N = 8 fix applies to E2 step 4.
- **If tv3 also fails U1 or U3:** run tv3idm once (`step4_jobs.repair('e2', 0, 'tv3idm')`) before the E2 choice.
- Content log: `reports/icml27/diversity/explore/content_repair_part1.log`.

**Working claim (a hypothesis formed after the pilot):** "Diversifying only the encoder can hurt unless the downstream parts are diversified too."
- **Prior-work check:** `docs/ICML_DIVERSITY_PRIOR_CLAIM.md`. Not found as a controlled result; closest is Schneider et al. 2024.
- **Theorem:** removed from the main-paper plan; its negative test stays on record.
- **Draft protocol:** H3 must be revised before freezing (header note in `docs/ICML_DIVERSITY_MISMATCH_PROTOCOL_DRAFT.md`).

**Exploratory follow-up queued (priority 120, below all repair and step-4 jobs):**
- **Jobs:** `120_x_e3b_swap_E1_D1_C64_s{0,1}`, arms LL and TL.
- **Plan:** frozen in `docs/ICML_DIVERSITY_SWAP_C64_PLAN.md` (d137afa).
- **Analysis:** `python3.13 -m icml27.diversity.theory_swaps --four-way`, which gives a per-seed classification.
- **If a step-4 job is queued while one of these runs,** stop the swap so step 4 is not delayed.

### Earlier (24 December 2026, 18:35 CST)

**Theory track: done** (`docs/ICML_DIVERSITY_THEORY.md` §5–8).
- **Seed-1 swap verdict: UNCLEAR.** True dynamics close 8.3 of 21.9 points (CI −7.3 to +24.0). The residual −13.5 [−24.0, −3.1] stays with the C1 cost head. With the C64 head and true dynamics it is −1.0. Seed 0: REPEATS (+28.1).
- **Step 3: DOES NOT EXPLAIN.** The fraction of extra one-step error explained by the uncovered component is −0.10 and −0.18. Novelty within covered directions predicts error better in 10/10 checkpoints.
- **Placement:** the theorem does not belong in the main paper; at most one appendix paragraph reporting the negative test.
- **Still to do:** T3. Compute U for the step-4 repaired encoders before their planning outputs are opened (`coverage.measure`).

**Smoke test of every job type: all pass.** 14 jobs, plus the guard. Report: `reports/icml27/diversity/smoke/report_2026-12-24.json`; harness `icml27/diversity/smoke_run.py`.
- **Covered:** E2 repair as 085; step-4 narrow and rich jobs at N = 1 and N = 8 with the 1p5/8p5 remedy; E3b step 4; tv3idm; seed-1 variants; E3b and E2 swaps (incl. TP).
- **Launch:** each job ran from its real `.sh` via `caffeinate -i -s /bin/zsh`, from the repo directory.
- **Isolation:** `ICML_SMOKE=/Users/Arjun/icml27_durable/smoke`, 30 steps, 2 goals. Nothing was written to real runs, data or reports (checked).
- **Step-4 jobs are written by `icml27/diversity/step4_jobs.py`.** Each job trains what its own cells need, so no job waits on another.
- **Guard:** `waitfor` waits on `DONE` (not `final.pt`) and exits 2 after 30 minutes with no live producer.
- **Watcher:** `python3.13 -m icml27.diversity.watch` exits on any failure, completion or stall.
- **Swap jobs:** `explore.resolve` knows only pilot run names, so swaps work on pilot cells only. None are planned for repaired cells.

**Queue.**
- 085 tv1_K1, tv1_K64 and tv3_K1 are training (about 0.3 s/step); tv3_K64 is pending.
- Repair chains are expected to finish around 23:30.
- **Then:**
  - apply U1–U3 and choose a setting;
  - apply the E2 floor rule (S(1,1,1) ≥ 24.9% on val, from the 085 output);
  - queue step 4 with `step4_jobs.narrow/rich`;
  - compute T3 U values as soon as each encoder exists.
- Step-4 results are expected early on 25 December, about 05:00–08:00.

### 24 December 2026, 17:55 CST: E2 repair jobs failed and were requeued

- **Failure:** at 17:48 all four 085 repair jobs failed within seconds with `NameError: r_chain`.
- **Cause:** the `explore.py` CLI block sat above the repair functions.
- **Effect:** none. No model trained, so no outcome is affected.
- **Fix:** the CLI was moved to the end of the file (commit f9f07d3), and the same four job scripts were requeued unchanged.
- **Now:** tv1_K1 is training at 0.21 s/step. Repair results are expected around 23:00–01:00, and step 4 on the afternoon of 25 December.
- **Steps 2–3 rules:** frozen in `docs/ICML_DIVERSITY_THEORY_PREREG2.md` (72f94a5). Step 2 waits for the 081 swaps.

### Theory track (24 December 2026, from 17:15 CST; user request)

- **Constraints:** CPU only, one process at a time, no queue changes, no frozen-rule edits.
- **Docs:** `docs/ICML_DIVERSITY_THEORY.md` (results) and `docs/ICML_DIVERSITY_THEORY_PREREG.md` (frozen at e17bd9e before measuring).
- **Results so far:**
  - U on the E3b pilot checkpoints: T1 PASS, T2 PASS (ρ 0.76, 0.70), but the margins are small. τ = 0.00045.
  - Seed-0 TL swap: change in the gap +28.1 [+10.4, +45.8].
- **Pending:**
  - The seed-1 swaps (081), then theory doc section 5.
  - T3: compute U for each step-4 repaired encoder before its planning output is opened. Use `coverage.measure(env, enc_run, dyn_run)` with `explore.r_enc` / `r_dyn` names.

### Earlier (24 December 2026, 16:30 CST)

**Pilot finished at 16:09. G1 = STOP**, applied exactly as written. Criterion 1 fails in both environments: E2 −6.2, E3b +5.2, against +15. Full per-replicate record: `docs/ICML_DIVERSITY_PILOT_RESULT.md`.
- **Mismatch (exploratory):** E3b E64_D1_C1 − E1_D1_C1 repeats in replicate 1.
  - r1: −21.9 [−36.5, −8.3]; r0: −19.8 [−34.4, −5.2].
  - Rescue at C64 repeats (+16.7 r1). Rescue at C1 does not (+3.1, CI includes 0).
- **Flag:** the E2 K = 64 encoders collapse within each layout, which the frozen exclusion check (overall std) does not detect. Nothing was excluded.
- **Queue:**
  - 080 (E3b TL swaps r0) is running. Next: 079 (dynerr r0+r1, encoder content r0+r1), 081 (TL swaps r1), then 085 (E2 repair, step 3).
- **Next:**
  - After 085, apply U1–U3, choose a setting, then queue step 4.
  - The user said to continue repairs and step 4 without waiting. No confirmatory runs.

### Earlier (24 December 2026, 14:00 CST)

**User decision (24 Dec, about 13:50).**
- Collapse is dropped as a contribution and cited as known (Sobal et al. 2022; PLDM App. D.1.2, verified from the PDF, p. 20).
- No "two ways" paper. The mismatch is the only main-track candidate.
- Order of work:
  1. Finish the pilot, apply G1 as written and report each seed; run the E3b replicate-1 mismatch checks, including the TL swaps.
  2. Verify the PLDM ablation table (done).
  3. Repair E2 with PLDM's across-time variance term (IDM only if needed); at most 3 settings, cutoffs fixed first.
  4. With the repaired loss, run E1_D1_C1, E64_D1_C1, E1_D64_C1 and E64_D64_C1 on E2 and E3b, one development seed each.
  5. Answer the reviewer objection (size, invisible on training layouts, offline predictor, cheap remedy).
- Decide by 28 December:
  - **GO** (update the draft protocol to the repaired loss and show it to the user before freezing) if the mismatch repeats in E3b replicate 1 AND survives the repaired loss in E3b and E2.
  - **Workshop or later conference** if it holds in E3b only.
  - **Stop the January main-track plan** if it vanishes.
- Steps 3–4 have a budget of about one day of queue time. No confirmatory run before the user replies.

**State.**
- **Pilot:** replicate 1 is running (061_*), with the last cells expected around 16:30. Then run `python3.13 -m icml27.diversity.pilot_analysis --forecast-hours H` and apply G1 exactly.
  - Replicate 0 already fails criterion 1 in both environments (E2 +1.3, E3b +10.4, against +15), which points to STOP.
- **E3b replicate-1 checks:**
  - TL swaps: queue jobs 080 (replicate 0) and 081 (replicate 1).
  - Also run `explore paired` for replicate 1 and `explore dynerr --env e3b --seeds 0,1`.
- **E2 repair:** the plan, settings (tv1, tv3; tv3idm as fallback), cutoffs U1–U3 and step 4–5 criteria are in `docs/ICML_DIVERSITY_E2_REPAIR.md`, committed before training.
  - Queue jobs 085_x_e2_repair_{tv1,tv3}_{K1,K64}_s0.
  - Baseline for U2: job 067 (E1_D1_C1 on the tr1 goals).
- **After 085:**
  - Run `content_runs` on the repaired K = 64 encoders, apply U1–U3, and choose a setting.
  - Then queue step 4 (`explore rchain`) for E2 and E3b with the chosen tag, plus the `1p5` mix cell for step 5.
- **Deferred** (`queue/deferred/`): 090 (E3 v1 TP), 065 (collapse 3× longer), 088 (baseline E2 swaps).
- **Records:**
  - Exploratory record: `docs/ICML_DIVERSITY_PILOT_EXPLORATORY.md`.
  - Prior work: `docs/ICML_DIVERSITY_PRIOR_MISMATCH.md` and `docs/ICML_DIVERSITY_PRIOR_COLLAPSE.md`.
  - Draft protocol (not frozen): `docs/ICML_DIVERSITY_MISMATCH_PROTOCOL_DRAFT.md`.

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
