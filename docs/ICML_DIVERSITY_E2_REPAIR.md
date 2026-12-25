# E2 repair and mismatch challenge (exploratory, development data; cutoffs fixed before training)

Written 24 December 2026, before any repaired model was trained. Development data only: replicate-0 pools (`{env}_K{k}_s0`), the pilot's validation goals, and the exploratory probe and goal sets. Not confirmatory. Code: `icml27/diversity/train.py` (`time_var`, `time_margin`, `idm`) and `icml27/diversity/explore.py` (`REPAIR`, `r_chain`, `content_runs`, `mix_dataset`).

The collapse itself is a known failure: Sobal et al. 2022 (arXiv 2211.10831), fixed by PLDM's across-time variance term (arXiv 2502.14819, App. D.1.1–D.1.2, verified from the PDF, p. 20). Here it is used only as a tool.

## Repaired loss

The LeWM loss is unchanged (prediction MSE + 0.09 × SIGReg), plus PLDM's across-time variance hinge:

> L_tv = w · mean_{b,j} relu(m − sqrt(Var_t z_{b,t,j} + 1e-4))

Var_t is taken over the 4 frames of each training sequence (t, t+5, t+10, t+15).

**Margin m = 0.5**, fixed from measurements of existing encoders before any repaired training. The table shows the mean per-dimension std within a 4-frame window, and the hinge at m = 0.5:

| Encoder | Window std | Hinge at 0.5 |
|---|---|---|
| E2 K = 1, on its own layout | 0.72 | 0.055 (nearly inactive) |
| E2 K = 64 (collapsed) | 0.01 | 0.49 (maximal) |
| E3b, all K | ≈ 0.44 | ≈ 0.14 |

**Settings.** At most 3; the same loss for K = 1 and K = 64:

| Tag | Weight w | IDM | When |
|---|---|---|---|
| tv1 | 1 | none | first |
| tv3 | 3 (about PLDM's ratio of variance-across-time to prediction weight) | none | first |
| tv3idm | 3 | MLP on (z_t, z_{t+1}) → 5-step action block, weight 1 | only if neither tv1 nor tv3 passes |

## Usability cutoffs for E2 (all must hold, replicate 0)

**U1. The K = 64 encoder keeps the ball.** On the `val` probe set (16 unseen layouts):
- within-episode share of latent variance ≥ 0.30;
- ball-position ridge-probe R² ≥ 0.80 on both coordinates, fit on half the layouts and scored on the other half.

For reference: the baseline K = 64 scores 3e-5 with strongly negative R², and the baseline K = 8 scores 0.58 with R² 0.96 / 0.88.

**U2. K = 1 still plans on its own layout.** Cell (1, 1, 1) on the 32 `tr1` goals must score both:
- ≥ 60% success;
- no more than 10 points below the baseline (1, 1, 1) on the same goals (job 067).

**U3. The all-64 cell beats random actions on unseen layouts.** Cell (64, 64, 64) on the 76 validation goals must score both:
- ≥ 25% success;
- a Wilson 95% lower bound above 9.9%, the random-action floor measured on these goals.

**Selection.**
- If more than one setting passes, choose the one with the highest (64, 64, 64) validation success; a tie goes to the smaller weight.
- If none passes, run tv3idm once.
- If tv3idm also fails, E2 is unusable, and the mismatch question rests on E3b only.

## Step 4: does the mismatch survive the repaired loss?

**Amended 24 December 2026, 13:45 CST, at the user's instruction, before any step 4 model was trained.** The pilot, G1 and U1–U3 are unchanged.

With the chosen setting, train cells (1, 1, 1), (64, 1, 1), (1, 64, 1) and (64, 64, 1) on E2 and on E3b, replicate 0 (one development seed). Evaluate them on the validation goals. The narrow level N is 1, except in E2 under the floor rule below.

**Reported in every environment, all as paired differences on the same goals with 95% CIs** (bootstrap over units, then goals within units). The rescue alone does not support the claim that a diverse encoder hurts.

| Quantity | Definition |
|---|---|
| Harm | S(64, N, 1) − S(N, N, 1) |
| Rescue | S(64, 64, 1) − S(64, N, 1) |
| Interaction | [S(64, 64, 1) − S(N, 64, 1)] − [S(64, N, 1) − S(N, N, 1)] |

**Decision on the harm, per environment:**
- **SURVIVES:** harm ≤ −7 points and the CI upper bound < 0.
- **VANISHES:** the CI excludes a harm of 7 points or more (lower bound > −7).
- **INCONCLUSIVE:** anything else. The affected cells get a second development seed (replicate 1), and both seeds are reported. Inconclusive is never read as a pass.

**E2 floor rule.** E2 can test the harm only if the narrow baseline S(N, N, 1), under the repaired loss and on the 76 validation goals, beats the random-action floor (9.9%) by at least 15 points, i.e. S ≥ 24.9%.
- If the narrow baseline at N = 1 fails this, E2 is reported as "untestable for harm at N = 1", not as "mismatch vanished". The one fix below is then applied.
- If the narrow baseline still fails after the fix, E2 is "untestable for harm" and the question rests on E3b.

**The one fix, chosen on development data: N = 8 as the narrow level in E2.**
- Every E2 cell becomes (8, 8, 1), (64, 8, 1), (8, 64, 1) and (64, 64, 1), with the same loss, steps, goals and planner.
- Basis, from pilot E2 rows (old loss, validation goals), with the random floor split by stratum (goals 3–4 cells apart / 5–6 / 7+): 15.6 / 7.8 / 0%.

  | Cell | Seed 0 | Seed 1 | By stratum, seed 0 / seed 1 |
  |---|---|---|---|
  | E1_D1_C1 | 6.6% | 21.1% | 9 / 6 / 0 and 25 / 25 / 0 |
  | E8_D8_C8 | 23.7% | 21.1% | 38 / 19 / 0 and 31 / 19 / 0 |

- The alternative, closer goals, was rejected because random success rises with them: on 3–4-cell goals the K = 1 cell scores 9 and 25% against 15.6% for random actions. A K = 1 encoder does not transfer to unseen mazes at any distance.
- **Added time:** one repaired K = 8 encoder (about 100 minutes, in parallel with other jobs); dynamics (8, 8), (64, 8) and (8, 64); cost (8, 1); four evaluations. About 2 hours of wall time.

## Step 5: what the result adds beyond "narrow dynamics fails on unfamiliar latents"

All exploratory, on replicate 0 with the chosen loss, in each environment where the harm is testable:

1. **Size:** the harm, rescue and interaction above, in points and relative to S(N, N, 1).
2. **Invisible on training layouts:**
   - Cells (N, N, 1) and (64, N, 1) on goals drawn on the narrow layouts: the `tr1` goals for N = 1. For N = 8, new goals on training layouts 0–7 are drawn in the same way.
   - The same comparison of rollout error on the matching probe set.
3. **Offline predictor:**
   - The relative 5-block rollout error on held-out probe layouts (`dynerr`, `val`) for every dynamics run.
   - Does the ratio (E64, D_N) / (E_N, D_N) predict the sign and size of the harm across environments, seeds and losses?
   - Its rank correlation with success, over all dynamics runs, is reported.
4. **Cheap remedy, control fixed now:**
   - Dynamics data D_Np5: 5% of the episodes (500) replace narrow episodes. The narrow layouts keep 9,500 episodes, split evenly as in D_N, at the same total of 10,000 episodes and the same 20,000 steps.
   - The 500 come only from training layouts 24–63 of the replicate (12 or 13 each). Never from the narrow layouts, never from layouts 8–23 (used as the `tr64` evaluation goals and probes), and never from any validation or test layout.
   - Cell (64, Np5, 1) is compared with (64, N, 1) and (64, 64, 1). The remedy "works" if it recovers at least half the gap from (64, N, 1) to (64, 64, 1).

## Correction (item 5 of the 24 December amendment)

Rechecked against the PLDM PDF, arXiv 2502.14819v4, p. 20, App. D.1.2. The column order is Two-Rooms, then Diverse Maze.
- Removing time-similarity (δ) gives 71.0 on Two-Rooms and **95.6** on Diverse Maze. It barely matters on the diverse maze.
- The terms that matter most on Diverse Maze are covariance (β, 7.8) and variance (α, 11.4).
- Any statement that time-similarity matters most on the diverse maze is wrong. The table in `docs/ICML_DIVERSITY_PRIOR_COLLAPSE.md` matches the PDF.

## Forecast

**Encoders:** E2 needs 4 (tv1 and tv3 × K = 1 and 64), plus up to 2 for tv3idm. E3b needs 2.

**Dynamics, costs and evaluations:** minutes to tens of minutes each.

**Total** (plus about 2 hours if the E2 N = 8 fix is needed): about 8 encoder trainings at about 100 minutes each with 3 shared slots. That is about 5–6 hours of wall time, plus about 3 hours of dynamics, cost, evaluation and mix-dataset builds. Overall about one day of queue time, behind the pilot and the E3b replicate-1 checks.

## Results (repair selection, 24 December 2026, 23:45 CST)

| Setting | U1: within-episode share; ball R² (x / y) | U2: (1,1,1) tr1 | U3: (64,64,64) val | S(1,1,1) val |
|---|---|---|---|---|
| tv1 | 0.425; 0.786 / −0.106, **FAIL** | 23/32 = 71.9%, pass | 21/76 = 27.6% (lower bound 18.8%), pass | 5/76 = 6.6% |
| tv3 | 0.372; −4.8 / −14.7, **FAIL** | 25/32 = 78.1%, pass | 13/76 = 17.1% (lower bound 10.3%), **FAIL** | 7/76 = 9.2% |
| tv3idm | 0.563; 0.969 / 0.973, pass | 24/32 = 75.0%, pass | 32/76 = 42.1% (lower bound 31.6%), pass | 5/76 = 6.6% |

- **Chosen: tv3idm,** the only setting that passes.
- **E2 floor rule fails at N = 1,** so the N = 8 fix applies.
- **Step 4 results:** see below.

## Step 4 results: E2 (tv3idm, N = 8, seed 0; opened 25 December about 02:02 CST, after T3 was committed in 5fb068f)

- **Output:** `reports/icml27/diversity/step4/step4_e2_tv3idm_N8_s0.json`.
- **Floor rule (checked first): FAIL.** S(8,8,1) on val = 14/76 = 18.4% (unit-weighted 20.8%), below the 24.9% needed.
  - The fix (N = 8) has been applied once, so **E2 is "untestable for harm"** and the question rests on E3b.
  - No further fix is tried.
- **Raw success, validation goals (76):**

  | Cell | Success | Unit-weighted |
  |---|---|---|
  | (8,8,1) | 14/76 | 20.8% |
  | (64,8,1) | 17/76 | 24.0% |
  | (8,64,1) | 24/76 | 33.9% |
  | (64,64,1) | 28/76 | 40.1% |
  | remedy (64,8p5,1) | 21/76 | 29.2% |

  On the narrow-layout goals (tr8, 34 goals): (8,8,1) 16/34 and (64,8,1) 20/34.
- **Quantities, reported but not decisive** because of the floor. Points, paired 95% CI:
  - harm S(64,8,1) − S(8,8,1): +3.1 [−10.9, +17.2];
  - rescue S(64,64,1) − S(64,8,1): +16.1 [+0.5, +32.3];
  - interaction: +3.1 [−18.2, +25.0];
  - remedy gain S(64,8p5,1) − S(64,8,1): +5.2 [−6.2, +17.2]. It recovers 32% of the gap, so it **does not work** by the committed rule (≥ 50%). Remedy minus half the gap: −2.9 [−14.3, +8.6];
  - harm on the narrow layouts: +12.5 [−20.8, +44.8].
- **T3:**
  - Predicted HARM (ΔU = 0.128 ≥ τ = 0.00045) and RESCUE.
  - The harm is not scored (untestable).
  - The rescue is a hit by the sign of the point estimate (+16.1).

## Speculative starts (24 December 2026, about 21:10 CST, at the user's instruction)

These are for speed only. **The U1–U3 cutoffs, the selection rule, the E2 floor rule and the fallback order are unchanged.**

- **Runs started early.** Encoder training only, through the queue, with the committed settings, seeds, data and run names (`explore.r_enc`, `REPAIR[tag]`, `pilot.STEPS`, pool `e2_K{k}_s0`):
  1. `e2_enc_K8_s0_tv3`, needed only if tv3 is selected (E2 N = 8 fix);
  2. `e2_enc_K64_s0_tv3idm`, needed only if tv1 and tv3 both fail (fallback).
- **No results are read early.** No probe, rollout error, success rate or other result from these runs is computed or read until the committed rule calls for that run. Checking that training runs and that losses are finite is allowed.
- **Resolution, when U1–U3 are applied to tv3:**
  - The run that is not needed is discarded unread, moved to `/Users/Arjun/icml27_durable/discarded/`, and listed in `docs/ICML_DIVERSITY_STATUS.md`.
  - The needed run is reused by its step-4 or fallback job. A guard makes that job wait while the speculative job is still training the same encoder, so no second copy is started.
- **Throttle.** If tv3_K64's seconds per step rise by more than 15% after a speculative start, or free RAM falls below 30%, the newest speculative job is stopped. The running seed-1 swap is never stopped.

## Amendment: decision if tv3idm fails (24 December 2026, 21:58 CST, the user's decision)

**Committed before any tv3idm result was read.** At 21:58 the two tv3idm jobs (`085_x_e2_repair_tv3idm_K{1,64}_s0`) were still training. No tv3idm output file existed, and nothing from them had been read. The tv1 and tv3 results were known: both failed (see Results in `docs/ICML_DIVERSITY_STATUS.md`).

**If tv3idm passes U1–U3:** follow the committed plan unchanged, for E2 and E3b.

**If tv3idm fails:**
1. **E2 is out.** It is recorded as unusable under all three settings (tv1, tv3, tv3idm). No further tuning.
2. **E3b step 4 uses tv1 as the primary loss.**
   - **Why tv1:** it came closest to the E2 cutoffs, passing U2 and U3 and failing only U1. It was chosen from E2 results only, before any repaired E3b result existed.
   - **Not a validated repair:** tv1 failed U1, and E3b did not show the E2 collapse. The only question is whether the E3b harm survives this change of loss.
3. **E3b validity check, fixed now.** With tv1, seed 0, each cell must score no more than 10 points below its original seed-0 pilot rate on the same 96 validation goals:
   - the narrow cell E1_D1_C1;
   - the diverse cell E64_D64_C64.

   If either misses, tv1 is "invalid for E3b", and its step-4 results are evidence neither for nor against the harm.
4. **Rules unchanged:**
   - the SURVIVES / VANISHES / INCONCLUSIVE rules;
   - all committed step-4 cells, at N = 1: (1,1,1), (64,1,1), (1,64,1), (64,64,1), the narrow-layout goals, and the 5% remedy (64,1p5,1);
   - the second-seed rule.

   Raw success rates are reported next to every gap.
5. **Robustness:** after tv1 is complete, the same E3b cells are run with tv3idm. Both are reported whatever they show, and the better one is never picked. If the two disagree, the claim is "depends on the loss".

**E1 as a possible second environment** (only if E2 is out):
6. An exploratory E1 plan is written and committed while the GPU jobs run (`docs/ICML_DIVERSITY_E1_EXPLORATORY.md`).
7. It is started only if the E3b harm SURVIVES under tv1 (and tv1 is valid for E3b). It is exploratory and cannot confirm the claim.

**Diagnostic, no rule changes.** Check the ball-probe code, and report R² on held-out episodes from the training layouts as well. If a code bug is confirmed: fix it, rerun the probe for every setting, and report it. Otherwise the frozen verdicts stand.

**Operating limits:**
- Keep the 30% free-RAM limit.
- Use the smoke-tested job scripts, and smoke-test any new job type first.
- Run overnight without waiting for the user.
- Start nothing confirmatory.

### Validity thresholds (computed 22:40 from the known pilot seed-0 rates, before any repaired E3b run)

| Cell | Pilot seed 0, 96 validation goals | tv1 must score at least |
|---|---|---|
| E1_D1_C1 | 71/96 = 74.0% | 64.0%, i.e. ≥ 62/96 |
| E64_D64_C64 | 81/96 = 84.4% | 74.4%, i.e. ≥ 72/96 |

**How the cells are run:**
- (64,64,64) is not a step-4 cell. It is added to the rich job (`step4_jobs.rich(..., validity=True)`), so the K64 tv1 encoder is still trained by one job only.
- E1_D1_C1 is the narrow job's (1,1,1) cell.

### Probe diagnostic (22:15; no rule change)

**Method.** `icml27/diversity/probe_diag.py` writes `reports/icml27/diversity/explore/probe_diag_e2.jsonl`. It was run on the tv1, tv3, baseline K64 and baseline K8 encoders, on the `val` probe set and on `tr64_s0` (16 of the K64 pool's own training layouts, fresh episodes).

**Code check.**
- The frozen U1 computation reproduces the logged numbers exactly: tv1 0.79 / −0.11; tv3 −4.8 / −14.7; baseline K8 0.96 / 0.88.
- The state used is the ball's MuJoCo position (qpos), aligned frame by frame with the latents.
- **No code bug was found. The frozen verdicts stand.**

**What the numbers show.** R² is for x / y; "same-layout episodes" means fit on half the episodes of each layout and scored on the other half (raw latents, ridge 1e-2).

| Encoder | Cross-layout (frozen U1), val | Cross-layout, own training layouts | Same-layout episodes, val | In-sample |
|---|---|---|---|---|
| tv1 K64 | 0.79 / −0.11 | −0.04 / −1.84 | 0.99 / 0.98 | 1.00 / 0.99 |
| tv3 K64 | −4.8 / −14.7 | −15.0 / −19.5 | 0.49 / 0.50 | 0.63 / 0.65 |
| baseline K64 (collapsed) | −3.8e4 / −1.9e4 | −1.5e5 / −3.1e4 | 0.24 / 0.12 | 0.49 / 0.33 |
| baseline K8 | 0.96 / 0.88 | 0.94 / 0.97 | 1.00 / 1.00 | 1.00 / 1.00 |

- **tv1** encodes the ball linearly within a layout, but in a layout-dependent way. The cross-layout probe fails even on its own training layouts, so this is not extrapolation to unseen layouts.
- **tv3** encodes the ball only weakly even within a layout: in-sample R² is about 0.6. Its extreme cross-layout values are partly the near-unregularized probe extrapolating. With standardized latents they are about −2 to −10, still failing.
- **Both encoders fail for reasons in the encoder itself, not in the probe code.**

## Amendment: E3b validity check for tv3idm (25 December 2026, 00:41 CST, the user's decision)

**Committed before any step-4 planning output was opened, for E2 or E3b.** Since step 4 was queued at 23:45, only the following have been read:
- the queue log and run-directory names;
- the T3 latents: U for e2 E64_D8 and E64_D64, committed 5f0eea7.

No `plan_Rtv3idm_*` file from the 090 jobs, and no summary row from them, has been opened.

1. **Validity check for tv3idm on E3b,** with the same cutoffs as the tv1 branch: E1_D1_C1 ≥ 62/96 and E64_D64_C64 ≥ 72/96 on the 96 validation goals.
   - If either fails, report "tv3idm invalid for E3b", not SURVIVES or VANISHES. Every cell is still reported.
   - E1_D1_C1 is the narrow job's (1,1,1) cell.
   - E64_D64_C64 is not in the queued jobs. It is added as one evaluation (`rchain e3b tv3idm "64,64,64" val`, which trains cost (64,64)). It starts only after both 090 E3b jobs have finished.
2. **If tv3idm is invalid for E3b,** the planned tv1 E3b jobs run with the same validity check: `narrow("e3b",0,"tv1",1)` and `rich("e3b",0,"tv1",1,validity=True)`. Both settings are reported, and the better one is never picked.
3. **E1 exploratory pilot** (`docs/ICML_DIVERSITY_E1_EXPLORATORY.md`, unchanged, all disclosures kept). It starts only if all three hold:
   - E3b is valid;
   - its harm SURVIVES;
   - E2 is "untestable for harm" or INCONCLUSIVE. For an inconclusive E2, the committed second seed runs first.
4. **Unchanged:** the harm rule, the floor rule, the T3 rule and the running jobs. The last T3 value (e2 E8_D8) and its predictions are committed before any E2 output is opened. The E3b T3 values are committed before any E3b output is opened.

## Decision (25 December 2026, about 02:15 CST, the user)

- **E2 verdict accepted: untestable for harm.** No further E2 rescue attempts.
- **E3b continues exactly as committed:** its jobs, the validity check, the T3 commit and the readout.
- **E1 and any second step-4 seed are held until the SIGReg kill test is done** (`docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md`). This holds even if E3b meets E1's start conditions, and it overrides item 3 of the 00:41 amendment.
- **The E3b layout-dependence probe is skipped.**

## Step 4 results: E3b (tv3idm, N = 1, seed 0; opened 25 December about 02:50 CST, after T3 was committed in 5cfa783)

- **Output:** `reports/icml27/diversity/step4/step4_e3b_tv3idm_N1_s0.json`.
- **Validity check (checked first): FAIL on both cells, so "tv3idm invalid for E3b".**

  | Cell | tv3idm | Needed | Pilot seed 0 (original loss) |
  |---|---|---|---|
  | E1_D1_C1 | 31/96 | ≥ 62/96 | 71/96 |
  | E64_D64_C64 | 29/96 | ≥ 72/96 | 81/96 |

  The repaired loss roughly halves E3b planning success. On its own training layout (tr1, 48 goals) the narrow cell scores only 14/48.
- **Reported, but not evidence for or against the harm:**
  - **Raw success, 96 validation goals (unit-weighted %):**

    | Cell | Success | Unit-weighted |
    |---|---|---|
    | (1,1,1) | 31/96 | 32.3% |
    | (64,1,1) | 28/96 | 29.2% |
    | (1,64,1) | 32/96 | 33.3% |
    | (64,64,1) | 29/96 | 30.2% |
    | remedy (64,1p5,1) | 26/96 | 27.1% |
    | (64,64,64) | 29/96 | 30.2% |

    On tr1 (48 goals): (1,1,1) 14/48, (64,1,1) 17/48.
  - **Contrasts** (points, paired 95% CI):
    - harm: −3.1 [−13.5, +6.2];
    - rescue: +1.0 [−7.3, +10.4];
    - interaction: 0.0 [−12.5, +13.5];
    - remedy gain: −2.1 [−11.5, +7.3]. The "recovered fraction" (−2.0) is meaningless with a +1.0 gap, so the remedy does not work;
    - harm on tr1 goals: +6.2 [−6.2, +18.8].
- **T3:**
  - Prediction: NO HARM (ΔU = −0.00007 < τ) and RESCUE (U 0.00577 against 0.00584).
  - The harm is not scored: the setting is invalid.
  - The rescue sign matches (+1.0), but a hit under an invalid setting carries no weight.
- **Next (committed amendment of 00:41, item 2):** run the tv1 E3b jobs with the same validity check, then report both settings. Neither is picked.

## Step 4 results: E3b (tv1, N = 1, seed 0; opened 25 December about 05:00 CST, after T3 was committed in 54fdca6)

- **Validity: FAILS on both cells, so the tv1 setting is invalid for E3b and the harm is not scored.**

  | Cell | tv1 | tv3idm | Needed | Pilot seed 0 (original loss) |
  |---|---|---|---|---|
  | E1_D1_C1 | 27/96 | 31/96 | ≥ 62/96 | 71/96 |
  | E64_D64_C64 | 33/96 | 29/96 | ≥ 72/96 | 81/96 |

  Both repaired losses fall to about a third of the pilot rate on E3b. Neither is picked over the other.
- **Reported, but not evidence for or against the harm:**
  - **Raw success, 96 validation goals (unit-weighted %):**

    | Cell | tv1 | tv3idm |
    |---|---|---|
    | (1,1,1) | 27/96 (28.1%) | 31/96 (32.3%) |
    | (64,1,1) | 34/96 (35.4%) | 28/96 (29.2%) |
    | (1,64,1) | 27/96 (28.1%) | 32/96 (33.3%) |
    | (64,64,1) | 31/96 (32.3%) | 29/96 (30.2%) |
    | remedy (64,1p5,1) | 29/96 (30.2%) | 26/96 (27.1%) |
    | (64,64,64) | 33/96 (34.4%) | 29/96 (30.2%) |

    On tr1 (48 goals) under tv1: (1,1,1) 16/48, (64,1,1) 15/48.
  - **Contrasts under tv1** (points, paired 95% CI; harm = S(64,1,1) − S(1,1,1), so negative means the diverse encoder is worse):
    - harm: +7.3 [0.0, +15.6]. The sign is opposite to tv3idm's −3.1 [−13.5, +6.2];
    - rescue: −3.1 [−10.4, +3.1];
    - interaction: −3.1 [−13.5, +7.3];
    - remedy gain: −5.2 [−13.5, +1.0]; remedy minus half the gap: −3.6 [−10.4, +2.6]. The "recovered fraction" (1.67) is meaningless with a negative gap, so the remedy does not work;
    - harm on tr1 goals: −2.1 [−14.6, +10.4].
- **T3 (tv1):**
  - Prediction: NO HARM (ΔU = −2.2e-5 < τ) and RESCUE.
  - The harm is not scored: the setting is invalid.
  - The rescue is scored a miss by the committed script (rescue −3.1). As with tv3idm, a score under an invalid setting carries no weight.
- **Consequence under the committed rules:**
  - E3b step 4 is untestable under both repaired losses.
  - E1's start condition (E3b valid with harm SURVIVES) is not met.
  - Nothing confirmatory is queued. Next steps wait for the user.

## Decision (25 December 2026, the user)

1. E3b step 4 is **closed as invalid** under both repaired losses. It is reported as **untested**, never as "no harm".
2. A protocol for E3b under the original loss, with new training seeds and new sealed layouts, is drafted as the backup and is not run: `docs/ICML_DIVERSITY_E3B_ORIGINAL_PROTOCOL_DRAFT.md`.
3. SIGReg direction: GO for one reduced kill test (`docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md`). The E1 swaps and second step-4 seeds stay on hold.
