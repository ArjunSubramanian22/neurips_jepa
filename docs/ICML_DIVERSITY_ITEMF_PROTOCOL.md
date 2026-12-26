# Item F: closed-loop planning on unseen sealed layouts — PROTOCOL DRAFT (not frozen)

Status: draft written 25 December 2026, for the user's code review. Amended the same evening (user decisions, before any tuning result existed; §9). **No sealed layout is opened and no final training run is started.** Runner: `icml27/diversity/itemf.py`. Tests: `tests/test_itemf.py`, `tests/test_itemf_losses.py`. Power: `icml27/diversity/itemf_power.py` → `reports/icml27/diversity/itemf/power.json`.

## 1. Questions (unseen layouts: sealed interpolation sets, E2 327000+ and E3b 347000+)

- **(i)** Does block batching beat normal batches in E2 without hurting E3b?
- **(ii)** How does it compare with properly tuned alternatives?
- **(iii)** Does fixed 64-layout training beat the best 8-layout training?

## 2. Arms

Every arm uses the M1 model (64-pixel conv encoder, LeWM predictor, BatchNorm projector), λ = 0.09 unless tuned, AdamW lr 3e-4, a 20,000-step cosine schedule with 500 warmup steps, batch 128, and fixed total data of 10,000 episodes.

| Arm | What | Training layouts | Source and differences |
|---|---|---|---|
| a | Original loss, random batches | 64 | LeWM (arXiv 2603.19312) loss on our M1 model |
| b | Block batches, G layouts × 128/G episodes (G tuned) | 64 | Ours |
| c | Original loss + inverse-dynamics MLP on (z_t, z_{t+1}) → the 5-step action block (weight tuned) | 64 | IDM terms as in H-JEPA (2610.06805, App. K) and SMWM/NoGaussian. Ours is a 3-layer MLP (512 hidden), MSE to normalised actions, added to the full LeWM loss. H-JEPA's weight scale (100 on its loss) does not transfer, so we tune on our scale. |
| d | Original loss + PLDM across-time variance hinge, weight × mean relu(0.5 − sqrt(Var_t z + 1e-4)) (weight tuned) | 64 | PLDM (arXiv 2502.14819, App. D.1.1). Only the across-time variance term is used, added to the LeWM loss. PLDM's other VICReg-style terms and its own architecture are not used. |
| e | Temporally centred SIGReg: SIGReg on r_t = z_t − (window mean), replacing the batch-axis target (λ tuned) | 64 | TC-LeWM (Liu et al., arXiv 2607.26924, Eq. 2 and 5; default W = 4, λ = 0.09). Our window is the 4-frame training sequence, which equals their default W = 4 for four-frame sequences. Their centring-window placement is not stated; ours is the clip mean. A normality test along time (LeNEPA, as cited by MotionJEPA "LeWM-Time") is degenerate with 4 frames and is not used. |
| f | Per-layout SIGReg on **8-layout × 16-episode block batches (our sampler)**: SIGReg within each layout's 16 samples, weighted by the layout's share (1/8 each), replacing the batch-wide term (λ tuned) | 64 | jackshuxu/wm-vit-sigreg (per-environment SIGReg, 2 environments, commit 3da8e93; no licence file, so reimplemented, not copied), credited. Their additional within-clip SIGReg, NCE and EMA terms are not used. **This version uses our block sampler**, so that every layout in a batch has many samples, as each of the source's two environments did. With random batches over 64 layouts a layout averages about 2 samples, so that version is kept only as a development-only check ("fr": random batches, λ = 0.09, tuning seed, both environments; never a final arm). |
| g | 8 training layouts, random batches, strongest 8-layout recipe | 8 | Recipe from development data: J8 (joint) beats E8_D8_C8 (staged). Mean of E2 and E3b two-seed means: J8 56.5 against 51.5 (E2 34.9 / 24.5; E3b 78.1 / 78.6). |
| h | Larger batch: random, N = 512, 5,000 steps (the same 2.56 M sequences as the others), warmup 125, lr 3e-4 | 64 | No source; its collapse price at K64 N512 is about c·(1 − 1/64 + 8) ≈ 8.4 (Prop. 1), so it is predicted to avoid collapse. **Costed: about the same as arm a per pipeline, so it fits and is included.** |

**Recipe (joint or staged) for a–f and h:** one recipe for all of these arms, chosen by a fixed rule on development data before the freeze (`itemf.choose_recipe`). Arm g uses J8 (above).
- **Rule:** the mean over E2 and E3b × {K1, K8, K64 random, K64 block} of the two-seed mean of (joint − staged) layout-mean success on the validation goals. Joint if > 0, otherwise staged.
- **Inputs:**
  - pilot J1/J8/J64 against E1_D1_C1/E8_D8_C8/E64_D64_C64;
  - block J64 (`Jblock64`, queued) against block E64_D64_C64 (follow-up).
- **Known part so far (6 of 8 pairs):** E2 K1 −2.7, K8 +10.5, K64 +2.1; E3b K1 +1.0, K8 −0.6, K64 −1.6; mean +1.5.
  - The two block pairs are not yet run. The recipe is decided by the rule when they finish, before tuning.
- **Joint:** plan with the encoder's own jointly trained predictor and the temporal cost (pilot.COST) on the arm's training data.
- **Staged:** additionally train a fresh dynamics model (frozen encoder, 20,000 steps) on the same data.

## 3. Tuning (development only; runs after item 3)

- **Data:** development seed 0 pools (`{env}_K64_s0`) and the pilot's validation goals (16 layouts × 6 goals; E2 76 reachable, E3b 96). No new seed, no sealed layout.
- **Budget:** three configurations for each of b–f, fixed now, plus the development-only check fr (not selected, never final). Index 1 is the source default or our default:

  | Arm | Config 0 | Config 1 | Config 2 |
  |---|---|---|---|
  | b | G = 16 (16 × 8) | G = 8 (8 × 16) | G = 4 (4 × 32) |
  | c | IDM 0.1 | 0.3 | 1.0 |
  | d | variance 0.1 | 0.3 | 1.0 |
  | e | TC-SIGReg λ 0.03 | 0.09 (TC-LeWM default) | 0.27 |
  | f | per-layout SIGReg λ 0.03, 8 × 16 blocks | 0.09, 8 × 16 | 0.27, 8 × 16 |

- **Grid reasoning:**
  - c and d span one decade at ratio 3, ending at the earlier repair's setting. tv1 (weight 1) and tv3idm (weight 3 plus IDM 1) broke E3b, so the grid runs below them.
  - e and f bracket the LeWM λ by ×3.
  - b brackets the kill-test G.
- **Untuned:** a (LeWM default), g (J8 recipe, chosen above) and h (no knob tuned).
- **Reuse:** existing development runs with identical configurations are reused instead of retrained:
  - a: pilot `{env}_enc_K64_s0` and its D64/C64;
  - b config 1: `kill_e2_c2_s0` and `kill_e3b_block_s0` and their D64/C64;
  - g: pilot `{env}_enc_K8_s0` and `cost_E8_C8`.
- **Planning:** every configuration is planned afresh with the chosen recipe into `reports/icml27/diversity/itemf/`.
- **New runs:** 14 configurations × 2 environments = 28 pipelines, plus the fr check (2 pipelines) and 4 plan-only jobs (a and b config 1, both environments).
- **Selection rule, one shared setting per arm across E2 and E3b (`itemf.select`):**
  - Pick the configuration with the highest mean of E2 and E3b development success, among those with E3b ≥ (arm a's E3b development success − 10 points).
  - If none qualifies, take the highest E3b.
  - Ties go to config 1, then to the lower index.
  - Secondary, reported only: the best configuration per environment.
- **Limitation:** one tuning seed. Development seed-to-seed SD of one cell is about 5 points in E2 (§6), so selection among close configurations is noisy.

## 4. Final runs (after the user's code review and approval only)

- **Seeds:** three new training seeds, 3, 4 and 5, in both environments. **In E2 only, arms a, b and g also get seeds 6 and 7 (five seeds: 3–7).** Every comparison uses only the seeds both arms share (`hier_contrast`, unit-tested), so E2 b − a and b − g use 5 seeds, and every other comparison uses 3. Each has its own new pools: K64 for a–f and h, and K8 for g, built by the existing pipeline (`pools.build`).
  - `pools.splits` with seeds 0–5 leaves every existing split unchanged (checked, and unit-tested against the stored meta of seeds 0–1).
  - The new training units are disjoint from the sealed tests, validation, development units and the seed 0–2 pools.
  - **E2 seeds 6 and 7:** existing splits and seeds 3–5 are unchanged with them added, and every unit is distinct (checked). Seed 6's generator seeds lie in the validation range (326019–326097) and seed 7's lie just past the sealed interpolation set (327039–327118). Their units are distinct from validation and sealed units by key, as the collision check verifies.
  - **E3b has only 526 distinct shapes. Seeds 3–5 use almost all the remaining ones,** so no further disjoint E3b seed exists. Seed 5's generator seeds reach the numeric range of the sealed generator; units are distinct by key, as checked.
- **Arms:** 8 arms × 2 environments × 3 seeds = 48 pipelines, plus 6 for E2 seeds 6–7 of a, b and g, so **54 pipelines**, each with the selected configuration. Final job names: `260_itemf_final_{env}_{arm}_s{seed}`.
- **Sealed test:** interpolation layouts only, 32 per environment, 6 goals per layout from goal seed 327900 / 347900 (E2 drops unreachable goals, as the validation set does).
  - **Collision check before opening:** `itemf.check` (keys only; overlap 0 for both environments, unit-tested).
  - **Opened once:** `itemf.sealed_goals` refuses unless both the written approval file `docs/ICML_DIVERSITY_ITEMF_SEALED_APPROVAL.md` exists and `ICML_OPEN_SEALED=itemf-final-approved` is set.
  - The goal file's SHA-256 is logged at the first opening, and smoke mode can never open it.
  - The extrapolation sets stay sealed.
- **Planner:** the pilot planner, unchanged: CEM 300 samples / 10 iterations / 30 elites, horizon 5, context 2, the pilot's CEM seeds, and the environment step budget.

## 5. Statistics

- **Estimate:** layout-mean success, averaged over seeds.
- **Uncertainty:** hierarchical paired bootstrap (`itemf.hier_contrast`, 10,000 draws): resample seeds, then layouts, then goals within layouts, with the same draws for both arms.
- **Primary, one per environment:**
  - **E2:** b − a, superiority. The 95% CI lower bound must be > 0.
  - **E3b:** b − a, non-inferiority with a **margin of 8 points, fixed now**. The 95% CI lower bound must be > −8.
- **Secondary family, per environment:** b − c, b − d, b − e, b − f, b − h, b − g (= question iii), m = 6.
  - Holm at α = 0.05 on two-sided bootstrap p-values (2 · min tail share).
  - Every estimate and unadjusted CI is reported as well.
- **Question (iii):** b against g in each environment, inside the secondary family.
- **Every run is reported:** per arm, seed and layout, with raw success counts.
- **Failures:**
  - A non-finite loss gets the existing single retry; a second failure is reported as a failed run and is not replaced.
  - RAM stops resume from the saved state (logged).
  - A bug that affects outcomes requires a logged amendment and a rerun of every affected arm.
- **Caveat:** a seed-level bootstrap over only 3 seeds is coarse and tends to understate uncertainty. This is stated next to every result, and the per-seed values are always shown.

## 6. Power (development data only; `itemf_power.py`)

**Model:**
- Var(estimate) = (σ_seed,diff² + σ_within,test²) / n_seeds.
- σ_within comes from the bootstrap on the 16 validation layouts, scaled to 32 layouts.
- σ_seed,cell is the seed SD beyond within-seed noise, pooled over the 6 pilot cells per environment.
  - E2: 4.8 points.
  - E3b: 0, floored, so E3b power is optimistic.
- Arms are treated as independent (conservative for paired goals).

| Comparison | Development per-seed differences | Power, 3 seeds | Power, 5 seeds* |
|---|---|---|---|
| E2 (i) b − a (**5 seeds used**) | +36.5, +35.4 | ≈ 1.00 | ≈ 1.00 |
| E3b (i) non-inferiority, margin 8, true difference ≈ +0.5 | +3.1, −2.1 | 0.79 | 0.95 |
| E2 (iii) b − g (g = J8; **5 seeds used**) | +1.0, +17.2 | 0.42 (Holm worst step 0.19) | **0.62 (0.35)** |
| E3b (iii) b − g | +9.4, +5.2 | 0.66 (0.39) | 0.86 (0.66) |

\*Five disjoint seeds are impossible in E3b (shape supply).

- **Minimum detectable difference at 80% power, 3 seeds:** E2 14.6 points; E3b 8.6 points.
- **Question (iii) is underpowered** even with five E2 seeds: power 0.62 at α = 0.05, 0.35 at the worst Holm step. In E3b (3 seeds) it is 0.66 (0.39). It stays **secondary**: it is reported as an estimate with its CI, and **the paper does not make it a main claim unless its Holm-adjusted test passes**.
- Minimum detectable difference at 80% power, E2 with 5 seeds: 11.3 points.
- **(ii):** there are no development data for tuned c–f yet. The same minimum detectable differences apply, so (ii) can detect only large differences.

## 7. Compute, disk and schedule

**Measured costs, with 3 jobs running:**
- encoder at 20,000 steps: 1.58 h (E2) and 1.54 h (E3b);
- dynamics: 0.13–0.17 h;
- cost head: 0.07–0.2 h;
- planning: about 3 min on the validation goals, about 6–8 min on the sealed goals (192 goals);
- one pipeline: about 1.9 h staged and 1.75 h joint;
- pool build: about 10 min on CPU.

| Block | Pipelines | Wall clock at 3 slots |
|---|---|---|
| Items 1–3 remaining (queued now) | — | about 12 h (until about 26 Dec, 08:00) |
| F tuning (after item 3) | 28 new + 2 fr + 4 plan-only | about 19 h → **ready for review** |
| Items 4–6 (approved; while the user reviews) | — | about 15 h |
| F final (after approval) | 54 + 16 pool builds + 1 rebuild check (builds occupy a slot) | about 35 h |
| **Total from now** | | **about 81 h of queue time**, plus review time |

- **Finish:** about 29 December if approval comes by 27 December, so **January 5 is met** with about 6 days of slack (about 4 days if the RAM guard holds the queue to 2 slots).
- **No arm needs to be cut.** If time runs short, the order to cut is:
  1. h (no source baseline);
  2. f (weak by construction at K = 64);
  3. the second recipe check.
- **Disk:** 16 new pools × 12 GB = 192 GB (E2 K64 and K8 for seeds 3–7; E3b K64 and K8 for seeds 3–5). Free space is about 262 GB. Pools for at most two seeds are kept at once (≤ 96 GB).
  - **Deletion (approved by the user, 25 December, only as follows; `itemf_disk.py`, unit-tested refusals):**
    - **First, the rebuild check:** one new pool (e2_K8_s3) is rebuilt under another name, and every file's SHA-256 must match exactly (meta.json without its name field). **If they do not match, nothing is ever deleted and the user is told.** On a match, only the verified duplicate is removed.
    - Only pools named `{e2,e3b}_K{64,8}_s{3..7}`, built for item F's final runs, may be deleted.
    - A pool is deleted only after every final run using it is verified done (script in `queue/done` and complete sealed output).
    - Each deletion is logged with the pool's checksums.
    - **Never deleted:** pools for seeds 0–2, trained models, results, or anything sealed.
- **RAM (user rule):**
  - No smoke test or dataset build runs beside three training jobs. Builds and smoke tests run as queue jobs that occupy one of the 3 slots.
  - The guard releases held jobs into any free slot when free RAM is ≥ 45%. Only jobs the guard actually stopped are limited to running next to one other job.

## 9. Amendments (25 December 2026, evening; user decisions; committed before any tuning result existed)

1. **Arm f** is per-layout SIGReg on 8 × 16 block batches, with the same three λ values. This version uses our sampler. The random-batch version (λ = 0.09) is a development-only check in both environments.
2. **E2:** five training seeds (3–7) for arms a, b and g; the other arms use seeds 3–5. Comparisons use shared seeds only. Power and hours are updated (§6, §7). Question (iii) stays secondary and is not a main claim unless its adjusted test passes.
3. **Disk:** deletion follows the rule in §7 only.
4. **RAM:** the slot and guard rules are in §7.

## 10. Amendment F2 (26 December 2026; user decisions AFTER the E2 tuning scores were seen; committed before selection and before any added configuration ran)

**Logged as post hoc for tuning.** The E2 development scores were known when this was decided: f 34 and 32 goals of 76 at λ 0.09 and 0.27, f0 stopped; e 7, 5 and 23. The E3b tuning runs were still in progress, and selection had not been run.

**1. Collapsed tuning runs are results.** Two tuning runs stopped at train.py's collapsed-latents guard (validation latent_std < 1e-3):
- `F_e2_f0_s0` stopped at step 7,000, with logged SIGReg 6.4328, equal to the constant-code floor of 6.433 for groups of 16.
- `F_e2_fr_s0` stopped at step 11,000, with logged SIGReg 1.140; the predicted constant-code floor for random K64 batches is 1.144.

Neither run is retried.
- **Tuning rule (`itemf.dev_result`, used by `select`):** a configuration whose plan file is missing scores 0 in that environment and is listed as "collapsed". This applies only if its training log shows the stop: no `final.pt`, and the last validation row has latent_std < 1e-3. Any other missing file raises an error. Unit tests: `tests/test_itemf.py::test_f2_*`.
- **Final runs (`itemf.final`):** the same case is handled the same way. A final seed whose training stops for collapsed latents gets a row for every sealed goal of that environment, with success = False and status "collapsed". Its summary line says "collapsed". It enters every contrast and every bootstrap like any other seed and is not retried.
  - A FloatingPointError without the logged stop, such as a nonfinite loss after its retry, is re-raised: that is a failed job, not a result.
  - A collapsed seed's sealed goals are opened by the same single `sealed_goals` call as every other final run; nothing is opened twice.

**2. Added configurations, for fair baselines.** They are appended at index 3, so indices 0–2 are unchanged, and they enter selection under the unchanged rule (§3). selected.json marks them `added_after_e2_scores`.

| Tag | Arm | Setting | Environments | Reason |
|---|---|---|---|---|
| f3 | f | per-layout SIGReg λ 0.72, 8 × 16 blocks | E2, E3b | scale match (below) |
| e3 | e | TC-SIGReg λ 0.81 | E2, E3b | the E2 best (λ 0.27) is at the grid edge |
| frx | fr (development check) | per-layout SIGReg λ 0.72, random batches | E2 only | scale check |

- **Scale verification, before adding f3** (desk computation with the module's own `SIGReg` and `group_sigreg`; `test_f2_constant_code_price_ratio`):
  - The Epps–Pulley statistic is multiplied by the sample count, so a constant code costs e·n, with e = 0.40205 at the constant 0, its minimum.
  - **Per group of 16:** 6.4328. **Per batch of 128:** 51.462. The ratio is exactly 8.
  - Group mode weights each group by n_g/B, so the 8 × 16 block price equals the single-group price, 6.4328.
  - λ = 0.72 = 0.09 × 128/16 gives 0.72 × 6.433 = 4.63, equal to the original loss's 0.09 × 51.46 = 4.63.
- **frx stays weaker:**
  - In random K64 batches of 128, E[Σ over groups with n_g > 1 of n_g²/B] = 2.85, simulated, so the constant-code price is 1.144.
  - At λ 0.72 the price is 0.82, still 5.6× below the original 4.63.
  - **So the paper may not claim that per-layout SIGReg fails on random batches in general,** only that it failed at the settings tested.
- **Cost:** 5 tuning jobs at about 1.6 h each, 8 job-hours. They run in the queue before selection.
- **Edge rule for the report:** selected.json records `selected_at_grid_edge` per arm. The ready-for-review report says if any winner, including the added ones, is still at an edge.

**3. Other arms: scale and edge check (desk; nothing changed without the user's approval).** This is reported in the ready-for-review note. Arm c's E2 best (IDM 0.1) is at the lower edge, and its IDM loss is flat, so it is raised as a question.

## 8. Not done here

- Item G stays on hold.
- No sealed layout is opened.
- No final training run is started.
