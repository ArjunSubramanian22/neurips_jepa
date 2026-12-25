# E1 as a possible second environment (exploratory; written 24 December 2026, 22:30 CST)

**Status: plan only, not started.**
- It may start only if the E3b harm SURVIVES under tv1 and tv1 is valid for E3b (`docs/ICML_DIVERSITY_E2_REPAIR.md`, amendment of 21:58).
- It applies only if E2 is out, that is, if tv3idm also fails U1–U3.
- It is exploratory, on a development seed, and **cannot confirm the claim**.

## Disclosures

- **E1 failed its registered gate.** The G0 primary is the F2 cost with CEM 300/30/30 on 192 fresh goals. It scored 127/192 = 66.1% (Wilson 95% interval 59.2–72.5), against a bar of 134/192 (`docs/ICML_DIVERSITY_E1_FIX.md`).
  - It reaches 144/192 = 75.0% only with the reduced planner, CEM 300/10/30, which later stages use under the planner-budget decision.
  - The G0 failure stays reported.
- **E1 was picked after E2 failed**, and after the E3b pilot and swap results were known.
- **No E1 pilot cell has been trained or evaluated.** The E1 pool datasets `e1_K{1,8,64}_s{0,1}` were built earlier and have not been used for staged training.

## Setup (all fixed; nothing tuned)

- **Model and training:**
  - M1 with the **original loss**: prediction + 0.09 × SIGReg, with no time-variance term.
  - 20,000 steps; `pilot.train_encoder`, `train_dynamics` and `train_cost`.
  - F2 cost settings as in `pilot.COST`.
- **Data:** replicate-0 pools `e1_K1_s0` and `e1_K64_s0`, 10,000 episodes each (`pools.dataset_name`). **Seed 0.**
- **Planner:** CEM 300/10/30, horizon 5, context 2, CEM seed `pilot.CEM_SEED["e1"]` (the current reduced planner).
- **Goals:** the pilot's E1 validation goals, `pilot.val_goals("e1")`: 16 validation layouts, up to 6 goals each (E2 yielded 76, E3b 96), at goal seed 316900. They are drawn once, cached, and never used before.
- **Cells:**

  | Cell | Encoder | Dynamics | Cost |
  |---|---|---|---|
  | E1_D1_C1 | K1 | K1 | K1 |
  | E64_D1_C1 | K64 | K1 | K1 |
  | E64_D64_C64 | K64 | K64 | K64 |
  | E1_D64_C64 | K1 | K64 | K64 |

  Training implied: encoders K1 and K64; dynamics (1,1), (64,1), (64,64) and (1,64); costs (1,1), (64,1), (64,64) and (1,64).
- **Jobs:** the smoke-tested pilot ops (`pilot encoder | dynamics | cost | eval`), launched through the queue at priority 130, below every E3b job. An E1 smoke run of the same job scripts (`ICML_SMOKE`, 30 steps, 2 goals) comes first. Its success rates are not read.

## Checks, fixed now, before any E1 result exists

1. **Random-action floor.** `explore.random_floor("e1", "val")` on the same goals is computed before any cell is evaluated.
2. **Floor rule for the narrow baseline.** E1 can test the harm only if S(E1_D1_C1) ≥ floor + 15 points. Otherwise E1 is "untestable for harm" and nothing else is read from it. There is no fix and no change of N.
3. **Within-layout collapse check.** This is the failure seen in E2, applied to the K64 encoder only.
   - On the `val` probe set, the within-episode share of latent variance must be ≥ 0.30.
   - The agent-position ridge probe (raw latents, ridge 1e-2) must reach R² ≥ 0.80 on both coordinates when fit and scored on different episodes of the same layouts (`probe_diag --env e1`, split `episodes`). Probe episodes come from `explore.probe_dataset("e1", "val")`, built at probe seed 319300 (added for this plan, following base + 9300).
   - The cross-layout R² is reported but not used, since in E2 it mixed encoder failure with probe transfer.
   - If either part fails, E1 is "unusable (collapse)" and the cells are not read.
   - The check runs on the encoder alone, before any E1 cell is evaluated.

## Quantities (paired, same goals; 95% CIs by bootstrap over units, then goals; 10,000 draws)

Raw success rates are reported next to every gap.

| Quantity | Definition |
|---|---|
| Harm | S(E64_D1_C1) − S(E1_D1_C1) |
| Joint diversity | S(E64_D64_C64) − S(E1_D1_C1) |
| Rescue | S(E64_D64_C64) − S(E64_D1_C1) |
| Downstream diversity with the narrow encoder | S(E1_D64_C64) − S(E1_D1_C1) |

- **Decision on the harm:** the step-4 labels, applied descriptively.
  - SURVIVES (here: "harm present"): harm ≤ −7 points with the CI upper bound < 0.
  - VANISHES: CI lower bound > −7.
  - INCONCLUSIVE otherwise.
- **No second seed is run without the user's approval.**

## Cost

**Time** (the queue has 3 GPU slots; about 0.2–0.3 s per step when shared):
- 2 encoders at about 100 min each, run in parallel;
- 4 dynamics runs at about 100 min each;
- 4 cost heads at about 30–60 min each;
- 4 evaluations of up to 96 goals at about 20–40 min each;
- the random floor and the content check at about 15 min (CPU).

Total: **about 6–8 hours of wall time** with nothing else queued.

**Disk:**
- 4 latent caches at about 0.4 GB each (10,000 × 101 × 192, fp16);
- 10 checkpoint directories at about 0.1 GB each;
- probe datasets of 64 episodes each, small.

Total: **about 3 GB.** Free disk at writing: 308 GB.

**Money:** none. **New downloads:** none.

## Results

Not run.
