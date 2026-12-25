# E3b step 4 under the original loss: DRAFT protocol (backup, not approved, not run)

Status: **DRAFT.** Committed 25 December 2026 at the user's decision ("Draft a protocol for E3b under the ORIGINAL loss with new training seeds and new sealed layouts. Commit it as a draft and do not run it. It is the backup."). Nothing here runs without the user's explicit approval. Any change before approval is a new draft commit. After approval it is frozen.

## Why this exists

- E3b step 4 is **closed as untested** under both repaired losses (tv1 and tv3idm). They failed the validity check on both cells (27/96 and 33/96; 31/96 and 29/96; needs 62 and 72). This is not "no harm" (`docs/ICML_DIVERSITY_E2_REPAIR.md`).
- Under the original loss, E3b did not collapse: K64 has 1.2% between-layout variance (`reports/icml27/diversity/sigreg/atoms.json`). It passed validity in the pilot (71/96 and 81/96, seed 0).
- Everything evaluated so far is development data: seeds 0 and 1, the 16 validation shapes, and the tr1, tr8 and tr64 goal sets and probe sets. None of it may enter this test.

## Question and claim tested

On E3b, under the original LeWM loss (pred MSE + 0.09 SIGReg; no time-variance term, no IDM), does diversifying only the encoder (64 shapes) hurt planning compared with a narrow encoder, when dynamics and goal cost stay narrow?

## Design

- **Training seeds: 2, 3 and 4.** These are new; no run with seed ≥ 2 exists for any environment.
  - Pools come from `pools.pool("e3b", s, k)`, at layout-generator seeds 342000+, 343000+ and 344000+. The `splits` function already reserves seed 2. Seeds 3 and 4 need `seeds=(0, 1, 2, 3, 4)`. That is a code change that adds pools without moving any existing split, and it must be checked before approval.
  - New rendering: 1M transitions per (seed, K), for K ∈ {1, 64} plus the 5% remedy mix.
- **Sealed test shapes:** the 32 interpolation shapes `splits("e3b")["test_interp"]` (generator seeds 347000+).
  - They were never opened: no sealed test exists in any results file or status record. Before approval, a collision check removes any shape that appears in development data: validation, the tr1/tr8/tr64 goal sets, the probe sets, the seed 0 and 1 pools and the Phase 0 units. Removed shapes are replaced by the next distinct shape from the same generator.
  - The test goals are drawn once, by the same rule as the validation goals (`pilot.val_goals`): 6 goals per shape, 192 goals in total.
  - The goals are cached under a sealed path, and the cache's SHA-256 hash is committed before any test planning. The test is opened once.
- **Cells (per seed),** same planner as the pilot (CEM 300/10/30, horizon 5, context 2):

  | Cell | Role | Evaluated on |
  |---|---|---|
  | (1,1,1) | narrow | test, validation |
  | (64,1,1) | encoder only diversified | test |
  | (1,64,1) | dynamics only | test |
  | (64,64,1) | rescue | test |
  | (64,1p5,1) | 5% remedy | test |
  | (64,64,64) | all diversified | test, validation |

- **Validity check, before the test is opened,** on the 96 development validation goals (seed 0 thresholds; every seed must pass):
  - S(1,1,1) ≥ 62/96 and S(64,64,64) ≥ 72/96.
  - A seed that fails is reported and excluded. If fewer than 2 of the 3 seeds are valid, the test is not opened, and the result is "untested".
- **Floor:** S(1,1,1) on test is at least the random floor + 15 points (`explore.random_floor`).

## Quantities, uncertainty and rules (as in the committed step 4)

- harm = S(64,1,1) − S(1,1,1); rescue = S(64,64,1) − S(64,1,1); interaction; remedy gain = S(64,1p5,1) − S(64,1,1).
- Unit-weighted success. The 95% CI is a hierarchical bootstrap over training seeds, then test shapes, then goals within shapes: 10,000 draws, rng 0. Both shapes and seeds count toward the uncertainty.
- **SURVIVES:** harm ≤ −7 points and CI upper < 0. **VANISHES:** CI lower > −7. Otherwise **INCONCLUSIVE.**
- **Remedy works** if S(64,1p5,1) − S(64,1,1) ≥ ½·[S(64,64,1) − S(64,1,1)] (1e-9 tolerance), and rescue > 0.
- Per-seed results are always reported next to the pooled result. No seed is dropped after it has been opened.
- **T3 coverage prediction:** computed from latents with the committed τ and committed before any test output is opened.

## Baselines and tuning

- No component is tuned on this test. Planner, cost head and training settings are the pilot's, identical for all cells, so every arm gets the same zero tuning budget.

## Cost (estimate, from the pilot and step-4 logs; not measured for seeds 2–4)

- **Rendering:** about 20–30 min per pool on CPU. 3 seeds × (K1, K64, remedy mix) means 9 pools, about 3–4 h of wall time.
- **Per seed:** 2 encoders (about 1.6 h each), 5 dynamics runs, 2 cost heads, 6 test planning cells and 2 validation cells. That is about 3–4 h of wall time at 3 GPU slots.
- **Total:** about 12–16 h of wall time, and about 3 GB of RAM per job.
- **Disk:** about 4 GB per pool. That needs checking against the 100 GB free floor before approval.

## Open before approval (the user decides)

1. Number of seeds (3 proposed).
2. Whether the hierarchical bootstrap is acceptable as the primary interval with 3 seeds.
3. Whether a FAIL in the SIGReg kill test, or the planning follow-up, changes the priority of this backup.
