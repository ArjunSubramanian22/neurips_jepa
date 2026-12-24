# Planner budget non-inferiority test (frozen before running)

**Question.** Can a reduced CEM budget replace 300/30/30 without losing more than 2 points of success?

**Arms.** Both arms use 300 samples and 30 elites, horizon 5, replanning every block, context 2, and temporal-head cost.
- Full: 30 iterations.
- Reduced: 10 iterations, about 3× fewer predictor calls.

This is the only reduced configuration tested.

**Models and goals.** Single-layout M1 models `e1_home_conv_s0` and `e2_home_conv_s0` with their heads `e1_home_temporal` and `e2_home_temporal`. Goals are development goals in each nominal layout:
- E1: 384 goals, seed 314000.
- E2: 576 requested goals, seed 324000. The nominal maze has no 7+ cell pairs, so 384 goals result.

Both arms plan on identical goals with an identical CEM noise seed.

**Metric.** Paired success difference, reduced minus full, averaged with equal weight over E1 and E2. The 95% interval is a percentile bootstrap over goals within each environment (20,000 draws).

**Decision rule.** Use the reduced planner in later stages only if the lower 95% bound is at least −2 points. Otherwise keep 300/30/30 and cut scope following the ordered cut list. No other configuration is tried after seeing results.

**Limitation stated in advance.** One model per environment, so the interval covers goals but not training seeds. The decision concerns the planner, not the model.

**Analysis.** `python3.13 -m icml27.diversity.budget` writes `reports/icml27/diversity/phase0/budget_decision.json`.

## Amendment, 23 December, before any budget result

E2 was missing D4RL's velocity clip (qvel clipped to ±5 before every frame-skip-5 step). The E2 nominal data and model were rebuilt with the clip. The E2 arms run on the rebuilt `e2_home_conv_s0` with the same goals, seeds and rule. No E2 budget result had been produced before the change.

## Result (24 December, 03:45 CST)

`python3.13 -m icml27.diversity.budget` → `reports/icml27/diversity/phase0/budget_decision.json`.

| Env | Goals | Full 300/30/30 | Reduced 300/10/30 | Difference | Discordant pairs |
|---|---:|---:|---:|---:|---:|
| E1 | 384 | 242 (63.0%) | 285 (74.2%) | +11.2 | 69 |
| E2 | 384 | 277 (72.1%) | 277 (72.1%) | 0.0 | 46 |

- **Pooled, equal weight:** +5.6 points, 95% CI [+2.9, +8.3]. The lower bound is at least −2, so the decision is to **use the reduced planner (300/10/30)** in later stages.
- **Goals:** E2 produced 384 of the 576 requested goals because the E2 home maze has no long stratum, as anticipated in the protocol.
- **Limitations:**
  - One model per environment, as stated in advance.
  - The test used the original temporal head, before the E1 cost fix.
  - That more iterations hurt on E1 suggests the planner exploits cost errors. This is reported as an ablation.
