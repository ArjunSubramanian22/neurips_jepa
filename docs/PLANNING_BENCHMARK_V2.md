# Planning benchmark v2

v2 is a separate protocol from `planning_benchmark_v1`. This pass did not edit `configs/experiments/planning_benchmark_v1.yaml`, `scripts/run_planning_benchmark.py`, or `experiments/runs/planning_benchmark_v1`.

v1, on the legacy integrator, scored report goals at 0% learned-model MPC success, 20% oracle CEM success, and 100% privileged-heuristic success. Its search was horizon 4, population 24, and 3 iterations, and a 4-step legacy goal moved the centroid by about `1e-4`. v2 asks whether a high-excitation goal and a predeclared search grid make the oracle problem well posed. It does not try to raise a score after seeing the outcome.

## What is frozen

The protocol file is `configs/experiments/planning_benchmark_v2.yaml`. A copy is `experiments/runs/planning_benchmark_v2/protocol.yaml`. SHA-256 `a36d5b2b3b4c0b1f632bf74ce02c46aeba3ae08eae93a40500b381753c35f9f2`, which matches `cem_freeze.json`.

| Choice | Value |
| --- | --- |
| Environment | `mpm_high_excitation`: gain 3200, damping 0.01, 64×64, action dim 4 |
| Dump used for action moments | `outputs/physics_mpm_high`, train episodes `0:1440` |
| Sealed dump test | episodes `1620:1800`, not read |
| Goal | one in-distribution push held for 6 frames |
| Tasks | center, region, configuration, bar orientation |
| Success | final distance ≤ 25% of the initial distance |
| Action box, every controller | contact `[0.08, 0.92]`, force `[-1.2, 1.2]` |
| Search grid | `search_v1` (population 24, 3 iterations) and `search_wider` (48, 4) |
| Horizon | 6, equal to the script length and the environment budget |

Goal seeds, fixed before scoring:

| Role | Seeds | Used |
| --- | --- | --- |
| Smoke | 9000 | Pipeline check only. Not a selection split. |
| Development | 100, 101, 102, 103 | Oracle grid and the scripted reachability check. |
| Validation | 110, 111, 112, 113 | Not run. |
| Final | 120, 121, 122, 123 | Sealed. The runner refuses `--role final`. |

Stiffness cycles through 18, 70, and 220. Geometry cycles through disk and bar, except bar orientation, which stays a bar. The bar push is shifted 0.12 off the centroid along the force normal so a rotation is available. Scripted actions are clipped into the shared action box before the goal is recorded, so a planner is allowed to emit them. `planner_view` does not include those actions.

Controllers share that action box and the same 6 environment steps. Random, mean-action, and the heuristic propose once per step. Oracle and, later, learned controllers share one CEM configuration. The mean action is the training-split mean, not a hand-written zero. The heuristic reads particle positions. The oracle reads the true simulator. A learned controller would see the current image and the goal image. The scripted replay is a diagnostic, not a competitor: it checks that the goal is reachable.

Unready goals are kept. Status priority is nonfinite simulation, then more than half the particles on the position clip, then identical start and goal images, then motion below the floor, then ready. The position floor is 0.002 and the angle floor is 0.01 rad. The first draft used 0.01 and 0.05. Smoke seed 9000, before any development seed, showed a constant in-distribution push moving the centroid by 0.0065 and the bar by 0.024 rad. The floor was lowered to sit under that observation and above the legacy `1e-4` scale. Development seeds were not used for that edit.

## Consistency

`experiments/runs/planning_benchmark_v2/consistency.json` passed.

- Environment fields match the high-excitation yaml.
- Actions are float32 `(1800, 15, 4)`. Observations are uint8 `(1800, 16, 3, 64, 64)`.
- Moments use episodes `0:1440` only. Mean `[0.502558, 0.428874, 0.012822, -0.013005]`, population std `[0.081836, 0.058878, 0.396675, 0.386017]`.

## Smoke, seed 9000

Not used to choose CEM. Tiny search: population 4, 1 iteration, same 6-step task. Output: `experiments/runs/planning_benchmark_v2/smoke/`.

| Controller | Scored | Success | Mean normalized progress |
| --- | ---: | ---: | ---: |
| Scripted replay | 4 | 4 | 1.00 |
| Random | 4 | 1 | -0.14 |
| Training-mean action | 4 | 0 | -0.00 |
| Privileged heuristic | 4 | 2 | 0.53 |
| Oracle, tiny search | 4 | 0 | 0.52 |

The scripted replay ends on the goal (final distance 0) in all four tasks. The one random success is the center-target draw on this single seed. The heuristic solves center and region and misses configuration and bar orientation. The tiny oracle search reduces distance by about half and does not meet the 25% rule. None of these rows entered selection.

## Oracle development

16 goals (4 tasks × seeds 100–103) × 2 searches, plus one scripted replay per goal. Wall clock 1015 seconds. Raw rows: `experiments/runs/planning_benchmark_v2/development_oracle/episodes.jsonl`.

Three goals are below the floor and stay in the file, unscored:

| Task | Seed | Stiffness | Initial distance |
| --- | --- | ---: | ---: |
| configuration | 101 | 220, bar | 0.00178 |
| bar orientation | 100 | 70 | 0.00021 rad |
| bar orientation | 103 | 70 | 0.00836 rad |

On the other 13 goals the scripted replay succeeds every time, with final distance 0. Those goals are reachable by an action sequence inside the planner bounds.

Both CEM settings time out on all 13 scored goals. Success rate 0. Mean normalized progress is 0.597 for `search_v1` and 0.576 for `search_wider`. Progress of 0.75 would meet the success rule. The best single `search_v1` episode reached 0.748. The median was 0.581. Twelve of thirteen `search_v1` episodes passed 0.50 progress, and none passed 0.75. The wider budget was not closer: its best episode was 0.713, and its mean final/initial distance was worse (0.424 versus 0.403).

Per-task mean progress under `search_v1`: bar orientation 0.708 (2 scored), region 0.630 (4), configuration 0.575 (3), center 0.526 (4).

The predeclared rule still freezes a config when every success rate is zero. `search_v1` wins on mean final/initial distance, then would also win on cumulative cost and on the smaller budget. `experiments/runs/planning_benchmark_v2/cem_freeze.json` records:

- `selected_config`: `search_v1`
- `oracle_clears_any_development_goal`: false
- `oracle_success_rate`: 0.0
- `validation_rows_read`: false
- `final_rows_read`: false
- `learned_controllers_ran`: false

No third search was added after these scores. The wider predeclared budget already failed to improve on the v1 budget, so the development evidence does not say “the oracle only needs more samples in this range.” It says the scripted push reaches the goal in six steps, and closed-loop CEM with a correct task-distance cost gets a bit over half of that reduction and then stops.

## Learned controllers

Validation seeds 110–113 were scored later under this frozen budget. That run did not edit `cem_freeze.json` and did not score final seeds. The results, the RSSM image-goal qualification, and the paired intervals are in `docs/PLANNING_BENCHMARK_V2_LEARNED.md`.

## What was not run

- Final seeds 120–123. `--role final` exits before scoring.
- Learned checkpoints were not part of the oracle development grid, so they did not choose the CEM budget.

## Code

| Piece | Role |
| --- | --- |
| `configs/experiments/planning_benchmark_v2.yaml` | Predeclared protocol |
| `src/planning_v2.py` | Goals, dump checks, metrics, development-only selection |
| `scripts/run_planning_benchmark_v2.py` | Smoke and oracle development runner |
| `tests/test_planning_benchmark_v2.py` | Snapshot restore, action scale, goals, oracle ranking, selection guards |
| `configs/experiments/planning_benchmark_v2_learned.yaml` | Validation protocol for the frozen budget |
| `scripts/run_planning_benchmark_v2_learned.py` | Learned, oracle, and control evaluation |
| `src/mpc.py`, `src/planning.py`, `src/planning_tasks.py` | Reused CEM, closed loop, and task distances |

Selection raises if a row is marked validation, final, or test. Smoke, development, validation, and final seed lists are checked for overlap at load.

## Reproduction

```bash
python3.13 -m pytest -q tests/test_planning_benchmark_v2.py
python3.13 scripts/run_planning_benchmark_v2.py --role smoke
python3.13 scripts/run_planning_benchmark_v2.py --role development
python3.13 -m pytest -q tests/test_planning_benchmark_v2_learned.py
python3.13 scripts/run_planning_benchmark_v2_learned.py --role validation
```

The development command refuses to overwrite `experiments/runs/planning_benchmark_v2/development_oracle` if `episodes.jsonl` is already there. Smoke rewrites `experiments/runs/planning_benchmark_v2/smoke`. Those two commands do not read validation or final seeds. The learned command scores validation only and refuses `--role final`.
