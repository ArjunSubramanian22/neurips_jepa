# PLDM reproduction notes

**Code.** github.com/vladisai/PLDM at commit `1bd7e564ecd961205bc18b23067b19e9ca24ac90` (MIT), cloned to `/Users/Arjun/icml27_durable/upstream/PLDM`. Its `.pt` and `.p` files (maps, trials, datasets) are pickles and were never loaded. Mazes and data come from our generator (`icml27/diversity/e2.py`).

**Port.** `icml27/diversity/pldm_port.py` reimplements the maze model, losses and MPPI planner from `pldm/configs/diverse_maze/icml/small_diverse_5maps.yaml` and the modules it names. Encoder and predictor parameter counts match the paper exactly: 33,296 and 20,370.

## Released evaluation protocol, from the code

- `d4rl_planning.medium`: 200 steps, action repeat 4 (mode `id`), replan every 4 steps, MPPI with 500 samples, σ = 5, λ = 0.0025, maximum plan length 100.
- Success: the custom `MazeEnv` reward is 1 when the ball is within 0.5 of the target. A trial counts as a success if any step has reward 1. The repeat wrapper returns only the last of its 4 steps.
- Layouts: a 4×4 interior with 50–75% open cells, a cellular-automaton smoothing pass, and longest BFS path under 8.
- Data: random actions at every step, initial speed uniform with norm at most 5, 100-step episodes, 1M transitions per setting.

## Finding: the released budget does not discriminate

On 200 held-out trials from 40 development mazes (seeds from 318500; start and goal at least 3 BFS cells apart), uniformly random actions reach the goal as follows:

| Budget (PLDM steps) | 12 | 25 | 50 | 100 | 200 (released) |
|---|---:|---:|---:|---:|---:|
| Random-policy success | 22% | 44% | 69.5% | 93.5% | 98.5–99.5% |

The two 200-step runs used different random-policy seeds: 199/200 in the logged run and 98.5% in the budget sweep. D4RL's velocity clip at ±5 is included (`e2.py`).

**Implication.** PLDM's held-out-layout comparison measures whether a method does better than wandering, at a budget where wandering already succeeds. Our E2 uses single D4RL steps with a 50-step budget, which equals 12.5 PLDM steps; random play solved 6% of E2 home goals before the clip fix. E2 results always report random-policy success next to every method.

**Caveat.** We did not reproduce PLDM's exact layouts: their maps are pickles and we don't load them, and our generator differs as noted. Figure numbers from PLDM were not read. Their trials use a minimum start–goal separation of 4–5 cells (OOD trials: 5) against our 3, which would lower random success somewhat. Rechecked at a separation of at least 5 cells (200 trials): random success is 13%, 30.5%, 62%, 85% and 97.5% at budgets of 12, 25, 50, 100 and 200. The finding holds.

## Status

- Data build (`pldm5_e2r4`, 5 maps × 2000 episodes) and the random baseline: done.
- PLDM training: the port runs at about 5 s per step while four jobs share the GPU, too slow for the released 10 epochs (about 67k steps). This will be profiled once the GPU frees up (GroupNorm on 1,920 frames per step is the suspect). If it can't be made feasible, the reproduction is documented as infeasible on this machine and PLDM is evaluated at reduced epochs, labelled as such.
