# Learned scoring on harder unseen layouts

Frozen anytime scoring produced no confirmed gain over the matched geometry controls on 240 goals across 12 new contact-sensitive layouts. The tests use a synthetic TwoRoom-style simulator with the original RGB interface, action menu and success budget. They exercise two mechanisms absent from the previous layout-transfer test, namely shortcuts too narrow for the actor and offset openings that can require substep wall sliding. [Frozen protocol](ICML_MAZE_SCORING_PROTOCOL.md) · [Locked seeds and witness lengths](../reports/icml27/maze_scoring/freeze.json)

| Planner | Narrow shortcuts | Offset doors | Total |
|---|---:|---:|---:|
| Anytime alone | 0/120 | 0/120 | 0/240 |
| Point geometry | 42/120 | 42/120 | 84/240 |
| Point geometry + anytime | 38/120 | 51/120 | 89/240 |
| Clearance-aware geometry | 85/120 | 32/120 | 117/240 |
| Clearance-aware geometry + anytime | 85/120 | 32/120 | 117/240 |
| Contact-aware geometry | 120/120 | 120/120 | 240/240 |

The paired gain from anytime scoring over point geometry was **+2.08 points** (95% CI [−1.67, +5.83], exact p = .424). Anytime changed the executed sequence on 113/240 goals, winning 15 and losing 10. The offset family had an exploratory +7.50-point gain, and the shortcut family had a −3.33-point change. Against clearance-aware geometry, anytime scoring changed 193/240 action sequences with identical goal-by-goal success. Among the 117 jointly successful episodes, it used 0.05 more steps on average. The hybrid evaluated an average of 267 forecast candidates per goal, while the clearance-only arm evaluated zero. [Paired comparisons](../reports/icml27/maze_scoring/paired.csv) · [Per-layout results](../reports/icml27/maze_scoring/per_layout.csv) · [Forecast counts](../reports/icml27/maze_scoring/summary.csv)

The shortcut layouts show the cost of planning for a point. Clearance-aware routing removed non-nominal contact movements in that family and increased success from 42 to 85 out of 120. On offset layouts, clearance-aware routing encountered a disconnected macro-action lattice on 90/120 goals and solved 32/120. The contact-aware planner used the same visible occupancy with the known footprint and substep collision rule. It solved all 120 offset goals and executed 425 moves that differed from their nominal straight displacement. This shows why footprint clearance alone can be too conservative here. Some feasible routes rely on contact to change the agent's lattice alignment. [Contact diagnostics](../reports/icml27/maze_scoring/failure_diagnostics.csv)

All 1,440 policy episodes replayed exactly. The contact-aware result is a positive control using the simulator's known movement rule and image-derived positions. The learned scorer was frozen from earlier TwoRoom data. The null comparisons concern that scorer under this visual interface and these layouts. [Verification](../reports/icml27/maze_scoring/verification.json) · [Raw goals](../reports/icml27/maze_scoring/goals.csv) · [Action traces](../reports/icml27/maze_scoring/traces.jsonl.gz)
