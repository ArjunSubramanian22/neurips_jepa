# Anytime reachability on held-out layouts

The frozen anytime scorer solved **1/96 TwoRoom goals** and **3/96 Wall goals** after the wall or doorway geometry changed. All 960 policy episodes replayed exactly, and each goal had a successful witness under the same action budget.

| Environment | Anytime | Original reachability | BC | Retrieval | Graph Anchors |
|---|---:|---:|---:|---:|---:|
| TwoRoom, four geometries | 1 | 6 | 0 | 0 | 4 |
| Wall, four geometries | 3 | 3 | 17 | 9 | 12 |

The gains on fresh goals in the prior fixed layouts did not transfer to these geometries. On Wall, the BC lead over anytime was 14.58 percentage points (paired 95% CI [6.25, 22.92]). On TwoRoom the original terminal scorer solved five cases that anytime missed. Success was low across all policies. The experiment shifts the geometry for both the world model and the goal scorer, so it does not isolate which component drives the failure. [Sealed protocol](ICML_HELDOUT_LAYOUTS_PROTOCOL.md) · [Per-layout results](../reports/icml27/heldout_layouts/per_layout.csv) · [Paired results](../reports/icml27/heldout_layouts/paired.csv) · [Raw trajectories](../reports/icml27/heldout_layouts/traces.jsonl.gz)

Anytime crossed the divider on 2/96 TwoRoom goals, versus 15/96 for the terminal scorer. On Wall it crossed on 11/96, compared with 30/96 for BC. The main observed failure was reaching the opposite room. These geometries were held out of the Stage 5 planner fitting and banks. The experiment does not establish what geometry the released models encountered during pretraining. [Crossing and first-action diagnostics](../reports/icml27/heldout_layouts/crossings.csv)
