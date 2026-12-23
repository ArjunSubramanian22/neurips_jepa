# Diagnosing and repairing doorway-layout transfer

## Matched decision intervention

The witness's next action was offered in all 48 probes on 24 previously evaluated goals. At the 24 near-crossing decisions, anytime scoring chose a shortest visual-route action in **3/24** cases with world-model forecasts and **13/24** with encoded simulator continuations of the same candidates. Witness-action agreement also rose from 3/24 to 12/24. At the initial states, visual-route agreement changed from 8/24 to 10/24.

The near-door improvement diagnoses a forecast contribution under identical candidates and a fixed scorer. The remaining disagreements with simulator inputs indicate that those inputs alone do not fully recover the route ranking. This is a local intervention on witness states. It gives no closed-loop performance estimate for an oracle planner, and witness agreement permits alternative feasible actions. [Per-decision interventions](../reports/icml27/layout_diagnosis/diagnostic.csv) · [Diagnostic totals](../reports/icml27/layout_diagnosis/diagnostic_totals.csv)

## Fresh layout test

| Panel and four new geometries | Anytime | Terminal reachability | BC | Retrieval | Graph Anchors | Geometry-only | Geometry + anytime |
|---|---:|---:|---:|---:|---:|---:|---:|
| TwoRoom | 7/64 | 6/64 | 2/64 | 1/64 | 2/64 | **64/64** | **64/64** |
| Wall | 9/64 | 9/64 | 24/64 | 35/64 | 2/64 | **64/64** | **64/64** |

The geometry-constrained repair improved over frozen anytime by **89.06 percentage points** in TwoRoom (paired 95% CI [82.81, 95.31]) and **85.94 points** in Wall ([78.13, 93.75]). Both primary exact paired tests passed the .025 threshold. A geometry-only controller matched success and mean execution length in both panels, with 5.0 macro-actions in TwoRoom and 6.5 in Wall. Anytime tie-breaking changed the executed action sequence on 26 TwoRoom and 32 Wall goals. It added neither success nor shorter mean paths. [Paired estimates](../reports/icml27/layout_diagnosis/paired.csv) · [Per-layout results](../reports/icml27/layout_diagnosis/per_layout.csv) · [Full trajectories](../reports/icml27/layout_diagnosis/traces.jsonl.gz)

All 128 goals and 896 executed policy episodes were replayed with zero physical error discrepancy. The visual planner uses the benchmark's visible red agent, dark walls and nominal action step scales. The result identifies a strong classical control for these rendered tasks and the value of explicit occupancy at layout transfer. It leaves transfer of the learned scorer alone unsupported. Geometry performance on other renderings and more complex environments remains unmeasured. [Frozen protocol](ICML_LAYOUT_DIAGNOSIS_PROTOCOL.md) · [Verification](../reports/icml27/layout_diagnosis/verification.json)
