# Stage 5 confirmation results

Learned reachability solved 820/1,280 goals (64.1%), compared with 714/1,280 (55.8%) for matched scalar temporal distance. The preregistered pooled advantage was 8.28 percentage points. Its 95% simultaneous interval was [5.39, 11.25] points, above the study's 5-point target. All three pooled primary contrasts passed the frozen superiority rule. The environment results narrow the finding to a strong navigation effect under the matched rollout budget. Push-T's reachability–temporal contrast was inconclusive and Reacher favored Graph Anchors. [Frozen protocol](ICML_STAGE5_PROTOCOL.md) · [Pretest seal](../reports/icml27/stage5/freeze.json) · [Paired results](../reports/icml27/stage5/paired.csv)

## Closed-loop successes

Each cell counts successes on the same 320 goals within its panel. The Li et al. TRM and Graph Anchors columns contain the published scoring approaches adapted to the common categorical controller and source trajectories. All MPC arms shared their candidate budget at each decision.

| Environment and encoder | Reachability | Temporal | TRM | Graph Anchors | Native latent | Goal-conditioned BC | Retrieval |
|---|---:|---:|---:|---:|---:|---:|---:|
| TwoRoom, LeWM ViT-Tiny | 296 | 253 | 102 | 82 | 18 | 311 | **315** |
| Push-T, LeWM ViT-Tiny | **96** | 85 | 46 | 37 | 51 | 68 | 41 |
| Wall, DINOv2 ViT-S/14 | 318 | 263 | 0 | 6 | 94 | **320** | 318 |
| Reacher, LeWM ViT-Tiny | 110 | 113 | 43 | **155** | 107 | 59 | 69 |
| **Total** | **820** | 714 | 191 | 280 | 270 | 758 | 743 |

| Pooled primary comparison | Reachability advantage (pp) | Paired 95% interval | 95% simultaneous interval | Holm-adjusted p |
|---|---:|---:|---:|---:|
| Temporal | +8.28 | [5.86, 10.70] | [5.39, 11.25] | 4.0e−11 |
| TRM | +49.14 | [46.64, 51.64] | [46.02, 52.19] | 4.7e−142 |
| Graph Anchors | +42.19 | [39.69, 44.69] | [39.06, 45.16] | 3.0e−98 |

TwoRoom and Wall account for 98 of the 106 pooled net wins over matched temporal distance. The advantage was +13.44 points on TwoRoom (paired 95% CI [8.13, 18.44]) and +17.19 on Wall ([13.13, 21.56]). Wall's gain came from far starts, where reachability solved 158/160 and temporal distance solved 103/160. Both solved all 160 near starts. Push-T differed by +3.44 points ([−0.94, 8.13]) and Reacher by −0.94 ([−6.25, 4.06]). Graph Anchors' Reacher advantage over reachability was 14.06 points ([8.13, 20.00]). [Per-panel simultaneous intervals and paired win counts](../reports/icml27/stage5/paired.csv) · [Wall near/far results](../reports/icml27/stage5/wall_strata.csv)

On Wall, TRM crossed the divider in 35/320 goals and Graph Anchors in 6/320, compared with 320/320 for reachability and BC. TRM finished within the goal threshold in zero cases. This large difference measures these scoring rules under the common controller, one-step Wall search, and shared offline bank. The Wall runs do not reproduce the published controllers or qualify the adaptations as competitive there. Goal-conditioned BC reached every Wall goal and retrieval beat reachability on TwoRoom. These controls constrain the practical contribution despite the temporal-distance result. [Executed trajectories](../reports/icml27/stage5/traces.jsonl.gz) · [TRM paper](https://arxiv.org/html/2605.22164v3) · [Graph Anchors paper](https://arxiv.org/html/2611.34509v2)

## Ablations and failure modes

Removing imagined training states reduced total successes from 820 to 772 (paired difference +3.75 points [1.33, 6.09] for the full method). On Push-T, the two reached 96 and 95 goals respectively. Removing censored rows reduced successes to 479 (+26.64 points [23.98, 29.30] for the full method), with most of that gap in TwoRoom. These secondary ablations are descriptive. Among reachability failures, 115/224 Push-T cases and 60/210 Reacher cases approached within twice the success tolerance. Six of the 24 TwoRoom failures never crossed the divider. Both Wall failures crossed the divider and subsequently missed the destination. [Failure summaries](../reports/icml27/stage5/failures.csv) · [All secondary contrasts](../reports/icml27/stage5/paired.csv)

## Verification and limits

The frozen test ran once on 1,280 distinct start–goal pairs with zero exclusions. Independent simulator replay reproduced all 11,520 policy episodes and their physical errors exactly. The assessment took 20 minutes 15 seconds elapsed, or 21 minutes 9 seconds through the final replay. Median all-arm assessment time was 3.3 seconds per TwoRoom goal, 3.3 for Push-T, 5.8 for Wall, and 2.4 for Reacher. These timings reflect concurrent execution and amortized forecast reuse. Wall splits goals across CPU and Metal in balanced fixed blocks. The 31 Wall source records invalidated by a native collision bug were repaired before the pretest seal. [Per-goal results](../reports/icml27/stage5/goals.csv) · [Runtime](../reports/icml27/stage5/run_clock.json) · [Per-arm timing and forecast counts](../reports/icml27/stage5/summary.csv) · [Source audit](../reports/icml27/stage5/pretest_checks.json)

The four panels use separately fitted heads. The intervals quantify variability over new goals conditional on one fit per arm and panel. Wall is the only DINO-WM panel, so the experiment cannot separate encoder effects from environment effects. The strongest defensible claim is that censor-aware reachability improved matched temporal-distance MPC on novel doorway-navigation goals in both tested encoder families. Stage 5 strengthens the paper's empirical case. A broad claim of superior planning remains unsupported given the simpler navigation controls, Reacher reversal, and inconclusive Push-T gain.

Regenerate the aggregate tables with `python3.13 -m icml27.stage5_report tables`. The committed tables were verified byte-for-byte with NumPy 2.3.5, pandas 3.0.3 and SciPy 1.18.0. Different NumPy versions can shift individual bootstrap endpoints while preserving the paired counts and point estimates.
