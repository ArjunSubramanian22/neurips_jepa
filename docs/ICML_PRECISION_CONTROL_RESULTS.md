# Action-conditioned pose forecasting on fresh goals

Development selected the policy that blended action-conditioned pose forecasts with anytime reachability. Fresh testing yielded **62/128 Push-T successes** versus **51/128** for the strongest previously tested precision-regularized scorer. The corresponding difference was +8.59 points (paired 95% CI [−0.78, 17.97], exact paired p = .099). Against the original reachability scorer it gained +10.94 points (95% CI [2.34, 19.53]), and against anytime reachability it gained +17.19 points (95% CI [9.38, 25.00]). Both are secondary comparisons.

On Reacher, the selected repair solved **60/128**, versus **68/128** for Graph Anchors. The difference was −6.25 points (95% CI [−16.41, 3.91], p = .280). The planned joint superiority claim failed. The graph blend solved 64/128 and the prior precision-only control solved 77/128. The latter's exploratory advantage over Graph Anchors was +7.03 points (95% CI [−1.56, 15.63], p = .150). No newly proposed variant exceeded Graph Anchors in Reacher success count. [Protocol](ICML_PRECISION_CONTROL_PROTOCOL.md) · [Sealed split and fit hashes](../reports/icml27/precision_control/freeze.json) · [Paired estimates](../reports/icml27/precision_control/paired.csv)

| Method | Push-T | Reacher |
|---|---:|---:|
| Pose forecasts with anytime reachability | 62/128 | 60/128 |
| Pose forecasts alone | 48/128 | 58/128 |
| Pose forecasts with Graph Anchors | 50/128 | 64/128 |
| Original reachability | 48/128 | 58/128 |
| Anytime reachability | 40/128 | 55/128 |
| Graph Anchors | 13/128 | 68/128 |
| Prior precision-only scorer | 46/128 | 77/128 |
| Prior precision-regularized reachability | 51/128 | 57/128 |

The 256 test goals and 2,048 policy episodes replayed exactly. The pose forecast uses the current and previous visual embeddings and commanded actions to predict physical goal error. The physical labels are used offline. Each method uses the same action proposal budget and evaluated dynamics task. The tests cover new goals with one set of fits per panel. [Raw paired goals](../reports/icml27/precision_control/goals.csv) · [Executed trajectories](../reports/icml27/precision_control/traces.jsonl.gz) · [Replay verification](../reports/icml27/precision_control/verification.json)

Together with the [held-out layout failure](ICML_HELDOUT_LAYOUTS_RESULTS.md), these outcomes support a narrower conclusion. Intermediate scoring helped within the original navigation layouts, and physical forecast supervision improved Push-T over the original reachability planners. The evidence for outperforming the strongest task-specific controls remains inconclusive.
