# Navigation and Reacher follow-up

## What drove the Stage 5 baseline leads

In TwoRoom, BC and retrieval agreed with the feasible witness's first move on 318/320 and 317/320 starts. Reachability agreed on 109/320. BC and retrieval also averaged about 10.5 executed moves, versus 13.1 for reachability. This is consistent with the direct policies learning the repeated detour geometry from demonstrations. Wall was already near its ceiling. BC agreed on 320/320 first moves and reachability on 319/320. [Stage 5 trace diagnostics](../reports/icml27/stage5_followup/stage5_trace_diagnostic.csv)

The root intervention held the candidate sequences and scoring rule fixed while substituting simulator observations for model forecasts. On eight TwoRoom development starts, original reachability ranked the witness first on four model-based decisions and three simulator-based decisions. Anytime scoring selected the witness first on seven starts in both conditions. The substitution changed four original-reachability actions. Forecast error affected choices, and replacing forecasts with observations still yielded only three witness-aligned decisions. The closed-loop goal comparison below tests whether the local improvement carries through the rollout. [Paired root interventions](../reports/icml27/stage5_followup/development_intervention.csv)

In Reacher, Graph Anchors reduced median best joint error from 0.091 to 0.053 radians in Stage 5, close to the 0.05-radian threshold. On the 32 development goals, it solved 13/32, versus 8/32 with the waypoint replaced by the final goal and 10/32 with terminal-only final-goal distance. Six of eight root probes used a graph waypoint. This supports a contribution from the waypoint, with the size of the difference uncertain on this development sample. The precision-only cost also solved 13/32, consistent with the final approach being sensitive to how finely the cost resolves joint error. [Development results](../reports/icml27/stage5_followup/development_summary.csv)

## Frozen fresh test

The development rule selected anytime reachability, which considers every forecast step when scoring a candidate plan. On 512 new goals it solved 338 (66.02%), compared with 314 (61.33%) for the original terminal scorer. The paired difference was **+4.69 percentage points** (95% CI [1.76, 7.81], exact paired p = .0037). Both navigation panels met the prespecified 5-point noninferiority rule against their strongest Stage 5 reference. Push-T did not meet that bound, and the repair fell short of the Reacher superiority target. [Sealed protocol](ICML_STAGE5_FOLLOWUP_PROTOCOL.md) · [Frozen split and selection](../reports/icml27/stage5_followup/freeze.json) · [Paired results](../reports/icml27/stage5_followup/paired.csv)

| Panel | Anytime reachability | Original reachability | Strongest Stage 5 reference |
|---|---:|---:|---:|
| TwoRoom | 128/128 | 113/128 | Retrieval, 128/128 |
| Push-T | 38/128 | 37/128 | Reachability, 37/128 |
| Wall | 128/128 | 128/128 | BC, 128/128 |
| Reacher | 44/128 | 36/128 | Graph Anchors, 54/128 |

In TwoRoom, anytime scoring beat the original terminal scorer by 11.72 points (95% CI [6.25, 17.97]). It tied retrieval's success rate while using 7.41 executed macro-actions on average, compared with 10.05 for retrieval. Its paths were shorter on 117/128 paired goals. Retrieval used zero forecast calls and consumed less measured planning time. Wall reached the success ceiling with either reachability scorer. [Per-goal outcomes and candidate counts](../reports/icml27/stage5_followup/goals.csv) · [Per-arm summary](../reports/icml27/stage5_followup/summary.csv)

Reacher's graph advantage over the primary repair was 7.81 points, with a paired 95% CI from −0.78 to 16.41. The secondary graph blend without a BC prior reached 56/128 against Graph Anchors' 54/128, a descriptive difference of +1.56 points (95% CI [−6.25, 9.38]). Precision-only scoring tied Graph Anchors at 54/128 and solved 51/128 TwoRoom goals. On Push-T the precision blend without a BC prior solved 45/128, versus 37/128 for original reachability (+6.25 points, descriptive 95% CI [−0.78, 13.28]). These controls separate a possible improvement in local precision from general rollout performance. They do not establish a replacement for the strongest Reacher baseline. [All score variants](../reports/icml27/stage5_followup/summary.csv)

## Verification and claim scope

The locked test included all 512 fresh goals and 12 policies. Independent simulator replay reproduced all 6,144 scored policy episodes with zero physical error discrepancy. The assessment took 3 minutes 59 seconds and completed replay in 5 minutes 52 seconds. Models and source trajectories came from Stage 5. The precision head used physical training labels, and no test scorer received physical goal errors as inputs. Candidate counts and timing share a forecast cache across arms. The experiment covers fresh starts and goals in fixed benchmark geometry, with a single fit per panel. [Replay and run timing](../reports/icml27/stage5_followup/verification.json) · [Full trajectories](../reports/icml27/stage5_followup/traces.jsonl.gz)

The strongest supported contribution is a failure mode of terminal reachability scoring and a simple repair that recovered navigation success while shortening TwoRoom paths. Competitive offline policies and the Reacher reversal remain relevant to an ICML review. Claims of general planning superiority would require performance against those controls on independent layouts and contact-rich or precise control tasks.
