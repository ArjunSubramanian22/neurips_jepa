# Planning validation

The original controller minimized distance six steps ahead even when only one execution step remained. On step k (zero indexed), its predicted endpoint was at k+6. The task ended at 6. A planner can keep postponing effort. For x(t+1) = x(t)+u(t), minimize effort subject to hitting 1 from 0. Equal controls minimize squared effort for each fixed horizon by Cauchy-Schwarz. Replanning with horizon 6 leaves (5/6)^6 = 0.335 of the distance after six steps, missing a 0.25 threshold. Using 6−k reaches the goal exactly. This is an illustrative tie-breaking rule. The particle optimizer does not explicitly minimize effort.

[Oracle replay](../icml27/oracle.py) used validation seeds 110–113 and four tasks. Every run used the same initial state, true dynamics, task distance, six executed steps at most, 25% distance threshold, ±1.2 force limits and [0.08,0.92] contact box. Fresh randomness per task and seed uses the original H6 generator. We shifted the winning sequence and truncated the warm start to the remaining length. Search remains terminal-distance only. The revised controller searches fewer coordinates and simulates fewer steps. Its later random draws are not sample-identical.

| Search | Success | Mean progress |
|---|---:|---:|
| Fixed 6, CEM 24 × 3 | 1/16 | .594 |
| Remaining, CEM 24 × 3 | 16/16 | .920 |
| Remaining, 72 random proposals per decision | 16/16 | .919 |
| Remaining, CEM 24 × 3 without warm start | 16/16 | .884 |
| Remaining, CEM 12 × 2 | 16/16 | .919 |

The fixed replay matched the historical oracle distances numerically. The main progress gain was .326 [.289, .363] resampling the four start seeds with all tasks together. With four independent seed clusters, treat the interval as descriptive. This isolates a change of horizon policy on these goals. Lower dimension and endpoint timing change together. Random shooting also saturates, so these tasks cannot distinguish strong search methods. The wider budget already failed on development in [v2](PLANNING_BENCHMARK_V2.md). The original script achieved exact replay.

[Learned replay](../icml27/control.py) held the same remaining-step policy and CEM budget. With five final seeds each, MSE reached 57/80 (.739 mean progress), VICReg 49/80 (.577), no-action 15/80 (−.848). The last represents three successes on 16 unique trajectories repeated five times. The learned agents use images, the oracle uses particles. RSSM was excluded here because its goal interface differs. The original four-family record remains in [the frozen comparison](PLANNING_BENCHMARK_V2_LEARNED.md).

The paired contrast audit is an offline force reversal at the start, not actions selected by CEM. Applying the original leave-one-goal-out estimator to revised H6 regret in the two action families gives MAE reduction −0.0000823 [−0.0001624, −0.0000177]. This is exploratory, conditional on fitted predictions, with related tasks sharing seeds. No evidence of incremental control benefit. No final v2 goals were accessed. Raw trajectories, plans and distance traces are in [oracle](../reports/icml27/oracle) and [control](../reports/icml27/control).

## New held-out closed-loop test

This phase opens the reserved 120–123 goals once through a [separate frozen evaluator](../icml27/holdout.py) plus 16 additional reset seeds 70100–70115. The original command and its lock remain unchanged. The evaluator hash and role assignments are in [freeze.json](../reports/icml27/test_goals/freeze.json). The 16 earlier validation goals informed this repair and contribute no test evidence. Both CEM arms use 24 proposals and three iterations with the same seed generator. The fixed policy holds six future steps throughout. The repaired policy shortens the proposed sequence with each executed action. This reduces computation and changes the optimization problem.

| Panel | Fixed oracle | Remaining oracle | MSE | VICReg | No action |
|---|---:|---:|---:|---:|---:|
| Reserved | 1/16 | 16/16 | 57/80 | 44/80 | 0/16 |
| Extension | 4/61 | 61/61 | 242/305 | 174/305 | 7/61 |
| Combined | 5/77 | 77/77 | 299/385 | 218/385 | 7/77 |

The 80 task/reset pairs include three below the predefined motion floor (bar orientation at 70101 and 70103, region at 70114). All 1,040 attempted controller/task combinations were retained. The table shows successes over eligible attempts. MSE and VICReg use five paired training IDs. No action uses one. These are 20 reset clusters, not 1,040 independent trials.

[Paired estimates](../reports/icml27/planning_estimates.csv) use 5,000 resamples of reset IDs with tasks intact and paired training IDs where applicable. The oracle success difference is +93.5 percentage points [88.2,98.7] and normalized progress changes by +.373 [.335,.412]. All 20 clusters have every eligible task solved under the repaired oracle. A nonparametric bootstrap of that arm alone is degenerate. Under independent exchangeable resets, the two-sided exact 95% lower bound on the chance of solving every eligible task on a reset is .832 (0.025 raised to 1/20). No guarantee of perfect performance follows. The MSE success advantage is 21.0 points [12.2,29.1] with paired seed differences 15.6–27.3 points. Its progress advantage is .125 [.075,.181]. [Per-attempt results](../reports/icml27/planning_test.csv) preserve the task names and eligibility.

Search timing generalizes to more resets of these same four tasks. It gives no evidence that privileged latent corrections would improve a deployed policy. This phase never selected actions with the oracle repair diagnostic.

## Does intermediate repair change a physical decision?

The [initial test](../icml27/pool.md) uses 64 additional resets (73000–73063), 238 eligible tasks of 256, and the first 24 CEM proposals at each reset and goal. Simulate all six actions of each candidate. Fix the physical task loss for every selection. Compare terminal latent-distance ranking after a step-three shared shift to ranking the unaltered rollout. In the matched comparison set both terminal means to the true EMA-encoded candidate mean, leaving only propagated differences between candidates. The reference mean is privileged in both arms. Regret is selected minus minimum task distance, divided by initial distance. A zero regret requires selecting the best proposal, not reaching a success threshold.

On VICReg, [initial estimates](../reports/icml27/candidate_test/estimates.csv) show centered response error increases by .804 [.745,.856] but matched-mean regret changes by −.0305 [−.0583,−.0001]. This last interval barely misses zero. Neither equal-size random nor reflected shifts are clearly worse than the observed correction. Without matching the mean the regret change is −.007 [−.039,.021]. MSE changes centered error by .0003 [−.0016,.0022] and matched regret by .0036 [−.0099,.0201].

We therefore [froze a replication](../icml27/decision.md) on 128 more resets (74000–74127) for VICReg. There were 472 eligible tasks out of 512. For three primary comparisons use 20,000 crossed draws and 98.33% intervals. Correction minus comparator in physical regret was −.0350 [−.0608,.0068] against baseline, −.0236 [−.0489,.0193] against random and −.0192 [−.0458,.0184] against reversal. **The criterion for a specific benefit failed.** All five seed means against baseline were negative. The unmatched change was −.0229 [−.0605,.0107]. See [replication table](../reports/icml27/decision/estimates.csv). Cloud loss increased by .799 [.747,.845] and pair-order accuracy increased .0070 [.0028,.0114] against baseline, but ordering also fails specificity against reflection. A feedback controller is never given true future states.

### Why signs can differ

Write predicted candidates as m + r u_i with centered stack U of unit Frobenius norm and scalar r>0. With target offset v = goal − m, squared latent cost difference between i and j divided by r equals

    r (||u_i||² − ||u_j||²) − 2 v · (u_i − u_j).

Equal centered radii eliminate the scale dependence. This holds automatically for a centered pair. With three or more candidates, unequal norms admit a positive crossing at the ratio of twice the projection difference to the squared-norm difference when signs agree. Pairwise response fidelity therefore cannot be interpreted as arbitrary pool selection accuracy. Center matching isolates this pathway from changes to the goal offset.

Use the four possible combinations of unmodified and corrected terminal radius and normalized shape, with terminal mean fixed. Average both orders of changing them. Changes in radius contributed +.842 [.797,.886] to centered response error and +.028 [.016,.040] to regret. Shape contributed −.043 [−.054,−.030] to error and −.063 [−.088,−.033] to regret. This is a secondary accounting convention for oracle effects and does not rescue the failed primary test. No claim of unique mediation follows.

## Full-coverage alternatives

[Selective action ranking](SELECTIVE_ACTION_RANKING.md) uses a third proposal bank. Deferral cannot beat an ensemble by choosing the identical actions. A rank bound explains the observed equality for particle MSE. The [nonprivileged spread constraint](../icml27/transport.md) failed its initial screen and gave no benefit on the new bank. See the [screen](../reports/icml27/transport.log) and [new physical comparisons](../reports/icml27/reliability/estimates.csv). Both are open-loop tests with a common candidate pool.
