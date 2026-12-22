# Does agreement identify reliable actions?

**The test transfers. Its answer depends on the task.** Across two particle training objectives, the plans selected when models agree have lower average physical regret. The reduction can come from the set of tasks that pass. In Pendulum it comes entirely from that source. A full-coverage policy that uses a rank ensemble when models disagree gives no convincing improvement over using the ensemble on every task.

[Protocol](../icml27/reliability.md) · [Transfer protocol](../icml27/reliability_transfer.md) · [Portable implementation](../icml27/selective.py) · [Source and license](../icml27/wmhs/README.md) · [Replay](../reports/icml27/release_replay.log)

## What transferred

[Subramanian (2026)](https://arxiv.org/abs/2610.04778) studies predictive reliability in a repeated-measures setting. We used the two original WMHS source files for validation thresholds, rank statistics, risk and coverage, high-error AUROC, channel means and block size. The evaluation uses new action scores, simulator outcomes, a spatial mask and reset groups. There are no clinical data or patient claims. [Selective classification](https://arxiv.org/abs/1705.08500) and [ensembles for model-based control](https://arxiv.org/abs/1805.12114) have substantial precedent. The proposed test asks what a reduction in retained physical regret means for decisions under degraded observations.

For each focal model, rank its preferred action sequence in each peer's predicted cost vector. Use average ranks for ties, starting at zero. Average the peer ranks and divide by the number of alternatives minus one. Keep choices at or below the calibration median for the focal model. The control uses the negative best-versus-second-best gap divided by cost standard deviation. No evaluation labels enter selection. The high-error cutoff is the calibration 90th percentile. Degenerate calibration scores cannot support this comparison.

Calibration used 238 eligible tasks on 64 previously studied particle resets. The score was fixed before scoring 240 eligible tasks on 64 new resets 75000–75063. Sixteen of 256 failed the existing eligibility checks. Each task uses 24 initial proposals of six actions with physical distance regret normalized by initial distance. The two visual tests use 512 old calibration resets per environment and 256 new resets each at 88000–88255. Four six-step constant commands each supply an attained goal image. Position regret is in workspace widths or tip radii. No planning feedback. Compare each physical outcome separately.

## Results

| Target | Clean coverage | All → retained regret | Reduction and 97.5% interval | Masked coverage | Masked all → retained |
|---|---:|---:|---:|---:|---:|
| Particle VICReg | 54.9% | .322 → .269 | .0526 [.0119,.0952] | 11.7% | .718 → .360 |
| Particle MSE | 58.1% | .250 → .207 | .0433 [.0142,.0741] | 14.9% | .493 → .162 |
| Pendulum tip | 82.5% | .0833 → .0785 | .0048 [.0014,.0082] | 2.9% | .172 → .201 |
| Push-T block | 59.3% | .0216 → .0200 | .0017 [−.0015,.0051] | 35.9% | .0230 → .0150 |
| Push-T pusher, secondary | 59.3% | .233 → .185 | .0474 [.0360,.0598] | 35.9% | .292 → .258 |

[Particle estimates](../reports/icml27/reliability/estimates.csv) · [Transfer estimates](../reports/icml27/reliability/transfer_estimates.csv) · [All paired contrasts](../reports/icml27/reliability/composition.csv)

![Regret versus actual retained coverage by task](../reports/icml27/reliability/coverage.png)

The mask fills the central half of the initial image width with training channel means and leaves the goal intact. Mean particle regret increases by .396 [.323,.478] and .243 [.182,.312], while coverage falls by 43.3 and 43.2 percentage points. Conditioning on the survivors can conceal this deterioration. Under masking Pendulum accepts only 2.9%, with no clear retained improvement. For the same clean Push-T decisions, pusher minus block proportional reduction is .127 [−.010,.267]. The paired difference is unresolved. On the 182 resets where the block varies, its reduction is .0040 [−.0002,.0086].

The clean particle reduction is positive for each focal initialization, .030–.067 VICReg and .033–.056 MSE. Mean high-error AUROCs are only .553 and .592. At equal per-model retention counts, the control gap's regret minus disagreement regret is .0188 [−.0253,.0680] and .0038 [−.0267,.0374]. This secondary comparator uses evaluation score ranks, with fractional weights on ties. Frozen controls use validation quantiles throughout. [Seed curves](../reports/icml27/reliability/curves.csv) · [Visual seed curves](../reports/icml27/reliability/transfer_curves.csv)

## Two checks on interpretation

**Task composition.** For a task with five predictions let B denote their average regret. Among accepted predictions the total reduction equals (all mean regret minus retained mean B) plus (retained mean B minus retained mean regret). The second term compares model choices on exactly the same tasks. It accounts for .0313 [.0163,.0469] with VICReg, .0086 [−.0021,.0211] with MSE and zero in Pendulum. All five Pendulum thresholds are zero, so acceptance requires agreement. These are post hoc descriptive contrasts. The within-task term does not establish the effect of changing the model.

**When fallback is redundant.** With M models and N alternatives, let c uniquely minimize the focal cost. For every other b, each model's zero-based ranks of c and b sum to at least one. If (M−1)(N−1) times disagreement is below M/2, c has smaller total rank than every b. If the condition holds for every acceptance, using the ensemble on rejection implements exactly the ensemble decision. With M=5, the MSE thresholds allow at most two rank points. VICReg allows five. Only 49 of 1,200 clean VICReg decisions are accepted and differ from the ensemble. For MSE and both small visual settings the observed count is zero. On VICReg full-coverage deferral gives .279 regret versus .277 for always using the ensemble. It requires all five models even on acceptance.

[Failed inference intervention](../icml27/transport.md). Capping the spread propagated under a common action raises VICReg regret by .0300 [.0060,.0572] in the initial screen, with worse mean regret for all five seeds. On the new clean tasks the changes are +.0162 [−.0018,.0362] for VICReg and +.0116 [.0047,.0207] for MSE. The method offers no demonstrated advantage.

All uncertainty here conditions on the trained models and calibration bank. Resample reset clusters 5,000 times, retaining their goals, models and paired conditions. Intervals outside the clean reduction table and block sensitivity are descriptive 95% intervals. The visual tests were specified after seeing particle results and change model, candidate count and task jointly. The tests cannot establish universal calibration or a closed-loop policy improvement.
