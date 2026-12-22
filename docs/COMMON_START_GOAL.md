# Exploratory common-start goal choice

This is a behavior-linked diagnostic, not closed-loop control or a confirmatory benchmark. Sixty new MPM episodes use dump seed 20261222 and indices 0--59. The per-episode RNG seed is dump seed + 10007*index; this seed is not congruent to training seed 0 or the earlier exploratory seed 2707 modulo 10007. This is still the same simulator and configuration, not an independent environment. No preregistration.

At H5, restore the same full simulator snapshot and replay the original action suffix and its force reversal through H10. Original replay frames match exactly and particle positions match within 1e-7. All 60 paired goal images differ in at least one pixel; particle-RMS endpoint gaps range 0.00205--0.05003. These checks do not establish that every pair is perceptually or physically meaningful.

For each model, encode H0 and H5 online and both H10 goal frames with its EMA target encoder. Roll the two suffixes from (i) encoded true H5, (ii) predicted H5, and (iii) true H5 plus each of eight random directions of the same norm as the prediction residual. Each candidate is ranked by mean squared distance to each goal embedding. Accuracy averages the two goal choices, assigning 0.5 on numerical ties. Physical regret is particle-RMS separation times incorrect-choice probability, averaged uniformly over the two goals. It is the regret of selecting between these two stored outcomes under that goal distribution, not a measured closed-loop return.

The ten historical checkpoints are JEPA and MSE objectives, seeds 42--46. One CSV per checkpoint has 60 episodes and 10 variants per episode. Random draws are averaged within episode; paired contrasts use episodes, not draws, as units. Outputs are in reports/icml27/common_start/summary_n60.csv and intervals_n60.csv. The latter uses 2,000 seeded episode bootstrap resamples per checkpoint (seed 20261223), 2.5/97.5 percentiles. Intervals are conditional on each trained checkpoint, share the same episodes, and are exploratory without multiplicity correction. Sparse outcomes and ceiling effects can make percentile intervals degenerate.

JEPA true-H5 accuracy ranges 0.9083--0.9583 across checkpoint means; predicted-H5 accuracy 0.8750--0.9250. The paired predicted-minus-true accuracy means range -0.0583 to -0.0167. Predicted-minus-matched-random means range -0.0198 to +0.0271; all five corresponding episode-bootstrap intervals include zero. This does not establish equivalence or exclude a small effect. In the MSE suite, predicted-H5 accuracy is 1.0 on this sample for every seed; true-H5 is 0.9833--1.0 and random-H5 0.9792--1.0. The task has strong ceiling effects.

The model's own target embedding defines its goal metric, so model comparisons conflate representation and dynamics. A high score here is not general physical planning ability; reversed-force alternatives may be unusually easy. The latent intervention is privileged, and the model is never executed in a closed feedback loop. The data were chosen after earlier exploratory audits; no main-track novelty or causal specificity claim follows from these results. A stronger study needs harder and independently generated action candidates, independent goal metric/outcome validation, other settings and architectures, explicit baselines, and held-out confirmation.

Reproduction (from repository root; outputs are exclusive):
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.13 -m unittest icml27.test_goal_choice icml27.test_summarize_goal_choice icml27.test_goal_uncertainty
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.13 -m icml27.common_start reports/icml27/common_start/seed20261222_n60.npz --seed 20261222 --n 60
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.13 -m icml27.goal_choice reports/icml27/common_start/seed20261222_n60.npz outputs/mpm_high_runs/jepa_s42/last.pt reports/icml27/common_start/jepa_s42_n60.csv --draws 8
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.13 -m icml27.summarize_goal_choice reports/icml27/common_start/{jepa,mse}_s*_n60.csv --output reports/icml27/common_start/summary_n60.csv --draws 8
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.13 -m icml27.goal_uncertainty reports/icml27/common_start/{jepa,mse}_s*_n60.csv --output reports/icml27/common_start/intervals_n60.csv
```
Repeat the goal_choice line with the remaining checkpoint paths and distinct outputs before aggregating. Existing paths must be moved or new paths chosen rather than overwritten.
