# Frozen visual representation transfer
Before scoring, use fresh 256 initial states per environment (92000–92255), training data only for feature statistics and fitting. Existing Gymnasium Push-T and arrow-free Pendulum training banks plus a new Acrobot training bank. Compare two families, residual MLP next-state and recurrent GRU sequence predictor. Both use 48 PCA coordinates with a shared scalar normalization. Train for 30 epochs with the same three IDs and matched batches. Primary comparison is adding a fixed unit variance floor at equal coefficient to prediction MSE. No covariance term. Third arm uses per-coordinate floor equal to the empirical training target standard deviation as a scale control.

Measure repair harm on observed prefixes through step two, oracle midpoint splice at three and terminal action response at six. GRU carries the identical pre-splice history. Pair variants at fixed reset, actions and seed. For each of six comparisons use two-sided 99.167% crossed intervals for fixed minus no penalty on mean normalized harm. Use the ratio of summed error differences to total target energy as a sensitivity. Report also base loss and response size. Require positive results across both models and multiple environments for a broad claim. Secondary control checks whether matching target spread eliminates the effect. No fresh training data replication within a simulator. Acrobot uses maximal opposite constant torques and one pair per reset.

After seeing early mixed transfer, add a post hoc direct MLP arm (identical to residual MLP with the output skip removed). Test whether adding the unscaled input explains differences. Also compare a matched target floor on frozen particle heads against the existing variance-only and weighted-only refits, same initialization, 30 epochs and evaluation states. Treat all as exploratory and inspect uncorrected loss to avoid rewarding an already poor baseline.

### Follow-up fixed before new goal generation
Use 93000–93255 fresh starts in each simulator. Forecast all six actions from the initial frame. Rank each attainable endpoint image among the fixed commands. Use mean physical distance regret per reset for Push-T block center (workspace widths), Pendulum tip and Acrobot tip (unit link lengths). Retain identical physical outcomes. Compare uncorrected response error (sum squared errors over sum target power) and physical regret for unit minus no floor. For a scale control refit both arms after dividing each coordinate by its training target standard deviation. Undo scaling before scoring and ranking. Compare to original target-specific floor and include direct MLP. Require consistent sign in the six original architecture-environment cells for a general deterioration claim. Report paired uncertainty separately. Do not tune on this panel.

After scoring the new starts, check 0.01 and 0.1 relative variance weights on the two original architectures as a sensitivity to regularizer strength. This uses the same goal data and is exploratory.

## Interpretation of the completed runs

**The original correction hypothesis failed its generalization criterion.** In the six primary cells, changes in correction harm are +.586 and +2.218 for Push-T and Pendulum GRUs, −.125 and −1.241 for Acrobot GRU and residual MLP, and inconclusive for the other two MLPs. The Acrobot GRU starts with response loss .385 under a unit floor compared with .016 without it. Its more beneficial correction leaves considerable error. The correction uses privileged states. [All paired estimates](../reports/icml27/variance_transfer/effects.csv).

**Physical choices show a broader effect at high penalty weight.** On the second set of 768 resets, adding the unit floor at weight one increased uncorrected response error and physical regret for all three seeds of each of the six original settings. The three direct MLP controls also worsened. Compare within rows because the distance units differ. Intervals for the six unit contrasts use 5,000 paired crossed draws with 99.167% coverage per contrast within each metric. Other intervals are exploratory 95%. Shared datasets, fitted PCA and seed identities limit generalization. These are small visual dynamics predictors trained here. This does not establish the effect on released foundation models.

| Physical target | Predictor | No penalty → unit floor | Added regret [interval] | Added regret after standardizing |
|---|---|---|---|---|
| Push-T block | Residual MLP | .0233 → .0467 | .0234 [.0125,.0336] | .0073 |
| Push-T block | GRU | .0238 → .0452 | .0214 [.0123,.0322] | .0065 |
| Pendulum tip | Residual MLP | .0757 → .1684 | .0926 [.0751,.1105] | .0369 |
| Pendulum tip | GRU | .0764 → .1953 | .1189 [.1040,.1358] | .0057 |
| Acrobot tip | Residual MLP | .0003 → .1765 | .1762 [.1423,.2035] | .0146 |
| Acrobot tip | GRU | .0000 → .0513 | .0513 [.0190,.0796] | .0006 |

![Physical regret by environment and architecture](../reports/icml27/variance_transfer/goals/physical.png)

[Physical outcomes and scaling interactions](../reports/icml27/variance_transfer/goals/effects.csv) · [Weight sensitivity](../reports/icml27/variance_transfer/goals/dose.csv)

The second panel uses four attained goals per Push-T or Pendulum reset and two for Acrobot. This measures open-loop selection. The variation across weight settings is critical. At 0.01 or 0.1 relative weight, none of the six paired 95% regret intervals excludes zero. These results do not show statistical equivalence. Scaling reduces the incremental harm in all six main settings, but the scaled baseline also changes. Replacing the unit floor with target SD reduces damage while failing to establish an advantage over omitting the penalty. In particles that replacement reduces correction harm from .329 to .004 and .334 to .002 across frozen encoders, yet both uncorrected losses remain higher than weighted prediction alone. Performance changes cannot be attributed solely to a particular representation defect.

### Why a fixed floor can change predictions

For a single coordinate let m be the conditional mean of the target given the predictor inputs, with positive standard deviation s. Assume unrestricted square-integrable predictions f and the population loss E[(f−Y)²] + λ max(0,γ−sd(f)). At fixed spread t, matching means and maximizing covariance with m minimizes prediction error by Cauchy–Schwarz. The optimum is E[m] + (t/s)(m−E[m]). The remaining scalar objective is (t−s)² + λ max(0,γ−t) plus an irreducible constant. Its minimizer is t = max(s,min(γ,s+λ/2)). Thus low predictable spread can imply large relative amplification. The data SD can exceed predictable SD. Even matching the target floor need not be optimal for prediction. This population calculation omits finite batch effects, ridge smoothing, capacity constraints and recursive inputs. It predicts no universal sign for correction harm or physical regret.

### Run record

81 original-scale visual predictors, 54 standardized and 36 weaker-weight controls, plus six target-floor particle refits. All run 30 epochs. The supplemental direct architecture and the weight check follow inspection of earlier results. Training uses 4,096 trajectories each for Push-T and Pendulum and 2,048 for Acrobot. The initial six comparisons cover three environments and two architectures with three paired initialization IDs, not independent environments per seed. The training-side standard deviation is computed across the six next-frame targets. All latent distances for the second panel use the original coordinates.

Run icml27.acrobot for training and the first Acrobot split. For existing visual environments use icml27.data.collect with variance=(92000,256) and variance_goals=(93000,256). Call icml27.acrobot.collect for variance_goals with that same start and count. Run icml27.variance_transfer with environment and architecture, icml27.cross with each source ID and --target, then icml27.variance_analysis. For scaling and dose checks run icml27.variance_goals and icml27.variance_dose for each environment followed by their report commands. Raw simulator banks remain local.
