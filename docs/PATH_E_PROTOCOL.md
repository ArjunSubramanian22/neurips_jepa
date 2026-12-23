# Predicting retrieval versus world-model planning

This is a new predictive study after the switching method failed Stage 4. The diagnostic is fit from source tasks and predicts the paired outcome of two fixed controllers from the initial observation and goal. It never controls either rollout.

## Splits and comparators

| Role | Environment | Frozen released model | Goals |
|---|---|---|---:|
| Fit | TwoRoom | LeWM | 128, 100000–100127 |
| Fit | Push-T | LeWM | 128, 101000–101127 |
| Transfer across model family | Push-T | DINO-WM with DINOv2 ViT-S/14 | 96, 102000–102095 |
| Transfer to a new environment and model family | Wall | DINO-WM with DINOv2 ViT-S/14 | 96, 103000–103095 |

Prior results informed the design. None of the goal IDs overlap their goal sets. The two immediately preceding IDs per panel are excluded mechanical checks. Alternate blocks of two seeds yield equally sized near and far strata. Near TwoRoom goals require two moves along a straight crossing and far goals are full detours, with 6 and 14 commands respectively. Push-T uses the existing six-command visible-goal and eight-command hidden-pusher tasks. Wall uses the released navigation simulator with wall coordinate 32 and doorway coordinate 30. Near goals cross the wall horizontally, while far goals require a detour via the opening. Use 7 and 13 commands. DINO-WM Wall is held out from diagnostic fitting along with its environment. That panel shifts model family and environment jointly.

Both controllers enumerate the same one-step command menu and choose the action whose visual latent prediction minimizes squared distance to the goal. The world model predicts each action. Retrieval instead estimates the costs from the weighted observed successors of the four nearest reference states, using the same command index. Replan from the observed image after any command that does not finish the task. Each command lasts five primitive steps. Use TwoRoom's eight compass moves, Push-T's three rotation-relative commands, and Wall's four cardinal moves at magnitude 0.6. TwoRoom succeeds at 16 px, Push-T at 10 px mean block landmark error, and Wall at 4.5 native coordinate units, using strict inequalities. The outcome is the resulting error at success or timeout. Use native release image and action preprocessing with the earlier approximations for LeWM simulation action statistics. Duplicate the measured current frame and use a zero previous action. DINO-WM receives proprioception as required by its checkpoint. Retrieval scores visual features only. The planner comparison is one-step categorical feedback under these shared constraints. Published continuous MPC and graph-based retrieval are different controllers.

Each model has 128 independent simulator reference starts with measured successors for every command following a seeded roll-in of at most three moves. Reference seeds are 104000–104127 for TwoRoom, 105000–105127 for both Push-T models, and 106000–106127 for Wall. Use spatially pooled visual keys for finding neighbors and full visual features for all goal costs. In Push-T, penalize mismatched rotated command banks when finding neighbors. Reference banks for transfer are permitted offline experience and contain no rollout outcomes from assessment goals. The comparison tests transfer without held-out outcome labels.

## Prediction and inference

Predict retrieval's paired return advantage. Each controller receives a point for success and 1 / (1 + error / threshold) for proximity. A decisive goal has an absolute paired advantage greater than 0.05. Use the same cutoff across panels. The primary estimand is AUROC on decisive goals using a ridge logistic regression. Features are the initial support for each method's action, the two candidate-score margins, normalized distances to the reference bank for the observation and goal, normalized distance to the goal, and rank agreement. Compute them before either rollout. Fit standardization, intercept and coefficients only on decisive source goals with equal total weight per source task. Clip standardized values to five standard deviations and use C=1. Compare with fitted one-feature regressions on support difference, state novelty and known difficulty, and with the pooled source event rate. Also report Spearman correlation over all goals, decisive coverage, success and endpoint differences.

Use 5,000 bootstrap draws over goals within difficulty strata. Use 5,000 Monte Carlo label permutations within strata to test AUROC against the no-extra-information null and Holm adjustment across the two transfers. Descriptive 95% percentile intervals accompany every comparison. A positive transfer claim requires AUROC at least 0.60, a 95% lower bound above 0.50, and adjusted p below 0.05 in both transfers. At least 12 retrieval wins and 12 world-model wins are needed per panel to apply that claim. Report ties, failures and all comparators. No post-hoc changes to goal counts, prediction target or outcome cutoff.

## Local setup

The study uses the released Wall checkpoint and simulator as the environment holdout. Reacher setup failed before any experiment because the installed dm-control expected a newer MuJoCo API, and the default renderer aborted during initialization. Wall runs in the CPU simulator. Its upstream dependency OmegaConf was added after the first import smoke test failed. Separate smoke logs preserve both attempts.

The fit freezes before full transfer evaluation. From the configured simulator environment, run `python -m icml27.path_e_results fit` after generating the two source panels and `python -m icml27.path_e_results evaluate` after generating the two transfer panels. The runner refuses full transfer evaluation without a frozen source fit. Each panel is resumable through its per-goal CSVs. The local reference banks retain feature arrays and are excluded from the published outputs.
