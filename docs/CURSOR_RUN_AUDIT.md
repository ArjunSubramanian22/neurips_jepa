# Cursor snapshot and result audit

Checked 22 December 2026 at 18:17 UTC. Local main, the local origin/main pointer and GitHub's latest returned commit agreed on [7046fcc](https://github.com/ArjunSubramanian22/neurips_jepa/commit/7046fcc7b8a5f6129803fd5fd698153daebb2087), titled “ide runs”. The parent was fe31120. The commit records 4,002 changed paths, including the ongoing ICML study and earlier work. The committed training status was 12/15, 2,542 epochs and 76 verified snapshots. Later results in the working tree supersede that snapshot. No merge, checkout, reset, or second trainer was used.

## Which work is new?

[Hash comparison](../reports/icml27/cursor_provenance.csv) against the pre-study inventory found that all ten changed src files, eighteen scripts, five configurations, 51 experiment files, twelve existing tests and one historical report matched the already audited local versions. The two extra tests are the ICML and temporal suites. The diff versus the parent adds explicit variance and covariance ablations and respects configured action normalization and augmentation. These settings were already present when the current training launched. The repository history changed without evidence that the training code changed mid-run.

The goal-code and arm-ratio sibling worktrees contain earlier, separate no-go pilots dated October. The action-prediction branch records an earlier negative regret result. None supplies a new independent replication of the main ICML experiment. No sibling files were changed. The archived planning, alignment and goal-equivalence studies retain their prior limitations.

## Verification of additional IDE studies

* All [29 local ICML module tests](../reports/icml27/cursor_checks.log) passed. The separate [51-case suite](../reports/icml27/switch_tests.log) overlaps some of these tests, so the counts should not be added.
* [Independent interval reconstruction](../reports/icml27/cursor_intervals.log) reproduced the mean and both fixed-seed bootstrap bounds of 1,140 entries from 190 source tables across ten audit files. Maximum absolute difference was 6.68e−17. This checks arithmetic. The 190 tables reuse starts and models.
* The [identity null](IDENTITY_NULL.md) confirms a cosine difference can arise by construction. [Action response](ACTION_RESPONSE.md) finds no consistent excess norm for the model's residual over isotropic shifts. [Temporal weights](TIMEWEIGHTED_BASELINE.md) show a simple force comparator can nearly solve the time-order assignment. [Order sensitivity](ORDER_SENSITIVITY.md) shows ambiguity for some allocations.
* [Common-start tests](MATCH_COMPARISONS.md) initially compared reversed contact positions to a force-centroid rule that necessarily ties because the force histories are identical. The commit includes a stronger local density advection comparator. I ran it on both cached panels and paired the results by initialization and episode. All 180 paired trajectories passed the force and reversed-position checks. No new training or simulator trajectories were needed.

## Spatial shortcut on contact reversal

The comparator uses the H5 density image and five Gaussian contact kernels weighted by remaining time. It approximates a density change by negative divergence of the mass flux, then matches this change to the difference of both goal images. Apply its original radius .10. Test .05 and .20 without selection. A correct assignment receives 1 and a tie .5. A model evaluated with a predicted H5 input has less state information than a comparator using the true H5 density. Include true H5 model inputs and initial-frame baseline sensitivity in the [full results](../reports/icml27/cursor_contact.csv).

| Panel | H5 comparator | VICReg predicted H5 | MSE predicted H5 | VICReg true H5 | MSE true H5 |
|---|---:|---:|---:|---:|---:|
| 60 episodes | .733 | .883 | .877 | .817 | .890 |
| 120 episodes | .821 | .875 | .927 | .890 | .933 |

For 120 episodes, the predicted-H5 VICReg margin over the comparator is .054 [−.016,.126] and the MSE margin .106 [.037,.175]. True H5 margins are .069 [−.001,.141] and .113 [.046,.180]. The comparator alone gets .729 at radius .05 and .804 at .20. Initial density at radius .10 gives .796. The result is sensitive to the strength of the comparator. A margin over a forced tie is not sufficient evidence of spatial reasoning. All intervals use the same five historical seeds and crossed episode draws. This is an exploratory reanalysis, with both goals jointly available. No online planner receives either oracle.

## Reproduction

Run `python3.13 -m icml27.cursor_check` and `python3.13 -m unittest discover -s icml27 -p 'test_*.py'` in the study environment. For each audit CSV under reports/icml27/parallel_pairs_20261221 and reports/icml27/env_transfer_20261222 run `python3.13 -m icml27.verify_match_intervals PATH`. The script reads the recorded per-episode results and checks the grid, means and interval endpoints.
