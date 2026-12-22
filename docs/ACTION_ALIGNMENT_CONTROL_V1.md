# Does counterfactual alignment improve physical control?

No. On unexamined states, the existing direction and magnitude auxiliaries raise one-step force-reversal cosine, and they do not reduce physical planning regret under the frozen v2 budget. All three auxiliaries are `no_go_alignment_without_control`. That is a negative result, not a reason to retune the weights. It is also not a new paired-effect method. Do-JEPA already trains on the latent effect of a same-state action pair.

The loss is `src/action_alignment.py`. The four arms are base VICReg, direction, magnitude, and direction plus magnitude, taken from `configs/experiments/action_alignment_v1.yaml`. This run does not change those losses. It trains them on the high-excitation dump because planning benchmark v2 uses that actuator. A legacy checkpoint scored on v2 would mix environments.

## Budget and selection

Every arm uses the same architecture, optimizer, augmentation, and 8 epochs. The historical VICReg campaign is 200 epochs. These checkpoints are not that campaign. The table uses `last.pt`. Validation loss still writes `best.pt` and is not the comparison checkpoint.

Coefficients were frozen from seed 42 on validation episodes 1440–1455, open-loop horizon 1, before confirmation or planning was scored. Direction weight maximizes cosine. Magnitude weight minimizes absolute log ratio. Ties would have gone to lower normalized vector error, then the smaller weight. Planning was not an input.

| Arm | Grid | Selected | Selection horizon-1 score |
| --- | --- | ---: | --- |
| Direction | 0.25, 1, 4 | 4 | cosine 0.930, 0.970, 0.977 |
| Magnitude | 0.25, 1, 4 | 4 | log-ratio distance 0.187, 0.156, 0.136 |

Direction plus magnitude uses both selected weights. It was not a third search. Magnitude 4 also had the worst selection cosine of the magnitude grid (0.596). The rule does not trade that against the log ratio.

The declared 25% fork subset was not 25% under the old hash: `1_000_003` is 3 modulo `1_000_000`, so every train transition fell under the cutoff. That hash was fixed before the grid. The trained runs apply the fork on about a quarter of each batch (`cf_applied` near 0.25, about 32 valid rows and 96 excluded). The one-epoch smoke in `outputs/action_alignment_control_v1/smoke` predates the fix and is not a result.

The train cache is episodes 0–1439 only (`outputs/counterfactual_pairs/mpm_high_force_reversal_train.npz`, 21600 pairs). Validation, confirmation, and test episodes are not in it. The target delta is the stop-gradient EMA encoder on the two future images. It does not receive the action or the particle state, and the planner never sees the alignment loss.

## Confirmation, dump seed 2

Episodes 0–15 of dump seed 2 were not used to pick weights. Horizon 1 is the training horizon. Horizon 10 is reported and was not a selector. Cosine was defined on every row.

Horizon-1 open loop:

| Arm | Seed | Cosine | Log-ratio distance | Normalized vector error | Pred rank | Retrieval top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 42 | 0.360 | 2.292 | 114.9 | 2.30 | 0.125 |
| Base | 43 | 0.220 | 2.947 | 502.2 | 2.86 | 0.188 |
| Direction | 42 | 0.977 | 0.256 | 0.121 | 1.89 | 0.312 |
| Direction | 43 | 0.978 | 0.521 | 0.857 | 3.05 | 0.375 |
| Magnitude | 42 | 0.658 | 0.127 | 0.734 | 1.26 | 0.375 |
| Magnitude | 43 | 0.551 | 0.210 | 1.229 | 2.11 | 0.062 |
| Both | 42 | 0.864 | 0.134 | 0.351 | 1.52 | 0.812 |
| Both | 43 | 0.954 | 0.134 | 0.106 | 2.66 | 0.062 |

Prediction and target effective ranks for both horizons are in `confirmation/summary.json`. Paired cosine minus base, episode bootstrap, both seeds:

| Arm | Seed 42 | Seed 43 |
| --- | --- | --- |
| Direction | +0.618 [0.564, 0.670] | +0.758 [0.745, 0.771] |
| Magnitude | +0.298 [0.240, 0.352] | +0.331 [0.246, 0.405] |
| Both | +0.504 [0.454, 0.555] | +0.734 [0.725, 0.744] |

One-step alignment improved on both seeds for every auxiliary. Horizon 10 did not. Direction cosine is 0.642 versus base 0.429 on seed 42, and 0.528 versus 0.665 on seed 43. Direction plus magnitude falls to 0.214 on seed 43 against a base of 0.665. The one-step loss does not carry to a ten-step open-loop direction.

Retrieval rises for direction on both seeds and stays below one half. The other arms disagree across seeds. Retrieval was not used to choose the weight.

## Planning, frozen v2

Horizon 6, validation goals 110–113, all four tasks, search population 24 and 3 iterations. Final goals 120–123 were not run. Regret is final distance minus the oracle final distance already stored for those goals. Positive regret is worse than the oracle. The decision interval is base regret minus variant regret, so a positive number would be a regret reduction.

| Arm | Seed | Success | Normalized progress | Mean regret | Regret reduction versus base |
| --- | ---: | ---: | ---: | ---: | --- |
| Base | 42 | 0/16 | −2.244 | 0.0363 | — |
| Base | 43 | 0/16 | −0.310 | 0.0125 | — |
| Direction | 42 | 1/16 | −1.354 | 0.0247 | +0.012 [−0.002, 0.024] |
| Direction | 43 | 3/16 | −1.470 | 0.0353 | −0.023 [−0.044, −0.006] |
| Magnitude | 42 | 2/16 | −0.814 | 0.0246 | +0.012 [−0.000, 0.023] |
| Magnitude | 43 | 1/16 | −2.163 | 0.0279 | −0.015 [−0.027, −0.005] |
| Both | 42 | 2/16 | −1.226 | 0.0263 | +0.010 [−0.004, 0.026] |
| Both | 43 | 2/16 | −3.321 | 0.0559 | −0.043 [−0.082, −0.014] |

Seed 42 never clears zero. Seed 43 is worse than its own base on every arm, and those intervals stay negative. A few successes do not offset the mean. Progress stays negative. The predeclared rule required both seeds to show a regret reduction. They do not.

Base progress on these 16 goals, −2.244 and −0.310, matches the 8-epoch full VICReg arm of the loss-term ablation. That is the same short schedule, not the 200-epoch planner.

## Conclusion

Go/no-go: no-go. Improving one-step counterfactual cosine, log-ratio distance, and normalized vector error did not improve physical regret. A longer replication is not warranted by the control outcome. The weights stay frozen. Test episodes 1620–1799 were not read.

`figures/action_alignment/control_decision.png` shows the mean of the two seeds. The whiskers are the span of the two seed intervals, not a pooled interval.

## Reproduce

```bash
python3.13 scripts/build_action_alignment_cache.py
python3.13 scripts/run_action_alignment_control.py --role grid
python3.13 scripts/eval_action_alignment_control.py --role selection
python3.13 scripts/select_action_alignment_coefficients.py
python3.13 scripts/run_action_alignment_control.py --role confirm
python3.13 scripts/eval_action_alignment_control.py --role confirmation
python3.13 scripts/eval_action_alignment_planning.py
python3.13 scripts/decide_action_alignment_control.py
python3.13 -m unittest tests.test_action_alignment_control tests.test_action_alignment
```

The cache builder, the coefficient file, and completed checkpoints refuse a second write. Raw rows are `experiments/runs/action_alignment_control_v1/`.
