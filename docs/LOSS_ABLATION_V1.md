# Loss-term ablation, high-excitation VICReg

The published open-loop gap is real on the slice used here, and this 8-epoch factorial does not reproduce it. Original checkpoints in `outputs/mpm_high_runs` were not modified.

## Question

On the already-opened high-excitation test, open-loop VICReg directional cosine falls to about 0.308 at ten steps while the response ratio stays near one. MSE stays near 0.810. Teacher forcing brings VICReg cosine back up. The question is which VICReg term, or the photometric augmentation, is responsible.

## Design

`configs/experiments/loss_ablation_v1.yaml` was fixed before these checkpoints were scored.

| Variant | Objective | Augmentation |
| --- | --- | --- |
| A | `25 * invariance` | on, as in the base yaml |
| B | `25 * invariance + 25 * variance` | on |
| C | `25 * invariance + 1 * covariance` | on |
| D | full VICReg, same weights | on |
| E | full VICReg | off |

A is weighted invariance. It is not the historical unweighted MSE (`loss_type: mse`, coefficient 1). B, C, and D use the same coefficients as the historical VICReg checkpoint (`25, 25, 1`). E removes color jitter 0.4 and blur probability 0.25. Crop was already off (`crop_scale_min: 1`).

Architecture, data, batch size 128, AdamW, learning rate `2e-4`, weight decay, gradient clip, action normalization, and the fresh-pool split match `configs/experiments/mpm_high_jepa_v1.yaml`. Seeds are 42 and 43 for every variant. The comparison checkpoint is `last.pt`. Validation loss still writes `best.pt`, and that file is not the table.

The schedule is 8 epochs with 1 warmup epoch. The historical run is 200 epochs with 20 warmup epochs. These are not the same optimization. The 8-epoch budget was chosen so every variant could be trained the same number of steps in this session. It is a negative control on whether the published signature appears early, not a substitute for epoch 200.

Outputs are under `outputs/mpm_high_loss_ablation/`. Smoke checkpoints, one epoch, are under `smoke/` and are not in the table.

Gradient checks in `tests/test_loss_ablation.py` use one constructed batch where the variance hinge is active and the features are correlated. Each included term has a nonzero gradient on the online latent. The sum of those gradients matches the scalar that is trained. The detached target gets no gradient. When the latent standard deviation is already above the hinge, the variance gradient is exactly zero even though the term is included. So a variance term can be present in the formula and still be inactive. In the 8-epoch runs it is not inactive: B and D validation losses stay near 45, which is the weighted variance hinge, while A and C, which omit that hinge, sit near 0.04 to 0.08.

## Scorer check on the same 16 validation episodes

Episodes 1440–1455, dump seed 0. Not the sealed test. Historical weights only.

Open-loop horizon 10:

| Checkpoint | Cosine | Norm ratio | Normalized vector error | Rollout MSE | Pred / target rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSE seed 42 | 0.861 | 0.990 | 0.273 | 0.176 | 5.74 / 6.91 |
| MSE seed 43 | 0.841 | 0.959 | 0.301 | 0.192 | 6.42 / 7.28 |
| VICReg seed 42 | 0.386 | 1.256 | 1.590 | 1.173 | 6.34 / 7.89 |
| VICReg seed 43 | 0.363 | 1.290 | 1.696 | 1.240 | 7.19 / 8.38 |

No cosine was undefined. Teacher-forced horizon 10 restores VICReg cosine to 0.924 and 0.918, with ratios still near 1.3. This is the published pattern, a few tenths higher than the test-set 0.308 / 0.810 figures, on a different episode block.

## Eight-epoch factorial

Open-loop horizon 10, same 16 validation episodes. Both seeds are shown because the schedule is short.

| Variant | Seed 42 cosine / ratio | Seed 43 cosine / ratio | Teacher-forced cosine, seeds 42 / 43 |
| --- | ---: | ---: | ---: |
| A invariance | 0.912 / 1.20 | 0.807 / 0.96 | 0.993 / 0.991 |
| B invariance + variance | 0.628 / 2.77 | 0.662 / 7.83 | 0.931 / 0.820 |
| C invariance + covariance | 0.952 / 0.26 | 0.931 / 0.23 | 0.994 / 0.994 |
| D full VICReg | 0.413 / 2.01 | 0.658 / 16.2 | 0.643 / 0.403 |
| E full, no photometric aug | 0.725 / 0.75 | 0.517 / 0.46 | 0.936 / 0.853 |

Null cosine counts are zero in every cell. Prediction and target effective ranks are about 1 to 4, against about 6 to 9 for the 200-epoch models. Target per-dimension variance is about 0.07 to 0.14 without the variance hinge and about 0.001 to 0.005 with it. The hinge has not finished its work.

What this supports, narrowly:

- Weighted invariance alone keeps open-loop cosine high and the ratio near one, and teacher forcing stays high.
- Adding the variance hinge is the change that lowers open-loop cosine and pushes the norm ratio above one. Teacher forcing brings B's cosine back up.
- Adding covariance alone does not lower cosine. It shrinks the ratio to about 0.2.
- Full VICReg at 8 epochs has low or middling cosine and a ratio that is still far above one, especially on seed 43. It does not yet have the historical near-unit ratio.
- Turning photometric augmentation off does not produce that signature either. Seed 42 stays near ratio 0.75 with cosine 0.73. Seed 43 drops to cosine 0.52 and ratio 0.46.

The same ordering appears on dump seed 2, episodes 0–15, which were not in the training dump and were not the intervention holdout. That is a confirmation of the 8-epoch pattern, not of the 200-epoch gap. D on that seed is cosine 0.431 / 0.722 with ratios 2.26 / 16.7. A stays at 0.907 / 0.758 with ratios near one.

Horizon 1 and horizon 5 are in `experiments/runs/loss_ablation_v1/table.csv`. For A, cosine is already high at one step. For D, cosine is low even at one step (0.30 and 0.24) and the ratio is already large. The historical 200-epoch model is different: its early cosine is higher and the ratio is near one by step 10. An 8-epoch full VICReg is not a small version of that model.

## Planning

v2 validation horizon 6 has success rates from 0.06 (oracle and no-action) to about 0.42 (action-conditioned JEPA), so the benchmark does separate controllers. The ablation planners used that frozen budget on goal seeds 110–113. They were not used to change it. Final goal seeds were not scored.

| Variant | Success, seeds 42 / 43 | Mean progress, seeds 42 / 43 |
| --- | ---: | ---: |
| A | 0.375 / 0.125 | 0.122 / 0.044 |
| B | 0.312 / 0.062 | -0.935 / -0.201 |
| C | 0.188 / 0.062 | -1.120 / -0.944 |
| D | 0.000 / 0.000 | -2.244 / -0.310 |
| E | 0.375 / 0.062 | -0.768 / -1.629 |

Every variant's progress is below the frozen oracle. The paired intervals exclude zero. Full VICReg never succeeds. Invariance-only is the least bad planner and still well below the 200-epoch VICReg and MSE runs. These planning numbers describe undertrained checkpoints. They are not a ranking of the published models.

## Conclusion

The cosine gap with a near-unit ratio is present in the 200-epoch MSE and VICReg checkpoints on this validation block. The matched 8-epoch ablation does not recreate that pair of facts. The variance hinge is the included term that first cuts open-loop cosine, and while it is still binding it also inflates the norm ratio. Covariance does not cut cosine. Photometric augmentation is not required for the short-run pattern. Teacher forcing repairs cosine for invariance and for invariance-plus-variance, and does so less completely for full VICReg at epoch 8. Attributing the published horizon-10 gap to one regularizer needs the same factorial at the original 200 epochs. That run was not done.

## Reproduction

```bash
python3.13 -m pytest -q tests/test_loss_ablation.py
python3.13 scripts/run_loss_ablation.py --role smoke
python3.13 scripts/run_loss_ablation.py --role train
python3.13 scripts/eval_loss_ablation.py --role validation
python3.13 scripts/eval_loss_ablation.py --role historical
python3.13 scripts/eval_loss_ablation.py --role confirmation
python3.13 scripts/eval_loss_ablation_planning.py
```

The train command refuses to overwrite `outputs/mpm_high_loss_ablation/*_s*/last.pt`. It does not write into `outputs/mpm_high_runs`.
