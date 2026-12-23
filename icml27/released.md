# Released predictor transfer and closed-loop Push-T

Two pilot starts 95100–95101 verified mechanics only. Freeze training starts 95200–95247 and evaluation starts 95248–95343. Use the released JEPA-WM and DINO-WM Push-T predictors, native image normalization and the two latest measured frames with the action taken between them. Use exactly the same simulation tree across variants. At reset draw uniform block rotation and interior position. Place the agent near the bar. Two possible relative commands in the block's initial frame, each held for five simulator steps. Apply one zero block before branching. For each of eight reachable terminal goal images plan three actions with feedback, rescoring after each executed command from the actual new observations. Enumerate both next actions and all four two-step sequences when at least two actions remain. Choose lowest terminal patch MSE to the desired image. Execute only the first action. Secondary one-step greedy feedback, an exact physical two-step controller and uniform random are controls. Score Euclidean block reference point endpoint error in workspace widths and fraction below 10 pixels. Goal images are provided. Actual branch outcomes are hidden until execution. This is a small contact-rich planning task, not the standard benchmark.

Use the original weights without changes, or fit the output channel gains and offsets only. This parameterization can be folded into DINO-WM's last LayerNorm and JEPA-WM's last linear layer. Freeze every earlier layer. Fit all 14 observed transitions per training reset. Per channel minimize population squared error plus lambda times max(0, floor minus output standard deviation). Pool across transitions and spatial tokens. Use exact empirical moments, no covariance or variance ridge. Compare zero versus unit penalty at floor one as primary, also test training target SD and weight 0.1 with unit floor. Apply the fitted output recursively at each simulated step. Compare block error differences averaged over goals within reset using 5,000 paired draws, 97.5% intervals per released checkpoint for primary contrasts. All other comparisons descriptive. The checkpoints share a DINOv2 backbone, environment and action bank. No new independent pretraining seeds or claims about full-network training.

## Additional predictor fine-tuning
To test whether output adaptation misses an internal effect, separately update all six predictor transformer blocks on each checkpoint. Start both arms from the identical release, keep visual encoder and external action/proprioception embeddings frozen, disable dropout, and use AdamW (1e-5, weight decay .01, gradient norm cap 1). Draw four distinct transition edges per calibration reset from RNG 20271223, shuffle jointly, 24 updates of eight. Optimize next-frame visual MSE alone or add one unit-weight std hinge per visual channel pooled across images and spatial tokens (sample variance, ridge .0001). Only evaluate the last iterate. Use the last 32 evaluation starts 95312–95343 for this secondary matched comparison, fixed before examining their outcomes. These starts are also in the primary comparison. Use the same two-step MPC and greedy feedback. Intervals conditional on this training order and a single pretraining checkpoint per model. No pretraining or independent seed claim.

## Exploratory controls added during evaluation

Early high success suggested a shortcut via the visible pusher. Test a linear least-squares pusher model on the same 48 training starts. Predict displacement and next velocity from current velocity and command, then score predicted pusher position against the exact goal pusher position. This deliberately privileged diagnostic receives no block state. Also rerender the 32 fine-tuning evaluation starts with the pusher removed from the terminal image only. Keep the block, background, actual physical trajectory and current observations fixed. Compare the same two tuned predictors and verify original costs at each reset. This changes the distribution of goal images, so a difference cannot by itself establish shortcut use. Report these checks and orientation errors as exploratory.

## Provenance and output guide

Models and simulator are from Meta's [JEPA-WMs release](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0) (CC BY-NC 4.0). The local experiments modify predictor parameters only. No upstream weights, adapted checkpoints or training images are distributed here. Both predictors use a frozen DINOv2 ViT-S/14. Inputs and local file names follow [dino.py](dino.py) and [released.py](released.py).

| Input | SHA-256 |
|---|---|
| [DINO-WM](https://dl.fbaipublicfiles.com/jepa-wms/pt_dino-wm.pth.tar) | 8ec9cb05f22812d7f12e3c216b0637f41641055c0653e503e2746edb981b550f |
| [JEPA-WM](https://dl.fbaipublicfiles.com/jepa-wms/pt_jepa-wm.pth.tar) | 9beca3eafe0739c3b3adb5d734fa435ccbda0fea8a65d53d4cccec176aaaa0eb |
| DINOv2 | b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9 |

[Output directory](../reports/icml27/released). The released model names in tables are shortened to dino and jepa. Within each model directory, first and second are candidate costs to each goal with rows indexed by binary tree nodes 2–15 and 4–15 respectively. The root is 1, its two children are 2 and 3, and terminal goals are 8–15. Arm order for the main arrays is released, mse, unit, weak, target. The released arm uses untouched weights. The oracle knows exact future block positions within its horizon and can still miss the three-action goal. The random baseline averages all eight sequences exactly.

The first DINO collection process cached only the first patch by mistake. The original controller stopped on the incompatible shape. [Recovery](repair_cache.py) recomputed predictions from the cached input tensors, checked the first patch against the original and replaced the files atomically. The final controller checks every shape, and [integrity checks](released_integrity.py) verify all 256 patches, paired states and command histories, and matched optimization starts. The first hidden-pusher rendering check also stopped when moving the body failed to change the image. The final version removes the shape after physics and checks image change and state equality. Initial failed logs are retained alongside successful ones.

For a new collection in the configured environment run the following from the project root. The recovery script is historical and unnecessary for new data.

```sh
for name in dino jepa; do
  python -m icml27.released "$name" 95100 95102
  python -m icml27.released "$name" 95200 95344
  python -m icml27.released_control "$name"
  for arm in mse unit; do
    python -m icml27.released_tune "$name" "$arm" eval
  done
  python -m icml27.live_feedback "$name"
  python -m icml27.released_hidden "$name"
done
python -m icml27.released_integrity
python -m icml27.released_results
python -m icml27.released_shortcut
python -m icml27.released_audit
```

The last command needs only NumPy, pandas and the committed outputs. It checks physical distances and threshold outcomes against the recorded simulator states and summarizes paired effects. In transfer.csv, response is squared error in the predicted difference between sibling actions divided by squared true sibling difference, summing across sibling pairs and visual features within reset. Lower is better. The endpoint angle is the smallest absolute difference modulo 360 degrees. Counts of improved or worse resets in paired_secondary.csv exclude exact ties. Percentile intervals are conditional on the fitted predictors. With very few action switches they can have an endpoint exactly at zero and should not be used as equivalence tests.

## Results, 23 December 2026

The unit penalty changed prediction errors more consistently than it changed actions. Training used 48 starts. The 96 matched evaluation starts generated 768 reachable goals, with eight correlated goals per start. Mean errors below are in simulator pixels, converted from [workspace widths](../reports/icml27/released/summary.csv). Positive differences indicate higher error with the penalty.

| Output adaptation | MSE only | MSE + unit | Difference and 97.5% paired interval | Success, MSE → unit | Changed sequences |
|---|---:|---:|---:|---:|---:|
| DINO-WM | 1.290 | 1.356 | +0.066 [−0.047, +0.193] | 93.49% → 92.97% | 8/768 |
| JEPA-WM | 1.217 | 1.102 | −0.115 [−0.328, +0.031] | 93.62% → 94.01% | 7/768 |

The penalty changed gains in 60/384 DINO-WM and 90/384 JEPA-WM channels. Neither primary interval excludes zero. The unmodified releases achieved 93.10% and 93.36% success, versus 21.52% for random sequences. [Feedback](../reports/icml27/released/replanning.csv) revised the second action in 15.1% and 14.3% of goals for the unmodified predictors. Mean errors fell by 2.09 and 2.04 pixels relative to committing to both planned actions and using feedback only for the last command. The two-step physical oracle uses block position alone, which omits orientation and pusher location and need not minimize three-step error.

### Updating the entire predictor

[Paired secondary estimates](../reports/icml27/released/paired_secondary.csv) use 32 overlapping starts and descriptive 95% intervals. Mean training hinge over the last eight updates fell from 0.01929 to 0.01518 for DINO-WM and 0.02983 to 0.02643 for JEPA-WM. Relative to MSE-only adaptation, held-out prediction MSE rose.

| Predictor | One-step MSE change | Two-step MSE change | Two-step response error change | Block error change, px |
|---|---:|---:|---:|---:|
| DINO-WM | +0.00114 [0.00095, 0.00133] | +0.00138 [0.00077, 0.00193] | +0.00304 [−0.00046, 0.00654] | −0.081 [−0.242, 0] |
| JEPA-WM | +0.00073 [0.00059, 0.00085] | +0.00104 [0.00087, 0.00120] | +0.00178 [0.00108, 0.00247] | +0.048 [0, 0.145] |

Only one of 256 [sequences](../reports/icml27/released/decisions.csv) changed per model. Each comparison uses one training order and one release. The results support a small prediction tradeoff under this update schedule. Claims of general planning harm or improvement remain unsupported.

### Why do decisions persist?

Run `python -m icml27.released_margins` on the saved candidate costs. For each baseline history, group sequences by first action and let g be the gap between the two group minima. Let d be the vector of cost changes across candidates under the penalty. Each group minimum moves by an amount between min(d) and max(d), even if the best continuation changes. Thus if g > max(d) − min(d), the winning action persists. If this holds at each baseline history, deterministic execution reaches the same observations and preserves the entire sequence by induction.

This retrospective sufficient condition [certifies](../reports/icml27/released/stability.csv) 750/768 and 742/768 sequences for output adaptation and 249/256 and 254/256 for all-block tuning, respectively. It uses both arms' scores. It does not predict performance before adaptation or guarantee correct actions.

### Goal information

In the [exploratory controls](../reports/icml27/released/shortcut.csv), the privileged pusher-only controller reached 78.91% success with 3.03 px mean error. Hiding the goal pusher raised MSE-only tuned error from 1.08 to 2.25 px for DINO-WM and 1.25 to 3.22 px for JEPA-WM. The penalty changed hidden-goal error by +0.016 [−0.207, 0.194] and −0.070 [−0.209, 0.000] px. The goal rendering matters. Both image distribution shift and information loss could contribute. The two-command alphabet, short horizon, high success, shared backbone and single environment limit generalization. This is a controlled stress test and cannot establish performance on standard continuous-action Push-T.
