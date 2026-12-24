# E1 fix: diagnosis, pre-listed fixes, selection rule

Written 24 December 2026, about 00:15 CST, after the swap diagnosis and before any fix was implemented or evaluated.

## Starting point

On the 192 E1 development home goals (seed 312000, CEM 300/30/30, context 2), M1 with the temporal-head cost succeeds on 121/192 (63.0%). The target is 70%.

## Swap diagnosis (71 failed development goals, CEM seed 315000)

Arms:
- **LL:** learned dynamics, learned cost.
- **TL:** true simulator rollouts, learned cost on the encoded true final frame.
- **LP:** learned dynamics, geodesic cost on the ridge-probed state (probe R² 0.998).
- **TP:** true dynamics, true geodesic cost.

| Arm | Short (7) | Medium (25) | Long (39) | Total |
|---|---:|---:|---:|---:|
| LL | 4 | 10 | 4 | 18/71 (25%) |
| TL | 6 | 17 | 7 | 30/71 (42%) |
| LP | 6 | 18 | 17 | 41/71 (58%) |
| TP | 7 | 22 | 28 | 57/71 (80%) |

- LL re-solves 18 goals by replanning noise alone. This is the floor against which the other arms are compared.
- The cost is the larger bottleneck: +23 goals from LP, against +12 from TL. The two gains roughly add (+39 from TP).
- The cost's failure sits in the long stratum. LP raises long-stratum success from 4 to 17, while TL raises it only from 4 to 7.

**Cost ranking check** (600 fresh pairs, seed 777; Spearman ρ between head output and true geodesic):

| | Short | Medium | Long | All |
|---|---:|---:|---:|---:|
| Temporal head | 0.92 | 0.84 | **0.24** | 0.91 |
| Euclidean distance (reference) | 0.96 | 0.48 | −0.20 | 0.63 |
| Latent L2 | | | | 0.15 |

The head saturates: its mean predicted separation is 48 steps at a 159 px geodesic and 64 steps at 239 px. Two training choices plausibly cause this:
1. Separations k are sampled log-uniformly, so pairs with k > 50 are rare.
2. The target log1p(k) compresses long separations.

## Pre-listed fixes (at most 4; no others will be tried)

Each fix is a change to the general M1 pipeline. The chosen fix becomes the default for every environment, so E2 and E3 are re-gated with it; it is not an E1-only setting.

| Id | Component | Change | Cost |
|---|---|---|---|
| F1 | Cost | Temporal head on all training episodes (not 3,000), 18,000 steps (not 6,000), separation k sampled uniformly on [0, 100 − t] (not log-uniformly). Target and loss unchanged. | minutes |
| F2 | Cost | F1, plus regress k/100 directly (linear target) with the same 0.2-quantile loss, instead of log1p(k). Planning uses the head output as the cost, as before. | minutes |
| F3 | Dynamics | Fine-tune the M1 predictor (encoder frozen, cached latents) for 5,000 steps with an open-loop loss over 5 predicted blocks after 3 observed frames, matching how CEM uses it. lr 1e-4, otherwise as training. | under 1 GPU-hour |
| F4 | Planner | CEM horizon 10 blocks (not 5), same samples, iterations and elites. | twice the planning compute |

## Selection rule (fixed now)

- **Goals:** every fix is evaluated on the same 192 development goals (seed 312000) with the home-eval CEM seed, paired with the 121/192 baseline. These goals are development data; none is a test goal.
- **Choice:** the configuration with the highest development success among F1–F4, ties broken by lower compute.
- **One combination allowed:** if the best cost fix (F1 or F2) and F3 each improve on the baseline by at least 3 points, the combination "best cost fix + F3" is also evaluated, and it is chosen if it beats the best single fix.
- **No rescue:** if no configuration beats 121/192, E1 is reported as failing G0 with its current pipeline, and the program continues only with environments that passed. At least two are required.

## Confirmatory retest (once)

- The chosen configuration is frozen in a commit (code, hashes, goal seed) before the run.
- It is evaluated on 192 fresh goals at seed 313000, never used before. CEM seed: the home-eval default.
- **Pass:** at least 70% success (134/192). The Wilson 95% interval is reported with it.
- The development baseline is also evaluated on the same 192 fresh goals, so old and new results are reported side by side.

## Development results (192 goals, seed 312000, CEM 300/30/30)

| Config | Success | Short / medium / long | vs baseline |
|---|---|---|---:|
| Baseline (original head) | 121/192 (63.0%) | 0.89 / 0.61 / 0.39 | — |
| F1: uniform k, all episodes, 18k steps | 125/192 (65.1%) | 0.84 / 0.61 / 0.50 | +2.1 |
| **F2: F1 + linear target** | **138/192 (71.9%)** | 0.86 / 0.77 / 0.53 | **+8.9** |
| F3: rollout fine-tune of the predictor | 109/192 (56.8%) | 0.88 / 0.50 / 0.33 | −6.3 |
| F4: CEM horizon 10 | 55/192 (28.6%) | 0.47 / 0.30 / 0.09 | −32.8 |

**Choice: F2.** F3 does not improve by 3 points or more, so no combination is evaluated. F2 becomes the default goal-cost configuration of the M1 pipeline for every environment: `--episodes 0 --steps 18000 --pairs uniform --target linear`.

F3 also failed to lower open-loop validation error: block-5 error went from 0.0112 to 0.0108, and block-1 error rose from 0.0026 to 0.0033. F4's collapse suggests that a longer horizon compounds model error under this cost.

## Frozen retest (24 December, 04:55 CST)

- **Model:** `e1_home_conv_s0` (final.pt sha256 prefix ed802a059e1d7185).
- **Cost:** `e1_home_temporal_F2` (final.pt sha256 prefix 2bad9d9df6e26a10).
- **Goals:** 192 fresh goals at seed 313000, never used before. CEM seed equals the goal seed, as in home-eval.
- **Primary:** CEM 300/30/30, horizon 5, context 2, the configuration selected on development goals. Pass: at least 134/192 (70%), with a Wilson 95% interval.
- **Reported alongside, on the same goals:**
  - The original head with 300/30/30 (old pipeline).
  - F2 with the reduced planner 300/10/30, which later stages use per the budget decision.
- **One run each, no reruns.**

## Retest result (24 December, 05:25 CST): E1 FAILS G0

- **Primary** (F2 head, CEM 300/30/30, 192 fresh goals at seed 313000): **127/192 = 66.1%**, Wilson 95% interval [59.2, 72.5]. The pass bar was 134/192 (70%), so **E1 fails G0**.
  - By stratum: short 0.80, medium 0.66, long 0.53. Random actions: 0.5%.
  - On development goals the same configuration scored 138/192 (71.9%). The 5.8-point drop on fresh goals is consistent with selection on development goals plus sampling noise.
- **Secondary arms** on the same goals (original head at 300/30/30; F2 at 300/10/30) are reported below when they finish. They cannot change the outcome.
- **Consequence**, per the user's rule ("If E1 still fails, continue only with environments that passed"): E1 leaves the main program. Its results so far are kept and reported as a negative result:
  - the swap diagnosis;
  - the cost saturation;
  - the planner-budget effect;
  - the failed gate.

**Secondary arms** on the same 192 fresh goals:

| Configuration | Success | Note |
|---|---|---|
| Original head, 300/30/30 | 115/192 (59.9%) | F2 gained +6.2 points on fresh goals |
| F2, 300/10/30 | 144/192 (75.0%) | the planner later stages use; the pre-registered primary (300/30/30) decides G0, so E1 still fails |
