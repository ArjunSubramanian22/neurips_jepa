# Stage 2 pilot: exploratory follow-ups (NOT confirmatory)

Everything here was chosen after looking at pilot replicate 0. It is hypothesis-generating only. Every goal, layout and seed used here is development data and may not enter a sealed test. Code: `icml27/diversity/explore.py`. Outputs: `reports/icml27/diversity/explore/`. The frozen pilot (`docs/ICML_DIVERSITY_PILOT_PROTOCOL.md`) was not changed and ran to completion first.

Requested on 24 December 2026, after replicate 0:

1. **Encoder–dynamics mismatch (E3b).** Does each of these repeat in replicate 1, with paired 95% CIs?
   - E64_D1_C1 is about 20 points below E1_D1_C1.
   - E64_D64_C64 is about 29 points above E64_D1_C64.

   The cause to test is dynamics prediction error on unseen layouts under the diverse encoder.
2. **E2 near the floor, and J8 beats J64.** Check success on training layouts, longer training at K = 64, and swaps. Decide between undertraining, a bad layout draw, a bug, or a task that is too hard.
3. **Prior work.** See `docs/ICML_DIVERSITY_PRIOR_MISMATCH.md`.

## Methods

**Paired differences.** `explore.paired`:
- Per replicate, cells are paired on the same 96 (E3b) or 76 (E2) validation goals.
- Success is averaged over goals within units, then over units.
- The 95% CI is a bootstrap over units, then goals within units (10,000 draws).
- The pooled value is the mean of the two replicates, with units and goals resampled inside each one. Replicates are held fixed because a two-replicate bootstrap is degenerate. Per-replicate values are always shown.

**Probe sets.** Fresh logging-policy episodes, built with data seeds 329300+ (E2) and 349300+ (E3b):

| Probe set | Episodes | Seen by |
|---|---|---|
| `val` | 16 validation layouts × 8 | No training set |
| `tr1_s{s}` | Training layout 0 × 64 | Every K |
| `tr64_s{s}` | Training layouts 8–23 × 8 | K = 64 only |

**Dynamics error.** `explore.dynerr`:
- Open-loop rollout of the logged actions for 5 blocks, from frames 10, 25, 40, 55 and 70, with two observed context frames, as in planning.
- `rel` is the MSE divided by the encoder's total latent variance on that probe set. It is scale-free across encoders.
- `copy` is the MSE divided by the error of predicting no change; below 1 means better than "nothing moves".
- Cost fidelity is the Spearman correlation between head(ẑ_H, g) and head(z_H, g), with the episode's last frame as g.

**Encoder content.** `explore.encoder_content`:
- The share of latent variance that lies within episodes; this part moves with the agent or object.
- A ridge probe of the state, fit on half the probe layouts and scored on the other half.

**Swaps.** `explore.swap_cell` uses the pilot planner (300/10/30, horizon 5, context 2) through `swap.run_arm`. The arms are:
- LL: learned dynamics and cost (the control, in the same code path).
- TL: true simulator rollouts scored by the learned cost on the encoded true frame.
- LP: learned dynamics and the privileged cost on the probed state.
- TP: true dynamics and the privileged cost.

The privileged cost is the maze shortest path (E2) or the pose error (E3b). Within a cell, TL depends only on the encoder and the cost head. So TL(E64, ·, C1) is the same planner for D1 and D64, and it shows directly how much of the D1 → D64 gap the dynamics explains.

## Results

(Filled in from the raw files as each run finishes; see below.)
