# E2 repair and mismatch challenge (exploratory, development data; cutoffs fixed before training)

Written 24 December 2026, before any repaired model was trained. Development data only: replicate-0 pools (`{env}_K{k}_s0`), the pilot's validation goals, and the exploratory probe and goal sets. Not confirmatory. Code: `icml27/diversity/train.py` (`time_var`, `time_margin`, `idm`) and `icml27/diversity/explore.py` (`REPAIR`, `r_chain`, `content_runs`, `mix_dataset`).

The collapse itself is a known failure: Sobal et al. 2022 (arXiv 2211.10831), fixed by PLDM's across-time variance term (arXiv 2502.14819, App. D.1.1–D.1.2, verified from the PDF, p. 20). Here it is used only as a tool.

## Repaired loss

The LeWM loss is unchanged (prediction MSE + 0.09 × SIGReg), plus PLDM's across-time variance hinge:

> L_tv = w · mean_{b,j} relu(m − sqrt(Var_t z_{b,t,j} + 1e-4))

Var_t is taken over the 4 frames of each training sequence (t, t+5, t+10, t+15).

**Margin m = 0.5**, fixed from measurements of existing encoders before any repaired training. The table shows the mean per-dimension std within a 4-frame window, and the hinge at m = 0.5:

| Encoder | Window std | Hinge at 0.5 |
|---|---|---|
| E2 K = 1, on its own layout | 0.72 | 0.055 (nearly inactive) |
| E2 K = 64 (collapsed) | 0.01 | 0.49 (maximal) |
| E3b, all K | ≈ 0.44 | ≈ 0.14 |

**Settings.** At most 3; the same loss for K = 1 and K = 64:

| Tag | Weight w | IDM | When |
|---|---|---|---|
| tv1 | 1 | none | first |
| tv3 | 3 (about PLDM's ratio of variance-across-time to prediction weight) | none | first |
| tv3idm | 3 | MLP on (z_t, z_{t+1}) → 5-step action block, weight 1 | only if neither tv1 nor tv3 passes |

## Usability cutoffs for E2 (all must hold, replicate 0)

**U1. The K = 64 encoder keeps the ball.** On the `val` probe set (16 unseen layouts):
- within-episode share of latent variance ≥ 0.30;
- ball-position ridge-probe R² ≥ 0.80 on both coordinates, fit on half the layouts and scored on the other half.

For reference: the baseline K = 64 scores 3e-5 with strongly negative R², and the baseline K = 8 scores 0.58 with R² 0.96 / 0.88.

**U2. K = 1 still plans on its own layout.** Cell (1, 1, 1) on the 32 `tr1` goals must score both:
- ≥ 60% success;
- no more than 10 points below the baseline (1, 1, 1) on the same goals (job 067).

**U3. The all-64 cell beats random actions on unseen layouts.** Cell (64, 64, 64) on the 76 validation goals must score both:
- ≥ 25% success;
- a Wilson 95% lower bound above 9.9%, the random-action floor measured on these goals.

**Selection.**
- If more than one setting passes, choose the one with the highest (64, 64, 64) validation success; a tie goes to the smaller weight.
- If none passes, run tv3idm once.
- If tv3idm also fails, E2 is unusable, and the mismatch question rests on E3b only.

## Step 4: does the mismatch survive the repaired loss?

With the chosen setting, train cells (1, 1, 1), (64, 1, 1), (1, 64, 1) and (64, 64, 1) on E2 and on E3b, replicate 0 (one development seed each). Evaluate them on the validation goals.

- **Mismatch** Δ_mis = S(64, 1, 1) − S(1, 1, 1), as a paired difference on the same goals. The 95% CI is a bootstrap over units, then goals.
- **SURVIVES** in an environment if Δ_mis ≤ −7 points and the CI upper bound is below 0.
- **VANISHES** if Δ_mis > −3 points.
- Anything else is **UNCLEAR**.
- Also reported: the interaction [S(64, 64, 1) − S(1, 64, 1)] − Δ_mis.

## Step 5: what the result adds beyond "narrow dynamics fails on unfamiliar latents"

All of these are exploratory, on replicate 0 with the chosen loss, in both environments.

1. **Size.** Δ_mis in points and relative to S(1, 1, 1), next to the gain from diversifying dynamics.
2. **Invisible on training layouts.**
   - Cells (1, 1, 1) and (64, 1, 1) on the 32–48 `tr1` goals, which are D1's own layout.
   - The same comparison of rollout error on the `tr1_s0` probe set.
   - Prediction: no planning difference on training layouts, so the harm cannot be seen during training.
3. **Offline predictor.**
   - The relative 5-block rollout error on held-out probe layouts (`dynerr`, `val`) for every dynamics run.
   - The question is whether its ratio (E64, D1) / (E1, D1) predicts the sign and size of Δ_mis across environments, seeds and losses.
   - Its rank correlation with success, over all dynamics runs, is reported.
4. **Cheap remedy.**
   - Dynamics data D_1p5: 9,500 episodes on layout 0 plus 500 spread over training layouts 1–63, at the same total of 10,000.
   - Cell (64, 1p5, 1) is compared with (64, 1, 1) and (64, 64, 1).
   - A remedy "works" if it recovers at least half the gap from (64, 1, 1) to (64, 64, 1).

## Forecast

**Encoders:** E2 needs 4 (tv1 and tv3 × K = 1 and 64), plus up to 2 for tv3idm. E3b needs 2.

**Dynamics, costs and evaluations:** minutes to tens of minutes each.

**Total:** about 8 encoder trainings at about 100 minutes each with 3 shared slots. That is about 5–6 hours of wall time, plus about 3 hours of dynamics, cost, evaluation and mix-dataset builds. Overall about one day of queue time, behind the pilot and the E3b replicate-1 checks.

## Results

Not run yet.
