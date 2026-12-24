# E2 re-gate after the velocity-clip fix (frozen 24 December, 05:00 CST)

**Why.** E2 lacked D4RL's velocity clip. After the fix, the nominal data, `e2_home_conv_s0` and the original temporal head were rebuilt.

**Development results** (seed 322000; the home maze has no long stratum, so 64 of the 96 requested goals were produced):
- Latent cost: 48/64 (75%).
- Original temporal head: 52/64 (81%).

**Pipeline cost.** E1's selection made F2 the default goal-cost configuration (`--episodes 0 --steps 18000 --pairs uniform --target linear`). E2's head is retrained with it as `e2_home_temporal_F2`. Nothing else changes.

**Frozen retest:**
- **Goals:** requested at seed 323000, never used before. `--goals 288` yields 192 goals over the two available strata.
- **Primary:** `e2_home_conv_s0` with `e2_home_temporal_F2`, CEM 300/30/30, horizon 5, context 2. Pass: at least 70%, with a Wilson 95% interval.
- **Reported on the same goals:**
  - The original head with 300/30/30.
  - F2 with the reduced planner 300/10/30.
  - Random-action success.
- **One run each, no reruns.**

## Result (24 December, 05:25 CST): E2 PASSES G0

- **Primary** (F2 head, CEM 300/30/30, seed 323000): **137/192 = 71.4%**, Wilson 95% interval [64.6, 77.3].
  - The pass rule was a point estimate of at least 70%. Its lower bound is below 70%, which is reported as stated.
  - By stratum: 0.58 (3–4 cells) and 0.84 (5–6 cells). Random actions: 12.0%.
- **Secondary arms** (original head; F2 at 300/10/30) are reported when they finish.

**Secondary arms** on the same 192 fresh goals:

| Configuration | Success | Note |
|---|---|---|
| Original head, 300/30/30 | 141/192 (73.4%) | F2 is 2.1 points lower on E2 |
| F2, 300/10/30 | 142/192 (74.0%) | |
