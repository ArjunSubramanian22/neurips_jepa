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
