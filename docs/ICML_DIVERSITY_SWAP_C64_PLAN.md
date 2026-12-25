# Exploratory follow-up: the E1_D1_C64 swaps (plan frozen 24 December 2026, before running)

**Purpose.** In the existing swaps, the C64 comparison set a diverse encoder with diverse-data cost (E64_D1_C64) against a narrow encoder with narrow-data cost (E1_D1_C1). That changed the cost data in one arm only. Adding E1_D1_C64 lets the encoder harm be measured with the same cost data in both arms. This is exploratory and changes no frozen rule.

## What was already known when this was written

- **All existing E3b swaps, both seeds** (LL and TL arms, 96 validation goals): E1_D1_C1, E64_D1_C1 and E64_D1_C64 (`docs/ICML_DIVERSITY_THEORY.md` §5).
  - Seed 0: REPEATS. Seed 1: UNCLEAR.
- **Pilot success rates for E1_D1_C64:** 78.1 (r0) and 80.2 (r1). These come from the pilot evaluation path, not the swap path.
- **Not known:** any E1_D1_C64 swap outcome.

## Jobs

Two queue jobs, `120_x_e3b_swap_E1_D1_C64_s{0,1}`. The command is the same as jobs 080/081:

`python3.13 -m icml27.diversity.explore swap --env e3b --seed S --cell E1_D1_C64 --arms LL,TL`

- Same 96 validation goals, the same planner (CEM 300/10/30, horizon 5, context 2), and the same per-unit CEM seeds.
- **Priority 120.** The queue starts pending jobs in name order, so these start only when no repair (085) or step-4/5 job is pending and a slot is free. They run in a spare slot and never take one a waiting repair or step-4 job could use.
- If a step-4 job is queued while one of these is running, the swap is stopped (it is restartable from scratch) so the step-4 job is not delayed.

## Analysis (`icml27/diversity/theory_swaps.py --four-way`, committed with this plan)

**Encoder harm with matched cost data**, for each seed and each (dynamics X ∈ {learned, true}, cost C ∈ {C1, C64}):

H[X, C] = S(E1_D1_C, X) − S(E64_D1_C, X), where positive means harm.

**Reductions from the baseline H0 = H[learned, C1]:**
- **dynamics:** H0 − H[true, C1].
- **cost:** H0 − H[learned, C64].
- **both:** H0 − H[true, C64].
- Also reported: the dynamics reduction at C64, and the cost reduction under true dynamics.

All are paired on goals, with 95% CIs from 10,000 bootstrap draws over units, then goals within units (rng seed 0), as for the other swaps.

**Classification, per seed, never pooled.** A change *fixes* the harm if it removes at least half of H0 and its CI lies above 0.
- **DYNAMICS:** true dynamics fix it and C64 cost does not.
- **COST:** C64 cost fixes it and true dynamics do not.
- **BOTH:** changing both fixes it, and the single changes do not split as above (each alone fixes it, or neither alone does).
- **UNRESOLVED:** H0's CI includes 0, or changing both does not fix it.

Two seeds cannot establish how often each cause occurs. If the seeds disagree, both verdicts are reported as they are.
