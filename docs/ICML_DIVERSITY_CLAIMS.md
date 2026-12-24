# Claims ledger: component-level layout diversity

Status on 23 December 2026. A claim enters the paper only with a frozen protocol, a sealed test opened once, and the analysis script committed before the test.

| Claim | Statement | Evidence | Status |
|---|---|---|---|
| C1 | At fixed total data, layout diversity has unequal and interacting effects across encoder, dynamics and goal cost | Phase 2 factorial | not run |
| C2 | Oracle substitution identifies the same bottleneck as the training factorial | Phase 3 | not run |
| C3 | An offline diagnostic, frozen and then tested prospectively on E3, predicts which component to diversify | Phase 4 | not run |
| C4 | Diagnose-then-diversify beats uniform joint diversification | Phase 5 | not run |

## Supporting facts measured so far (development data only)

- At a single layout, a learned temporal-distance cost beats terminal latent L2 on E1 home goals: 121/192 against 50/192 on the same goals, same model and same planner. The gain is concentrated in long goals: 39.1% against 1.6%. This is consistent with 2608.12959, 2605.22164 and 2611.34509, and is not a new claim.
- On E2, latent L2 and the temporal head are close: 52/64 against 50/64.
- G0 is not passed. See [ICML_DIVERSITY_PHASE0_RESULTS.md](ICML_DIVERSITY_PHASE0_RESULTS.md).
