# Stage 4 decision for the author

**Recommendation. Choose A and authorize one bounded development iteration on switching during an episode.** The two-policy one-switch oracle clears the five-point criterion on both development tasks. Push-T clears it by only three extra successes and its interval reaches zero. Proceed as a feasibility test of a sequential gate.

| Development evidence | TwoRoom detours | Hard Push-T |
|---|---:|---:|
| Best fixed policy among model and retrieval | 6/32 | 3/32 |
| Oracle choosing one fixed policy for each goal | 7/32 | 4/32 |
| Oracle allowed one switch during a rollout | 19/32 | 6/32 |
| Existing calibrated gate on a separate 96-goal development split | 39 vs 20 successes for best baseline | 6 vs 7 successes for best baseline |

[Restricted-oracle outputs](../reports/icml27/stage3/pair_oracles.csv) · [Gate outputs](../reports/icml27/decision_calibration/summary.csv)

The relevant opportunity is timing. Selecting an expert once per episode gained one success per task. Changing experts later added twelve in TwoRoom and two in Push-T. The oracles choose retrospectively using simulator outcomes. The earlier gate used a separate LeWM regression per task and extra simulator branches during calibration. It improved TwoRoom and failed to beat the best Push-T policy. One-step retrieval correction also failed against its matched controls. The released planner reproduces 86% in the intended TwoRoom setting, close to the paper's 87%, so a broad claim that the checkpoint or latent planning is broken is untenable. [Baseline audit](ICML_BASELINE_AUDIT.md) · [Diagnostic crossover](ICML_DIAGNOSIS.md)

If authorized, first freeze a development-only comparison of a calibrated single switch to elapsed-step, model-margin and data-distance triggers. Estimate paired continuation return from the same branch budget for all learned comparisons. Include tuned component policies, graph waypoints and an equal-data offline control. Test on separate development models or layouts before considering confirmation. Require a reproducible gain over the best component and the simplest switch trigger. If that fails, retire the gate. Path E would require prospective held-out transfer evidence, so the current fallback is F unless that evidence can be obtained.

The crossover shows a goal-cost problem even with measured futures, but no three-step shortlist could solve the early TwoRoom states. Ranking alone cannot resolve that. A generic temporal-distance cost, graph waypoint or action discrimination loss has close published precedents. The novelty case for A is the empirical value of *when* to switch under matched experience and computation. Learning to defer and uncertainty-based arbitration are established, so the gate itself cannot carry the paper. [Novelty audit](NOVELTY.md)

**Current verdict. Reject as a main-track methods submission on the completed evidence.** We have one encoder family in these experiments and a pilot benefit in one environment. Before confirmation, a five-point success effect needs a paired power calculation tied to observed discordance and planned multiplicity. The target is four suitable benchmarks and two encoder families with official baselines under shared budgets. The official writing and checks window is January 13–22 AOE. [Schedule](ICML_2027_SCHEDULE.md)

The author authorized A for one development iteration. The calibrated single switch solved 37/96 TwoRoom goals versus 38/96 for the elapsed rule. On Push-T it tied the tuned world model at 9/96. The development advance rule failed. The methods submission still lacks a gain over competitive controls. Stages 5–7 were not opened. [Completed iteration](SINGLE_SWITCH_DEVELOPMENT.md)
