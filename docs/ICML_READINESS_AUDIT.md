# ICML 2027 adversarial review

## Learned reachability on fresh goals

Path C provides a positive method result on fresh goals in both tested settings. The same-data scalar temporal control captures much of the benefit. Position the gain as a case for offline temporal supervision until a separate confirmation establishes performance against published methods, on other models and benchmarks, and isolates what the distribution contributes. [Protocol and results](PATH_C_RESULTS.md)

## Matched scoring objectives on fresh goals

The matched Path B test closed another methods direction. Training on differences yielded high initial geometric-cost ranking in TwoRoom, while absolute-cost scoring produced more successes. No competitive planning gain was established for the difference-trained scorer. [Protocol and results](PATH_B_RESULTS.md)

## Held-out retrieval diagnostic

The new held-out prediction test does not rescue the methods claim. Retrieval success reversed across the two tasks, while the frozen diagnostic failed to rank per-goal advantages reliably. The strongest defensible result is the failure of this specific source-trained diagnostic to transfer. The current paper still falls short of the main-track bar. [Protocol and results](PATH_E_RESULTS.md)

## Harder Push-T and TwoRoom, 23 December 2026

Assessment remains lean reject. The harder tests support model-dependent action sensitivity. Shared training orders, differences in token pooling and near-floor detour success limit causal interpretation. Consistent control harm and a useful planner repair remain unproven. [Protocol and estimates](../icml27/hard.md#results-23-december-2026)

## Closed-loop variance test, 23 December 2026

The released-model evidence strengthens the prediction-error result. The main-track assessment remains lean reject. Planning harm failed to transfer consistently, both checkpoints share an encoder and task, and the retrospective action margin requires both models’ scores. There is no demonstrated prospective method advantage. [Protocol and estimates](../icml27/released.md#results-23-december-2026)

**Assessment on the evidence available so far: lean reject.** Stronger than the workshop framing, with a defensible negative result and a conditional propagation effect. I would still challenge the method's incremental value and transfer. This is a separate adversarial reading of the claims by the same research assistant. No independent human or external reviewer has endorsed it.

## Three strongest reasons for rejection

| Objection | Test that could change the judgment | Result and judgment |
|---|---|---|
| 1. Min et al. already intervene during continuation. The decomposition might simply give names to a known effect. | Show that the full accounting identifies information a midpoint comparison misses. Test whether moving an action change moves the measured effect. On new starts compare its intervention choices with a midpoint probe, direct open calibration and ordinary one-at-a-time sweeps. | [Command timing](MECHANISM_ANALYSIS.md) reveals the onset and cancellation. One-at-a-time gains are similar. [Timing recommendations](EXTERNAL_VALIDATION.md) lose to direct open calibration on both environments. Exact quantitative allocation is the defensible distinction. Incremental utility remains weak. |
| 2. A custom particle representation, an action schedule and tiny visible responses could be creating the result. | Equal-norm translations, donor controls, identity and affine nulls, alternate encoder references, fresh draws, energy weighting, object-conditioned trials and equal-angle turns across systems. | Midpoint harm survives these particle controls. DINO-WM instead benefits slightly from center repair and shows a different switch response. Object-aligned actions expose a real diagnostic boundary. This rules out universality and leaves the training versus environment explanation underdetermined. [Evidence](EXTERNAL_VALIDATION.md) |
| 3. A large change in representation error may be useless for decisions. The old oracle might just be broken. | Score 24 common proposals against simulator distance with terminal means matched. Replicate against equal-size random and reflected shifts. Test the repaired planner once on untouched goals. | [Physical decision tests](PLANNING_VALIDATION.md) reproduce the error increase but fail the primary specificity criterion. The deadline policy generalizes to 77/77 eligible goals. It also shortens search and leaves the oracle at ceiling. No deployed intervention benefit. |

## Contribution type

The [official guidance](https://icml.cc/Conferences/2027/ContributionTypes) describes the contribution categories. Under [the call](https://icml.cc/Conferences/2027/CallForPapers) the main content has an eight-page limit. This draft includes extra references and an appendix.

* **Datasets, Evaluations and Benchmarks** is the closest fit. An actionable recommendation is to check shared corrections against no-op and equal-length controls, report whether actions actually move the object, and separate temporal diagnosis from ranking or control. The strongest threat is that a cheaper intervention sweep reaches similar conclusions.
* **Negative Results** is plausible if framed narrowly around the failure to infer intervention priority or physical regret from component scores. The evidence does not refute a clearly specified community-wide belief across many modern architectures.
* **General** is difficult to defend. The accounting is exact but uses standard ingredients. The empirical effect depends on the predictor. A training method or robust planning improvement has not been established.

## Scope and integrity

The [claim matrix](NOVELTY_AUDIT.md) distinguishes an unperturbed path from a paper that already queries continuations. The [statistical record](STATISTICAL_ANALYSIS.md) identifies dependence and reuse. No inference treats 70 variants as independent environments. Multiple testing and data-adaptive follow-ups remain. The MPS log contains nonfinite validation values. The CPU audit verified all 90 checkpoints. The cause of 123 nonfinite validation entries remains unknown. A public artifact still requires portable paths, release review of checkpoint and dataset rights, an anonymization check, and a way to reproduce the pre-existing local training dump. The authors need to verify publication status of workshop material and the research draft. The research repository includes code and outputs. No conference submission or payment occurred.


## Judgment after the completed studies

**Lean reject for main track.** The [matched training comparison](MECHANISM_ANALYSIS.md) isolates a penalty associated with harmful repair across three seeds in one recipe. [Selective ranking](SELECTIVE_ACTION_RANKING.md) tests an additional decision-level prediction on new starts. Its clean advantage can come entirely from easier goals. The bounded inference method fails, and disagreement fails to demonstrate an advantage over always using the ensemble. The code supports an evaluation contribution with specific limits. Direct continuation probes remain competitive, the released predictor shows a different pattern, and there is no new controller win.

## Frozen predictor crossover, completed

[Protocol and results](../icml27/cross.md) · [Factorial](../reports/icml27/cross/factorial.csv) · [Penalty controls](../reports/icml27/cross/terms.csv) · [Physical outcomes](../reports/icml27/cross/policy.csv). All 30 refits finished. Changing predictor loss induced harmful midpoint correction on both frozen representations. The diagnostic had mixed transfer and the non-oracle policy failed to outperform the ensemble. Mechanistic evidence is stronger. Practical superiority and independent architecture transfer remain unresolved.
