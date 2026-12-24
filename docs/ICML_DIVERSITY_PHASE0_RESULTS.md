# Phase 0 results (in progress, 23 December 2026)

**G0 status: not passed.** E2 meets its single-layout target. E1 and E3 do not on the first attempt. The DINO-WM evaluation reproduction and the 96-px E3 pilot are still running. PLDM is blocked on download approval. Everything here is development data; no sealed unit exists yet. The protocol is in [ICML_DIVERSITY_PHASE0_PROTOCOL.md](ICML_DIVERSITY_PHASE0_PROTOCOL.md).

## Checks

| Check | Result | Criterion | Status |
|---|---|---|---|
| Test suite | 540 passed, plus 6 new environment tests passed | all pass | pass |
| `python3.13 -m icml27.verify_results` | exit 0, "Offline replay passed" | exit 0 | pass |
| `split_version` test failure | Four configs lacked the field the test requires. Metadata was added in commit c4b091c; no scored result changes | resolved | pass |
| Native LeWM TwoRoom, 200 fresh rows | 162/200 = 81.0%, 95% CI [74.9, 86.2] | consistent with 87% | pass |
| E1 privileged ceiling | 91/91 on development layouts 309000–309019 | ≥90% | pass |
| E2 privileged ceiling | 25/25 on development mazes 319900–319911 | ≥90% | pass |
| E3 privileged ceiling | 55/60 = 91.7% on development shapes 339900–339919 | ≥90% | pass |
| M1 single-layout, E1 | 121/192 = 63.0% (temporal cost) | ≥70% | **fail** |
| M1 single-layout, E2 | 52/64 = 81.3% (latent L2) | ≥70% | pass |
| M1 single-layout, E3 (64 px) | 13/96 = 13.5% (temporal cost) | ≥50% | **fail** |
| DINO-WM Wall evaluation reproduction | running; 1 of 96 episodes done | about 64.1 (Terver et al. Table 2, not verified verbatim) | running |
| PLDM | needs code download approval | reproduce or document | blocked |

**Native LeWM goals.** The 200 goals were rows of the released training dataset, with the goal taken 25 simulator steps later. Rows were drawn with seed 300000, excluding the 50 earlier rows drawn with seed 42. The earlier 50-row run gave 43/50.

## M1 single-layout planning

Model: conv M1, 20,000 steps, one seed. Planner: CEM 300/30/30, horizon 5, replanning every 5-step block, with two previous observed frames as context. Goals are unseen start–goal pairs in the training layout, stratified by path length. "Random" means uniform random actions on the same pairs.

| Environment | Cost | Success | Short | Medium | Long | Random |
|---|---|---:|---:|---:|---:|---:|
| E1 nominal TwoRoom (budget 100) | latent L2 | 50/192 (26.0%) | 57.8% | 18.8% | 1.6% | 0.5% |
| E1 | temporal head | 121/192 (63.0%) | 89.1% | 60.9% | 39.1% | 0.5% |
| E2 nominal maze (budget 50) | latent L2 | 52/64 (81.3%) | 75.0% | 87.5% | no pairs | 6.3% |
| E2 | temporal head | 50/64 (78.1%) | 71.9% | 84.4% | no pairs | 6.3% |
| E3 T pentomino, 64 px (budget 50) | latent L2 | 12/96 (12.5%) | 25.0% | 6.3% | 6.3% | 2.1% |
| E3 | temporal head | 13/96 (13.5%) | 18.8% | 9.4% | 12.5% | 2.1% |

Earlier development runs on the step-9,000 E1 checkpoint without frame context:
- 16-goal smoke on the step-1,000 checkpoint: 5/16.
- 48 goals, latent L2: 13/48.
- 48 goals, temporal head fit on 1,000 episodes: 33/48.

All runs are listed in `reports/icml27/diversity/phase0/home_summary.jsonl`.

**Final validation prediction loss.** E1 0.0027, E2 0.214, E3 about 0.009. E2's loss comes mostly from the first prediction position, which sees one frame and cannot infer the ball's velocity: error 0.45 at position 0 against 0.10–0.13 with history. PLDM supplies velocity as an input for the same reason.

**Failure analysis.**
- E1 failures stop a median 38 px from the goal; the 75th percentile is 85 px. They are concentrated in the medium and long strata. The temporal head is what makes cross-door goals solvable at all: long-stratum success went from 1.6% to 39%.
- E3 failures reduce the median pose error only from 3.9 to 3.0–3.3 tolerance units. 18–20% of goals end within 20 px in position and 40% within 20° in angle. At 64 px the T pentomino spans about 9 pixels, so a 20° tolerance is about 1.5 pixels at the block's edge.

## Development changes made during Phase 0

- E2 step size: 20 substeps changed to 5. With PLDM's action repeat inside each step, a 5-step block crossed the maze in four blocks.
- E2 kinematics are refreshed after each step, so rendered frames match the stored state (maximum re-render difference 1 gray level, previously 36).
- The planner gained observed history (`context=2`), the setting the predictor was trained with.
- An E3 docstring was corrected: pymunk damping 0 removes body velocity every substep, so the 7-dimensional state is complete. This was confirmed by an exact state round trip in the tests.

## Measured resources (Apple M5 Pro, 24 GB, MPS)

| Job | Measurement |
|---|---|
| Build 1M transitions | E1 2.0 min, E2 about 2.6 min, E3 25 s (64 px) or 39 s (96 px); 12 GB on disk at 64 px, 26 GB at 96 px |
| Conv M1 training | 0.167 s/step alone (0.029 data loading), 1.26 GB MPS. Three jobs in parallel: 0.31 s/step each, 1.6× the throughput of one job. 20k steps take 56 min alone |
| ViT M1 training | 0.295 s/step alone, 4.76 GB MPS |
| Conv M1 training at 96 px | 0.62 s/step while sharing the GPU with one other training |
| Temporal head | 75 s for 1,000 episodes and 3,000 steps; a few minutes for 3,000 episodes and 6,000 steps |
| CEM 300/30/30 home planning, 16 goals per batch, with 2–3 jobs sharing the GPU | E1 15.1 s/goal, E2 8.3–9.7 s/goal, E3 8.2–8.6 s/goal |
| DINO-WM Wall, CEM 300/30/10, horizon 6 | 983 s for one plan while sharing the GPU |
| Native LeWM, CPU, 4 shards × 3 threads | 9.45 s/goal |
| Memory | Each conv training process uses about 0.35 GB resident plus about 1.3 GB MPS; free memory stayed at or above 14% with five jobs |

## Time forecast for this MacBook

The forecast is built from the measurements above. Unmeasured inputs are marked as estimates.

- **Phase 1 pilot**, K = 1, 8 and 64 on three environments with two seeds:
  - 18 trainings, about 10.5 h at 1.6× parallel throughput.
  - Evaluations, about 5 h with a reduced planner. That planner is not yet measured.
- **Phase 2 factorial**, E1 and E2, 27 cells, three seeds:
  - Training is about 24 h per pass over the six environment–seed pairs. Each pair needs three encoder-plus-dynamics runs, six predictor retrains (an estimated 30 min each) and nine cost heads.
  - Evaluation covers 51,840 episodes (27 cells × 320 goals × 6). At the full CEM budget (about 10 s/goal) that is about 144 h. A planner reduced about 9× (for example 100/10/10), with larger batches, would take an estimated 19 h. It is admissible only if it falls within 2 points of the full budget, which Phase 1 must measure.
- **Phase 3, oracle substitution:** an estimated 1 day.
- **Phase 4, prospective diagnostic on E3:** an estimated 1 day.
- **Phase 5:** an estimated 1 day.

Total: about 5–8 days of continuous machine time if the reduced planner qualifies, and 12 or more days at the full budget. The abstract deadline of 14 January leaves 21 days. The program fits only if Phase 0 closes within a few days and the reduced planner qualifies.
