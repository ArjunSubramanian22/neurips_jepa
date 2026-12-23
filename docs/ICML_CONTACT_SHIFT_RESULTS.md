# Push-T under held-out block geometry and contact dynamics

On 640 fresh Push-T goals, an image-derived geometric planner restored transfer that the frozen learned scorers lost. Adding frozen learned scoring to that planner **reduced** success. The test uses the Push-T simulator released with DINO-WM and JEPA-WMs, with five of its built-in conditions:

- Nominal T.
- The released L block.
- The released wide T.
- A 30-pixel lateral shift of the center of gravity.
- Damping 0.1, under which the block keeps sliding after contact.

[Frozen protocol](ICML_CONTACT_SHIFT_PROTOCOL.md) · [Locked seeds, witnesses and calibration](../reports/icml27/contact_shift/freeze.json)

| Planner | Nominal T | L block | Wide T | Center of gravity | Damping | Shifted | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original reachability | 35 | 25 | 19 | 30 | 30 | 104/512 | 139/640 |
| Anytime reachability | 32 | 22 | 26 | 26 | 28 | 102/512 | 134/640 |
| Precision-regularized reachability | 45 | 32 | 23 | 30 | 31 | 116/512 | 161/640 |
| Learned pose forecasting | 40 | 26 | 18 | 27 | 34 | 105/512 | 145/640 |
| Pose + anytime (locked learned recipe) | 44 | 23 | 18 | 20 | 35 | 96/512 | 140/640 |
| **Geometry** | **92** | **79** | **60** | **50** | **51** | **240/512** | **332/640** |
| Geometry + anytime | 85 | 67 | 51 | 42 | 45 | 205/512 | 290/640 |
| Oracle (true state and parameters) | 97 | 92 | 92 | 99 | 86 | 369/512 | 466/640 |

Each condition has 128 goals. All arms share the same 24 candidate sequences per decision, the same command menu, the eight-command budget and the 10-pixel success threshold.

## Primary comparisons

**Geometry restores transfer.** On the 512 shifted goals, geometry solved 240 and the locked learned recipe solved 96. The difference was **+28.13 points** (95% CI [23.63, 32.62]; 162 wins and 18 losses; exact p = 3.7 × 10⁻³⁰). Geometry also led in every individual condition: +43.8 points on the L block, +32.8 on the wide T, +23.4 with the shifted center of gravity and +12.5 with damping. It led on nominal goals as well, at +37.5 points.

**Learned scoring does not add to geometry. It subtracts.** Across all 640 goals, geometry plus anytime solved 290 and geometry alone solved 332. The difference was **−6.56 points** (95% CI [−9.69, −3.44]; 31 wins and 73 losses; exact p = 4.7 × 10⁻⁵). The point estimate was negative in all five conditions, with a range of −4.7 to −9.4 points. The only individually reliable condition was the L block (−9.38, p = .012). [Paired comparisons](../reports/icml27/contact_shift/paired.csv) · [Per condition and center-of-gravity sign](../reports/icml27/contact_shift/per_condition.csv)

## Diagnosis

**The familiar learned gain was small, and it vanished under shift.** The locked recipe beat original reachability by +7.03 points on nominal goals (95% CI [−3.13, 17.19], p = .22). This is smaller than the +10.94 points measured in the earlier precision-control test. On shifted goals the difference was −1.56 points. The nominal-minus-shifted interaction was +8.59 points with a 95% CI of [−2.15, 19.14]. The pattern is consistent with the earlier navigation finding, but this test alone does not establish the collapse. [Interaction estimates](../reports/icml27/contact_shift/interaction.csv)

**Forecasts are the failure point.** One-step landmark forecast errors were measured at every witness state:

| Condition | True motion | Learned pose forecast | Geometric forecast | Learned goal readout error |
|---|---:|---:|---:|---:|
| Nominal T | 14.6 | 13.0 | 1.5 | 7.5 |
| L block | 13.2 | 57.7 | 3.2 | 58.9 |
| Wide T | 14.3 | 35.6 | 4.6 | 27.5 |
| Center of gravity | 14.4 | 15.5 | 6.0 | 9.0 |
| Damping | 16.2 | 16.8 | 6.6 | 10.2 |

Values are mean errors in pixels per goal.

- **Learned forecasts.** Even on nominal goals, the learned pose dynamics barely improve on predicting no motion. Under the new shapes their error rises by a factor of 2.7 to 4.4, and the learned goal readout fails along with them.
- **Geometric forecasts.** Error rises from 1.5 to between 3.2 and 6.6 pixels. Geometric pose estimation stays below 1.2 pixels in every condition.
- **Learned versus geometric.** In every condition the learned-minus-geometric paired difference excludes zero. [Forecast summary](../reports/icml27/contact_shift/forecast_errors.csv) · [Per-step diagnostics](../reports/icml27/contact_shift/forecast_steps.csv)

**What geometry cannot see.** With exact forecasts on the same support, the oracle exceeded geometry by +3.9 points on nominal goals (not significant). The gap was much larger in the shifted conditions:

- +38.3 points with the shifted center of gravity.
- +27.3 with damping.
- +25.0 on the wide T.
- +10.2 on the L block.

The released simulator gives non-T shapes non-uniform mass properties that a uniform-density model cannot infer from pixels. The remaining gap therefore comes from dynamics that the images do not reveal. It is not explained by search under the shared three-command proposals.

## Scope

All 640 goals and 5,120 policy episodes replayed exactly in the simulator. [Verification](../reports/icml27/contact_shift/verification.json) · [Raw goals](../reports/icml27/contact_shift/goals.csv) · [Action traces](../reports/icml27/contact_shift/traces.jsonl.gz)

**What the geometry planner was given.**

- Images, the executed command history and the same candidates as every other arm.
- The released nominal contact rule and PD controller.
- An inertia scale of 1.5, chosen on the 128 nominal training seeds the learned heads were fit on.

That is structural prior knowledge the learned heads lack. Neither family received the held-out shapes, center of gravity or damping except through images.

**What the learned arms were.** These were frozen LeWM scorers from earlier nominal Push-T data, so the result concerns transfer of frozen learned scoring. It does not test learned models adapted or retrained under shift.

**Cost.** Geometry spent a mean of 0.99 seconds planning per decision. The locked learned recipe spent 0.27 seconds. [Timing](../reports/icml27/contact_shift/timing.csv)

**Generality.** The test covers one simulator and the asymmetric shapes it ships with.
