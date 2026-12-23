# Push-T under held-out block geometry and contact dynamics

Replicate the layout-transfer diagnosis on Push-T, using the simulator released with DINO-WM and JEPA-WMs. Then test whether frozen learned scoring adds anything to an information-matched geometric planner. The released simulator exposes block shape, center of gravity and space damping as constructor options. Use five conditions and change nothing else:

- **Nominal.** The T block with nominal physics, which supplied all training data for the learned scorers.
- **Held-out geometry, L.** The released L block, which has no rotational symmetry.
- **Held-out geometry, wide T.** The released small T, which has a 120 × 40 bar and a 40 × 40 stem. The training T has a 120 × 30 bar and a 30 × 90 stem.
- **Held-out mass distribution.** The T block with its center of gravity moved 30 pixels sideways from (0, 45), alternating in sign.
- **Held-out damping.** The T block with space damping 0.1 instead of 0, so the block keeps sliding after contact.

The symmetric released shapes (I, Z, square and +) are excluded because their image goals do not determine the landmark metric.

## Goals

Tasks follow the hard Stage 5 Push-T recipe:

- A random block pose.
- Three pushes defined in the block frame and held for five simulator steps each.
- A goal produced by eight random commands that moves the T landmarks at least 40 pixels.
- A goal image with the pusher hidden.
- An eight-command budget and a 10-pixel mean landmark success threshold.

For the T block the generator is identical to the original: a check on Stage 5 seeds reproduced starts, targets, witnesses, goal images and commands exactly. For a different block the pusher starts 31 pixels beyond the lowest edge of the block frame, the T's own offset, and its lateral range is scaled to the block width.

Test seeds are 176000–176639, with conditions cycling seed by seed. That gives 128 goals per condition and 64 per center-of-gravity sign. Seeds 175990–175999 are engineering smoke checks only. Freeze the seeds, conditions and generator witnesses before any scored test episode.

## Arms

Every arm uses the original stage-wise proposal of 24 sequences of up to three commands. It also uses the same command menu, budget and success test.

**Frozen learned scorers.** These are unchanged from the precision-control test and use the frozen LeWM encoder and predictor. They see images and action history and were fit only on nominal T data.

- Original reachability.
- Anytime reachability.
- Precision-regularized reachability.
- Action-conditioned pose forecasting.
- Pose forecasting blended with anytime reachability (72/28). This is the recipe locked by the precision-control test.

**Geometry.** The planner reads the block's soft silhouette from the goal image and builds a polygon from it with a convex decomposition. At each decision it registers the current silhouette to the goal silhouette, giving the block's pose relative to the goal.

- The pusher's position comes from the first image. Its later position and velocity are tracked through the executed command history with the released PD controller. The pusher is a kinematic body, so contacts cannot change its motion. It can leave the camera frame.
- Candidates are forecast with the nominal contact rule: a uniform-density block of unit mass, zero damping and zero pusher-block friction, using the public 15-pixel pusher.
- The candidate score is the pose-forecasting objective. It is the mean point displacement over the silhouette divided by the 10-pixel threshold, plus 0.06 per prefix step, minimized over prefixes.
- The one free parameter is an inertia scale chosen from {0.75, 1, 1.25, 1.5, 2, 3}. It is the value that minimizes one-step landmark forecast error along the witnesses of the 128 nominal Stage 5 training seeds, the data the learned scorers were fit on. The chosen value is 1.5.
- The planner uses no simulator state, physical labels or shifted parameters.

**Geometry plus anytime.** The geometric score replaces the learned pose score in the locked 72/28 recipe.

**Oracle.** A privileged positive control. It forecasts the same candidates with the true simulator state and true parameters and scores them on the true landmark distance. It measures what remains under the shared three-command support once forecasts are exact.

## Information matching

Every arm receives the same images, the same command history, the same candidates and the same budget. The learned scorers learned nominal dynamics from 128 training episodes with state labels. The geometry planner has the released nominal contact rule and controller, calibrated on those same episodes. Neither the learned scorers nor the geometry planner receives the held-out shape parameters, center of gravity or damping, except through images. The geometry planner therefore holds structural prior knowledge that the learned heads do not. Results must be described in those terms.

## Analysis

Primary comparisons use two-sided exact paired binomial tests, with α = .025 for each:

1. Geometry against pose plus anytime on the 512 shifted goals. This tests whether explicit geometry restores transfer.
2. Geometry plus anytime against geometry on all 640 goals. This tests whether learned scoring adds anything.

Report paired 95% bootstrap intervals stratified by condition, with 20,000 resamples. Report the same comparisons per condition, together with these secondary comparisons:

- Pose plus anytime against original reachability, which is the familiar learned gain. Also report its nominal-minus-shifted interaction.
- Learned pose forecasting against geometric forecasting under the same objective.
- Oracle against geometry.

Diagnostics log one-step landmark forecast errors at every witness state. These cover the learned pose dynamics and the geometric forecaster, along with the learned goal readout error and the geometric pose error. Use all goals with no outcome-based exclusions. Replay every executed policy action in the simulator and require exact agreement before reporting.
