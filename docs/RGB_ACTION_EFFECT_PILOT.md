# RGB action-effect pilot

Directional prediction on the high-excitation raster does not survive removal of the velocity channels. Appearance RGB still shows the same physical fork, and that image was not given to those models. On the arm, whose training image is already a side-camera RGB frame, MSE and RSSM keep a defined one-step direction and the arm VICReg checkpoint does not.

This is a scoped pilot: four validation episodes for the particle simulator and six for the arm, two seeds each. It does not retrain anything, does not read a test split, and does not write into the original arm result directories.

## What is a model input

The MPM checkpoints were trained on the density/velocity raster from `render_rgb` in `scripts/generate_trajectories.py`. Channels are density, horizontal velocity, and vertical velocity. The pilot scores two inputs for those checkpoints:

- `matched_raster`: the training observation
- `velocity_ablated_raster`: the same splat with velocity set to zero

`appearance_rgb` is `rgb_v1` at 64 pixels. It ignores velocity. A second framing shifts the camera center to `(0.42, 0.58)` and the scale to `1.15`. Both are audit images. Neither is passed to an MPM model. Particle positions and velocities are stored only as the physical audit.

The arm checkpoints were trained on the side-camera image. That is the only image they receive. Object position, joint position, object velocity, and finger-object contact counts are audit fields. The XML has one camera, named `side`. A second viewpoint would not match those checkpoints, so none was added.

## Rendering, without a model

Same high-excitation force reversal, validation episodes 1440–1443. Median fraction of pixels that change:

| View | Horizon 1 | Horizon 10 |
| --- | ---: | ---: |
| Matched raster | 0.191 | 0.233 |
| Velocity-ablated raster | 0.095 | 0.169 |
| Appearance RGB | 0.077 | 0.228 |
| Shifted appearance camera | 0.115 | 0.268 |

Every view changed. At one step the physical root-mean-square particle displacement is only 0.0012, and most of the raster change is velocity paint: dropping velocity cuts the affected fraction about in half. By ten steps the displacement is 0.073 and appearance RGB changes about as many pixels as the full raster (0.228 versus 0.233). The shifted camera changes the pixel count again, so framing is part of the observation effect. The qualitative pair is episode 1443, horizon 1, in `figures/rgb_action_effect/appearance_rgb_difference.png`. It is not a model input.

Changing velocity and holding position fixed leaves appearance RGB unchanged and changes the training raster. That is the renderer, not a representation.

## Predicted direction on the raster

Open loop, seeds 42 and 43 pooled. Cosine is undefined when the predicted displacement is at the norm floor, and it is not filled with zero. The no-action VICReg checkpoint is undefined on all 8 rows in every view. Its normalized vector error is 1, which is a prediction that does not move.

| Family | View | Horizon | Cosine | Log-ratio distance | Normalized vector error |
| --- | --- | ---: | ---: | ---: | ---: |
| VICReg + action | matched | 1 | 0.759 | 0.146 | 0.561 |
| VICReg + action | velocity removed | 1 | −0.036 | 1.937 | 50.3 |
| MSE + action | matched | 1 | 0.861 | 0.136 | 0.262 |
| MSE + action | velocity removed | 1 | −0.063 | 1.864 | 45.0 |
| VICReg + action | matched | 10 | 0.323 | 0.216 | 1.665 |
| VICReg + action | velocity removed | 10 | −0.016 | 0.208 | 2.400 |
| MSE + action | matched | 10 | 0.873 | 0.032 | 0.244 |
| MSE + action | velocity removed | 10 | 0.298 | 0.058 | 1.364 |

At one step, removing velocity collapses direction for both action-conditioned families and inflates the vector error by about two orders of magnitude. At ten steps MSE keeps a positive cosine and VICReg does not. This says the existing raster models use the privileged velocity channels. It does not say what a model trained on appearance RGB would do. `figures/rgb_action_effect/mpm_cosine_by_view.png` shows the horizon-1 medians, including the negative ablated values. The no-action arm is omitted there because its cosine is undefined.

## Arm camera RGB

Validation episodes 480–485, one of each campaign kind. The intervention reflects each joint target through the center of its control range. That is not an MPM force reversal. Seeds 42 and 43.

| Family | Horizon | Cosine | Log-ratio distance | Normalized vector error | Undefined cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSE | 1 | 0.751 | 0.427 | 0.567 | 0/12 |
| MSE | 10 | 0.495 | 0.267 | 1.295 | 0/12 |
| RSSM | 1 | 0.689 | 0.517 | 0.530 | 0/12 |
| RSSM | 10 | 0.609 | 0.868 | 0.642 | 0/12 |
| VICReg | 1 | 0.071 | 5.704 | 9.0e4 | 0/12 |
| VICReg | 10 | 0.071 | 5.283 | 3.9e4 | 0/12 |
| VICReg no-action | 1 and 10 | — | — | 1 | 12/12 |

MSE and RSSM keep a defined direction on the camera image. The arm VICReg checkpoint’s direction is near zero and its vector error is enormous, so “RGB” is not one representation result. The no-action checkpoint does not move, and its cosine stays undefined. RSSM’s target is the filtered stochastic posterior along the true frames and actions. That is an audit target. It is not the particle state, and it is not the same latent as VICReg.

On the initial frame of these six episodes, coarse color counts see the green object (about 3–5% of pixels), the arm (about 3–4%), and the cyan post (3.4%). Those counts are not a segmentation model, and they are the start frame rather than the future frame. Finger-object contacts on the recorded command, excluding the floor, were present for push, switch, and random-hold, and absent for fold, hold, and sequence. The reflected command still moves the object on the hold episode, because reflecting the hold target is a different command.

## Checks

Physics state restore on the arm matches position and velocity exactly. Two camera renders of that restored state match each other. The render taken before the extra step and the render after restore differ by at most 2 uint8 levels, so the offscreen camera is not byte-identical across a restore. The matched particle raster reproduced the replay frame on every pilot episode. Force reversal flips only the force channels. Reflected arm actions differ from the recorded actions and change the image. Test episodes 1620–1799 and 600–719 were refused. Action moments used the train prefix only.

## Limitations

Four and six episodes cannot support a confidence interval that would transfer to the test split. Seeds are pooled in the medians. The velocity-ablated raster is not the training distribution. Appearance RGB was not used to train or evaluate a new encoder. The arm has one camera. Color fractions and contact counts are audits, not learned outputs.
