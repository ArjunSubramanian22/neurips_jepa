# AC-JEPA research and experimental audit

Audit date: 28 November 2026. Workspace: `/Users/Arjun/cursor/neurips_jepa`. Git `HEAD` is `fe31120` (`main`, 158 commits). The working tree is dirty: later studies, the revised manuscript, and many result files are uncommitted relative to public `origin/main`. Across all local branches the history contains 193 commits, dated 4 September 2026 through 16 October 2026, all attributed to the git identity `ELAbundio`.

This audit reads implementation, configs, saved metrics, and git history. It does not retrain models, rescore locked test episodes, or modify research artifacts. No Jupyter notebooks, TensorBoard event files, or Weights & Biases runs are in the tree. Quantitative claims below are taken from the cited files. Where a number is only a derived count (frames = episodes × length), that derivation is stated. Where evidence is absent, it is marked unavailable.

The confirmatory matrix at `experiments/CONFIRMATORY_MATRIX.md` is an earlier queue snapshot (16 complete, 49 not run, 3 blocked). It predates the finished five-seed high-excitation grid in `outputs/mpm_high_runs/`. The governing status for completed science is the saved run directories and `docs/CLAIM_MAP.md`, not that matrix.

---

## 1. Research overview

### Motivation and hypotheses

The project starts from a narrow question: a latent world model can be trained to predict the next embedding and still fail to distinguish actions. Small prediction error can come from a scene that barely changes. A large latent response can point the wrong way. A planning score can look strong because the goal encoder was given information the deployed planner would not have.

The October 2026 campaign freezes four hypotheses in `experiments/CAMPAIGN_2026.md`:

1. On the high-excitation particle checkpoints, open-loop VICReg directional cosine falls from one step to ten while the response ratio stays near one. MSE and the RSSM stochastic mean do not show that split. The claim is about these checkpoints and this simulator.
2. Giving the RSSM only the final goal image, with no goal trajectory and no generating actions, changes its candidate ranking relative to the older privileged-target score.
3. RSSM stochastic-target cosine depends on the images, the actions, or both. Blank images, the other fork’s images, and zero actions are the controls.
4. The MuJoCo arm either reproduces the direction-versus-magnitude split or shows that the particle result does not travel.

All four were run. (1), (2), and (3) hold in the form stated above, with an important correction on (3): a four-episode sign claim about cross-fork images did not survive the full validation slice. (4) came out as a boundary, not a replication.

### The modeling problem

Two different bottlenecks are easy to collapse into one story.

**Observation bottleneck.** An action changes particle positions, and the quantized raster does not change. The predictor never sees a difference it could have learned.

**Predictor bottleneck.** The raster and the target embedding both move, and the predictor’s displacement has the wrong direction, the wrong magnitude, or both.

A third measurement sits between them: the stop-gradient target encoder may itself ignore a visible change. The audit therefore traces one intervention through four levels: simulator state, rendered observation, target embedding, and predictor output. Cosine is left undefined when either displacement has norm at or below \(10^{-8}\). Undefined is a null response. It is not stored as cosine zero.

The later norm ratio is

\[
r = \frac{\lVert \Delta_{\mathrm{pred}} \rVert}{\lVert \Delta_{\mathrm{tgt}} \rVert}.
\]

Directional cosine is the cosine of those two displacement vectors. Parallel gain, used in the October decomposition, is cosine times \(r\). The legacy phase-2 “squared-response ratio” \(D_{\mathrm{pred}}/D_{\mathrm{tgt}}\) uses squared displacements. `paper/main.tex` treats that quantity as a different statistic from \(r\).

### Methodological contributions that the repository actually implements

These are present as code and as saved evaluations:

- Exact simulator-state forks, so two actions are applied to one restored physical state (`src/envs/fork_audit.py`, `src/counterfactual_study.py`).
- A four-level action-effect audit with an explicit null rule for cosine.
- Separate reporting of direction and magnitude, including open-loop versus teacher-forced rollouts.
- An excitation axis: the same family of simulators at a weak force and at a high force, so “the model ignored the action” can be separated from “the action barely moved the scene.”
- A no-action predictor that receives \(z_t\) alone (`condition_on_action: false`).
- Variance-normalized contrasts and a matched isotropic state perturbation on the legacy checkpoints.
- Matched-information candidate ranking: every model sees the same final image, and the RSSM is denied the goal trajectory and the generating actions.
- A sealed arm test, scored once (`experiments/runs/arm_campaign_v2/test_once/TEST_EVALUATED.lock`).
- A physical-index correction: open-loop latent columns were retained, and corrected physical columns were written as v2 siblings (`experiments/PHYSICAL_INDEX_CORRECTION.md`). Headline tables use the v2 files.

What the repository does **not** contribute, despite nearby vocabulary: a new large-scale video JEPA, a camera-RGB particle world model, a closed-loop manipulation policy, or a training objective shown to fix the directional failure. FiLM, gated fusion, and cross-attention are implemented and were not trained on the high-excitation dump. The confirmatory matrix still marks them `NOT_RUN`.

### Relation to JEPA, V-JEPA, and V-JEPA 2

I-JEPA and V-JEPA predict in representation space rather than pixels. V-JEPA 2 (Assran et al., 2025, cited in `paper/main.tex`) is a large video model whose latents are used as costs for action choice. This repository cites that use as motivation.

The implemented model is a different object:

| | This repository | V-JEPA / V-JEPA 2, as cited |
| --- | --- | --- |
| Data | Simulated 64×64 rasters and one planar arm | Natural or large-scale video in the cited line of work |
| Scale | About 0.87 million trainable parameters on the headline config | Large video transformers; no such model is trained here |
| Action | Explicit 2D contact-and-force, or 2D joint targets, fused into a predictor | The paper invokes V-JEPA 2 as an action-cost consumer; this repo does not reproduce that system |
| Target | EMA encoder, stop-gradient | JEPA-style target networks; the code comment in `experiments/CAMPAIGN_2026.md` says the local VICReg is not the standard two-view objective and is not a claim about every JEPA |
| Loss | Weighted invariance + variance hinge + covariance, or plain MSE | Not a reimplementation of the V-JEPA 2 training recipe |
| Claim | A diagnostic of visibility, magnitude, and direction | No accuracy comparison against V-JEPA 2 appears in the saved results |

`src/models/ac_jepa.py` is an original module in this tree: a ViT encoder, an action-conditioned predictor, and an EMA target updated by \(\bar\theta \leftarrow \tau \bar\theta + (1-\tau)\theta\) with default \(\tau = 0.996\). Gradients flow through the online encoder and the predictor. The target encoder is not trained by backpropagation.

### How the work evolved

1. **September 2026.** First commits (`jepa`, effective-rank diagnostics). A workshop-scale AC-JEPA on a weak MLS-MPM dump. Legacy manuscript: `paper/legacy_workshop.tex`.
2. **Legacy audit.** Weak excitation makes many real particle motions disappear in uint8 rasters. Visible pairs still show a tiny predictor response. Stiffness probes fail on the raster and succeed when material parameters are handed to the probe. Latent MSE favors the MSE objective inside its own space; effective rank shows those spaces are concentrated.
3. **High excitation.** Force gain 3200 and damping 0.01 make the intervention visible. Five seeds of VICReg, MSE, no-action VICReg, and a compact RSSM. The failure mode changes: VICReg keeps a near-unit response ratio while open-loop cosine falls. The physical column indexing is corrected before the headline is treated as final.
4. **15–16 October 2026.** Arm campaign, matched planning, RSSM target controls, response decomposition, goal-equivalence pilot. `paper/diagnostic.tex` is a 15 October note. The current workshop manuscript is `paper/main.tex`.
5. **After the public commit `fe31120` (uncommitted in this tree).** Planning benchmark v2, an 8-epoch loss-term ablation, an 8-epoch action-alignment control, an RGB / velocity-channel pilot, and a cosine-versus-regret regression. Three sibling worktrees record no-go pilots: intervention features do not predict regret; moving the arm VICReg hinge does not fix the readout; giving the RSSM an in-trajectory goal code does not pass its gate.
6. **16 October direction note.** `reports/CVPR_DIRECTION_REASSESSMENT_2026-10-16.md` proposes a goal-equivalence benchmark and states that the project is not a CVPR-ready method claim. The pilot that followed failed its combined positive gate.

### Manuscripts and how they relate

| Document | Role | What it is allowed to say |
| --- | --- | --- |
| `paper/legacy_workshop.tex` | Original workshop draft | Historical. Not the build target. |
| `paper/revised/submitted_main.tex` | Supplied submitted prose | Stronger mechanistic wording on the 190× state perturbation (“isolating action-path under-use”). Kept for comparison. |
| `paper/main.tex` | Current manuscript | NeurIPS 2026 style, workshop “Physical World AI: Geometry, Characteristics, and Multimodal Sensing.” Eight main-text pages plus references, appendix, and checklist. Title: *Auditing Action Effects in Latent World Models: Visibility, Magnitude, and Direction*. Author line: Arjun Subramanian. |
| `paper/diagnostic.tex` | 15 October diagnostic note | Same scientific core, shorter, empty author field. Not the build target. |
| `paper/CLAIMS.md`, `docs/CLAIM_MAP.md` | Claim-to-file map | Lists which numbers are in the manuscript and which local studies are excluded. |
| `reports/CVPR_DIRECTION_REASSESSMENT_2026-10-16.md` | Research-direction memo | A proposal. It is not a paper and it says the project is not CVPR-ready. |

`docs/CLAIM_MAP.md` names four local studies that are not manuscript objects and are not in public commit `fe31120`: `planning_benchmark_v2`, `loss_ablation_v1`, `action_alignment_control_v1`, `rgb_action_effect_pilot_v1`. Goal equivalence is in the working-tree manuscript appendix; the same map says the confirmation file is not in `fe31120`.

Public repository, as recorded in `README.md` on 18 October 2026: `https://github.com/ArjunSubramanian22/neurips_jepa`, commit `fe31120`, visibility public. That check found no root `README.md` on that commit. Later local runs must not be described as public.

---

## 2. Architecture and implementation

### Headline AC-JEPA

Config used for the workshop schedule and the high-excitation campaign (`configs/workshop_vicreg.yaml`, `configs/experiments/mpm_high_jepa_v1.yaml`):

| Piece | Setting |
| --- | --- |
| Input | 3 × 64 × 64 |
| Patch | 8 × 8, so 64 patch tokens plus one CLS token |
| Encoder | Pre-LN ViT, width 128, depth 4, 4 heads, MLP ratio 2, drop-path 0.05 |
| Latent | 128 ( `latent_dim: 0` keeps `embed_dim` ) |
| Predictor | Width 128, depth 4, 4 heads. Action MLP width 64. Fusion: concatenate the action embedding with \(z_t\) |
| Target | EMA copy of the encoder, momentum 0.996 |
| Action | 4-D on particles: contact \((x,y)\) and force \((f_x,f_y)\). 2-D joint targets on the arm |
| Trainable parameters | 874,368 on the particle config, counted by instantiating `ACJEPA` during this audit. Encoder 563,584, predictor 310,784, EMA target another 563,584. Total parameters including the EMA copy: 1,437,952. The no-action predictor is 861,568 trainable. The arm’s 2-D action changes the count to 874,240. |
| Unused default in `ModelConfig` | Width 256, encoder depth 6: 7,092,480 trainable parameters. The saved headline runs do not use this default. |

A CNN / ResNet-style encoder exists (`ResNetEncoder`) and is not the headline backbone. Optional readouts (`weighted_pool`, `patch_tokens`, `local_head`) are implemented and the scientific report lists them as not run.

### Action conditioning

`ActionPredictor` supports five fusion modes (`src/models/ac_jepa.py`):

- `concat`: embed \(a_t\), concatenate with \(z_t\), residual MLP / transformer predictor. This is the trained headline.
- `film`: feature-wise linear modulation. Implemented. No high-excitation checkpoint.
- `gate`: gated residual (`src/models/action_conditioning.py`). Implemented. Not trained on the headline dump.
- `cross_attn`: latent queries attend to action tokens. Implemented. Not trained on the headline dump.
- `token`: action as an extra transformer token. Implemented. Not the headline.
- `condition_on_action: false`: the predictor maps \(z_t\) only. This **was** trained, five seeds, on the high-excitation dump, and four seeds on the legacy dump.

`action_conditioning_grad_norm` logs the gradient norm on the action path. The compute note for high-excitation seed 42 records an action-gradient norm of about 11.

### Objectives

`src/losses.py` implements VICReg between the predictor output \(\hat z_{t+1}\) and the detached target \(z_{t+1}\):

- Invariance: mean squared error.
- Variance: \(\mathrm{mean}_j \mathrm{ReLU}(\gamma - \mathrm{std}_j)\), \(\gamma = 1\).
- Covariance: off-diagonal squared covariance, divided by dimension.

Headline weights are \(\lambda=25\), \(\mu=25\), \(\nu=1\). Variance and covariance are evaluated on both tensors; gradients flow only through \(\hat z\). The campaign note is explicit that this is not the original two-view VICReg of Bardes, Ponce, and LeCun: there is one predicted view and one EMA target view.

`prediction_objective` also implements `vicreg_inv` (weighted invariance only), `vicreg_no_cov`, `vicreg_no_var`, unweighted `mse`, plus `smooth_l1` and `cosine` as code paths. The 8-epoch ablation trained A–E below. It did not train the historical unweighted MSE as one of those cells. Historical MSE checkpoints use `loss_type: mse`.

Collapse control, in the code that was actually trained, is the variance hinge and the covariance penalty, plus the EMA target. There is no negative-sample contrastive loss in the headline objective.

### Other architectures that exist as code

Parameter counts below are from instantiating the headline `ModelConfig` during this audit.

| Model | File | What it is | Parameters | Trained on the headline dump? |
| --- | --- | --- | --- | --- |
| Compact RSSM | `src/models/rssm.py` | Original PlaNet / Dreamer-style RSSM. Deterministic width 128, diagonal-Gaussian stochastic width 32, evaluated latent is their concatenation (160). KL balance 0.8, free nats 1.0. Pixel decoder is part of training. The file says it is not derived from the DreamerV3 source tree. | 2,798,179 | Yes. Five seeds, 200 epochs, high excitation. |
| Causal latent transformer | `src/models/latent_transformer.py` | Frozen frame encoder plus a causal transformer over a short latent/action history. Width 128, 2 layers, 4 heads, history 4. | 1,093,120 | A small arm-pilot checkpoint exists. The five-seed high-excitation cell is `NOT_RUN` in the matrix, and no `latent_tf` history appears under `outputs/mpm_high_runs/`. |
| Observation U-Net | `src/models/obs_pred.py` | Predicts future pixels, FiLM-conditioned on the action. | 673,923 | Not a completed headline run. A short baseline history exists under `outputs/baselines/`. |
| Pixel autoencoder | `src/models/pixel_ae.py` | Pixel reconstruction baseline. | Not recounted here | 8-epoch smoke in `outputs/baselines/pixel_ae/history.json` (14 seconds). Not a result. |
| Particle GNN | `src/models/particle_gnn.py` | GNS / DPI-Net family on particle state. | Not recounted here | Listed as a `loss_type: gnn` path. No completed scientific campaign was found in the run reports. |
| Inverse-dynamics head | `src/models/inverse_dynamics.py` | Optional auxiliary from \((z_t, z_{t+1})\) to \(a_t\). | Small head | Declared. Matrix status `NOT_RUN` for the high-excitation screen. |
| Counterfactual alignment | `src/action_alignment.py` | On a fork, match direction and/or magnitude of \(\Delta_{\mathrm{pred}}\) to the stop-gradient target displacement. Families include force reversal, 90° rotation, half force, center shift, and a same-time shuffle. | Loss, not a new backbone | Trained only in the later 8-epoch control. See §4. |

### Rollouts

One-step prediction is the training task. Multi-step evaluation has two protocols:

- **Open loop.** The predictor consumes its own previous latent.
- **Teacher forcing.** The encoder sees the true intermediate frames.

At horizon 1 the two protocols are the same transition, and the saved tables match to the reported precision. Horizons 5 and 10 diverge. That divergence is one of the main findings.

### Physics in the model

The world models are not physics-informed neural networks. They do not embed a neo-Hookean residual or a material parameter. Physics lives in the simulator and in the labels used by probes. The “physics” in the predictor is whatever the raster makes visible.

---

## 3. Dataset and computational scale

### Simulated corpora that exist on disk

Counts are from each dump’s `metadata.json`. Frame totals are episodes × `episode_length`. These dumps are separate simulations. Photometric jitter and blur are on-the-fly augmentation (`color_jitter: 0.4`, `blur_prob: 0.25` in the headline yaml) and are not extra trajectories. `crop_scale_min: 1.0` disables geometric crop in the headline configs.

| Dump | Episodes | Frames | What it is | Generation time recorded |
| --- | ---: | ---: | --- | --- |
| `outputs/physics_mpm/` | 2,000 | 32,000 | Legacy MLS-MPM, weak excitation. Gain 55, damping 0.08, command hold 3 (`configs/environments/mpm_legacy.yaml`). | 85.3 s |
| `outputs/physics_mpm_high/` | 1,800 | 28,800 | High excitation. Gain 3200, damping 0.01, command hold 8. Split `fresh_pool_v2`: train `0:1440`, validation `1440:1620` (180), test `1620:1800` (180). | 58.2 s |
| `outputs/mujoco_arm_campaign/` | 720 | 11,520 | Planar arm. 480 train / 120 validation / 120 test. Length 16. | Campaign text: written in 19.2 s |
| `outputs/mujoco_arm/` | 32 | 256 | Earlier arm file, length 8. The campaign text says this file is a pilot and is not the arm test. | Unavailable as a separate science claim |
| `outputs/dummy_physics/` | Present | Small | Smoke arrays. Not a scientific corpus. | — |

Documented scientific frames in those four dumps: **72,576**. Unique episodes: **4,552**. Both particle dumps use the same three Young’s moduli, \(\{18, 70, 220\}\), and geometries `{disk, bar}`. They are not two draws of one excitation.

Additional simulations that are not those dumps:

- Response-decomposition holdout: 24 trajectories at dump seed 1, episodes 0–23 (`experiments/RESPONSE_DECOMPOSITION.md`). A full frame count for that side dump is not in a `metadata.json` next to the main corpora.
- Goal-equivalence and RGB pilots re-render existing arm and particle states. They are not new training sets.
- Configs exist for medium excitation and persistent excitation (`configs/environments/`). No `metadata.json` for those dumps was found under `outputs/`. Treat them as specified and not generated in the audited tree.

### Physical parameters

| Quantity | Value | Source |
| --- | --- | --- |
| Simulator | 2D MLS-MPM, neo-Hookean, NumPy backend. Comment cites Hu et al. 2018 / Taichi’s 88-line MPM. | Both particle `metadata.json` files |
| Particles | `n_grid: 32`, so \(32^2 = 1{,}024\) particles in 2D | `configs/environments/mpm_legacy.yaml`, `mpm_high_excitation.yaml` |
| Spacing, density, gravity | 0.026, \(\rho = 1\), gravity 0 | Same yaml files |
| Integrator | `dt: 0.001`, 8 substeps | Same |
| Raster | 64×64, 3 channels, \(\sigma = 1.35\). Channels are density, horizontal velocity, and vertical velocity. The function name `render_rgb` does not mean camera RGB. | Environment yaml; `docs/RGB_ACTION_EFFECT_PILOT.md` |
| Materials | Three discrete stiffnesses, 18 / 70 / 220. Not a continuous sweep, and not a held-out fourth material. | `metadata.json` |
| Arm | MuJoCo 3.3.7, Apache-2.0. Two revolute joints, one free object, one static post, one side camera, 64×64 RGB. Tasks named in the environment file: `push_object`, `fold_clear`, `cover_post`. Links do not collide. | `configs/environments/mujoco_arm.yaml`; goal-equivalence report |
| Box-push environment | Implemented in `src/envs/mujoco_box_push.py` | No campaign metadata dump was found under `outputs/` |

Legacy split `legacy_v1` holds out the last 10% (episodes 1800–1999) as validation. There is no untouched legacy test. `cvpr_v1` is a saved id list (`configs/protocols/cvpr_v1_episode_ids.json`): 1,440 train ids inside `0:1800`, 180 validation, 180 test, with `1800:2000` excluded. `docs/IMPLEMENTATION_AUDIT.md` says models trained on `legacy_v1` saw the `cvpr_v1` test ids, and a pairing check refuses to score those checkpoints as `cvpr_v1`. The headline numbers in the current paper’s high-excitation section are the `fresh_pool_v2` test, not `cvpr_v1`.

### Training samples

High-excitation training uses episodes `0:1440`. Each episode has length 16, so 15 transitions. That is **21,600 unique transitions** per epoch. The compute note records 169 optimizer steps at batch 128: \(1440 \times 15 / 128 = 168.75\). Two hundred epochs reuse those transitions; they are not 200 times more physical data. With augmentation on, each epoch’s tensors differ by jitter and blur. The underlying trajectories do not.

Legacy training, under the same windowing and a 1,800-episode train prefix, is **27,000 unique transitions** per epoch. That figure is the split arithmetic. A logged step count for every legacy run was not re-derived here.

### Runs, checkpoints, and machine time

Logged `history.json` files, excluding nothing, sum to **421,446 seconds (117.1 hours)** across **124** files. Many of those files are short smokes or live under `paper/` and `anonymous_release/`. The distinct long trainings are:

| Block | Logged time | What |
| --- | ---: | --- |
| `outputs/mpm_high_runs/` | 50.48 h | 20 runs, 200 epochs, Apple MPS. Five seeds (42–46) × {VICReg+action, MSE+action, VICReg no-action, RSSM}. |
| Legacy 200-epoch histories under `outputs/` and `results/reviewer_strengthening/` | About 36.4 h | Early VICReg / MSE / no-action runs, seeds 44–45 added later, and a corrected-objective MSE pair. Durations differ across directories, so these are separate logged runs, not copies of one file. |
| `outputs/mujoco_arm_campaign_runs/` | 1.27 h | 22 histories, max 20 epochs. The production arm grid. |
| `outputs/mpm_high_loss_ablation/` | 1.18 h | 8-epoch factorial, plus smoke. |
| `outputs/action_alignment_control_v1/` | 1.22 h | 8-epoch alignment grid, plus smoke. |
| Early arm runs, ablations, baselines | Under 0.2 h combined | Not headline results. |

Histories with at least 20 epochs and more than 60 seconds: **54 files, 88.1 hours**. The other 60 histories sum to **2.5 hours**.

Device string on the long runs is `mps`. `experiments/CAMPAIGN_2026.md` describes the machine as an Apple M1 with 8 CPU cores and 8 GB RAM. No CUDA training is recorded in those histories. GPU-hours in the cluster sense are **unavailable**. The honest compute statement is about 50 hours for the high-excitation grid and on the order of 90 hours of substantive logged training, all on one laptop GPU.

Checkpoints: **239** `.pt` files, **2.07 GB**. `outputs/mpm_high_runs/` holds 44 of them (last and best for the 20 runs, plus a few extras). The yaml asks for a checkpoint every 25 epochs; the directory listing shows that not every intermediate file was retained. High-excitation JEPA checkpoints are described as about 12 MB, arm JEPA checkpoints about 2 MB.

Batch size 128 and 200 epochs are the headline schedule (`lr 2×10^{-4}`, weight decay 0.05, warmup 20, grad clip 1, AMP on). The arm grid is 20 epochs. The later ablations are 8 epochs. One high-excitation JEPA epoch is about 39–43 seconds on this machine (`reports/compute_budget.md`; seed-42 wall time 2.14 h / 200).

### What was not counted twice

- The 180 high-excitation test episodes are a suffix of the 1,800, not a 181st-through-360th new corpus.
- Validation screens on episodes 1440–1463 are a slice of the same dump.
- Teacher-forced and open-loop tables are two readouts of one rollout design.
- Sibling worktrees (`neurips_jepa_action_prediction`, `neurips_jepa_arm_ratio`, `neurips_jepa_goal_context`) are git worktrees of this repository. Their decision memos are included below. Their wall-clock is not added again on top of `outputs/mpm_high_runs/`, because those pilots mostly rescore existing checkpoints. The arm-ratio pilot did train a hinge variant; its extra hours are in that worktree and were **not** added into the 117-hour sum, which covers only this checkout.

---

## 4. Complete experimental history

Status labels: **confirmed** means the saved aggregate matches the manuscript and the protocol was multi-seed; **replicated** means a predeclared second slice agreed; **exploratory** means a pilot whose own gate failed or whose schedule is far from the paper; **negative** means the predeclared success rule failed; **not run** means code or a queue row exists and no result file does.

| Experiment | Purpose | Data and protocol | Seeds | Result, in short | In the current manuscript? | Status | Where |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Legacy weak-excitation forks | Does the raster keep the action? | 3,000 one-step shuffled pairs, 200 validation episodes, legacy dump | Evaluation of trained seeds 42–43 for the response table; visibility count is over the pairs | 1,246 / 3,000 pairs (41.53%) have different particles and identical uint8 rasters. Median position RMS \(1.19×10^{-5}\). | Yes | Confirmed for this regime | `paper/main.tex`; `paper/revised/data/reviewer_strengthening/01_simulator_counterfactual/`; `paper/CLAIMS.md` |
| Legacy high-visibility sensitivity | Is the predictor inert, or specifically weak on actions? | Top third of nonzero one-step raster MSE, \(n=579\) per seed | 42, 43 | Squared-response ratios 0.0051 and 0.0217; variance-normalized 0.0027 and 0.0116. Matched state perturbation / action: 189.5× and 53.2×. | Yes, with a revised caveat | Confirmed numbers; mechanism wording was narrowed | `paper/main.tex` around the phase-2 paragraph; `paper/revised/submitted_main.tex` for the earlier wording |
| Legacy rollout, rank, probes | Do objectives and probes separate? | Episodes 1800–1999 | VICReg action and no-action seeds 42–45; MSE seeds 42–43 | H10 latent MSE about 0.138 (MSE) vs about 1.156 (VICReg seeds 42–43), ratio 8.36. Ranks of a few dimensions out of 128. Stiffness probes at majority. | Yes, with the scale caveat | Confirmed | `paper/revised/data/phase2/final_checkpoint_results.csv` |
| High-excitation training grid | Give the intervention a visible consequence | 1,440 train episodes, 200 epochs, batch 128 | 42–46, four families | 20 finished runs, 50.48 h. Validation losses for the early VICReg seeds are about 25. | Training is the instrument | Confirmed complete | `outputs/mpm_high_runs/*/history.json` |
| Canonical counterfactual | Direction vs magnitude | Median of seeds, of episodes, of six branch times. Test episodes 1620–1799, already scored. v2 physical columns. | 5 | Open-loop test, H1 → H10 cosine / ratio: VICReg 0.618 / 0.914 → 0.308 / 1.138; MSE 0.727 / 0.807 → 0.810 / 0.954; RSSM 0.924 / 0.840 → 0.914 / 0.711; no-action cosine undefined, ratio 0. | Yes | Confirmed | `experiments/runs/canonical_counterfactual/headline.json`, `summary.md` |
| Legacy excitation, same table | Does the split appear when motion is tiny? | Legacy validation | VICReg 4 seeds, MSE 2 | VICReg cosine 0.073 → 0.016 and the ratio falls with it (0.121 → 0.053). Position RMS at H10 is \(2.3×10^{-4}\). | Yes, as the contrast regime | Confirmed | Same `headline.json`, regime `mpm_legacy` |
| Teacher forcing on the same forks | Is the failure open-loop? | Same episodes | 5 | VICReg test H10 cosine returns to 0.936. Ratio 1.265. | Yes, in the campaign and diagnostic | Confirmed | `headline.json` |
| RSSM target controls | What is the RSSM cosine made of? | Validation episodes 1440–1619, branches 0 and 3 | 5 | Zeroing the action drops H1 stochastic cosine into about 0.15–0.35 for every seed. Blanking the image hurts H10. Cross-fork H10 is not negative for every seed (seed 45 is +0.156; pooled median −0.041). | The caveat is in the manuscript; the full control table is the run report | Confirmed, and one pilot claim was withdrawn | `experiments/runs/rssm_target_controls_val/report.md` |
| Bottleneck labels | Per-transition taxonomy | Validation-scale thresholds, then H1/H10 | 5 | High excitation: observation bottleneck is 1 row per seed at H1. MSE and RSSM are mostly “successful tracking” under a cosine ≥ 0.5 and ratio ≥ 0.2 rule. VICReg has several hundred predictor-bottleneck rows. | Not a headline table | Confirmed as a label count | `experiments/runs/mpm_high_bottleneck/report.md` |
| Matched final-image ranking | Compare models with the same goal information | 24 validation episodes (1440–1463). 8 constant actions or 16 sequences. | 5 | Constant H10 top-1: MSE 99.2%, VICReg 75.8%, RSSM 20.0%, no-action 12.5% (chance 12.5%). RSSM’s older privileged top-1 was 42.5%. | Yes. The manuscript calls it candidate selection. | Confirmed on validation, not on the sealed test | `experiments/runs/mpm_high_planning_matched/report.md` |
| Planning separability | Are those libraries ties? | Same 24 episodes | Same models | Constant-action oracle margin is never “close.” Sequence library is crowded (62.5% of H5 episodes close). | No | Confirmed diagnostic | `experiments/runs/mpm_high_planning_separability/report.md` |
| Arm campaign and sealed test | Does the particle split travel? | 120 test episodes, scored once. Best and last checkpoints both kept. | 5 | VICReg best-checkpoint cosine 0.016 at H1 and 0.039 at H10; response ratio about 50–60. MSE cosine rises from 0.178 to 0.405 while its ratio falls from 0.69 to 0.45. No-action delta is 0. | Yes | Confirmed boundary | `experiments/ARM_DECISION.md`; `experiments/runs/arm_campaign_v2/test_once/summary.json` |
| Response decomposition | When is a ratio near 1 actually calibration? | 24 new episodes, dump seed 1; replication on validation 1456–1471 | 42 and 43 | Zero, reverse, and 90° rotation pass a frozen “material trap” for VICReg. Half force does not. MSE does not. | Appendix of the working-tree manuscript | Replicated on the declared second block | `experiments/RESPONSE_DECOMPOSITION.md` |
| Goal equivalence | Do task-irrelevant pixels change physical regret? | Arm, 16 constant holds, 8 steps. 29/32 development and 30/32 replication object states feasible. | Checkpoints 42 and 43, plus pixel MSE and a frozen ResNet-18 | Object-task regret rises by about 0.07–0.13 m. An object crop removes it. The arm-task control fails. `positive_pilot_confirmed` is false. | Appendix, marked exploratory | Replicated object effect; combined gate false | `experiments/GOAL_EQUIVALENCE.md` |
| Planning benchmark v1 | Closed-loop on the legacy integrator | Legacy goals, CEM horizon 4, population 24, 3 iterations | Report goals | Learned MPC success 0%. Oracle CEM 20%. Privileged heuristic 100%. A 4-step legacy goal moves the centroid by about \(10^{-4}\). | No | Negative, and the goal is below the later motion floor | `docs/PLANNING_BENCHMARK_V2.md` |
| Planning benchmark v2, oracle | Is a high-excitation goal well posed? | 4 tasks × development seeds 100–103. Search frozen before learned eval. | Goal seeds, not training seeds | Scripted replay succeeds on 13 scored goals. Both CEM budgets time out with success 0. Mean progress 0.597 (`search_v1`) and 0.576 (wider). `search_v1` frozen. | No | Confirmed negative for the oracle at horizon 6 | `docs/PLANNING_BENCHMARK_V2.md`; `experiments/runs/planning_benchmark_v2/` |
| Planning benchmark v2, learned | Do the trained models plan under that frozen budget? | Validation goal seeds 110–113, 16 goals, horizon 6, population 24, 3 CEM iterations. Final seeds 120–123 not run. | Training seeds 42–46 | Success: VICReg 0.425, MSE 0.400, heuristic 0.375, RSSM 0.138, oracle 0.062, no-action 0.062, random 0.062. Action models beat no-action; the progress interval vs oracle includes values on both sides for VICReg and covers zero for MSE. | No | Multi-seed on 16 goals; horizon 6 was frozen and is hard for the true dynamics too | `docs/PLANNING_BENCHMARK_V2_LEARNED.md` |
| Loss-term ablation | Which VICReg term makes the H10 gap? | 8 epochs, seeds 42–43, five variants. Historical 200-epoch checkpoints scored on the same 16 episodes as a check. | 2 | The 200-epoch pattern is visible on the 16 episodes (VICReg H10 cosine 0.386 and 0.363, ratio 1.26 and 1.29; MSE 0.861 and 0.841). The 8-epoch factorial does not reproduce “low cosine and ratio near 1.” | No | Exploratory negative | `docs/LOSS_ABLATION_V1.md` |
| Action-alignment control | Does a fork loss improve planning regret? | 8 epochs. Weights chosen on episodes 1440–1455 at horizon 1 only. Confirmation: dump seed 2, episodes 0–15. Planning: v2 goals 110–113. | 42, 43 | Direction weight 4 raises H1 cosine by +0.618 and +0.758. Horizon 10 does not carry. Neither seed’s regret falls on all three arms. Decision: `no_go_alignment_without_control`. | No | Negative, short schedule | `docs/ACTION_ALIGNMENT_CONTROL_V1.md` |
| RGB / velocity pilot | Are the particle models using velocity paint? | 4 validation particle episodes; 6 arm episodes. No retraining. | 42 and 43, pooled | H1 cosine on the matched raster: VICReg 0.759, MSE 0.861. With velocity zeroed: −0.036 and −0.063. Appearance RGB was rendered and not fed to the particle models. | No | Exploratory, small \(n\) | `docs/RGB_ACTION_EFFECT_PILOT.md` |
| Cosine incremental regression | Does cosine add regret information? | 960 audit rows; 720 with defined cosine; 16 v2 goals | 15 checkpoints | Goal-clustered MAE change −0.00008, interval [−0.00061, 0.00036], below the 0.001 floor. | No | Negative association study | `docs/METRIC_PLANNING_INCREMENTAL.md` |
| Intervention features → regret | Do orthogonal energy and parallel gain predict which episode is missed? | 240 rows, fit 1440–1451, holdout 1452–1463. Sequence library, H10. | Checkpoints 42–46, VICReg and MSE | Incremental \(R^2 = -0.032\), interval [−0.079, 0.037]. Family membership already explains the baseline. | No. Sibling worktree. | Negative | `neurips_jepa_action_prediction/experiments/ACTION_DECISION_PREDICTION.md` |
| Arm ratio mechanism | Is the arm explosion a variance-hinge placement bug? | Validation-side slices. Sealed test not read. | 2 for the intervention | Moving the hinge changes encoder scale. It does not improve one-step latent error, and a joint readout does not beat holding still. | No. Sibling worktree. | Negative | `neurips_jepa_arm_ratio/experiments/ARM_RATIO_MECHANISM.md` |
| Goal-code context | Does an in-trajectory RSSM posterior fix action selection? | 8 development episodes (1488–1495), 8 constant actions | 42, 43 | Gate G6 fails. Seeds disagree. Replication episodes were not scored. | No. Sibling worktree. | Negative | `neurips_jepa_goal_context/experiments/GOAL_CODE_CONTEXT_DECISION.md` |
| Conditioning screens (FiLM, gate, cross-attention), inverse auxiliary, latent transformer and U-Net on the high-excitation dump, capacity sweep | Would a different action path or a wider net change the audit? | Queued | — | No result files. `reports/latest/RESULTS.md` lists them `not_run`. | No | Unsupported | `experiments/CONFIRMATORY_MATRIX.md`; `reports/latest/RESULTS.md` |

Smoke histories under `outputs/baselines/` (pixel AE 14 s, a short AC-JEPA 7 s) are pipeline checks. They are not in the table of findings.

---

## 5. Physical prediction and rollout

### One step and many steps

On the high-excitation **test** (180 episodes, five seeds, median-of-medians), open loop:

| Model | H1 cosine | H1 ratio | H10 cosine | H10 ratio | H10 position RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| VICReg + action | 0.618 | 0.914 | 0.308 | 1.138 | 0.062 |
| MSE + action | 0.727 | 0.807 | 0.810 | 0.954 | 0.062 |
| RSSM stochastic mean | 0.924 | 0.840 | 0.914 | 0.711 | 0.062 |
| VICReg, no action | undefined | 0 | undefined | 0 | 0.062 |

Position RMS and raster MSE are properties of the fork, so they match across models. Raster MSE at H10 on the test is 0.024. The same ordering appears on the validation slice (VICReg cosine 0.626 → 0.316). Per-seed H10 VICReg cosines on the test are 0.326, 0.308, 0.282, 0.329, 0.287. The median is not one lucky seed.

Teacher forcing at H10 on that test: VICReg cosine 0.936, MSE 0.969, RSSM 0.961. The no-action model stays undefined at H1 and reaches cosine 0.938 at H10 under teacher forcing, because it is then shown the true frames. Its open-loop displacement stays zero.

Legacy weak excitation does not show a “ratio near 1, cosine falling” pattern. Both cosine and ratio are small, and the particles barely move.

### Error accumulation

VICReg open-loop cosine declines from H1 to H5 to H10 (0.618, 0.532, 0.308 on the test) while the ratio drifts from 0.914 to 1.058 to 1.138. MSE cosine rises from H1 to H5 and stays near 0.81 at H10. So “error accumulates” is the right description for VICReg’s direction, and the wrong description for MSE on this dump.

Legacy latent MSE, a different space, grows with horizon for both objectives: VICReg seed 42 is 0.076 at H1, 0.620 at H5, 1.211 at H10; MSE seed 42 is 0.007, 0.074, 0.148 (`final_checkpoint_results.csv`).

### Baselines that were actually scored

- **No-action VICReg.** Open-loop predicted displacement is zero. This is the action-independent control, and it is the cleanest one in the repository.
- **MSE prediction** in the same architecture family. It keeps direction on the high-excitation test.
- **RSSM.** Strong stochastic cosine, with the target-control caveat in §7.
- **Persistence / mean action / random**, on planning benchmark v2: mean-action success 0, progress about 0; random success 0.062 and negative progress. Those are planners, not latent-forecast baselines.
- **Frozen ImageNet ResNet-18**, goal-equivalence only. It pays the same object-task penalty as the learned models. It was not trained here.
- **Observation U-Net, latent transformer, particle GNN, pixel AE.** Not completed as high-excitation scientific comparisons.

### Generalization that was and was not tested

- **New episodes of the same simulator.** The high-excitation test suffix and the 24-episode decomposition holdout (dump seed 1) are this kind of generalization. The directional split and the “material trap” appear there.
- **A second embodiment.** The arm is the transfer test. The split does not appear.
- **Unseen materials.** Training already mixes \(E \in \{18, 70, 220\}\). No held-out fourth stiffness, and no continuous modulus sweep, was found as a completed evaluation.
- **Out-of-distribution actions.** Force reversal, 90° rotation, half force, and shuffled actions are interventions at states from the training distribution. They are not a separate “train on small forces, test on large forces” study. Half-force is the intervention where VICReg’s ratio and its vector error agree; zero, reverse, and rotate are where the ratio stays near 1 while the vector error says the rollout is worse.
- **Camera appearance.** Not a trained condition for the particle models. The RGB pilot only re-renders.

The strongest valid improvement that is easy to over-read is MSE’s held-out directional cosine at ten steps (0.810 versus VICReg’s 0.308) together with matched-library top-1 of 99.2% versus 75.8% on 24 validation episodes. Both are real on their protocols. Neither is a closed-loop control result, and the latent cosine comparison is inside each model’s own target definition. The RSSM’s 0.91 cosine is a different target.

---

## 6. Counterfactual action evaluation

### Protocol

A state is restored. Two actions are applied. The code records particle displacement, raster MSE, the fraction of identical uint8 pixels, the target-encoder displacement, and the predictor displacement. High-excitation headlines aggregate as the median across seeds of the median across episodes of the median across six branch times, dropping rows whose cosine status is not `ok`. Sources: `experiments/runs/mpm_high_multih/branch_rows_physindex_v2.csv` (194,400 rows) and `experiments/runs/mpm_high_test_final/branch_rows_physindex_v2.csv` (129,600 rows). This audit did not re-open those locks; it read the aggregates that `scripts/build_research_revision.py` is written to check.

### The four numbers you asked about

**41.5% identical rasters.** Confirmed, and regime-specific. `paper/main.tex` states that 1,246 of 3,000 one-step legacy shuffled-action pairs (41.53%) have nonzero particle differences and identical uint8 rasters. Median particle position RMS is \(1.19×10^{-5}\) simulator units, about \(7.50×10^{-4}\) pixels on a 63-pixel span. Mean-action replacement yields 57.93% identical pairs. The submitted prose adds that 48.5% of shuffled pairs preserve density and change velocity, and 9.9% change density. This is the weak-excitation validation diagnostic. It does not describe the high-excitation test, where H1 position RMS is 0.00123, about 75 times the legacy one-step figure in `headline.json` (\(1.65×10^{-5}\)), and the bottleneck report counts a single observation-bottleneck row per seed.

**579 high-visibility counterfactuals.** Confirmed as the legacy definition: the top third of nonzero one-step raster-MSE values, \(n=579\), two seeds. On that subset the manuscript reports median squared-response ratios 0.0051 and 0.0217 (seeds 42 and 43), and variance-normalized ratios 0.0027 and 0.0116. The submitted prose gives the raw contrasts: seed 42 target \(4.13×10^{-4}\) versus predictor \(2.14×10^{-6}\); seed 43 target \(1.35×10^{-4}\) versus predictor \(3.04×10^{-6}\). Predictor variance is larger than target variance (0.510 vs 0.272; 0.289 vs 0.154), so the gap is not a globally shrunk predictor. Later high-excitation runs do not reuse this 579-row subset. They replace the question: once the raster moves, does the direction stay aligned?

**190× and 53×.** Confirmed as the legacy high-visibility medians, and the causal sentence was later narrowed. The submitted manuscript says a matched isotropic state perturbation produces 190× and 53× larger predictor changes, and that state response exceeds action response on 97.2% and 96.7% of those pairs. The full-pair medians, before the visibility cut, are 59.5× and 16.9×. The current `paper/main.tex` prints 189.5× and 53.2× and adds that an isotropic latent kick can leave the data manifold, so the ratio does not isolate a unique mechanism and does not prove that the action path alone caused the attenuation. The numbers stand. The sentence “this isolates action-path under-use” does not survive the revision. Nothing in the high-excitation grid or the arm grid is a second measurement of this 190× ratio. Those later experiments use cosine and the norm ratio instead.

**8.36× lower ten-step latent MSE.** Confirmed for two matched legacy seeds, and it is not a physical-error claim. From `final_checkpoint_results.csv`, horizon-10 latent MSE is 0.1478 and 0.1287 for MSE seeds 42 and 43 (mean 0.1382) and 1.2110 and 1.1006 for VICReg seeds 42 and 43 (mean 1.1558). The ratio is 8.36. The same file shows effective rank at horizon 1 of about 4.3 and 3.6 (MSE predictions) versus 6.0 and 2.4 (VICReg predictions), out of 128 dimensions. One VICReg target branch has effective rank about 2.11. The current manuscript keeps the 8.36× figure and says the spaces are not a common physical scale. A later 16-episode rescore of the **high-excitation** 200-epoch checkpoints (`docs/LOSS_ABLATION_V1.md`) finds rollout MSE 0.176 and 0.192 (MSE) versus 1.173 and 1.240 (VICReg). That is a similar gap on a different dump and a different slice. It is not the 8.36× calculation, and it was not substituted into the paper.

### What later runs do to these findings

| Later evidence | Effect on the four claims |
| --- | --- |
| High-excitation five-seed test | Supersedes 41.5% as the main failure mode. The interesting failure becomes directional, under visible motion. It does not retract 41.5% inside the weak regime. |
| Arm sealed test | Bounds the directional finding. A large ratio with cosine near zero is a different failure, seen on the arm. |
| RSSM controls | Stops a reader from treating RSSM cosine as the same measurement as JEPA cosine. |
| 8-epoch loss ablation | Does not identify which VICReg term produces the published pair of facts. The variance hinge is implicated only at epoch 8, where the ratio is still far above 1. |
| Alignment control | Shows that raising one-step cosine with an auxiliary loss is possible on a short schedule, and that this did not reduce physical regret. |
| Velocity ablation | Extends the visibility story: at one step, zeroing velocity collapses cosine for both VICReg and MSE. The models were using the velocity channels. |
| Decomposition features and the cosine regression | Weaken any claim that the directional statistics predict which planning episode fails. |

---

## 7. Representation learning and physical identifiability

Three layers stay separate in the saved probes.

**Absent from the observation.** On the legacy dump, full-resolution float rasters and uint8 rasters both fail a stiffness readout: linear and MLP probes sit on the 33.5% majority baseline (`paper/revised/data/phase2/stiffness_positive_controls.csv`, rows `float_full` and `uint8_full`). A mechanical-state feature vector of 3,072 dimensions also sits at 33.5%. Adding the material parameters (`mechanical_plus_material`) reaches 100% with a linear probe. A privileged material MLP on `privileged_mulam` reaches 100%. The current manuscript’s summary is the right one: fixed stiffness probes fail upstream of the encoder. That failure prevents assigning the problem uniquely to the encoder. It does not prove that no readout could ever recover stiffness, and it does not prove statistical non-identifiability.

**Discarded or unused by the encoder.** Geometry probes on the learned latents in `final_checkpoint_results.csv` are about 0.99–1.00. Contact probes are about 0.36–0.43, near a weak signal over the majority line. Stiffness probes on those same latents are about 0.30–0.35, i.e. majority. Because the raster probe already fails, a failed latent probe does not show that the encoder threw stiffness away.

**Under-used by the predictor.** This is the high-excitation VICReg result. The target displacement is informative enough that teacher forcing reaches cosine 0.936, and the open-loop predictor’s norm matches that target, while the open-loop angle does not. The no-action predictor’s zero displacement shows the action channel is necessary for any open-loop response at all.

Effective rank on the legacy VICReg models is low: target rank at horizon 1 is 4.64 and 2.11 for seeds 42 and 43. Pooled ranks over horizons 1–10 are larger (12.27 predicted for seed 42) and the manuscript warns that the pooled number overstates single-horizon diversity. High-excitation 8-epoch ablations have ranks around 1–4, against about 6–9 for the 200-epoch models on the same 16 episodes (`docs/LOSS_ABLATION_V1.md`). The hinge has not finished in 8 epochs: target per-dimension variance is about 0.07–0.14 without it and about 0.001–0.005 with it.

On the arm, the ratio explosion is a large predictor norm over a small target norm. The mechanism pilot, on a slice that includes training episodes for seed 42, measures median ratio 168, cosine 0.121, predictor contrast 5.06, target contrast 0.027, encoder standard deviation 0.0032, predictor standard deviation 0.378 (`experiments/ARM_RATIO_MECHANISM.md` in the arm-ratio worktree). The target is small. It is not a division by a vector at the \(10^{-8}\) floor (0 of 24 rows). Moving the variance hinge onto the encoder changes that scale and does not produce a joint-angle readout that beats a constant. That pilot did not read the sealed test.

Action-path attenuation, as a trained intervention, was tested only in the 8-epoch alignment control. One-step force-reversal cosine became high. Ten-step cosine did not follow. Planning regret did not fall on both seeds.

---

## 8. Planning, control, and robotics

Implemented and evaluated:

- **Finite-candidate ranking** with a shared final image. This is the planning result in the manuscript. On 24 validation episodes, eight constant actions, horizon 10: MSE top-1 99.2% (endpoint RMS 0.0003), VICReg 75.8% (0.0097), image-only RSSM 20.0% (0.0432), no-action 12.5% (0.0429). Chance is 12.5%. The physical oracle’s top-1 is 1: the generating action is identifiable from the endpoint particles. Sixteen time-varying sequences, chance 6.25%: MSE 87.5%, VICReg 36.7%, RSSM 7.5%, no-action 8.3%. RSSM under the older privileged target, which saw the goal trajectory and the generating actions, was 35.8% / 42.5% at H5 / H10. Matching the goal information removes that advantage.
- **Closed-loop CEM** in `src/planning.py` and `src/mpc.py`, evaluated in benchmarks v1 and v2. v1 on the legacy integrator: learned success 0%, oracle CEM 20%, privileged heuristic 100%, with goals that barely move. v2 on high excitation, validation, horizon 6, frozen `search_v1`: action-conditioned VICReg success 0.425 and MSE 0.400, against oracle CEM 0.062 and no-action 0.062. At horizon 2 the same oracle succeeds on all 16 goals and MSE succeeds on about 91%. Horizon 6 was predeclared and was not replaced by the easier horizon.
- **Goal-conditioned costs** in the goal-equivalence pilot: pixel MSE, learned latents, a frozen ResNet-18, and hand-built crops. The object crop removes an 8–13 cm penalty. The combined positive label is false because the arm-task control went the wrong direction.
- **A MuJoCo arm** with push, fold, and cover tasks in the environment file, used as a second observation domain and as the goal-equivalence scene. It is a simplified planar arm. It is not a demonstrated manipulation policy.

Evaluated and negative:

- Alignment losses do not reduce v2 regret (`docs/ACTION_ALIGNMENT_CONTROL_V1.md`).
- Extra intervention features do not predict regret beyond family and simpler metrics (sibling action-prediction memo).
- An in-trajectory RSSM goal code does not pass the selection gate (sibling goal-context memo).
- Directional cosine does not reduce out-of-sample regret error once vector error, ratio distance, rollout MSE, task, horizon, and family are in the regression.

Proposed and not run:

- Closed-loop evaluation of the matched high-excitation protocol was explicitly “not launched” in `experiments/CAMPAIGN_2026.md`. v2 is a different goal protocol.
- Final v2 goal seeds 120–123 were refused by the runner.
- A 200-epoch version of the loss-term factorial and of the alignment losses was not run.
- FiLM, gate, cross-attention, and inverse-dynamics screens were not run.
- No third environment was built after the arm boundary. The campaign decision says none will be built to recover the particle curve.

---

## 9. Strongest findings

Ranked by how much a careful reader can stand behind them. Each classification uses the labels you asked for. “Sweep-selected” is reserved for numbers that were chosen after looking at a search; the alignment weights were selected on horizon-1 cosine or log-ratio and then failed the confirmation rule, so they appear as negative rather than as a winning hyperparameter.

### 1. Open-loop VICReg keeps response size and loses direction

1. On visible high-excitation forks, the predicted displacement stays about as long as the target displacement while its angle worsens with horizon.
2. Test, five-seed median: cosine 0.618 at H1 and 0.308 at H10; norm ratio 0.914 and 1.138.
3. Comparators on the same forks: MSE cosine 0.810 at H10 with ratio 0.954; no-action ratio 0; teacher-forced VICReg cosine 0.936 at H10.
4. 180 held-out episodes, six branch times, 129,600 test rows in the v2 file.
5. Five training seeds, 42–46. Per-seed H10 cosines span 0.282–0.329.
6. **Confirmed.** The validation slice shows the same shape (0.626 → 0.316). Aggregation is nested medians, not a mean that one episode can dominate.
7. It separates “the model answered” from “the model answered in the right direction,” which latent MSE and a single response norm both miss.
8. One simulator family, one objective implementation, raster inputs that include velocity. RSSM is not a pure replication of the same target.
9. `experiments/runs/canonical_counterfactual/headline.json`, `summary.md`; branch CSVs named above.
10. In `paper/main.tex` and `paper/diagnostic.tex`.

### 2. The same split is absent when the action barely moves the particles

1. Under legacy excitation, cosine and ratio are both small.
2. VICReg open-loop cosine 0.073 at H1 and 0.016 at H10; ratio 0.121 and 0.053. H10 position RMS \(2.31×10^{-4}\).
3. The high-excitation VICReg row above.
4. Legacy validation. Four VICReg seeds, two MSE seeds. Cosine at H1 is defined on a subset of episodes (the diagnostic note says 141 of 180).
5. Four and two.
6. **Confirmed** as a regime contrast. It is not a failed rerun of the high-excitation test.
7. It stops the weak-excitation “dead predictor” story from being copied onto a regime where the scene actually moves.
8. Fewer MSE seeds than the high-excitation grid. No RSSM on this regime in the headline file.
9. `headline.json`, regime `mpm_legacy`; `paper/diagnostic.tex`.
10. In the current manuscript as the weak-excitation setting.

### 3. Teacher forcing restores VICReg’s direction

1. When the encoder is shown the true intermediate frames, H10 cosine returns to the mid-0.9s while the open-loop cosine stays near 0.3.
2. Test H10 teacher-forced VICReg cosine 0.936, ratio 1.265, five seeds.
3. Open-loop VICReg on the same episodes, cosine 0.308.
4. Same 180 test episodes.
5. Five.
6. **Confirmed.** H1 open-loop and H1 teacher-forced match, which is the internal check that horizon 1 is one transition.
7. The information is still in the targets along the way. The open-loop predictor does not keep it.
8. Teacher forcing is an analysis protocol. It is not a deployable policy.
9. `headline.json`.
10. Used in the manuscript’s account of open-loop versus conditioned prediction.

### 4. A predictor that never sees the action produces a zero displacement

1. Open-loop no-action VICReg has undefined cosine at H1, H5, and H10, and response ratio 0, on legacy, validation, and test.
2. Ratio 0.0 and cosine null on all five high-excitation seeds.
3. The action-conditioned VICReg, which moves.
4. Same forks as finding 1.
5. Five on high excitation; four on legacy.
6. **Confirmed.**
7. It makes “cosine zero” the wrong null. The right null is undefined.
8. At long horizon, teacher forcing gives the no-action model a high cosine, because the true frames are an input. Open-loop is the control that matters.
9. `headline.json`, `experiments/ARM_DECISION.md`.
10. In the manuscript.

### 5. MSE prediction does not show the VICReg split

1. On the same high-excitation test, MSE cosine stays high and the ratio stays near one.
2. H10 cosine 0.810, ratio 0.954. Seed cosines at H10 span 0.803–0.828.
3. VICReg H10 cosine 0.308 on the identical episodes.
4. 180 test episodes, five seeds.
5. Five.
6. **Confirmed** for these checkpoints. The campaign text refuses a general ranking of objectives.
7. The failure is tied to this VICReg training, not to “latent world models” as a class, inside this simulator.
8. The two losses train different representations. Cosine is comparable in angle; latent MSE is not comparable in scale across them.
9. `headline.json`.
10. In the manuscript.

### 6. 41.53% of weak-excitation one-step pairs are physically real and visually identical

1. Shuffled actions move particles and often leave the uint8 raster unchanged.
2. 1,246 / 3,000 = 41.53%. Mean-action replacement: 57.93% identical. Median position RMS \(1.19×10^{-5}\).
3. A nonzero particle difference is the comparator. There is no second renderer in this count.
4. 200 validation episodes, one step.
5. The pair count is one evaluation design; the response ratios that accompany it are two seeds.
6. **Confirmed.**
7. It is a quantization and excitation result. World-model error is undefined on pairs the raster has erased.
8. The motions are tiny. High excitation largely removes this bottleneck. Do not export 41.5% to the later regime.
9. `paper/main.tex`; `paper/CLAIMS.md`; counterfactual aggregate under `paper/revised/data/reviewer_strengthening/01_simulator_counterfactual/`.
10. In the manuscript. The current abstract still leads with it, then moves to the high-excitation result.

### 7. On 579 visible legacy pairs, action sensitivity is tiny beside a matched state kick

1. Conditioning on pairs the raster does show, the predictor’s squared response is a few percent of the target’s, and an isotropic state perturbation of matched norm moves the predictor far more.
2. Ratios 0.0051 and 0.0217; variance-normalized 0.0027 and 0.0116; state/action 189.5× and 53.2× (reported as 190× and 53× in the submitted abstract). State response larger on 97.2% and 96.7% of the high-visibility pairs.
3. The action intervention on the same pairs. Also the uncut medians 59.5× and 16.9×.
4. 579 pairs per seed, top third of nonzero raster MSE.
5. Two.
6. **Confirmed** as a two-seed legacy measurement. The off-manifold caveat means the mechanistic label is weaker than the number.
7. It shows the predictor can move, on this checkpoint, for some input directions.
8. Two seeds, weak excitation, isotropic Gaussian direction in latent space, squared distances rather than the later norm ratio. Not replicated on the high-excitation models.
9. `paper/main.tex`; `paper/revised/submitted_main.tex`; `paper/revised/appendix.tex`.
10. In the manuscript. Wording was narrowed after the submitted draft.

### 8. The arm does not reproduce the particle pattern

1. Reflected joint targets change the arm image, and VICReg’s cosine stays near zero while its response ratio is tens.
2. Best checkpoint, median of five seeds, 120 test episodes: cosine 0.016 at H1 and 0.039 at H10. Seed H1 ratios include 181, 47, 61, 80, and 64. Object L2 at H1 is numerically zero; raster MSE is 0.014. The decision memo summarizes the ratio as about 50–60 and MSE cosine as rising from 0.178 to 0.405 with ratio falling from 0.69 to 0.45.
3. The high-excitation VICReg row (cosine falling, ratio near 1).
4. 120 sealed test episodes, both best and last checkpoints.
5. Five. The test was scored once.
6. **Confirmed** boundary.
7. It is the result that makes the particle finding a finding about a regime rather than a law.
8. The arm is planar, 64×64, non-colliding links, one camera. Last-checkpoint ratios are larger still (H1 seed ratios about 350–520 in `summary.json`). Both checkpoints were predeclared.
9. `experiments/runs/arm_campaign_v2/test_once/summary.json`; `experiments/ARM_DECISION.md`.
10. In the manuscript.

### 9. RSSM’s high cosine uses an action-conditioned posterior target

1. Blank images, swapped images, and zero actions change the stochastic cosine in different ways. One-step alignment depends strongly on the action inside the target.
2. Zero-action H1 cosines: 0.220, 0.350, 0.180, 0.155, 0.259. Intact H1 is about 0.90–0.98. A claim that every seed’s H10 cross-fork cosine is negative is false: seed 45 is +0.156, pooled median −0.041.
3. Intact posterior versus ablated posterior, same checkpoints.
4. 180 validation episodes, two branch times, 1,800 contrasts per mode and horizon.
5. Five.
6. **Confirmed** controls. The universal-sign claim is **superseded**.
7. It keeps the RSSM row in the headline table from being read as a JEPA that simply “got the angle right.”
8. Validation, not the sealed test. The stochastic-mean correction itself replaced an earlier concat-state cosine that was about 0.997 because the deterministic state was shared (`experiments/PRETEST_FINDINGS.md`).
9. `experiments/runs/rssm_target_controls_val/report.md`; `experiments/PRETEST_FINDINGS.md`.
10. The manuscript says an RSSM comparison requires these controls.

### 10. Matching goal information removes the RSSM’s planning advantage

1. With only the final image, RSSM constant-action top-1 falls to chance. MSE and VICReg, which already used that image, do not.
2. H10 constant top-1: MSE 99.2%, VICReg 75.8%, RSSM 20.0%, no-action 12.5%. Privileged RSSM had been 42.5%. Sequence H10: MSE 87.5%, VICReg 36.7%, RSSM 7.5%.
3. Chance 12.5% (8 actions) or 6.25% (16 sequences). Physical oracle top-1 is 1.
4. 24 validation episodes. Five-seed means.
5. Five.
6. **Confirmed** on that validation slice. Not a test-set lock.
7. It is a methods correction: privileged targets were inflating the recurrent baseline.
8. Finite library, generating action included, validation only. Endpoint RMS for MSE is 0.0003 on constant H10, which is a very accurate selection on an identifiable library, not a robot result. The separability report says the constant-action library has no near-ties.
9. `experiments/runs/mpm_high_planning_matched/report.md`; `experiments/runs/mpm_high_planning_separability/report.md`.
10. In the manuscript as candidate selection, with an explicit statement that it is not closed-loop control.

### 11. Legacy MSE has 8.36× lower ten-step latent MSE, in its own space

1. Matched legacy seeds, horizon 10, mean latent MSE 0.1382 versus 1.1558.
2. 8.36×. Seed values in `final_checkpoint_results.csv` as cited in §6.
3. VICReg seeds 42 and 43, same dump and episodes. Seeds 44 and 45 exist for VICReg and are not in this pair.
4. Episodes 1800–1999.
5. Two per objective for the ratio.
6. **Confirmed** arithmetic. The physical interpretation is **unsupported**.
7. Useful as a warning about metrics. The rank numbers show why a lower MSE can be a narrower space.
8. Not the high-excitation test. Not a common physical unit. The manuscript already says this.
9. `paper/revised/data/phase2/final_checkpoint_results.csv`; `paper/main.tex`.
10. In the manuscript, with the caveat.

### 12. Stiffness is available to a privileged probe and unavailable to the raster probe

1. Handing the probe the material parameters yields perfect stiffness classification. Handing it the raster, or a mechanical state vector, yields the majority class.
2. Majority 33.5%. Privileged MLP 100%. `float_full` and `uint8_full` linear/MLP probes 33.5% or 33.0%. Latent stiffness probes on VICReg and MSE checkpoints about 0.30–0.35. Geometry probes about 1.0.
3. Majority class, and the privileged-material probe.
4. Legacy phase-2 protocol. The positive-control file records small repeat counts (2 or 3) on the privileged rows and 3,072-D mechanical features.
5. Probe fits are not the five-seed high-excitation grid.
6. **Confirmed** as a probe result. “Stiffness is non-identifiable” is **unsupported**.
7. It places the material failure in the observation, or at least upstream of a simple latent probe.
8. Three discrete classes, linear and MLP probes, legacy excitation. A different probe family was not searched.
9. `paper/revised/data/phase2/stiffness_positive_controls.csv`; `final_checkpoint_results.csv`; `paper/revised/data/observability_replay/probe_protocol.md`.
10. In the manuscript, in the cautious form.

### 13. Task-irrelevant arm pose costs about 8–13 cm, and an object crop removes it

1. Under an object goal, images that match the object and change the arm raise physical regret for pixel costs, learned costs, and a frozen ResNet-18. Cropping to the object removes the increase. The predeclared arm-task control does not pass.
2. Replication, paired regret increase in meters: pixel 0.110 [0.075, 0.152]; MSE seeds 0.089 and 0.077; RSSM 0.116 and 0.131; VICReg 0.087 and 0.078; ResNet-18 0.112; object crop 0.001 [0, 0.003]; oracle 0. Development is similar (pixel 0.081). Pixel success 0.44 and 0.42; object-crop success 1.00 and 0.97.
3. Physical oracle, regret 0. Object crop. Chance is not the comparator; the paired change is.
4. 29 development and 30 replication feasible states. Intervals are 10,000 state resamples.
5. Two learned seeds per family, plus non-learned costs. Checkpoints were not retrained.
6. **Replicated** object effect. Combined positive label **negative**.
7. It shows a goal-image cost charging for pixels the task did not request, and it shows a crop that deletes the charge. The crop is an evaluation, not a new method.
8. Planar arm, 64×64, arm often leaves the frame on the pose task, links do not collide. Not a public manipulation benchmark.
9. `experiments/GOAL_EQUIVALENCE.md`; `experiments/runs/goal_equivalence_v1/`.
10. Appendix of the working-tree manuscript. Not in public commit `fe31120`.

### 14. A ratio near one can be an orthogonal residual

1. For open-loop VICReg, zero force, reversal, and 90° rotation put the norm ratio closer to 1 than teacher forcing does, while normalized vector error is worse in the open-loop condition. Half force does not pass that rule. MSE does not.
2. Example, reversal, seed 42, H10: open loop 0.361 / 1.170 / 1.48 versus teacher forcing 0.938 / 1.279 / 0.24 (cosine / ratio / normalized error). Parallel gain on the development slice is about 0.44 open-loop versus about 1.1 teacher-forced.
3. Teacher forcing and MSE on the same new episodes.
4. 24 new episodes, two branch times; replication block of 16 validation episodes.
5. Two.
6. **Replicated** under the frozen rule.
7. It explains why “ratio ≈ 1” is not a calibration certificate.
8. Same simulator as the training dump. Not the arm. Not a new training method.
9. `experiments/RESPONSE_DECOMPOSITION.md`; `experiments/runs/intervention_decomposition_holdout/summary.json`.
10. Appendix of the working-tree manuscript.

### 15. On a harder closed-loop benchmark, action conditioning matters and the true dynamics still struggle

1. Under the frozen v2 CEM budget, both action-conditioned JEPA families beat the no-action control on 16 validation goals. At the predeclared horizon of 6, oracle CEM succeeds once.
2. Horizon 6 success / progress: scripted replay 1.00 / 1.00; MSE 0.400 / 0.614 [0.520, 0.688]; VICReg 0.425 / 0.459 [0.280, 0.615]; oracle 0.062 / 0.594 [0.545, 0.644]; no-action 0.062 / −0.705; RSSM 0.138 / −2.165; random 0.062. Paired progress, VICReg action minus no-action, 1.16 [0.72, 1.73]. MSE minus oracle 0.020 [−0.098, 0.099].
3. No-action, random, mean action, heuristic, scripted replay, and oracle CEM.
4. 16 goals, 4 tasks, 6 executed steps, population 24, 3 iterations. Goal-resampled intervals, 4,000 draws.
5. Five training seeds. Per-seed VICReg success spans 0.375–0.562; MSE 0.250–0.562. No-action trajectories collapse to one path because every candidate receives the same cost.
6. **Confirmed** inside v2’s validation goals. Development oracle success was 0/13 scored. This is not a test-set result.
7. It is the strongest evidence that the action channel changes a physical plan, and it is also evidence that horizon 6 is a hard search problem for the real simulator.
8. Sixteen goals. Final seeds not run. RSSM’s negative progress is about this image-goal interface. Success rates near 40% are easy to quote without the oracle’s 6%.
9. `docs/PLANNING_BENCHMARK_V2_LEARNED.md`; `experiments/runs/planning_benchmark_v2/learned_validation/`.
10. **Not in the manuscript.** Not in public `fe31120`.

### 16. The particle models’ one-step direction depends on the velocity channels

1. Zeroing velocity in the training raster collapses one-step cosine and inflates normalized vector error by about two orders of magnitude. Appearance RGB changes under the same fork and was not given to these models.
2. Pooled seeds 42–43, four episodes. H1 cosine, matched raster: VICReg 0.759, MSE 0.861. Velocity removed: −0.036 and −0.063. Normalized error about 0.56 and 0.26 versus about 50 and 45. At H10, MSE remains at 0.298 and VICReg at −0.016. Pixel-change fractions at H1: matched 0.191, velocity-ablated 0.095, appearance RGB 0.077.
3. The matched training raster on the same four episodes.
4. Four particle episodes, two horizons. Six arm episodes reported separately: arm MSE H1 cosine 0.751, RSSM 0.689, VICReg 0.071, on camera RGB those arm models were trained on.
5. Two, pooled. The memo says this \(n\) cannot support an interval that would transfer to the test split.
6. **Exploratory.**
7. It identifies the observation the particle result actually used.
8. Ablated inputs are off the training distribution. No appearance-RGB model was trained.
9. `docs/RGB_ACTION_EFFECT_PILOT.md`; `experiments/runs/rgb_action_effect_pilot_v1/summary.json`.
10. **Not in the manuscript.**

### 17. Raising one-step counterfactual cosine did not reduce planning regret

1. Direction and magnitude auxiliaries, weights selected on a 16-episode horizon-1 screen, improve one-step confirmation metrics and fail the regret rule on both seeds.
2. Confirmation H1, direction versus base: cosine 0.977 and 0.978 versus 0.360 and 0.220. Paired gains +0.618 [0.564, 0.670] and +0.758 [0.745, 0.771]. Planning regret reduction versus base is positive on seed 42 with intervals that touch or cross zero, and negative on seed 43 for every arm (both: −0.043 [−0.082, −0.014]). Success counts are a few goals out of 16. Base success is 0/16.
3. The 8-epoch VICReg base on the same goals.
4. Confirmation: 16 episodes of a fresh dump seed. Planning: 16 v2 goals.
5. Two. Weights chosen at horizon 1 before confirmation.
6. **Negative.** The cosine gain is **sweep-selected** at horizon 1 and then replicated on the confirmation episodes; the planning conclusion is the predeclared one.
7. It separates a better intervention cosine from a better controller, on this short training budget.
8. Eight epochs, not 200. The base planner is the undertrained VICReg, whose progress matches the loss-ablation’s full VICReg arm (−2.244 and −0.310). A 200-epoch alignment run might differ. It was not run, and the memo says a longer run is not warranted by the control outcome.
9. `docs/ACTION_ALIGNMENT_CONTROL_V1.md`; `experiments/runs/action_alignment_control_v1/decision.json`.
10. **Not in the manuscript.**

### 18. An 8-epoch factorial does not recreate the published cosine-and-ratio pair

1. Weighted invariance alone stays aligned. Adding the variance hinge lowers cosine and pushes the ratio well above one. Covariance alone shrinks the ratio to about 0.2 without lowering cosine. Full VICReg at epoch 8 has a low cosine and a ratio that is still far from one, especially on seed 43 (0.658 / 16.2).
2. Open-loop H10, 16 validation episodes: A 0.912/1.20 and 0.807/0.96; B 0.628/2.77 and 0.662/7.83; C 0.952/0.26 and 0.931/0.23; D 0.413/2.01 and 0.658/16.2; E 0.725/0.75 and 0.517/0.46.
3. The 200-epoch checkpoints on the same 16 episodes, which do show cosine about 0.37 and ratio about 1.27 for VICReg, and cosine about 0.85 and ratio about 0.97 for MSE.
4. 16 episodes, plus a confirmation dump seed where D remains miscalibrated and A stays near ratio 1.
5. Two.
6. **Exploratory** and **negative** relative to the question “which term produces the paper’s result.”
7. It is a useful negative: the published signature is not an early-training triviality, and the variance hinge is the term that first breaks cosine while it is still binding.
8. Not the original schedule. Planning numbers in that memo are about undertrained checkpoints (full VICReg success 0).
9. `docs/LOSS_ABLATION_V1.md`; `experiments/runs/loss_ablation_v1/`.
10. **Not in the manuscript.**

### 19. Directional features do not predict which planning episode fails

1. Adding log-ratio distance, orthogonal energy, and parallel gain to a regression of physical regret lowers holdout \(R^2\).
2. Baseline \(R^2\) 0.272, full 0.240, incremental −0.032, interval [−0.079, 0.037]. A family-only predictor already has holdout \(R^2\) 0.271. Holdout mean regret 0.0194 (VICReg) and 0.0012 (MSE).
3. Validation loss, cosine, normalized vector error, and effect RMSE.
4. 240 rows, 120 fit and 120 holdout, 12 episodes each. Sequence library, horizon 10.
5. Five checkpoints × two families.
6. **Negative**, predeclared incremental-\(R^2\) bar of 0.05.
7. It blocks a claim that the decomposition is a planning diagnostic beyond the family gap.
8. Twelve holdout episodes. Linear models. The fit block already spans orthogonal energy at \(R^2\) 0.974.
9. Sibling `experiments/ACTION_DECISION_PREDICTION.md`.
10. **Not in the manuscript.**

### 20. Effective rank shows the legacy latent spaces are concentrated

1. Single-horizon participation ratios are a few dimensions out of 128, and a pooled-over-horizon rank looks healthier than any one horizon.
2. VICReg seed 43 target rank at H1 is 2.11; predicted rank 2.44. MSE seed 42 predicted rank at H1 is 4.30. Pooled predicted rank for VICReg seed 42 is 12.27 versus 5.97 at H1.
3. The ambient dimension, 128.
4. Legacy episodes 1800–1999.
5. The checkpoint table covers VICReg seeds 42–45 and MSE seeds 42–43.
6. **Confirmed** measurement.
7. It is the reason the 8.36× MSE gap cannot be read as “MSE models physics 8 times better.”
8. Rank is a statistic of the learned coordinates, not a physical dimension count.
9. `paper/revised/data/phase2/final_checkpoint_results.csv`.
10. In the manuscript.

---

## 10. Individual contributions

The manuscript title page names **Arjun Subramanian** as the sole author, with a CSAIL / MIT affiliation. Git history attributes all **193** commits to **`ELAbundio`**. The repository contains no second author, no contributor list, and no file that maps that git identity onto the manuscript name. This audit does not establish any coauthor. It also does not independently prove that the git identity and the manuscript author are the same person; that inference is outside the files. What follows is the work the repository documents as a single-author project.

| Kind of work | What the files support |
| --- | --- |
| Mathematical definitions | The fork cosine, the norm ratio, the undefined-cosine rule, parallel gain as cosine times ratio, and the legacy squared-response ratio. VICReg, EMA, RSSM KL, and CEM are implemented from known methods; the file headers cite Bardes et al., Hafner et al., and the MPM papers. The local VICReg is a one-target variant, and the campaign text says so. |
| Evaluation methodology | Four-level forks, excitation as a factor, matched goal information, sealed one-time arm test, v2 physical-index correction, predeclared gates that were allowed to fail. |
| Architecture | `ACJEPA`, the action-fusion options, the no-action switch, the compact RSSM, the causal latent transformer, the observation U-Net, inverse dynamics, and the alignment loss. Headline science uses concat fusion, VICReg or MSE, the no-action control, and the RSSM. |
| Simulators | NumPy MLS-MPM dump generator and a MuJoCo arm with restorable state. Box-push code exists without a completed campaign dump in `outputs/`. |
| Datasets | 2,000 + 1,800 particle episodes and 720 arm episodes, with stiffness and geometry labels, plus the small arm pilot. |
| Experimental implementation | Training, the confirmatory queue, the revision builder, and the later ablation and planning runners. Tests under `tests/` lock split rules, fork invariants, and metric identities. |
| Scientific results | Sections 5–9. The failures are part of the contribution: arm boundary, failed combined goal-equivalence gate, failed alignment-to-control transfer, failed incremental prediction of regret. |
| Manuscripts | `paper/main.tex` and the legacy and submitted drafts. `paper/check_claims.py` checks saved headline numbers against the prose. |

No commit in this history is attributed to anyone other than `ELAbundio`. External libraries (PyTorch, MuJoCo, a frozen ImageNet ResNet-18) are dependencies, not coauthors.

---

## 11. Text for university applications

### Technical summary (500 words)

This project asks when a small action-conditioned world model has actually used its action. The model is a vision transformer with 874,000 trainable parameters. It encodes a 64×64 frame to a 128-dimensional latent and predicts the next latent from that vector and an action. The target is an exponential-moving-average copy of the encoder. One objective is mean squared error. The other is a one-target VICReg loss: invariance, a variance hinge, and a covariance penalty, with weights 25, 25, and 1. V-JEPA 2 appears as a citation, because latent predictions are used as costs for choosing actions. The saved results contain no large video model and no comparison against V-JEPA 2.

The data are simulated. A 2D MLS-MPM neo-Hookean solver produced 2,000 weak-excitation episodes and 1,800 high-excitation episodes, 16 frames each, 1,024 particles, at Young's moduli 18, 70, and 220, with disk and bar shapes. The stored image is a density-and-velocity raster. A MuJoCo planar arm contributes 720 episodes of 64×64 camera images. Headline training is 200 epochs at batch 128 on an Apple GPU. Twenty high-excitation runs, five seeds and four families, took 50.5 hours. In total, logged histories here sum to about 117 hours.

The evaluation restores one simulator state and applies two actions. It records particle motion, the raster, the target-encoder displacement, and the predictor displacement. Cosine is undefined when a displacement is essentially zero. On the weak dump, 1,246 of 3,000 one-step pairs (41.5%) differ in the particles and match as uint8 images. On 579 pairs where the raster changes, the predictor's squared response is 0.0051 and 0.0217 of the target across two seeds. A matched random kick to the latent moves the predictor 189.5× and 53.2× more.

Raising the force changes the failure. Across five seeds and 180 held-out episodes, open-loop VICReg cosine falls from 0.618 at one step to 0.308 at ten, while the response-length ratio moves from 0.914 to 1.138. MSE stays at cosine 0.810. A predictor given no action does not move, so its cosine stays undefined. Showing VICReg the true intermediate frames brings ten-step cosine back to 0.936. On the arm, VICReg cosine stays near 0.02–0.04 and the response ratio is about 50. An RSSM looks well aligned; zeroing the action inside its target drops one-step cosine into roughly 0.15–0.35.

Work outside the workshop paper mostly limits the claim. An object crop removes an 8–13 cm penalty that full-image costs assign to an irrelevant arm pose, and the study's combined gate fails. An eight-epoch alignment loss raises one-step cosine and leaves planning regret unimproved under the predeclared rule. Extra directional features do not predict which episode a planner misses. Zeroing the velocity channels collapses one-step direction. On a closed-loop search with 16 goals, action-conditioned models beat a no-action control, and a search that uses the true simulator succeeds on 1 of 16 goals at the frozen horizon. The result I would defend is the measurement. Response size can hide directional error, inside one regime, with an arm boundary and a zero-action null.

### Accessible summary (250 words)

I studied a simple kind of imagination for physical systems. A neural network looks at a small picture of a simulated material, or of a simple robot arm, and predicts the next internal summary of that picture after an action. The predictor has under a million trained parameters. The pictures come from a particle simulator, 3,800 episodes across two force settings, and from 720 episodes of a planar arm.

The test rewinds the simulator to one exact state, tries two actions, and follows the difference through the particles, the pixels, the network's target, and the network's answer. On the gentler simulation, 41.5% of one comparison set moves the particles and leaves the saved image unchanged. On the stronger simulation, one training objective keeps the answer about the right length while directional agreement falls from 0.62 to 0.31 over ten steps, across five runs and 180 new episodes. A second objective keeps the direction. A copy of the network that never sees the action predicts a change of zero. The arm produces a large response whose direction stays near zero.

Choosing the recorded action from a short list can look excellent for the mean-squared-error model. A harder closed-loop search is stricter. The true physics, searched the same way, clears the success bar on one of sixteen goals. A model can look responsive and still point the wrong way. The experiments locate that failure. I would quote the diagnostic ahead of the planning percentage. The arm boundary belongs in the same account.

### Honors-application paragraph (100 words)

I built a small action-conditioned world model and a test that follows one action through a simulator, its pixels, and the model's prediction. On 3,800 episodes and a 720-episode robot-arm set, I trained compact predictors. Across five seeds and 180 held-out episodes, one objective keeps the right response size while its direction falls from 0.62 to 0.31. Another objective keeps the direction. The arm does not copy the failure. On a gentler simulation, 41.5% of one comparison set changes the particles and leaves the image identical. The work measures when a world model's answer is only apparently about the action.

### Novelty paragraph (50 words)

I isolated a failure mode in action-conditioned prediction: an answer can keep the right magnitude while its direction collapses. Replaying two actions from one simulator state makes that split measurable, and a robot-arm experiment shows where it stops. The novelty is the measurement. Five training seeds agree on this simulator.

### Résumé bullets

1. Built an action-conditioned latent world model (874k trainable parameters) and trained 20 high-excitation runs for 200 epochs on a 1,800-episode MLS-MPM dataset, using an Apple GPU for 50.5 logged hours.
2. Designed a simulator-state fork audit that scores one action change in particle space, raster space, target embeddings, and predictor outputs, with cosine left undefined on a null response.
3. Showed, on 180 held-out episodes and five seeds, that open-loop VICReg directional cosine falls from 0.618 to 0.308 while the response-norm ratio stays near 1 (0.914 to 1.138); MSE cosine remains 0.810.
4. Established a negative transfer bound on a sealed 120-episode MuJoCo arm test: five-seed VICReg cosine stays near 0.02–0.04 and the response ratio is about 50, so the particle pattern does not copy.
5. Quantified an observation bottleneck on a weak-excitation dump: 1,246 of 3,000 one-step pairs (41.5%) differ physically and match exactly as uint8 rasters.
6. Corrected a planning comparison by denying the RSSM privileged goal actions; image-only top-1 on 24 episodes fell to 20%, while MSE selected the generating action on 99.2% of an eight-action library.
7. Reported a predeclared failure of goal-image costs: task-irrelevant arm pose adds about 8–13 cm of object regret for learned and pixel costs, and an object crop removes it; the study’s combined success gate failed.
8. Ran a no-go alignment study: auxiliary losses raised one-step counterfactual cosine by about +0.62 and +0.76 and did not reduce physical planning regret on both seeds.
9. Showed that one-step directional agreement on the particle raster collapses when velocity channels are removed (cosine from about 0.76–0.86 to about 0), on a four-episode pilot.
10. Wrote a NeurIPS 2026 workshop manuscript that separates visibility, magnitude, and direction, and that keeps the arm boundary and the metric caveats in the main text.

### Five discoveries that can anchor an essay

1. **The right-sized wrong answer.** On the strong particle simulation, the network’s prediction stays about as large as it should and points the wrong way more and more as it imagines further ahead. Five separate training runs agree. Being “responsive” and being “right” come apart.
2. **The motion the picture deletes.** In the gentler simulation, more than two fifths of the action comparisons change the particles and leave the saved image byte-for-byte identical. A model cannot be blamed for missing a difference its eyes were never given.
3. **The control that answers with silence.** A copy of the network that is not allowed to see the action predicts a change of zero. The honest score is “undefined,” not a low grade. That null is what makes the other numbers interpretable.
4. **The arm that would not play along.** The same training recipe on a simple robot arm produces a huge response and almost no directional agreement. The particle story was real, and it was not a law. Writing the boundary down is the scientific part.
5. **The crop that tells the truth.** When the goal is “move the object,” pictures that differ only in the arm’s pose make every full-image cost pick a worse action, by about 8–13 cm, including a frozen ImageNet network that was never trained on this lab. Looking only at the object removes the penalty. The study’s stricter test still failed, which is the sentence an essay should not drop.

### Claims to avoid

These are easy to say and not supported, or supported only inside a caveat the files insist on.

- “I built a V-JEPA-style foundation model” or any comparison in which this system beats V-JEPA 2. No such evaluation exists. The headline model has 874k trainable parameters.
- “The model understands continuum mechanics” or “learns neo-Hookean materials.” The predictor never sees the constitutive law. Stiffness probes on the raster sit at the 33.5% majority rate.
- “41.5% of actions are invisible” as a general fact. That rate is 1,246 of 3,000 one-step pairs on the weak legacy validation set.
- “The predictor is 190× less sensitive to actions than to state” as a mechanism that was isolated. The current manuscript says the isotropic perturbation can leave the data manifold. The figure is two legacy seeds.
- “MSE is 8.36× more accurate at physics.” The 8.36× gap is ten-step latent MSE for two legacy seeds in independently trained coordinates. Effective rank is a few dimensions out of 128.
- “99% planning success” without saying it is top-1 selection of the generating action from eight candidates on 24 validation episodes.
- “The model succeeds at closed-loop control.” On the unpublished v2 benchmark, horizon-6 success is about 40% for the action-conditioned models, and the true-dynamics search succeeds on 1 of 16 goals. Legacy closed-loop success was 0%.
- “RSSM is the most accurate world model” from its 0.92 cosine. Zeroing the action inside the target drops one-step cosine to roughly 0.15–0.35.
- “A new alignment loss fixes action sensitivity.” It raises one-step cosine on an 8-epoch run and fails the planning-regret gate.
- “Goal equivalence is a positive method result.” The object effect replicates; `positive_pilot_confirmed` is false.
- “The project is CVPR-ready.” The 16 October reassessment and the goal-equivalence report both say it is not.
- “Five-seed stiffness non-identifiability.” The probes do not prove absence of information.
- Cluster-scale compute. The logged device is Apple MPS, about 50 hours for the main grid.
- Unpublished v2, alignment, loss-ablation, and RGB numbers as part of the NeurIPS workshop paper. `docs/CLAIM_MAP.md` excludes them, and they are not in public commit `fe31120`.
- The stale confirmatory matrix as a census of what finished. It still marks high-excitation seeds 44–46 as not run; `outputs/mpm_high_runs/` contains those 200-epoch histories.

---

## 12. Source index for the headline arithmetic

| Claim | Value used here | File |
| --- | --- | --- |
| High-excitation test, VICReg H1 / H10 | cosine 0.61842 / 0.30794; ratio 0.91394 / 1.13799 | `experiments/runs/canonical_counterfactual/headline.json`, regime `mpm_high_test`, `vicreg_action`, `open_loop` |
| Same, MSE and RSSM | MSE H10 cosine 0.81023; RSSM H10 cosine 0.91403 | Same file |
| Paper rounding | 0.618, 0.308, 0.914, 1.138 | `paper/main.tex` abstract; `experiments/runs/canonical_counterfactual/summary.md` |
| Identical rasters | 1,246 / 3,000 = 41.53% | `paper/main.tex`; `paper/CLAIMS.md` |
| 579 and 189.5× / 53.2× | As printed in the revised main text | `paper/main.tex` |
| 8.36× | (1.21103 + 1.10064) / (0.14783 + 0.12866) = 8.36 | `paper/revised/data/phase2/final_checkpoint_results.csv` |
| Trainable parameter count | 874,368 | Instantiated `ACJEPA` from `configs/experiments/mpm_high_jepa_v1.yaml` during this audit |
| High-excitation wall time | 50.48 h, 20 histories | `outputs/mpm_high_runs/*/history.json` |
| Episode counts | 2,000; 1,800; 720; 32 | Each `outputs/*/metadata.json` |

Aggregation rule, so a quoted median is not a cherry-picked episode: median across seeds, of median across episodes, of median across branch times, omitting undefined cosines (`experiments/runs/canonical_counterfactual/summary.md`).
