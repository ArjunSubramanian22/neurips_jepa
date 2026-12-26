# Public benchmark: scoping (desk work only; nothing installed or downloaded)

Written 26 December 2026. Goal (user): test, on an established benchmark, whether more training environments cause collapse and whether block batching prevents it.

## 1. Facts checked (sources at the end)

This Mac: Apple Silicon (arm64), Python 3.13.2. Already present in the stage-5 environment: `mujoco` 3.3.7, `dm_control` 1.0.34 (on the env's PYTHONPATH), Pillow, torch 2.12.1 with MPS. DMC Reacher has already been rendered here (`MUJOCO_GL=glfw`; the 512-goal Reacher confirmation replayed all 1,024 episodes). Free disk 247 GB.

| | **Procgen** (OpenAI, 2020) | **Distracting Control Suite** (DCS; Stone et al., 2021) | **DMC-VB** (Ortiz et al., NeurIPS 2024 D&B) |
|---|---|---|---|
| Runs on this Mac? | **Not natively.** Latest `procgen` 0.10.7 (Jan 2022) ships only x86-64 wheels for cp37–cp310; no arm64, no cp311+. It pins `numpy<2.0`, for which there is no Python 3.13 wheel. Options: a separate Python 3.10 build from source (CMake + Qt 5; Qt not installed), or x86 Python 3.10 under Rosetta for data generation only. The `procgen-gym` port (Python ≥ 3.13) says "macOS: Not supported". | **Yes.** dm_control + MuJoCo already work here. DCS is pure Python on top. Its `background.py` imports TensorFlow (for `tf.io.gfile` only); TF is not installed. | Data are offline (no simulator needed for training), but see size. |
| Licence | MIT | Code Apache-2.0. DAVIS 2017 images: terms **not stated** on the DAVIS download page; must be checked before download. | Code Apache-2.0; data CC-BY 4.0 |
| Download | 30 MB wheel (x86) + a Python 3.10 toolchain if built | `distracting-control` 0.1.1rc3 wheel **0.03 MB** + **DAVIS-2017-trainval-480p.zip, 832,766,765 bytes (833 MB)** (Content-Length from the ETH server, headers only) | ~950 GB–1.6 TB full (README is inconsistent); locomotion alone up to ~260 GB |
| Fixed within an episode | Level seed: layout, background image, asset theme (per level) | Static mode: one DAVIS frame chosen at reset, held for the episode; camera pose and colours sampled at reset and held (static mode sets all step noise to 0) | Distractor setting per subset; not ours to vary |
| Diversity axis | `num_levels` (standard train-level count) | Number of background videos (0–60; presets easy 4, medium 8, hard 60); with static frames, a bank of K (video, frame) pairs | Fixed by the dataset (none / static / dynamic) |
| State labels for probes | None documented beyond pixels and info keys; gym3 `get_state` returns serialised C++ bytes (parsing is game-specific) | Full MuJoCo physics state (joint angles, velocities, target position) | Ground-truth states included |
| Planning / control test | Possible (e.g. Maze to the goal) but discrete 15-way actions; our CEM planner is continuous. New code. | **Reacher planning is native to LeWM** (one of its four planning tasks), and we already have Reacher goal and success code | Navigation / hidden-goal tasks; no simulator in the loop for planning |
| Hours (setup + 6-h test) | 2–4 h setup risk (build or Rosetta), state parsing ~2 h, then the test | ~1 h setup (shim + bank + data build), then the test | Download alone is days on a home link; out of scope |

**Rejected:** DMC-VB (size; cannot vary the number of environments). Procgen is the more natural "training levels" axis but is not runnable on this Mac without a second Python toolchain and a source build, has no clean state labels, and needs a discrete planner. If the user wants Procgen anyway, the cheapest path is x86 Python 3.10 under Rosetta for data generation only (training stays in our arm64 env); not costed beyond the estimate above.

## 2. Has anyone shown this effect there? (searched 26 December 2026; not exhaustive)

No paper found that reports a JEPA or self-supervised world model collapsing to environment identity as the number of Procgen levels or DCS backgrounds grows, or batch composition as a cause or remedy. Closest:
- Anand et al. 2021 (arXiv 2111.01587): MuZero on Procgen; self-supervision helps more with ≥ 100 levels than with 10. Performance, not collapse; the opposite direction.
- Stone et al. 2021 (arXiv 2101.02722): more background videos make DCS harder for RL agents (performance drop), not attributed to collapse.
- Nikulin et al. 2025 (arXiv 2502.00379): latent action models encode background distractors. Not a world-model collapse result.
- **SADL (arXiv 2611.21596, Nov 2026): collapse in LeWM and INTACT through a batch-normalised projector; fix is a one-sided encoder constraint.** Our M1 projector has BatchNorm1d, so this is a must-cite and must-discuss related paper. It does not vary the number of environments or batch composition (per its abstract and a summary of its appendix; to be read in full before citing).
- H-JEPA App. L (already credited for the mechanism and qualitative scene-count dependence).

## 3. Recommendation: DCS Reacher, static backgrounds

It runs here today, has exact state labels, keeps the context fixed within an episode exactly as our E3b backgrounds do, and Reacher planning is LeWM's own task. The diversity axis (number of backgrounds) is a standard DCS knob; we only make it finer (a fixed bank of K frames instead of the 4/8/60-video presets), which must be disclosed.

**Exact packages and data (approval needed before any of it):**
1. `distracting-control==0.1.1rc3` wheel from PyPI, 0.03 MB, Apache-2.0. Read before use. Install with `--no-deps` (its `gym` dependency is not used by the five source files; `dm_control` is already present). Because `background.py` imports TensorFlow only for `tf.io.gfile`, we would **not** install TensorFlow: we reimplement that one helper with `os.listdir`/`open`, disclose it, and check it against the original source (same rule as item 6).
2. `DAVIS-2017-trainval-480p.zip`, 833 MB, from data.vision.ee.ethz.ch (the URL on the DAVIS page). Into its own new directory; read with `python -I`; JPEG frames only. **Licence/terms to be confirmed first.**
3. Nothing else. Cost: $0. Disk: ~1.7 GB with the unzipped copy, plus ~4 GB for the rendered pools.

Two known gaps in DCS to handle in our wrapper (both disclosed): `color.py` ignores its seed (we switch colour and camera distraction off, so this does not matter for the test), and the background RNG is unseeded unless a seed is passed (we pass one per episode from the bank).

## 4. Draft go/no-go test (≤ 6 h wall clock; to be frozen and committed before any run)

**Setup.** DCS Reacher (`reacher-easy`), static background only (camera and colour distraction off), ground plane alpha 0 (DCS's Reacher default), 64 × 64 render, random actions with action repeat 2, episodes of 100 steps. Training backgrounds come from the 60 DAVIS training videos; the 30 validation videos are reserved and not used in this test.
- **Few:** K = 4 backgrounds (4 frames, one from each of 4 videos).
- **Many:** K = 1,024 (video, frame) pairs from the 60 training videos.
- Pools: 2,048 episodes per K, the same episode count for both, so data volume is equal.

**Model and loss.** Primary: our M1 encoder, predictor and SIGReg loss (λ = 0.09, batch 128, the item-3 recipe), changing only the sampler, so it is directly comparable with E3b. The official LeWM model and loss come second, run only if the item-6 code has passed its own smoke test by then. It would be configured at 64 px (patch 8) and run on the same three cells for seed 0 only. If it is not ready, it is labelled "not run".

**Cells (seeds 0 and 1):**
| Cell | Backgrounds | Batch |
|---|---|---|
| R4 | K = 4 | random |
| R1024 | K = 1,024 | random (EPL ≈ 1.07) |
| B1024G32 | K = 1,024 | block, 32 backgrounds × 4 episodes (EPL 4) |

**Metrics.** These are item 3's classes and thresholds, unchanged, measured at 5,000 steps:
- within-background variance share;
- R²min of a pooled linear probe on held-out episodes.

The probe targets are sin and cos of both joint angles, plus fingertip x and y.
- Collapsed: share < 0.05.
- Healthy: share ≥ 0.30 and R²min ≥ 0.80.
- Partial: otherwise.

**Predictions (to be committed before any run):**
1. R4 is healthy in both seeds.
2. R1024 is collapsed in both seeds.
3. B1024G32 is healthy in both seeds.

**Go** means all three hold in both seeds (6/6 runs). Only then would the full benchmark experiment be proposed, and it needs a separate approval: a K sweep, 3 seeds, Reacher planning, and the official-model replication.

**Stop rules:**
- **S0, setup:** if the background is not constant within an episode (frame hash check), or rendering is slower than 500 frames/s, stop. No training.
- **S1, seed 0 first:**
  - If R4 is not healthy, stop. The benchmark and model are not a valid testbed at this budget. Report it; no claim either way.
  - If R1024 is not collapsed (partial or healthy), stop after seed 1 of R1024 alone. Report the result as a null on "more environments cause collapse" on this benchmark. No tuning to rescue it.
- **S2:** if R1024 collapses but B1024G32 is not healthy in either seed, report it as a failure of the block claim on this benchmark.
- **Hard stop:** 6 h after the first job starts. Anything unfinished is labelled "not run".
- **No-go** on any rule above. A failure is reported in the paper, not dropped.

**Hours:**
| Step | Estimate |
|---|---|
| Shim and bank code + smoke test | ~1 h desk + 10 min as a queue job |
| Pool builds | 2 × ~15 min (one slot each) |
| 6 M1 runs at 5,000 steps (item 3 runs measured ~0.6 h each with 3 slots) | ≈ 3.6 job-hours ≈ 1.3 h wall |
| Official LeWM model, seed 0 × 3 cells, if ready | ≈ 3–4.5 job-hours ≈ 1.5 h wall (not yet measured; ViT at 64 px is slower than M1) |
| **Total** | **≈ 3.5–4.5 h wall**, inside the 6-h cap with ~1.5 h margin for the RAM guard |

## Sources
- Procgen on PyPI (https://pypi.org/project/procgen/), procgen-gym (https://pypi.org/project/procgen-gym/), procgen2 (https://pypi.org/project/procgen2/), repo (https://github.com/openai/procgen)
- distracting-control on PyPI (JSON API), source (https://github.com/google-research/google-research/tree/master/distracting_control)
- DAVIS 2017 download page (https://davischallenge.org/davis2017/code.html); archive size from the HTTP Content-Length header
- DCS paper (https://arxiv.org/abs/2101.02722); DMC-VB (https://arxiv.org/abs/2409.18330, https://github.com/google-deepmind/dmc_vision_benchmark)
- Anand et al. (https://arxiv.org/abs/2111.01587); Nikulin et al. (https://arxiv.org/abs/2502.00379); SADL (https://arxiv.org/abs/2611.21596); LeWM (https://arxiv.org/abs/2603.19312)
