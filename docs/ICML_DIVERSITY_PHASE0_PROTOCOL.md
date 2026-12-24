# Phase 0 protocol: environments, models and feasibility (G0)

Branch `icml27/diversity`. Code is in `icml27/diversity/`, outputs are in `reports/icml27/diversity/phase0/`, and datasets and checkpoints are in `/Users/Arjun/icml27_durable/` (untracked). Phase 0 is development work. No sealed test unit is generated or opened here.

## Seed ranges

| Use | Seeds |
|---|---|
| Native LeWM row draw (TwoRoom release data) | 300000 |
| DINO-WM Wall reproduction episodes | 303000–303095 (smoke 302990–302991) |
| Development layouts, all environments | 309000–309999 and 319900–319999, 339000–339999 |
| E1 layout pool | 310000– ; E1 nominal data 311000; E1 home goals 312000 |
| E2 layout pool | 320000– ; E2 nominal data 321000; E2 home goals 322000 |
| E3 shape pool | 340000– ; E3 nominal data 341000; E3 home goals 342000 |

Seeds 333333 and 390120 already appear in earlier experiments and are excluded. Every layout, shape and seed used in Phase 0 counts as development data.

## Environments

**E1, procedural TwoRoom.** This is a reimplementation of the stable_worldmodel TwoRoom geometry and collision rule with a variable wall:
- Axis horizontal or vertical; center 84–140 in steps of 4; thickness 8–20 in steps of 2.
- 1–2 doors with half-size 9–20 and gaps of at least 12.

Rendering is at 224 px, area-averaged to 64. Agreement with stable_worldmodel at wall center 112 was checked over 4,000 transitions: position differences were at most 1.2e-4, and image differences at most 0.12/255. Episodes are 100 steps of a noisy door-seeking expert with noise 0.9. Success is within 16 px within 100 steps. Home goals are stratified by geodesic length in three bins: 40–120, 120–200 and ≥200 px.

**E2, PointMaze.** The MJCF is D4RL `point_maze`, rebuilt for the installed mujoco 3.3.7. Layouts follow PLDM: 4×4 interior, 8–12 open cells (50–75%), all connected. Observations are a 64-px top-down camera. One environment step is one D4RL step (5 MuJoCo substeps of 0.01 s). Changed during development on 23 December: the first version used 20 substeps, PLDM's action repeat, but then a 5-step action block crossed the maze in four blocks. Data come from uniform random actions with random starts and initial speeds of up to 5. Success is within 0.5 cell within 50 steps. Goals are cell centers with ±0.25 jitter, start and goal at least three cells apart (PLDM), stratified by BFS distance in bins 3–4, 5–6 and 7+.

**E3, polyomino Push-T.** This is a fresh pymunk implementation, not copied from the CC BY-NC jepa-wms code:
- 512-px arena; kinematic pusher disk of radius 15 driven by a PD controller (kp 100, kv 20) at 100 Hz with 10 Hz control.
- Actions are relative pusher targets scaled by 30 px.
- The block is a uniform union of 24-px squares; the shapes are free polyominoes of 4–8 cells.

Success is position within 20 px and symmetry-aware angle within 20°, within 50 steps. Goals are the state after 25 scripted-policy steps, stratified by initial pose error in bins 1.5–3, 3–5 and ≥5. The nominal shape is the T pentomino.

## Model M1

The model is a 64-px LeWM-style JEPA:
- Encoder: conv (4 stride-2 convs, GroupNorm, 1.48M parameters) or ViT (patch 8, depth 6).
- Projector and pred_proj: BatchNorm MLPs with hidden size 512.
- Predictor: AdaLN, depth 4, 4 heads of 48.
- Context: history 3, frameskip 5, 10-dim action blocks.
- Loss: next-latent MSE plus 0.09 × SIGReg (17 knots, 1024 projections).
- Training: AdamW at lr 3e-4 with 500 warmup steps and cosine decay, batch 128, 20,000 steps on MPS.
- Validation: 5% of episodes are held out. The collapse guard trips if latent std falls below 1e-3.

**Planner.** CEM with 300 samples, 30 iterations and 30 elites, horizon 5, unit initial std in normalized action space, executing 1 block before replanning. The cost is terminal latent L2 (LeWM).

## G0 criteria

| Check | Criterion |
|---|---|
| Tests and offline replay | `pytest` passes; `python3.13 -m icml27.verify_results` exits 0 |
| Native LeWM TwoRoom | ≥200 fresh goals, rate consistent with the published 87% |
| M1 single layout | ≥70% on E1 and E2, ≥50% on E3, on unseen start–goal pairs in the training unit |
| Privileged ceiling | ≥90% with true dynamics and the true geodesic or pose cost |
| PLDM | Reproduce, or document why that is impossible |
| DINO-WM | Evaluation reproduction with the released Wall checkpoint and config |
| Resources | Throughput, peak memory and wall clock measured for every job type |
