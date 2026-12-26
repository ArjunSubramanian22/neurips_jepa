# Public-benchmark go/no-go: DCS Reacher with static backgrounds (FROZEN before any training)

**Status.** Frozen 26 December 2026. Approved by the user the same day, with five design fixes, all applied below. Predictions: `reports/icml27/diversity/dcs/predictions.json`. Code: `icml27/diversity/dcs_env.py`, `icml27/diversity/dcs_gonogo.py`. Scoping: `docs/ICML_DIVERSITY_BENCHMARK_SCOPING.md`.

**Question.** On an established benchmark, does training on more environments (backgrounds) make a SIGReg JEPA world model lose within-context state information, and do block batches prevent that loss?

## Data and software (downloaded 26 December 2026, user approval)

| File | Source | SHA-256 | Size |
|---|---|---|---|
| `distracting_control-0.1.1rc3-py3-none-any.whl` | PyPI | `aa63c7eb767191c44016aacd41d1d7a7bf4b3ec91d21428192dda630d0bd9145` (matches PyPI's digest) | 30,543 B |
| `DAVIS-2017-trainval-480p.zip` | data.vision.ee.ethz.ch (link on davischallenge.org) | `e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492` | 832,766,765 B |

**The DCS wheel is a third-party repackage** (Ge Yang, `geyang/distracting_control`; licence field "UNKNOWN"). Its core files carry the Google Research Apache-2.0 header.
- **Modifications the repackager already made** (per its own comments): `tf.io.gfile` is replaced by `os.listdir`, and `tf.image.resize` by cv2 bilinear resizing.
- **Install:** with `--no-deps` into its own directory.
- **How we load it:** its package `__init__` imports gym, which is not installed. We load `background.py` (and `mixins.py`) through a stub package object, so the `__init__` never runs and both files run unmodified.
- **Per-episode frame choice:** the wrapper draws its choices from a random state. We give it a scripted random state that returns our bank's (video, frame), so the official code path textures and uploads exactly that frame. This is disclosed.
- **Not used:** camera and colour distraction.

**DAVIS terms.** The website states none. The archive's README gives CC BY-NC 4.0 for the DAVIS-owned sequences; its Credits line says CC BY 4.0, which is inconsistent. For the 46 videos listed in `SOURCES.md` (YouTube, Pexels and others), the README refers to each source's own terms.
- Use is local and non-commercial.
- **No DAVIS frame, or any frame rendered from one, is committed, redistributed or shown in the paper** until the terms are clear (user rule).
- Rendered bank frames stay in `/Users/Arjun/icml27_durable/dcs_local/`, outside the repository.

## Environment

- **Task:** dm_control `reacher-easy` with the official DCS static background (`dynamic=False`, `video_alpha=1.0`, `ground_plane_alpha=0.0`).
- **Episodes:** 100 data steps each. Actions are i.i.d. uniform in [−1, 1]², each held for 2 control steps. The initial pose and target come from the dm_control task's random state, seeded per episode.
- **Render:** 64 × 64, camera 0.
- **State:** shoulder angle, wrist angle, their velocities, fingertip (x, y) and target (x, y).
- **The background is constant within an episode by construction.** The sky texture is also checked byte-for-byte at the end of every episode (S0).

**Backgrounds, with the 60-video limit disclosed.**
- All frames come from the 60 DCS training videos, in the official list order. The 30 validation videos are not used.
- **K = 1,024:** frames evenly spaced within each video. Each video gives floor(1024/60) = 17 frames, and the first 4 videos give 18. The indices are round(linspace(0, F − 1, n)) over the video's sorted frames.
  - **These are 1,024 frames from only 60 videos, not 1,024 independent backgrounds.** Frames of one video share scene and colours.
  - Every result for K = 1,024 must say "1,024 frames from 60 videos".
- **K = 4:** the middle frame of each of the first 4 training videos, the videos DCS "easy" uses.
- **Pools:** 10,000 episodes each, the E3b pool size, balanced over the K frames. That is 2,500 episodes per frame at K = 4, and 9 or 10 at K = 1,024. Data volume is equal across pools.
  - There is one pool per K, shared by both training seeds. Seed variation therefore covers model initialisation and batch sampling, not data resampling.

**Similarity measurement (before any training; descriptive only).**
- The job `similarity` renders every bank frame at 64 × 64 with one fixed arm pose and target. It reports:
  - the RMS pixel difference within and between videos;
  - the fraction of frames whose nearest neighbour comes from the same video;
  - the difference between adjacent bank frames of one video;
  - an arm-only reference: one background with 64 different poses.
- **It cannot change the bank rule, cells, thresholds or predictions.**
- Results go to `reports/icml27/diversity/dcs/similarity.json`, numbers only.

## Model and training

- Our M1 encoder, predictor and SIGReg loss, unchanged: λ = 0.09, batch 128, AdamW 3e-4, 20,000-step cosine schedule paused at 5,000 steps.
- Checkpoints at 500, 1,000, 2,000 and 5,000 steps. Only the dataset and the sampler differ from item 3.
- The official LeWM model is **not** part of this test. It is item 6, which comes next. A DCS replication with the official model is labelled "not run" here.

| Cell | Backgrounds | Batch | Size-biased episodes per background, r |
|---|---|---|---|
| R4 | K = 4 | random | ≈ 32.75 |
| R1024 | K = 1,024 (60 videos) | random | ≈ 1.12 |
| B1024G32 | K = 1,024 (60 videos) | block, 32 frames × 4 episodes | 4 |

Seeds 0 and 1 in every cell.

## Metrics (item 3's, unchanged)

At each checkpoint, in eval mode:
- **Within-background variance share, grouped by FRAME:** the official classes and thresholds. It uses a balanced sample of max(2, 2048/K) episodes per frame, every 5th frame.
- **The same share grouped by VIDEO** (reported, not used for classes).
- **R²min:** a pooled ridge probe (λ = 1e-2, raw latents) on the run's held-out episodes (5% split), fit on even and scored on odd held-out episodes. Targets: sin and cos of both joint angles, fingertip x and y. **R²min for the class is the minimum over fingertip x and y** (amendment A1 below). All six R² values are reported.
- **Classes at 5,000 steps:**
  - **collapsed** if the frame share < 0.05;
  - **healthy** if share ≥ 0.30 and R²min ≥ 0.80;
  - **partial** otherwise.
- **Partial is never called collapsed.**

## Predictions and GO rule (`predictions.json`)

| Run | Prediction |
|---|---|
| R4, seeds 0 and 1 | healthy |
| R1024, seeds 0 and 1 | **not healthy** (partial or collapsed) |
| B1024G32, seeds 0 and 1 | healthy |

**GO** requires all three, in both seeds.
- **Reason for "not healthy" rather than "collapsed"** (fixed in advance): E3b showed a gradual loss with the number of backgrounds, and the 60 videos limit the real diversity of 1,024 frames.
- Whether R1024 meets the strict "collapsed" class is reported separately, per seed, and is not part of GO.
- **GO** leads only to a proposal for the full benchmark experiment, which needs a separate approval. **NO-GO** is reported in the paper.

## Stop rules and order

- **S0, setup** (similarity job, before the builds): stop with no build and no training if single-process rendering is slower than 500 frames/s, or if the background changes within an episode.
- **Order:**
  1. Smoke test (a queue job; success rates are not looked at).
  2. similarity / S0.
  3. Both pool builds.
  4. R4 s0, R4 s1, R1024 s0 and R1024 s1.
  5. gate.
  6. B1024G32 s0 and s1.
  7. score.
- **S1, the gate**, after R4 and R1024 in both seeds:
  - **stop** if R4 is not healthy in both seeds (not a valid testbed at this budget);
  - **stop** if R1024 is healthy in both seeds (no loss to prevent; NO-GO);
  - **otherwise run both seeds of B1024G32.** If R1024 is healthy in only one seed, GO is already impossible, but B1024G32 still runs, as "always run both seeds of R1024 and B1024G32 unless R4 fails" requires.
- **6-hour cap:** no go/no-go job starts more than 6 h after the similarity job started (`start_stamp.json`). A job already running at the cap finishes; any such overrun is disclosed. Jobs not started are labelled "not run".
- **No tuning to rescue any outcome.** No threshold changes after results.

## Hours (estimate)

| Step | Estimate |
|---|---|
| similarity | ~10 min |
| 2 pool builds | ~30–60 min each, one slot each (~1.01 M frames per pool; to be measured) |
| 6 training runs at 5,000 steps | ~0.6–0.7 h each |
| gate and score | minutes |
| **Total** | **≈ 3–4 h wall on 3 slots**, inside the cap |

## Amendments (logged before any go/no-go run)

**A1 (26 December 2026, user instruction, before the smoke test or any go/no-go job had started):**
- **Change:** the class R²min is the minimum over **fingertip x and y only**, no longer the minimum over all six targets.
- **Reason:** to match item 3. Item 3's class used position x and y only (`bg_test.py`, the probe on `state_features(...)[..., :2]`) and not the block's angle. The frozen six-target minimum would have made "healthy" harder to reach here than in item 3, for a reason unrelated to collapse.
- **Still reported:** all six R² values, the six-target minimum (`r2_min_all6`), the angle minimum (`r2_min_angles`), and a flag `angles_poorly_decoded` (angle minimum < 0.80). That cut was fixed now, before any run. When it is true, the result says so.
- **Unchanged:** cells, seeds, thresholds, the variance shares, S0, S1, GO, and the 6-hour cap.
