# Item 6: official LeWM model and loss, changing only the sampler (FROZEN before any item 6 training)

**Status.** Frozen 26 December 2026. The order and scope were approved by the user on 25 and 26 December. Predictions: `reports/icml27/diversity/item6/predictions.json`. Code: `icml27/diversity/item6.py`, plus `icml27/diversity/lewm_jepa.py` (the vendored official `jepa.py`).

**Question.** Do the random-batch loss of state information and its prevention by block batches appear with the official LeWM model and loss, and not only with our smaller M1 model?

**Naming:** "official LeWM model and loss", never "official training code". The training loop is ours.

## What is official, what is ours

**Official** (github.com/lucas-maes/le-wm, MIT, commit `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`):
- `jepa.py`, vendored byte-for-byte. Without our 3-line header, its SHA-256 is `41bad7fd…`, the same as the fetched file.
- `module.py`, already vendored as `lewm_module.py` and byte-identical apart from the header.
- Model sizes from `config/train/model/lewm.yaml`:
  - ViT-tiny encoder, patch 14, 224 px, CLS token;
  - predictor depth 6, 16 heads, mlp 2048, dim_head 64, dropout 0.1;
  - projector and pred_proj MLP(192 → 2048 → 192) with BatchNorm1d;
  - SIGReg with 17 knots and 1,024 projections.
- The loss: `train.py:lejepa_forward`, copied verbatim, with λ = 0.09, history 3 and num_preds 1.
- AdamW lr 5e-5, weight decay 1e-3, gradient clip 1.0, batch 128, frameskip 5.

**Reimplemented helpers** (the originals import stable-pretraining, which is not installed; disclosed):
- `vit_hf`: transformers 4.57.6 `ViTModel` with the configuration read from stable-pretraining at `616d387` (item 6 helper check, ITEMS.md), and `interpolate_pos_encoding = True`. This is not necessarily the stable-pretraining version LeWM pinned.
- The image preprocessor: ImageNet normalisation, then resize to 224 (bilinear, antialias). Our frames are 64 × 64, so this upsamples.

**Ours:**
- The training loop, as `train.py`: 500 linear warmup steps, then a cosine over 20,000 steps, **paused at 5,000**.
- fp32 instead of bf16, since bf16 isn't used on MPS.
- **Gradient checkpointing in the ViT encoder**, for memory only. Encoder dropout is 0, so the forward pass is unchanged.
- The data (our E2 and E3b pools) and the sampler: random batches, or block batches of G contexts.
- Not run: the official epoch-based LinearWarmupCosineAnnealingLR, LeWM's own datasets, and its planner.

## Cells (seeds 0 and 1)

| Cell | Data | Batch | Role | M1 reference at 5,000 steps |
|---|---|---|---|---|
| E2R | E2, 64 layouts (`e2_K64_s{seed}`) | random | primary | collapsed in both seeds (sweep S1) |
| E2B | same | block, 8 layouts × 16 | primary | healthy in both seeds (kill cell 2) |
| E3bR | E3b, 1,024 backgrounds (`e3b_K64_s{seed}@bg1024`) | random | secondary | collapsed in both seeds (item 3) |
| E3bB | same | block, 32 backgrounds × 4 | secondary | healthy in both seeds (item 3) |

The secondary cells are queued after the primary ones and are reported separately.

## Metrics and classes (unchanged)

- **E2 cells:** `kill_test.measure`'s metrics, which are the within-layout share and the position-probe R²min on held-out episodes.
- **E3b cells:** `bg_test.measure`'s metrics, which are the within-background share on a balanced sample and the probe on held-out episodes.
- Checkpoints at 500, 1,000, 2,000 and 5,000 steps. **Classes at 5,000 steps:**
  - collapsed: share < 0.05;
  - healthy: share ≥ 0.30 and R²min ≥ 0.80;
  - partial: otherwise.
- **Partial is never called collapsed.**

## Predictions and pass rule

| Cell | Prediction (both seeds) |
|---|---|
| E2R | not healthy (partial or collapsed) |
| E2B | healthy |
| E3bR | not healthy (partial or collapsed) |
| E3bB | healthy |

- **Primary replication:** E2R not healthy and E2B healthy, in both seeds.
- **Secondary replication:** the same pattern for E3bR and E3bB.
- Whether random batches meet the strict "collapsed" class is reported separately, per run.
- **Why "not healthy" and not "collapsed":** the official model trains at a 6× lower learning rate (5e-5) than M1 (3e-4) over the same 5,000 steps, so its collapse may be incomplete at the class checkpoint. This is fixed in advance.
- A failed replication is reported in the paper as a limit on generality, with nothing tuned to rescue it.

## Order, resources, stop rules

1. `290_smoke_item6`, a queue job. It records seconds per step and MPS memory. Success rates are not looked at, and there is nothing to plan.
2. `291_item6_{E2R,E2B}_s{0,1}`, the primary cells.
3. `292_item6_{E3bR,E3bB}_s{0,1}`, the secondary cells.

- **Release:** after the go/no-go chain ends, by a scratchpad release script.
- **Memory:** if the smoke test shows MPS driver memory above 10 GB per job, the item 6 jobs run at most 2 at a time. That decision is made from the smoke log before release, and it depends on cost, not results.
- **Hours:** not yet measured. The ViT at 224 px with gradient checkpointing is estimated at 1–3 s per step, so roughly 1.5–4 h per run, 8 runs, and 12–32 job-hours. If the measured rate makes the secondary cells exceed 20 job-hours, they are labelled "not run" and the user is told. That rule depends on cost only.
