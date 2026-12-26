"""Item 6: the official LeWM model and loss in our training loop, changing only the sampler
(docs/ICML_DIVERSITY_ITEM6_PROTOCOL.md; predictions in reports/icml27/diversity/item6/predictions.json).

Official files, commit 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac of github.com/lucas-maes/le-wm (MIT):
  model: jepa.py (vendored unmodified as lewm_jepa.py) + module.py (vendored unmodified as lewm_module.py) with the
         config/train/model/lewm.yaml sizes: ViT-tiny patch 14 at 224, predictor depth 6 / 16 heads / mlp 2048 / dim_head 64
         / dropout 0.1, projector and pred_proj MLP(192, 2048, 192, BatchNorm1d), SIGReg(knots 17, num_proj 1024).
  loss:  train.py:lejepa_forward, copied verbatim below (lambda 0.09, history 3, num_preds 1).
Reimplemented helpers (disclosed; the originals import stable-pretraining, which is not installed):
  vit_hf      -> transformers ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                 intermediate_size=768, image_size=224, patch_size=14), add_pooling_layer=False, use_mask_token=False),
                 config.interpolate_pos_encoding = True (as stable_pretraining.backbone.utils.vit_hf at 616d387).
  preprocess  -> ImageNet normalisation then resize to 224 (bilinear, antialias), as utils.get_img_preprocessor
                 (ToImage + Resize(224)). Our frames are 64 x 64, so this upsamples.
Our training loop (as train.py): 20,000-step schedule (500 linear warmup, cosine), paused at 5,000; AdamW with the
official lr 5e-5 and weight decay 1e-3; gradient clip 1.0 (official); batch 128; fp32 (official: bf16, not used on
MPS); gradient checkpointing in the ViT encoder (memory only; dropout is 0 in the encoder, so the forward is unchanged).
Sampler: random batches (default) or block batches (G contexts per batch), data.Episodes.sample, unchanged.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from icml27.diversity import data, smoke, swap
from icml27.diversity import kill_test as KT
from icml27.diversity import train as T
from icml27.diversity.lewm_jepa import JEPA
from icml27.diversity.lewm_module import MLP, SIGReg, ARPredictor, Embedder

OUT = smoke.path(Path("reports/icml27/diversity/item6"), "item6")
METRICS = OUT / "metrics.jsonl"
CKPTS = (500, 1000, 2000, 5000)
STEPS, STOP, WARMUP, BATCH, LR, WD = 20000, 5000, 500, 128, 5e-5, 1e-3
# cell: dataset pattern, G (None = random batches), role
CELLS = {"E2R": ("e2_K64_s{s}", None, "primary"), "E2B": ("e2_K64_s{s}", 8, "primary"),
         "E3bR": ("e3b_K64_s{s}@bg1024", None, "secondary"), "E3bB": ("e3b_K64_s{s}@bg1024", 32, "secondary")}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---- official loss: le-wm train.py:lejepa_forward, verbatim ---------------------------------------------------------
def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds:] # label
    pred_emb = self.model.predict(ctx_emb, ctx_act) # pred

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"]= self.sigreg(emb.transpose(0, 1))
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output
# ---------------------------------------------------------------------------------------------------------------------

CFG = SimpleNamespace(history_size=3, num_preds=1, loss=SimpleNamespace(sigreg=SimpleNamespace(weight=0.09)))


class Module(torch.nn.Module):
    """Holds model and sigreg as the official spt.Module does; log_dict is a no-op (our loop logs)."""

    def __init__(self, model, sigreg):
        super().__init__()
        self.model, self.sigreg = model, sigreg

    def log_dict(self, *a, **k):
        pass


def vit_hf():
    from transformers import ViTConfig, ViTModel

    m = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                           image_size=224, patch_size=14), add_pooling_layer=False, use_mask_token=False)
    m.config.interpolate_pos_encoding = True
    return m


def build(action_dim, checkpointing=True):
    enc = vit_hf()
    if checkpointing:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = JEPA(enc,
                 ARPredictor(num_frames=3, input_dim=192, hidden_dim=192, output_dim=192, depth=6, heads=16,
                             mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
                 Embedder(input_dim=action_dim, emb_dim=192),
                 MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d),
                 MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d))
    return Module(model, SIGReg(knots=17, num_proj=1024))


def preprocess(pix, device):
    """uint8 (B, T, H, W, 3) -> float (B, T, 3, 224, 224): ImageNet normalisation, then resize to 224."""
    b, t = pix.shape[:2]
    x = pix.to(device).float().div(255).flatten(0, 1).permute(0, 3, 1, 2)
    x = (x - MEAN.to(device)) / STD.to(device)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return x.view(b, t, 3, 224, 224)


def run_name(cell, seed):
    return f"item6_{cell}_s{seed}"


def train(cell, seed, device="mps"):
    pattern, G, _ = CELLS[cell]
    name, dataset = run_name(cell, seed), pattern.format(s=seed)
    steps, stop, ckpts = smoke.pick(STEPS, 30), smoke.pick(STOP, 20), smoke.pick(CKPTS, (10, 20))
    out = T.RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"PAUSED_{stop}").exists():
        return out
    ds = data.Episodes(dataset)
    train_ep, _ = T.split_episodes(ds.meta["episodes"], seed)
    torch.manual_seed(seed)
    mod = build(5 * ds.meta["action_dim"]).to(device)
    params = [p for p in mod.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    state_path, start, rng_state = out / "state.pt", 0, None
    if state_path.exists():
        ck = torch.load(state_path, map_location=device, weights_only=False)
        mod.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, rng_state = ck["step"], ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
    rng = np.random.default_rng(seed + 1)
    if rng_state is not None:
        rng.bit_generator.state = rng_state
    config = dict(name=name, dataset=dataset, cell=cell, seed=seed, steps=steps, stop_at=stop, lr=LR, weight_decay=WD,
                  batch=BATCH, layouts_per_batch=G, model="official LeWM model and loss (le-wm 8edfeb3)",
                  precision="fp32", gradient_checkpointing=True, train_episodes=len(train_ep))
    (out / "config.json").write_text(json.dumps(config, indent=1))
    log = (out / "log.jsonl").open("a")

    def save_state(step):
        T.atomic_save({"model": mod.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                       "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, state_path)

    step, tick, last_save = start, time.time(), time.time()
    mod.train()
    while step < stop:
        pix, act = ds.sample(rng, BATCH, train_ep) if G is None else ds.sample(rng, BATCH, train_ep, layouts=G)
        batch = {"pixels": preprocess(pix, device), "action": act.to(device)}
        output = lejepa_forward(mod, batch, "train", CFG)
        loss = output["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: nonfinite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step()
        step += 1
        if step % smoke.pick(50, 5) == 0:
            now = time.time()
            row = {"step": step, "loss": loss.item(), "pred": output["pred_loss"].item(),
                   "sigreg": output["sigreg_loss"].item(), "lr": sched.get_last_lr()[0],
                   "sec_per_step": (now - tick) / smoke.pick(50, 5)}
            if device == "mps":
                row["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 1e9
            log.write(json.dumps(row) + "\n")
            log.flush()
            tick = now
        if step in ckpts:
            T.atomic_save({"model": mod.model.state_dict(), "config": config, "step": step}, out / f"ckpt_{step}.pt")
        if time.time() - last_save > 600 or step >= stop:
            save_state(step)
            last_save = time.time()
    (out / f"PAUSED_{stop}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    return out


class Encoder:
    def __init__(self, ck, ds, device):
        self.mod = build(5 * ds.meta["action_dim"], checkpointing=False).to(device)
        self.mod.model.load_state_dict(ck["model"])
        self.mod.eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, pix):
        x = preprocess(torch.from_numpy(np.ascontiguousarray(pix)), self.device)
        return self.mod.model.encode({"pixels": x})["emb"].float().cpu().numpy().astype(np.float64)


def encode_eps(enc, ds, eps, frames=slice(None)):
    return np.concatenate([enc(ds.pixels[eps[i : i + 8]][:, frames]) for i in range(0, len(eps), 8)])


def split(z, groups):
    g = z.reshape(-1, z.shape[-1]).mean(0)
    tot = ((z - g) ** 2).sum(-1).mean()
    epm = z.mean(1)
    gm = np.stack([epm[groups == v].mean(0) for v in groups])
    we = float(((z - epm[:, None]) ** 2).sum(-1).mean() / tot)
    be = float(((epm - gm) ** 2).sum(-1).mean() / tot)
    bg = float(((gm - g) ** 2).sum(-1).mean() / tot)
    return {"within_episode": we, "between_episodes_within_group": be, "between_groups": bg, "within_group_share": we + be}


def classify(share, r2):
    return "collapsed" if share < 0.05 else ("healthy" if share >= 0.30 and min(r2) >= 0.80 else "partial")


@torch.no_grad()
def measure(run, which, device):
    """E2 cells: kill_test.measure's metrics (held-out episodes; within-layout share; position probe fit on every other
    held-out episode of each layout). E3b cells: bg_test.measure's metrics (balanced sample over backgrounds; held-out
    probe fit on even / scored on odd episodes). Same thresholds and classes."""
    ck = torch.load(T.RUNS / run / f"ckpt_{which}.pt", map_location=device, weights_only=False)
    cfg = ck["config"]
    ds = data.Episodes(cfg["dataset"])
    enc = Encoder(ck, ds, device)
    _, val = T.split_episodes(ds.meta["episodes"], cfg["seed"])
    val = smoke.pick(val, val[:24])
    row = {"run": run, "checkpoint": which, "cell": cfg["cell"], "seed": cfg["seed"]}
    if cfg["cell"].startswith("E2"):
        z = encode_eps(enc, ds, val)
        u = ds.units[val]
        sp = split(z, u)
        y = swap.state_features(ds.meta["env"], np.asarray(ds.states[val]))[..., :2]
        fit = np.zeros(len(val), bool)
        for v in np.unique(u):
            fit[np.flatnonzero(u == v)[::2]] = True
        d = z.shape[-1]
        r2 = KT.ridge_r2(z[fit].reshape(-1, d), y[fit].reshape(-1, 2), z[~fit].reshape(-1, d), y[~fit].reshape(-1, 2))
        row.update(held_out_episodes=int(len(val)), by_layout=sp)
    else:
        K = ds.meta["backgrounds"]
        rng = np.random.default_rng(515100 + K)
        per = max(2, 2048 // K)
        bal = np.concatenate([rng.choice(np.flatnonzero(ds.units == b), per, replace=False) for b in range(K)])
        bal = smoke.pick(bal, bal[:24])
        sp = split(encode_eps(enc, ds, bal, slice(None, None, 5)), ds.units[bal])
        zv = encode_eps(enc, ds, val)
        y = swap.state_features("e3b", np.asarray(ds.states[val]))[..., :2]
        fit = np.arange(len(val)) % 2 == 0
        d = zv.shape[-1]
        r2 = KT.ridge_r2(zv[fit].reshape(-1, d), y[fit].reshape(-1, 2), zv[~fit].reshape(-1, d), y[~fit].reshape(-1, 2))
        row.update(balanced_episodes=int(len(bal)), held_out_episodes=int(len(val)), by_background=sp)
    share = sp["within_group_share"]
    row.update(within_context_share=share, r2=r2, r2_min=float(min(r2)), **{"class": classify(share, r2)},
               **{f"train_{k}": v for k, v in KT.log_window(run, which).items()})
    return row


def do_metrics(cell, seed, device):
    run = run_name(cell, seed)
    done = set()
    if METRICS.exists():
        done = {(r["run"], r["checkpoint"]) for r in map(json.loads, METRICS.read_text().splitlines())}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in smoke.pick(CKPTS, (10, 20)):
        if (run, which) in done:
            continue
        row = measure(run, which, device)
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def score():
    P = json.loads((Path("reports/icml27/diversity/item6") / "predictions.json").read_text())
    last = smoke.pick(5000, 20)
    rows = {(r["cell"], r["seed"]): r for r in map(json.loads, METRICS.read_text().splitlines()) if r["checkpoint"] == last}
    runs = {f"{c}_s{s}": (rows[(c, s)]["class"] if (c, s) in rows else "not run") for c in CELLS for s in (0, 1)}
    ok = lambda c, want: all(runs[f"{c}_s{s}"] in want for s in (0, 1))  # noqa: E731
    out = {"runs": runs,
           "primary_replication": ok("E2R", ("partial", "collapsed")) and ok("E2B", ("healthy",)),
           "secondary_replication": ok("E3bR", ("partial", "collapsed")) and ok("E3bB", ("healthy",)),
           "random_strictly_collapsed": {k: v == "collapsed" for k, v in runs.items() if "R_s" in k},
           "predictions": P["cells"]}
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["train", "metrics", "score"])
    ap.add_argument("--cell")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    if a.op == "train":
        train(a.cell, a.seed, a.device)
    elif a.op == "metrics":
        do_metrics(a.cell, a.seed, a.device)
    else:
        score()


if __name__ == "__main__":
    main()
