"""Resumable M1 training with atomic checkpoints, NaN and collapse guards."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from icml27.diversity.data import Episodes
from icml27.diversity.model import WorldModel

RUNS = Path("/Users/Arjun/icml27_durable/runs")


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def split_episodes(n, seed, val_fraction=0.05):
    order = np.random.default_rng(seed).permutation(n)
    k = max(1, int(round(n * val_fraction)))
    return np.sort(order[k:]), np.sort(order[:k])


def train(name, dataset, steps, encoder="conv", lr=3e-4, batch=128, seed=0, device="mps",
          eval_every=1000, save_minutes=10.0, warmup=500):
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    data = Episodes(dataset)
    train_ep, val_ep = split_episodes(data.meta["episodes"], seed)
    torch.manual_seed(seed)
    model = WorldModel(encoder, size=data.meta["size"], action_dim=5 * data.meta["action_dim"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    state_path = out / "state.pt"
    start, rng_state = 0, None
    if state_path.exists():
        ck = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, rng_state = ck["step"], ck["rng"]
    rng = np.random.default_rng(seed + 1)
    if rng_state is not None:
        rng.bit_generator.state = rng_state
    config = dict(name=name, dataset=dataset, steps=steps, encoder=encoder, lr=lr, batch=batch,
                  seed=seed, device=device, train_episodes=len(train_ep), val_episodes=len(val_ep))
    (out / "config.json").write_text(json.dumps(config, indent=1))
    log = (out / "log.jsonl").open("a")
    val_rng = np.random.default_rng(12345)
    val_batches = [data.sample(val_rng, batch, val_ep) for _ in range(8)]
    last_save, tick, retried = time.time(), time.time(), False
    step = start
    while step < steps:
        model.train()
        pix, act = data.sample(rng, batch, train_ep)
        loss, pred, reg = model.loss(pix.to(device), act.to(device))
        if not torch.isfinite(loss):
            if retried:
                raise FloatingPointError(f"{name}: nonfinite loss at step {step} after a retry")
            retried = True
            ck = torch.load(state_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
            step = ck["step"]
            log.write(json.dumps({"step": step, "event": "nonfinite_retry"}) + "\n")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(), sched.step()
        step += 1
        if step % 100 == 0:
            now = time.time()
            log.write(json.dumps({"step": step, "loss": loss.item(), "pred": pred.item(), "sigreg": reg.item(),
                                  "lr": sched.get_last_lr()[0], "sec_per_step": (now - tick) / 100}) + "\n")
            log.flush()
            tick = now
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vals, stds = [], []
                for vp, va in val_batches:
                    _, vpred, _ = model.loss(vp.to(device), va.to(device))
                    vals.append(vpred.item())
                    stds.append(model.encode(vp.to(device)).flatten(0, 1).std(0).mean().item())
            row = {"step": step, "val_pred": float(np.mean(vals)), "latent_std": float(np.mean(stds))}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if row["latent_std"] < 1e-3:
                raise FloatingPointError(f"{name}: collapsed latents at step {step}")
        if time.time() - last_save > save_minutes * 60 or step == steps or step % eval_every == 0:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "step": step, "rng": rng.bit_generator.state}, state_path)
            last_save = time.time()
    atomic_save({"model": model.state_dict(), "config": config}, out / "final.pt")
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("dataset")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--encoder", default="conv")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    train(a.name, a.dataset, a.steps, a.encoder, a.lr, a.batch, a.seed, a.device)
