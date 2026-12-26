"""Resumable M1 training with atomic checkpoints, NaN and collapse guards."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import smoke
from icml27.diversity.data import FRAMESKIP, LENGTH, STEPS, Episodes
from icml27.diversity.model import HISTORY, WorldModel

RUNS = smoke.path(Path("/Users/Arjun/icml27_durable/runs"), "runs")


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def cached_latents(encoder_run, dataset, model, data, device, chunk=64):
    """Latents of every frame of `dataset` under a frozen encoder (eval mode), cached as
    float16 at runs/<encoder_run>/latents_<dataset>.npy and shared by every predictor
    and cost trained on that encoder and dataset."""
    path = RUNS / encoder_run / f"latents_{dataset}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    model.encoder.eval(), model.projector.eval()
    e = data.pixels.shape[0]
    tmp = path.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(e, LENGTH + 1, 192))
    for lo in range(0, smoke.pick(e, min(e, 256)), chunk):
        pix = torch.from_numpy(np.ascontiguousarray(data.pixels[lo : lo + chunk])).to(device)
        out[lo : lo + chunk] = model.encode(pix).half().cpu().numpy()
    out.flush()
    del out
    tmp.replace(path)
    return np.load(path, mmap_mode="r")


def sample_latents(lat, data, rng, batch, episodes):
    """Same index draw as Episodes.sample, returning cached latents instead of pixels."""
    span = FRAMESKIP * (STEPS - 1)
    ep = rng.choice(episodes, size=batch)
    t = rng.integers(0, LENGTH - span - FRAMESKIP + 1, size=batch)
    frames = t[:, None] + FRAMESKIP * np.arange(STEPS)
    z = np.asarray(lat[ep[:, None], frames], np.float32)
    act = np.empty((batch, STEPS, FRAMESKIP * data.actions.shape[-1]), np.float32)
    for i in range(batch):
        act[i] = data.normalize(data.actions[ep[i], t[i] : t[i] + FRAMESKIP * STEPS]).reshape(STEPS, -1)
    return torch.from_numpy(z), torch.from_numpy(act)


def latent_loss(model, z, actions):
    pred = model.predict(z[:, :HISTORY], model.action_encoder(actions)[:, :HISTORY])
    return (pred - z[:, 1:]).square().mean()


def split_episodes(n, seed, val_fraction=0.05):
    order = np.random.default_rng(seed).permutation(n)
    k = max(1, int(round(n * val_fraction)))
    return np.sort(order[k:]), np.sort(order[:k])


def train(name, dataset, steps, encoder="conv", lr=3e-4, batch=128, seed=0, device="mps",
          eval_every=1000, save_minutes=10.0, warmup=500, frozen_encoder=None, time_var=0.0, time_margin=0.5,
          idm=0.0, layouts_per_batch=None, layout_subset=None, stop_at=None, ckpt_steps=(), sigreg_weight=0.09,
          sigreg_mode="batch", norm="batch"):
    """frozen_encoder: run name whose encoder and projector are loaded and frozen; the
    action encoder, predictor and pred_proj are then trained from scratch on `dataset`
    with the prediction loss only (SIGReg on fixed latents is constant).

    time_var, time_margin: PLDM's across-time variance term (arXiv 2502.14819, App. D.1.1),
    weight * mean over samples and dims of relu(margin - sqrt(Var_t(z) + 1e-4)), computed over
    the 4 frames of each training sequence. idm: weight of an inverse-dynamics MLP that predicts
    the 5-step action block between consecutive frames from (z_t, z_{t+1}); its head is saved
    separately (idm.pt) so final.pt loads into the plain WorldModel. Both default to 0 (off).

    SIGReg kill test (docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md), all default to off and leave the default path
    unchanged: layouts_per_batch=G draws block batches (Episodes.block_episodes); layout_subset restricts the
    training and held-out episodes to the given layout ids (the split itself is unchanged); stop_at pauses
    the run at that step under the full `steps` learning-rate schedule (state.pt and PAUSED_<step>; final.pt
    is not written); ckpt_steps saves model-only checkpoints ckpt_<step>.pt.

    Item F: sigreg_mode "tc" (temporally centred SIGReg) or "layout" (per-layout SIGReg, groups = data.units of each
    sample's episode); see WorldModel.loss. Default "batch" leaves the default path unchanged."""
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists() and (out / "final.pt").exists():
        return out
    data = Episodes(dataset)
    train_ep, val_ep = split_episodes(data.meta["episodes"], seed)
    if layout_subset is not None:
        keep = np.isin(data.units, np.asarray(layout_subset))
        train_ep, val_ep = train_ep[keep[train_ep]], val_ep[keep[val_ep]]
    if stop_at is not None and (out / f"PAUSED_{stop_at}").exists():
        return out
    torch.manual_seed(seed)
    model = WorldModel(encoder, size=data.meta["size"], action_dim=5 * data.meta["action_dim"], norm=norm).to(device)
    reg_weight = sigreg_weight  # 0.09 unless a sweep cell sets it (item 2, lambda cells)
    if frozen_encoder:
        src = torch.load(RUNS / frozen_encoder / "final.pt", map_location=device, weights_only=False)
        keep = {k: v for k, v in src["model"].items() if k.startswith(("encoder.", "projector."))}
        missing = model.load_state_dict(keep, strict=False)
        assert not missing.unexpected_keys
        for m in (model.encoder, model.projector):
            for prm in m.parameters():
                prm.requires_grad_(False)
        reg_weight = 0.0
        lat = cached_latents(frozen_encoder, dataset, model, data, device)
    idm_head = None
    if idm and not frozen_encoder:
        from torch import nn

        d = model.projector(model.encoder(torch.zeros(2, 3, data.meta["size"], data.meta["size"], device=device))).shape[-1]
        idm_head = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                 nn.Linear(512, 5 * data.meta["action_dim"])).to(device)
    params = [q for q in model.parameters() if q.requires_grad] + (list(idm_head.parameters()) if idm_head else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    state_path = out / "state.pt"
    start, rng_state = 0, None
    if state_path.exists():
        ck = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, rng_state = ck["step"], ck["rng"]
        if idm_head is not None:
            idm_head.load_state_dict(ck["idm"])
    rng = np.random.default_rng(seed + 1)
    if rng_state is not None:
        rng.bit_generator.state = rng_state
    config = dict(name=name, dataset=dataset, steps=steps, encoder=encoder, lr=lr, batch=batch,
                  seed=seed, device=device, train_episodes=len(train_ep), val_episodes=len(val_ep),
                  frozen_encoder=frozen_encoder, time_var=time_var, time_margin=time_margin, idm=idm)
    extra = dict(layouts_per_batch=layouts_per_batch, layout_subset=layout_subset, stop_at=stop_at,
                 ckpt_steps=list(ckpt_steps), sigreg_weight=None if sigreg_weight == 0.09 else sigreg_weight,
                 sigreg_mode=None if sigreg_mode == "batch" else sigreg_mode, norm=None if norm == "batch" else norm)
    config.update({k: v for k, v in extra.items() if v not in (None, [])})
    (out / "config.json").write_text(json.dumps(config, indent=1))
    log = (out / "log.jsonl").open("a")
    val_rng = np.random.default_rng(12345)
    if frozen_encoder:
        val_batches = [sample_latents(lat, data, val_rng, batch, val_ep) for _ in range(8)]
    else:
        val_batches = [data.sample(val_rng, batch, val_ep) for _ in range(8)]
    last_save, tick, retried = time.time(), time.time(), False
    step = start
    while step < steps:
        model.train()
        if frozen_encoder:
            model.encoder.eval(), model.projector.eval()
            zb, act = sample_latents(lat, data, rng, batch, train_ep)
            loss = latent_loss(model, zb.to(device), act.to(device))
            pred, reg = loss.detach(), torch.zeros(())
        else:
            if sigreg_mode == "batch":
                pix, act = data.sample(rng, batch, train_ep) if layouts_per_batch is None else \
                    data.sample(rng, batch, train_ep, layouts=layouts_per_batch)
            else:
                pix, act, ep_ids = data.sample(rng, batch, train_ep, layouts=layouts_per_batch, return_eps=True)
            if sigreg_mode != "batch":
                mode = {"tc": "tc", "layout": "group", "vicreg": "vicreg"}[sigreg_mode]
                groups = torch.from_numpy(data.units[ep_ids]) if mode == "group" else None
                loss, pred, reg, z = model.loss(pix.to(device), act.to(device), weight=reg_weight, return_z=True,
                                                reg_mode=mode, groups=groups)
            elif time_var or idm_head is not None:
                loss, pred, reg, z = model.loss(pix.to(device), act.to(device), weight=reg_weight, return_z=True)
            else:
                loss, pred, reg = model.loss(pix.to(device), act.to(device), weight=reg_weight)
            if time_var:
                loss = loss + time_var * torch.relu(time_margin - torch.sqrt(z.var(1) + 1e-4)).mean()
            if idm_head is not None:
                a = act.to(device)[:, :-1]
                loss = loss + idm * (idm_head(torch.cat([z[:, :-1], z[:, 1:]], -1)) - a).square().mean()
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
        torch.nn.utils.clip_grad_norm_(params, 1.0)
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
                    if frozen_encoder:
                        vals.append(latent_loss(model, vp.to(device), va.to(device)).item())
                        stds.append(vp.flatten(0, 1).std(0).mean().item())
                        continue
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
                         "step": step, "rng": rng.bit_generator.state,
                         **({"idm": idm_head.state_dict()} if idm_head is not None else {})}, state_path)
            last_save = time.time()
        if step in ckpt_steps:
            atomic_save({"model": model.state_dict(), "config": config, "step": step}, out / f"ckpt_{step}.pt")
        if stop_at is not None and step >= stop_at:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "step": step, "rng": rng.bit_generator.state,
                         **({"idm": idm_head.state_dict()} if idm_head is not None else {})}, state_path)
            (out / f"PAUSED_{stop_at}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
            return out
    atomic_save({"model": model.state_dict(), "config": config}, out / "final.pt")
    if idm_head is not None:
        atomic_save({"idm": idm_head.state_dict()}, out / "idm.pt")
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    return out


def finetune_rollout(name, base_run, steps=5000, lr=1e-4, horizon=5, batch=128, seed=0, device="mps"):
    """E1 fix F3: fine-tune the predictor of `base_run` (encoder and projector frozen,
    cached latents) with an open-loop loss over `horizon` predicted blocks after
    HISTORY observed frames, the way CEM uses it."""
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        return out
    base = torch.load(RUNS / base_run / "final.pt", map_location=device, weights_only=False)
    bcfg = base["config"]
    data = Episodes(bcfg["dataset"])
    train_ep, val_ep = split_episodes(data.meta["episodes"], bcfg["seed"])
    torch.manual_seed(seed)
    model = WorldModel(bcfg["encoder"], size=data.meta["size"], action_dim=5 * data.meta["action_dim"]).to(device)
    model.load_state_dict(base["model"])
    encoder_run = bcfg.get("frozen_encoder") or base_run
    lat = cached_latents(encoder_run, bcfg["dataset"], model, data, device)
    for m in (model.encoder, model.projector):
        for q in m.parameters():
            q.requires_grad_(False)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n_frames = HISTORY + horizon
    span = FRAMESKIP * (n_frames - 1)
    width = FRAMESKIP * data.actions.shape[-1]

    def sample(rng, b, eps):
        ep = rng.choice(eps, size=b)
        t = rng.integers(0, LENGTH - span - FRAMESKIP + 1, size=b)
        frames = t[:, None] + FRAMESKIP * np.arange(n_frames)
        z = np.asarray(lat[ep[:, None], frames], np.float32)
        act = np.empty((b, n_frames, width), np.float32)
        for i in range(b):
            act[i] = data.normalize(data.actions[ep[i], t[i] : t[i] + FRAMESKIP * n_frames]).reshape(n_frames, -1)
        return torch.from_numpy(z).to(device), torch.from_numpy(act).to(device)

    def rollout_loss(z, act):
        emb = model.action_encoder(act)
        hist, losses = z[:, :HISTORY], []
        for j in range(horizon):
            k = HISTORY - 1 + j
            x = model.predict(hist[:, -HISTORY:], emb[:, k - HISTORY + 1 : k + 1])[:, -1:]
            losses.append((x[:, 0] - z[:, k + 1]).square().mean())
            hist = torch.cat([hist, x], 1)
        return torch.stack(losses)

    rng = np.random.default_rng(seed + 7)
    vrng = np.random.default_rng(12345)
    val = [sample(vrng, batch, val_ep) for _ in range(8)]
    log = (out / "log.jsonl").open("w")

    def validate(step):
        model.eval()
        with torch.no_grad():
            v = torch.stack([rollout_loss(*b) for b in val]).mean(0).cpu().numpy()
        model.train()
        model.encoder.eval(), model.projector.eval()
        log.write(json.dumps({"step": step, "val_by_block": [round(float(x), 5) for x in v]}) + "\n")
        log.flush()

    model.train()
    model.encoder.eval(), model.projector.eval()
    validate(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        loss = rollout_loss(*sample(rng, batch, train_ep)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: nonfinite loss at step {step}")
        if step % 500 == 0 or step == steps:
            log.write(json.dumps({"step": step, "loss": loss.item(), "sec": time.time() - t0}) + "\n")
            validate(step)
    config = dict(bcfg, name=name, finetune_from=base_run, finetune_steps=steps, finetune_lr=lr,
                  finetune_horizon=horizon, finetune_seed=seed)
    atomic_save({"model": model.state_dict(), "config": config}, out / "final.pt")
    if idm_head is not None:
        atomic_save({"idm": idm_head.state_dict()}, out / "idm.pt")
    (out / "config.json").write_text(json.dumps(config, indent=1))
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("dataset", nargs="?", default="")
    p.add_argument("--finetune-rollout", default=None, help="base run for E1 fix F3")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--encoder", default="conv")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--frozen-encoder", default=None)
    a = p.parse_args()
    if a.finetune_rollout:
        finetune_rollout(a.name, a.finetune_rollout, steps=a.steps if a.steps != 20000 else 5000)
        raise SystemExit
    train(a.name, a.dataset, a.steps, a.encoder, a.lr, a.batch, a.seed, a.device, frozen_encoder=a.frozen_encoder)
