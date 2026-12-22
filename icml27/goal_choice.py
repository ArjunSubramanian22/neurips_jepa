"""Exploratory two-action common-start goal-choice probe."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from icml27.action_response import matched_direction
from scripts.eval_loss_ablation import load_model_from_checkpoint

def choice_credit(pred, goals, atol=1e-8, rtol=1e-6):
    """Return expected credit under random tie-breaking for each goal."""
    if pred.ndim != 3 or pred.shape != goals.shape or pred.shape[1] != 2:
        raise ValueError("expected [episode, two actions/goals, dimension]")
    if not torch.isfinite(pred).all() or not torch.isfinite(goals).all():
        raise ValueError("non-finite inputs")
    d = ((pred[:, None, :, :] - goals[:, :, None, :]) ** 2).mean(-1)
    diagonal = torch.stack([d[:, 0, 0], d[:, 1, 1]], dim=1)
    alternate = torch.stack([d[:, 0, 1], d[:, 1, 0]], dim=1)
    margin = alternate - diagonal
    tol = atol + rtol * torch.maximum(diagonal.abs(), alternate.abs())
    return torch.where(margin > tol, 1.0, torch.where(margin < -tol, 0.0, 0.5)), margin

@torch.no_grad()
def evaluate(cache, checkpoint, output, draws=8, seed=20261221):
    if output.exists():
        raise FileExistsError(output)
    if draws < 1:
        raise ValueError("draws must be positive")
    with np.load(cache, allow_pickle=False) as data:
        x = torch.from_numpy(data["frames"]).float() / 255.0
        prefix, suffix = data["prefix"].copy(), data["suffix"].copy()
        ids, gap, pixels = data["episode"].copy(), data["physical_gap"].copy(), data["pixel_gap"].copy()
        dump_seed = int(data["seed"])
    n = len(ids)
    if x.shape[0:2] != (n, 4) or prefix.shape != (n, 5, 4) or suffix.shape != (n, 2, 5, 4) or not np.isfinite(gap).all() or (gap < 0).any():
        raise ValueError("invalid cache")
    train = np.load("outputs/physics_mpm_high/actions.npy", mmap_mode="r")[:1440].reshape(-1, 4)
    mean, std = train.mean(0), train.std(0)
    if (std <= 0).any():
        raise ValueError("invalid action normalization")
    prefix = torch.from_numpy((prefix - mean) / std).float()
    suffix = torch.from_numpy((suffix - mean) / std).float()
    model, cfg = load_model_from_checkpoint(checkpoint, torch.device("cpu"))
    model.eval()
    if cfg.data.split_version != "fresh_pool_v2":
        raise ValueError("unexpected training split")
    def encode(v, target=False):
        return torch.cat([model.encode(t, target=target) for t in v.split(32)])
    z0, z = encode(x[:, 0]), encode(x[:, 1])
    goals = torch.stack([encode(x[:, 2], True), encode(x[:, 3], True)], dim=1)
    mid = model.rollout(z0, prefix)[:, -1]
    u = mid - z
    generator = torch.Generator(device="cpu").manual_seed(seed)
    variants = [("true", -1, torch.zeros_like(u)), ("error", -1, u)] + [("random", i, matched_direction(u, generator)) for i in range(draws)]
    def roll(v):
        return torch.stack([model.rollout(z + v, suffix[:, i])[:, -1] for i in range(2)], dim=1)
    clean = roll(torch.zeros_like(u))
    rows = []
    for kind, draw, v in variants:
        pred = clean if kind == "true" else roll(v)
        credit, margin = choice_credit(pred, goals)
        acc = credit.mean(1).cpu().numpy()
        delta = ((pred[:, 0] - pred[:, 1]) - (clean[:, 0] - clean[:, 1])).norm(dim=-1).cpu().numpy()
        rows.append(pd.DataFrame(dict(episode=ids, kind=kind, draw=draw, accuracy=acc, regret=gap * (1 - acc), physical_gap=gap, pixel_gap=pixels, response_norm=delta, u_norm=v.norm(dim=-1).cpu().numpy(), margin0=margin[:, 0].cpu().numpy(), margin1=margin[:, 1].cpu().numpy())))
    d = pd.concat(rows, ignore_index=True)
    d["cache"], d["checkpoint"], d["dump_seed"], d["random_seed"] = str(cache), str(checkpoint), dump_seed, seed
    output.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(output, index=False, mode="x")
    print("wrote", output, "episodes", n, "rows", len(d))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261221)
    args = p.parse_args()
    torch.set_num_threads(1)
    evaluate(args.cache, args.checkpoint, args.output, args.draws, args.seed)
