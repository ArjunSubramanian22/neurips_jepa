"""Exploratory energy-matched random decomposition for paired repairs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from icml27.mechanism import cache
from icml27.visual import metrics
from scripts.eval_loss_ablation import load_model_from_checkpoint

def random_split(center, contrast, generator):
    """Random orthogonal split with the same sum and individual energies."""
    if center.shape != contrast.shape or center.ndim != 3:
        raise ValueError("expected matching N x 2 x D tensors")
    c, t = center.flatten(1).double(), contrast.flatten(1).double()
    if not torch.isfinite(c).all() or not torch.isfinite(t).all():
        raise ValueError("non-finite corrections")
    cn, tn = c.norm(dim=1, keepdim=True), t.norm(dim=1, keepdim=True)
    if ((c * t).sum(1, keepdim=True).abs() > 1e-6 * (1 + cn * tn)).any():
        raise ValueError("components must be orthogonal")
    d = c + t
    d2 = (d * d).sum(1, keepdim=True).clamp_min(1e-30)
    u = torch.randn(d.shape, generator=generator, dtype=d.dtype, device=d.device)
    u = u - (u * d).sum(1, keepdim=True) / d2 * d
    un = u.norm(dim=1, keepdim=True)
    if (un < 1e-12).any():
        raise ValueError("degenerate random orthogonal direction")
    first = cn.square() / d2 * d + cn * tn / d2.sqrt() * u / un
    second = d - first
    return first.reshape_as(center).to(center.dtype), second.reshape_as(contrast).to(contrast.dtype)

@torch.no_grad()
def evaluate(path, output, draws=8, seed=20261221):
    if output.exists():
        raise FileExistsError(output)
    if draws < 1:
        raise ValueError("draws must be positive")
    x, actions = cache(True)
    model, cfg = load_model_from_checkpoint(path, torch.device("cpu"))
    assert cfg.data.split_version == "fresh_pool_v2"
    def encode(time, target=False):
        return torch.cat([model.encode(z, target=target) for z in x[:, time].split(32)])
    def pair(z):
        return z.reshape(-1, 2, z.shape[-1])
    start = encode(0)
    mid = model.rollout(start, actions[:, :5])[:, -1]
    truth = pair(encode(10, True))
    error = pair(encode(5) - mid)
    center = error.mean(1, keepdim=True).expand_as(error)
    contrast = error - center
    nc = center.flatten(1).norm(dim=1, keepdim=True)
    nt = contrast.flatten(1).norm(dim=1, keepdim=True)
    radius = torch.minimum(nc, nt).unsqueeze(-1)
    def equal(z, norm):
        return z * radius / norm.unsqueeze(-1).clamp_min(1e-8)
    variants = [("open", -1, torch.zeros_like(error)), ("both", -1, error)]
    variants += [("center", -1, center), ("contrast", -1, contrast)]
    variants += [("center_equal", -1, equal(center, nc)), ("contrast_equal", -1, equal(contrast, nt))]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for draw in range(draws):
        c, t = random_split(center, contrast, generator)
        variants += [("random_center", draw, c), ("random_contrast", draw, t)]
        variants += [("random_center_equal", draw, equal(c, nc)), ("random_contrast_equal", draw, equal(t, nt))]
    rows = []
    for name, draw, correction in variants:
        pred = model.rollout(mid + correction.reshape_as(mid), actions[:, 5:])[:, -1]
        frame = pd.DataFrame({k: v.cpu().numpy() for k, v in metrics(pair(pred), truth).items()})
        frame["episode"] = np.arange(len(frame))
        frame["variant"], frame["draw"] = name, draw
        rows.append(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(output, index=False, mode="x")
    print("wrote", output, "episodes", len(truth), "draws", draws, "seed", seed)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.checkpoint, args.output, args.draws, args.seed)
