"""Exploratory action-conditioned perturbation response; not a behavior metric."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from icml27.mechanism import cache
from scripts.eval_loss_ablation import load_model_from_checkpoint

def interaction(rollout, z, u, a, b):
    """Difference of perturbation responses with one shared latent and perturbation."""
    if z.ndim != 2 or u.shape != z.shape or a.ndim != 3 or a.shape != b.shape or a.shape[0] != z.shape[0]:
        raise ValueError("incompatible batches")
    return (rollout(z + u, a) - rollout(z, a)) - (rollout(z + u, b) - rollout(z, b))

def matched_direction(u, generator):
    if u.ndim != 2 or not torch.isfinite(u).all():
        raise ValueError("expected finite batch of vectors")
    r = torch.randn(u.shape, generator=generator, dtype=u.dtype, device=u.device)
    rn = r.norm(dim=1, keepdim=True)
    if (rn < 1e-12).any():
        raise ValueError("degenerate random direction")
    return r * (u.norm(dim=1, keepdim=True) / rn)

@torch.no_grad()
def evaluate(checkpoint, output, draws=8, seed=20261221):
    if output.exists():
        raise FileExistsError(output)
    if draws < 1:
        raise ValueError("draws must be positive")
    x, actions = cache(True)
    model, cfg = load_model_from_checkpoint(checkpoint, torch.device("cpu"))
    model.eval()
    assert cfg.data.split_version == "fresh_pool_v2"
    def encode(t):
        return torch.cat([model.encode(v, target=False) for v in x[:, t].split(32)])
    start, truth = encode(0), encode(5)
    mid = model.rollout(start, actions[:, :5])[:, -1]
    z = truth.reshape(-1, 2, truth.shape[-1])[:, 0]
    u = (mid - truth).reshape(-1, 2, truth.shape[-1])[:, 0]
    paired_actions = actions.reshape(-1, 2, *actions.shape[1:])
    a, b = paired_actions[:, 0, 5:], paired_actions[:, 1, 5:]
    same = interaction(model.rollout, z, u, a, a).abs().max().item()
    if same > 1e-6:
        raise ValueError("same-action control failed")
    g = torch.Generator(device="cpu").manual_seed(seed)
    variants = [("error", -1, u)] + [("random", i, matched_direction(u, g)) for i in range(draws)]
    rows = []
    for kind, draw, vector in variants:
        for scale in (0.5, 1.0, 2.0):
            v = scale * vector
            effect = interaction(model.rollout, z, v, a, b).double().norm(dim=-1).cpu().numpy()
            n, k = effect.shape
            den = np.repeat(v.double().norm(dim=1).cpu().numpy(), k)
            response = effect.reshape(-1)
            ratio = np.full(response.shape, np.nan)
            np.divide(response, den, out=ratio, where=den > 1e-8)
            rows.append(pd.DataFrame(dict(episode=np.repeat(np.arange(n), k), horizon=np.tile(np.arange(1, k + 1), n), kind=kind, draw=draw, scale=scale, u_norm=den, response_norm=response, ratio=ratio, seed=seed, checkpoint=str(checkpoint))))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(output, index=False, mode="x")
    print("wrote", output, "episodes", len(z), "draws", draws, "same-action max", same)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.checkpoint, args.output, args.draws, args.seed)
