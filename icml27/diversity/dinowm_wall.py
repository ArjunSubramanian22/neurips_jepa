"""Phase 0: evaluation reproduction of released DINO-WM on Wall.

Matches the released jepa-wms config
configs/evals/simu_env_planning/wall/dino-wm/wall_L2_cem_sourcerandstate_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml:
start and goal from DotWall.generate_random_state(seed) (opposite sides of the
fixed wall), one CEM plan (300 samples, 30 iterations, 10 elites, horizon 6,
unit initial std in normalized action space, 10-dim blocks of 5 commands)
executed open loop for 6 x 5 = 30 steps, terminal L2 cost on visual patches
plus 0.1 x proprio embedding, success if the final position is within 4.5 of
the goal. Seeds 303000-303095 (96 episodes).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from icml27 import path_e

OUT = Path("reports/icml27/diversity/phase0/dinowm_wall")
A_MEAN = torch.tensor([-0.005564616, 0.013197819])
A_STD = torch.tensor([0.7523329, 0.7466898])
FIRST_SEED = 303000


class Model:
    def __init__(self, device):
        self.env, self.encode_raw, _, self.observe = path_e.wall_setup(device)
        # Recover the pieces wall_setup closes over.
        cells = {name: c.cell_contents for name, c in zip(_.__code__.co_freevars, _.__closure__)}
        self.predictor, self.linear, self.device = cells["predictor"], cells["linear"], device

    @torch.no_grad()
    def encode(self, rgb, state):
        return self.encode_raw(rgb[None], state[None])[:, None].to(self.device)  # (1, 1, 256, 394)

    @torch.no_grad()
    def rollout(self, z0, blocks):
        """z0: (1, 1, 256, 394); blocks: (S, H, 10) normalized -> (S, 256, 394) final latent."""
        s, h, _ = blocks.shape
        emb = self.linear(blocks, "action")  # (S, H, 10)
        hist = z0.expand(s, -1, -1, -1)
        for t in range(h):
            ctx = hist[:, -2:]  # released wrapper ctxt_window=2
            k = ctx.shape[1]
            a = emb[:, t - k + 1 : t + 1]
            x = torch.cat([ctx, a[:, :, None].expand(-1, -1, 256, -1)], -1)
            nxt = self.predictor(x.flatten(1, 2))[:, -256:, :394]
            hist = torch.cat([hist, nxt[:, None]], 1)
        return hist[:, -1]


def cost(pred, goal, alpha=0.1):
    visual = (pred[..., :384] - goal[..., :384]).square().mean((-1, -2))
    proprio = (pred[..., 384:394] - goal[..., 384:394]).square().mean((-1, -2))
    return visual + alpha * proprio


@torch.no_grad()
def cem(model, z0, zg, gen, samples=300, iterations=30, elites=10, horizon=6, chunk=100):
    mean = torch.zeros(horizon, 10, device=model.device)
    std = torch.ones_like(mean)
    for _ in range(iterations):
        acts = mean + std * torch.randn(samples, horizon, 10, generator=gen).to(model.device)
        acts[0] = mean
        c = torch.cat([cost(model.rollout(z0, a), zg[:, 0]) for a in acts.split(chunk)])
        e = acts[c.topk(elites, largest=False).indices]
        mean, std = e.mean(0), e.std(0)
    return mean


def episode(model, seed):
    start, goal = model.env.generate_random_state(seed)
    goal_rgb, goal_state = model.observe(model.env.reset(location=torch.tensor(goal, dtype=torch.float32))[0])
    rgb, state = model.observe(model.env.reset(location=torch.tensor(start, dtype=torch.float32))[0])
    z0, zg = model.encode(rgb, state), model.encode(goal_rgb, goal_state)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    plan = cem(model, z0, zg, gen).cpu().view(6, 5, 2) * A_STD + A_MEAN
    seconds = time.time() - t0
    for u in plan.reshape(-1, 2):
        o, _, _, info = model.env.step(u.float())
    final = info["state"].numpy()
    dist = float(np.linalg.norm(final[:2] - goal[:2]))
    return {"seed": seed, "start": start.tolist(), "goal": goal.tolist(), "final": final.tolist(),
            "distance": dist, "success": dist < 4.5, "plan_seconds": seconds,
            "actions": plan.reshape(-1, 2).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--episodes", type=int, default=96)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model = Model(a.device)
    for i in range(a.shard, a.episodes, a.shards):
        seed = FIRST_SEED + i
        path = OUT / f"{seed}.json"
        if path.exists():
            continue
        r = episode(model, seed)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(r))
        tmp.rename(path)
        print(seed, r["success"], round(r["distance"], 2), round(r["plan_seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
