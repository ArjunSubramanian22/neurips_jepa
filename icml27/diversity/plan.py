"""Batched continuous-action CEM with receding-horizon replanning."""

import numpy as np
import torch

from icml27.diversity.data import FRAMESKIP


class CEM:
    def __init__(self, samples=300, iterations=30, elites=30, horizon=5, execute=1):
        self.samples, self.iterations, self.elites = samples, iterations, elites
        self.horizon, self.execute = horizon, execute

    @torch.no_grad()
    def plan(self, model, z, cost, action_dim, generator, past_z=None, past_a=None):
        """z: (B, D) current latents; cost(pred (B*S, H, D), index (B*S,)) -> (B*S,).

        Returns normalized action blocks (B, horizon, 5 * action_dim).
        """
        b, device = len(z), z.device
        width = FRAMESKIP * action_dim
        mean = torch.zeros(b, self.horizon, width, device=device)
        std = torch.ones_like(mean)
        index = torch.arange(b, device=device).repeat_interleave(self.samples)
        for _ in range(self.iterations):
            noise = torch.randn(b, self.samples, self.horizon, width, generator=generator, device="cpu").to(device)
            acts = mean[:, None] + std[:, None] * noise
            acts[:, 0] = mean
            flat = acts.flatten(0, 1)
            pred = model.rollout(z[index], flat, None if past_z is None else past_z[index],
                                 None if past_a is None else past_a[index])
            c = cost(pred, index).view(b, self.samples)
            elite = c.topk(self.elites, largest=False).indices
            chosen = torch.gather(acts, 1, elite[..., None, None].expand(-1, -1, self.horizon, width))
            mean, std = chosen.mean(1), chosen.std(1)
        return mean


def latent_l2(goal):
    """Released LeWM cost: squared distance of the final predicted latent."""

    def cost(pred, index):
        return (pred[:, -1] - goal[index]).square().sum(-1)

    return cost


@torch.no_grad()
def run_episodes(model, env, units, starts, goals, budget, data_mean, data_std, planner, cost_fn,
                 device="mps", seed=0, batch=16, context=2):
    """context: number of previous block-spaced observed frames fed to the predictor."""
    """Closed-loop evaluation. Returns per-goal dicts with executed actions."""
    model.eval()
    results = []
    generator = torch.Generator().manual_seed(seed)
    mean = torch.tensor(data_mean, device=device)
    std = torch.tensor(data_std, device=device)
    for lo in range(0, len(starts), batch):
        sl = slice(lo, lo + batch)
        u, pos, tgt = units[sl], np.array(starts[sl], np.float64), np.array(goals[sl], np.float64)
        n = len(pos)
        goal_img = torch.from_numpy(env.render_many(u, tgt))[:, None].to(device)
        gz = model.encode(goal_img)[:, 0]
        done = np.zeros(n, bool)
        steps = np.zeros(n, int)
        traces = [[] for _ in range(n)]
        cost = cost_fn(gz)
        t = 0
        past_z, past_a = [], []
        while t < budget and not done.all():
            img = torch.from_numpy(env.render_many(u, pos))[:, None].to(device)
            z = model.encode(img)[:, 0]
            pz = torch.stack(past_z[-context:], 1) if context and past_z else None
            pa = torch.stack(past_a[-context:], 1) if context and past_z else None
            blocks = planner.plan(model, z, cost, env.ACTION_DIM, generator, pz, pa)
            past_z.append(z)
            raw = (blocks[:, 0].view(n, -1, env.ACTION_DIM) * std + mean).clamp(-1, 1)
            past_a.append(((raw - mean) / std).view(n, -1))  # the block actually executed
            acts = (blocks[:, : planner.execute].reshape(n, -1, env.ACTION_DIM) * std + mean)
            acts = acts.clamp(-1, 1).cpu().numpy()
            for k in range(acts.shape[1]):
                if t >= budget:
                    break
                for i in range(n):
                    if done[i]:
                        continue
                    pos[i] = env.step(u[i], pos[i], acts[i, k])
                    traces[i].append(acts[i, k].tolist())
                    steps[i] += 1
                    if env.success(pos[i], tgt[i], u[i]):
                        done[i] = True
                t += 1
        for i in range(n):
            results.append({"success": bool(done[i]), "steps": int(steps[i]),
                            "final_distance": float(np.linalg.norm(pos[i][:2] - tgt[i][:2])), "final_state": pos[i].tolist(),
                            "actions": traces[i]})
    return results
