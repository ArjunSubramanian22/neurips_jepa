"""Exploratory paired latent interventions at step five. Validation only."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from icml27.visual import OUT, ROOT, metrics
from scripts.eval_loss_ablation import (
    MLSMPM2D,
    _intervene,
    apply_action_frames,
    environment_from_dict,
    load_model_from_checkpoint,
    render_rgb,
    replay_episode,
)


def cache(confirm=False):
    path = ROOT / ("reset_fresh.npz" if confirm else "reset_validation.npz")
    if not path.exists():
        spec = environment_from_dict(
            yaml.safe_load(
                Path("configs/environments/mpm_high_excitation.yaml").read_text()
            )
        )
        frames, actions = [], []
        for ep in range(128) if confirm else range(1440, 1504):
            r = replay_episode(
                ep,
                dump_seed=2707 if confirm else 0,
                episode_length=16,
                mpm=spec.mpm,
                hold=8,
            )
            a = r["actions"][:10].astype(np.float32)
            b = np.stack([_intervene(item, "force_reversal") for item in a])
            sim = MLSMPM2D(spec.mpm)
            sim.restore(r["snapshots"][0])
            other = [r["frames"][0]]
            for act in b:
                apply_action_frames(sim, act, 1)
                other.append(
                    render_rgb(sim.x, sim.v, spec.mpm.img_size, spec.mpm.render_sigma)
                )
            frames.append([r["frames"][:11], np.stack(other)])
            actions.append([a, b])
        np.savez(path, x=frames, a=actions)
    data = np.load(path)
    train = np.load("outputs/physics_mpm_high/actions.npy", mmap_mode="r")[
        :1440
    ].reshape(-1, 4)
    return torch.tensor(data["x"]).flatten(0, 1).float() / 255, torch.tensor(
        (data["a"] - train.mean(0)) / train.std(0)
    ).flatten(0, 1).float()


@torch.no_grad()
def evaluate(path, x, a, confirm=False):
    name = path.parent.name + "_" + path.stem
    dest = OUT / ("fresh" if confirm else "mechanism") / f"{name}.csv"
    if dest.exists():
        return
    m, cfg = load_model_from_checkpoint(path, torch.device("cpu"))
    assert cfg.data.split_version == "fresh_pool_v2"

    def encode(t, target=False):
        return torch.cat(
            [m.encode(chunk, target=target) for chunk in x[:, t].split(32)]
        )

    def pair(t):
        return t.reshape(-1, 2, t.shape[-1])

    z0 = encode(0)
    truth = encode(10, True)
    mid = m.rollout(z0, a[:, :5])[:, -1]
    delta = encode(5) - mid
    common = pair(delta).mean(1, keepdim=True).expand(-1, 2, -1).reshape_as(delta)
    results = []
    variants = dict(open=0, center=common, contrast=delta - common, both=delta)
    if confirm:
        lengths = [
            pair(v).flatten(1).norm(dim=1).repeat_interleave(2)[:, None]
            for v in (common, delta - common)
        ]
        radius = torch.minimum(*lengths)
        for key, length in zip(("center", "contrast"), lengths):
            variants[key + "_equal"] = variants[key] * (radius / length.clamp_min(1e-8))
    for key, correction in variants.items():
        pred = m.rollout(mid + correction, a[:, 5:])[:, -1]
        row = pd.DataFrame(
            {k: v.numpy() for k, v in metrics(pair(pred), pair(truth)).items()}
        )
        row["reset"] = key
        row["run"] = name
        row["episode"] = np.arange(128) if confirm else np.arange(1440, 1504)
        results.append(row)
    df = pd.concat(results)
    df.to_csv(dest, index=False)
    print(name, df.groupby("reset").cos.median().to_dict())


if __name__ == "__main__":
    torch.set_num_threads(2)
    (OUT / "mechanism").mkdir(exist_ok=True)
    x, a = cache()
    for seed in range(42, 47):
        for model in ("jepa", "mse"):
            evaluate(Path(f"outputs/mpm_high_runs/{model}_s{seed}/last.pt"), x, a)
    for path in sorted(ROOT.glob("*_*/epoch*.pt")):
        evaluate(path, x, a)
    for done in sorted(ROOT.glob("*_*/done")):
        evaluate(done.parent / "last.pt", x, a)
