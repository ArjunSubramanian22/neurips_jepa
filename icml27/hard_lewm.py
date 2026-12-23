"""Load the authors' weights with strict matching, then adapt only prediction layers."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from icml27.hard import OUT
from icml27.released import CACHE, tree
from icml27.released_tune import schedule


def source(name):
    path = Path("/private/tmp/icml27ref/le-wm-main") / f"{name}.py"
    spec = importlib.util.spec_from_file_location("lewm_" + name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup(name="lewm"):
    from transformers import ViTConfig, ViTModel

    from icml27.dino import module

    torch.set_num_threads(2)
    config = json.loads(Path(f"/private/tmp/icml-{name}.json").read_text())
    assert config["encoder"]["size"] == "tiny"
    encoder = ViTModel(
        ViTConfig(
            hidden_size=192,
            num_hidden_layers=12,
            num_attention_heads=3,
            intermediate_size=768,
            image_size=224,
            patch_size=14,
        ),
        add_pooling_layer=False,
        use_mask_token=False,
    )
    m = source("module")

    def args(k):
        return {
            key: v for key, v in config[k].items() if key not in ["_target_", "norm_fn"]
        }

    def mlp(k):
        return m.MLP(**args(k), norm_fn=nn.BatchNorm1d)

    model = source("jepa").JEPA(
        encoder,
        m.ARPredictor(**args("predictor")),
        m.Embedder(**args("action_encoder")),
        mlp("projector"),
        mlp("pred_proj"),
    )
    model.load_state_dict(
        torch.load(
            f"/private/tmp/icml-{name}.pt", map_location="cpu", weights_only=True
        ),
        strict=True,
    )
    model.eval().requires_grad_(False)

    def encode(images, proprio=None):
        x = torch.tensor(np.array(images)).float().permute(0, 3, 1, 2) / 255
        x = (
            x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return torch.cat(
            [model.encode({"pixels": v[:, None]})["emb"] for v in x.split(8)]
        )

    def advance(z, a):
        if name == "lewm":
            a = (a - torch.tensor([-0.0087, 0.0068])) / torch.tensor([0.2019, 0.2002])
        else:
            a = a / 0.867
        emb = model.action_encoder(a.repeat(1, 1, 5))
        return model.predict(z[:, :, 0], emb)[:, -1:]

    advance.world_model = model
    advance.predictor = nn.ModuleList(
        [model.predictor, model.pred_proj]
    ).requires_grad_(True)
    env = (
        module("evals/simu_env_planning/envs/pusht_env/pusht_env.py").PushTEnv(
            with_velocity=True, with_target=True
        )
        if name == "lewm"
        else None
    )
    return env, encode, advance


def tune(name, step, x, u, y):
    import copy

    import pandas as pd

    model = step.predictor
    base = copy.deepcopy(model.state_dict())
    for arm in ["mse", "unit"]:
        path = CACHE / f"tuned_{name}_{arm}.pt"
        if path.exists():
            continue
        model.load_state_dict(base)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        rows = []
        for j, (a, b, t) in enumerate(zip(x.split(8), u.split(8), y.split(8))):
            opt.zero_grad(set_to_none=True)
            pred = step(a, b)
            mse = (pred - t).square().mean()
            sd = (pred.flatten(0, 1).var(0) + 0.0001).sqrt()
            hinge = (1 - sd).relu().mean()
            (mse + (hinge if arm == "unit" else 0)).backward()
            grad = nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            rows.append(
                [
                    j + 1,
                    mse.item(),
                    hinge.item(),
                    (sd < 1).float().mean().item(),
                    grad.item(),
                ]
            )
        assert len(rows) == 24
        pd.DataFrame(rows, columns=["update", "mse", "hinge", "active", "grad"]).to_csv(
            OUT / f"{name}_{arm}_updates.csv", index=False
        )
        torch.save(model.state_dict(), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(name, arm, rows[0], rows[-1])


def train():
    env, encode, step = setup()
    items = schedule().reshape(-1, 2)
    starts = {}
    for s in np.unique(items[:, 0]):
        images, _, y, u = tree(env, int(s))
        b = torch.load(CACHE / "jepa" / f"{s}.pt", weights_only=True)
        np.testing.assert_array_equal(b["y"].numpy(), y)
        starts[s] = (encode(images), torch.tensor(u, dtype=torch.float))
        print("encoded", s, flush=True)
    x = torch.stack([starts[s][0][[i // 4, i // 2]] for s, i in items])
    u = torch.stack([starts[s][1][[i // 2, i]] for s, i in items])
    y = torch.stack([starts[s][0][i] for s, i in items])
    tune("lewm", step, x, u, y)


if __name__ == "__main__":
    train()
