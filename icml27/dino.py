"""Frozen DINO-WM baseline from Meta JEPA-WMs. Use upstream simulator and predictor."""

import importlib.util
import sys
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import torch

from icml27.visual import OUT, metrics

sys.modules["gym"] = gymnasium  # upstream only uses Env and spaces
base = Path("/private/tmp/icml27ref")
ref = base / "jepa-wms-main"
sys.path.insert(0, str(base / "dinov2-main"))
from dinov2.hub.backbones import dinov2_vits14


def module(path):
    spec = importlib.util.spec_from_file_location("upstream", ref / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup():
    torch.set_num_threads(4)
    enc = dinov2_vits14(pretrained=False)
    enc.load_state_dict(
        torch.load("/private/tmp/icml27-enc.pt", map_location="cpu", weights_only=True)
    )
    pred = module("app/plan_common/models/vit.py").ViTPredictor(
        num_patches=256,
        num_frames=4,
        dim=414,
        depth=6,
        heads=16,
        mlp_dim=2048,
        dropout=0.1,
    )
    ck = torch.load(
        "/private/tmp/icml27-dino.pth.tar", map_location="cpu", weights_only=True
    )
    pred.load_state_dict(
        {k.removeprefix("module."): v for k, v in ck["predictor"].items()}
    )

    def embedding(key):
        p = ck[key + "_encoder"]
        return lambda x: torch.nn.functional.linear(
            x, p["module.patch_embed.weight"][:, :, 0], p["module.patch_embed.bias"]
        )

    env = module("evals/simu_env_planning/envs/pusht_env/pusht_env.py").PushTEnv(
        with_velocity=True, with_target=True
    )
    return enc.eval(), pred.eval(), embedding("action"), embedding("proprio"), env


def pair(env, seed, scale):
    rng = np.random.default_rng(seed + 89000)
    a = rng.normal(size=2)
    a = scale * a / np.linalg.norm(a)
    branches = []
    for sign in (1, -1):
        env.seed(seed)
        x, y = env.reset()
        branch = [(x, y)]
        for action in [np.zeros(2)] + [a * sign] * 3:
            for _ in range(5):
                x, _, _, info = env.step(action)
            branch.append((x, info["state"]))
        branches.append(branch)
    images = np.array([[x["visual"] for x, y in b] for b in branches])
    states = np.array([[y for x, y in b] for b in branches])
    prop = np.array([[x["proprio"] for x, y in b] for b in branches])
    assert np.array_equal(images[0, :2], images[1, :2]) and np.array_equal(
        states[0, :2], states[1, :2]
    )
    return images, states, prop, np.array([a, -a])


@torch.inference_mode()
def run(start, n, scale):
    enc, pred, act, prop, env = setup()
    for seed in range(start, start + n):
        path = OUT / "dino" / f"{seed}_{scale}.csv"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            continue
        images, states, p, u = pair(env, seed, scale)
        pixels = torch.tensor(images).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        z = enc.forward_features(pixels.flatten(0, 1))["x_norm_patchtokens"].reshape(
            2, 5, 256, 384
        )
        pp = prop(
            (
                torch.tensor(p).float()
                - torch.tensor([236.615494, 264.567413, -2.93032, 2.543079])
            )
            / torch.tensor([101.120201, 87.0112, 74.845558, 74.140091])
        )
        obs = torch.cat([z, pp.unsqueeze(2).expand(-1, -1, 256, -1)], -1)
        raw = torch.tensor(u).float()

        def actions(a):
            return act(
                (
                    (a - torch.tensor([-0.0087, 0.0068]))
                    / torch.tensor([0.2019, 0.2002])
                ).repeat(1, 5)
            )[:, None].expand(-1, 256, -1)

        zero = actions(torch.zeros_like(raw))
        command = actions(raw)
        previous = torch.cat([obs[:, 0], zero], -1)
        cur = obs[:, 1]
        rows = []
        for h in (1, 2, 3):
            inp = torch.cat([cur, command], -1)
            out = pred(torch.cat([previous, inp], 1))[:, -256:, :404]
            previous, cur = inp, out
            goal = z[:, h + 1]

            def audit(protocol, response):
                for pooling in ("patch", "mean"):

                    def rep(v):
                        return (v if pooling == "patch" else v.mean(1)).reshape(
                            1, 2, -1
                        )

                    item = {
                        k: v.item()
                        for k, v in metrics(rep(response), rep(goal)).items()
                    }
                    item["persistence"] = float(
                        (rep(z[:, 1]) - rep(goal)).square().mean()
                    )
                    item["retrieval"] = float(
                        (
                            torch.cdist(rep(goal)[0], rep(response)[0]).argmin(1)
                            == torch.arange(2)
                        )
                        .float()
                        .mean()
                    )
                    rows.append(
                        dict(
                            state=seed,
                            scale=scale,
                            h=h,
                            pooling=pooling,
                            protocol=protocol,
                            block_shift=np.linalg.norm(
                                states[0, h + 1, 2:4] - states[1, h + 1, 2:4]
                            ),
                            pixel_change=float(
                                (pixels[0, h + 1] - pixels[1, h + 1]).square().mean()
                            ),
                            **item,
                        )
                    )

            audit("open", out[:, :, :384])
            if h > 1:
                tf = pred(
                    torch.cat(
                        [
                            torch.cat([obs[:, h - 1], command], -1),
                            torch.cat([obs[:, h], command], -1),
                        ],
                        1,
                    )
                )
                audit("teacher", tf[:, -256:, :384])
        df = pd.DataFrame(rows)
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(path)
        print(
            seed,
            scale,
            df.query("protocol=='open' and pooling=='patch'")[
                ["cos", "ratio"]
            ].values.tolist(),
            flush=True,
        )


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
