"""Push-T closed-loop bank for two released models. One process per model."""

import sys
from pathlib import Path

import numpy as np
import torch

from icml27.dino import module, ref, setup

CACHE = Path("outputs/icml27/released")
OUT = Path("reports/icml27/released")


def load(name):
    enc, pred, act, prop, env = setup()
    torch.set_num_threads(3)
    if name == "jepa":
        import types

        import src
        import src.models

        src.__path__.insert(0, str(ref / "src"))
        src.models.__path__.insert(0, str(ref / "src/models"))
        import src.utils

        src.utils.__path__.insert(0, str(ref / "src/utils"))

        # Upstream imports timm even when stochastic depth is disabled.
        def disabled(*args, **kwargs):
            raise RuntimeError("Unexpected stochastic depth")

        if "timm.layers" not in sys.modules:
            stub = types.ModuleType("timm.layers")
            stub.drop_path = disabled
            sys.modules["timm.layers"] = stub
        cls = module("app/plan_common/models/AdaLN_vit.py").vit_predictor_AdaLN
        pred = cls(
            img_size=224,
            patch_size=14,
            num_frames=4,
            tubelet_size=1,
            embed_dim=384,
            predictor_embed_dim=384,
            depth=6,
            num_heads=16,
            local_window=(3, -1, -1),
            action_dim=10,
            proprio_dim=4,
            proprio_encoder_inpred=False,
            proprio_emb_dim=16,
        )
        ck = torch.load(
            "/private/tmp/icml27-jwm.pth.tar", map_location="cpu", weights_only=True
        )
        pred.load_state_dict(
            {k.removeprefix("module."): v for k, v in ck["predictor"].items()},
            strict=True,
        )
        p = ck["proprio_encoder"]

        def prop(t):
            return torch.nn.functional.linear(
                t, p["module.patch_embed.weight"][:, :, 0], p["module.patch_embed.bias"]
            )
    else:
        assert name == "dino"
    pred.eval()

    def encode(images, proprio):
        pixels = torch.tensor(images).permute(0, 3, 1, 2).float() / 255
        if name == "jepa":
            pixels = (
                pixels - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        else:
            pixels = pixels * 2 - 1
        z = torch.cat(
            [enc.forward_features(t)["x_norm_patchtokens"] for t in pixels.split(8)]
        )
        pp = prop(
            (
                torch.tensor(proprio).float()
                - torch.tensor([236.615494, 264.567413, -2.93032, 2.543079])
            )
            / torch.tensor([101.120201, 87.0112, 74.845558, 74.140091])
        )
        return torch.cat([z, pp[:, None].expand(-1, 256, -1)], -1)

    def advance(x, a):
        a = (
            (a - torch.tensor([-0.0087, 0.0068])) / torch.tensor([0.2019, 0.2002])
        ).repeat(1, 1, 5)
        if name == "jepa":
            y, _, pp = pred(
                x[..., :384].reshape(-1, 2, 1, 16, 16, 384), a, x[..., 384:]
            )
            return torch.cat([y[:, -1], pp[:, -1]], -1)
        inp = torch.cat([x, act(a)[:, :, None].expand(-1, -1, 256, -1)], -1)
        return pred(inp.flatten(1, 2))[:, -256:, :404]

    advance.predictor = pred
    return env, encode, advance


def tree(env, seed, hide_goal_agent=False):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    pos = rng.uniform(198, 314, 2)
    start = np.r_[pos + rot @ np.array([rng.uniform(-35, 35), -31.0]), pos, angle, 0, 0]
    env.reset_to_state = start
    commands = np.array([[-0.15, 0.17], [0.15, 0.17]]) @ rot.T
    nodes = {}
    for leaf in range(8, 16):
        env.seed(seed)
        obs, y = env.reset()
        nodes[0] = (obs["visual"], obs["proprio"], y, np.zeros(2))
        for i in (1, leaf >> 2, leaf >> 1, leaf):
            u = commands[i % 2] if i != 1 else np.zeros(2)
            for _ in range(5):
                obs, _, done, info = env.step(u)
                assert not done
            row = (obs["visual"], obs["proprio"], info["state"], u)
            if i in nodes:
                assert all(np.array_equal(a, b) for a, b in zip(row, nodes[i]))
            nodes[i] = row
        if hide_goal_agent:
            # Rendering only, after the last physics step. Each leaf starts with reset().
            assert not env.render_action
            env.space.remove(*list(env.agent.shapes))
            image = env._render_frame("rgb_array")
            assert not np.array_equal(image, nodes[leaf][0])
            nodes[leaf] = (image, *nodes[leaf][1:])
    return [np.stack(t) for t in zip(*(nodes[i] for i in range(16)))]


@torch.no_grad()
def collect(name, ids):
    env, encode, advance = load(name)
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    for seed in ids:
        path = folder / f"{seed}.pt"
        if path.exists():
            continue
        images, p, y, u = tree(env, seed)
        z = encode(images, p)
        cmd = torch.tensor(u, dtype=torch.float)
        children = torch.arange(2, 16)
        parents = children // 2
        history = torch.stack([parents // 2, parents], 1)
        actions = torch.stack([parents, children], 1)
        out = torch.cat(
            [advance(z[h], cmd[a]) for h, a in zip(history.split(7), actions.split(7))]
        )
        assert out.shape == z[2:].shape and torch.isfinite(out).all()
        payload = {"z": z, "out": out, "u": cmd, "y": torch.tensor(y)}
        torch.save(payload, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(
            name,
            seed,
            float(out.std()),
            np.linalg.norm(y[8:, 2:4] - y[1, 2:4], axis=-1).mean(),
            flush=True,
        )


if __name__ == "__main__":
    collect(sys.argv[1], range(int(sys.argv[2]), int(sys.argv[3])))
