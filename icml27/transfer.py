"""Transfer the repair test to DINO-WM. Shared context, restore predicted block 1 only."""

import pandas as pd
import torch

from icml27.dino import OUT, metrics, pair, setup


@torch.inference_mode()
def run(geometry=False):
    enc, pred, act, prop, env = setup()
    outdir = OUT / ("transfer_geometry" if geometry else "transfer")
    outdir.mkdir(exist_ok=True)
    for seed in range(53000, 53064) if geometry else range(52000, 52064):
        path = outdir / f"{seed}.csv"
        if path.exists():
            continue
        images, states, p, u = pair(env, seed, 0.2)
        pix = torch.tensor(images).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        z = enc.forward_features(pix.flatten(0, 1))["x_norm_patchtokens"].reshape(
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

        def inp(o, a):
            v = act(
                (
                    (a - torch.tensor([-0.0087, 0.0068]))
                    / torch.tensor([0.2019, 0.2002])
                ).repeat(1, 5)
            )
            return torch.cat([o, v[:, None].expand(-1, 256, -1)], -1)

        def step(l, r):
            return pred(torch.cat([l, r], 1))[:, -256:, :404]

        a = torch.tensor(u).float()
        start = inp(obs[:, 1], a)
        first = step(inp(obs[:, 0], a * 0), start)
        diff = obs[:, 2] - first
        center = diff.mean(0, keepdim=True)
        results = []
        variants = dict(
            open=first,
            center=first + center,
            contrast=first + diff - center,
            both=first + diff,
        )
        if geometry:
            from icml27.geometry import repairs

            fixes = repairs(first.reshape(1, 2, -1), obs[:, 2].reshape(1, 2, -1))
            variants = {k: v.reshape_as(first) for k, v in fixes.items()}
        for mode, value in variants.items():
            second = inp(value, a)
            third = inp(step(start, second), a)
            final = step(second, third)[:, :, :384]
            item = metrics(final.reshape(1, 2, -1), z[:, 4].reshape(1, 2, -1))
            results.append(
                dict(state=seed, reset=mode, **{k: v.item() for k, v in item.items()})
            )
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(results).to_csv(tmp, index=False)
        tmp.replace(path)
        print(seed, [r["cos"] for r in results])


if __name__ == "__main__":
    import sys

    run("--geometry" in sys.argv)
