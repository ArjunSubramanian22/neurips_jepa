"""Recover patch outputs for early DINO cache entries without rerendering."""

import torch

from icml27.released import CACHE, load
from icml27.released_control import TEST, TRAIN


@torch.no_grad()
def run():
    _, _, advance = load("dino")
    for seed in [95100, 95101, *TRAIN, *TEST]:
        path = CACHE / "dino" / f"{seed}.pt"
        b = torch.load(path, weights_only=True)
        if b["out"].shape == b["z"][2:].shape:
            continue
        k = torch.arange(2, 16)
        hist = torch.stack([k // 4, k // 2], 1)
        actions = torch.stack([k // 2, k], 1)
        y = torch.cat(
            [
                advance(b["z"][h], b["u"][a])
                for h, a in zip(hist.split(7), actions.split(7))
            ]
        )
        torch.testing.assert_close(y[:, 0], b["out"])
        assert y.shape == b["z"][2:].shape
        b["out"] = y
        torch.save(b, path.with_suffix(".fixed"))
        path.with_suffix(".fixed").replace(path)
        print(seed, flush=True)


if __name__ == "__main__":
    run()
