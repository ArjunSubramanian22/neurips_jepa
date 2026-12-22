"""Action-free frames, random training torque and paired held-out commands."""

import cv2
import gymnasium as gym
import numpy as np

from icml27.visual import ROOT


def collect(split, start, n):
    dest = ROOT / f"acro_{split}.npz"
    if dest.exists():
        return
    env = gym.make("Acrobot-v1", render_mode="rgb_array")
    xs, us, ys = [], [], []
    for seed in range(start, start + n):
        actions = (
            [int(np.random.default_rng(seed + 100000).integers(3))]
            if split == "train"
            else [0, 2]
        )
        frames, states = [], []
        for u in actions:
            x, _ = env.reset(seed=seed)
            track = [x]
            views = [cv2.resize(env.render(), (24, 24), interpolation=cv2.INTER_AREA)]
            for _ in range(6):
                x, _, done, truncated, _ = env.step(u)
                assert not (done or truncated)
                views.append(
                    cv2.resize(env.render(), (24, 24), interpolation=cv2.INTER_AREA)
                )
                track.append(x)
            frames.append(views)
            states.append(track)
        assert np.array_equal(frames[0][0], frames[-1][0])
        xs.append(frames)
        us.append([[u - 1] for u in actions])
        ys.append(states)
        if len(xs) % 256 == 0:
            print(split, len(xs), flush=True)
    env.close()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        x=xs,
        u=us,
        y=ys,
        end=np.zeros((n, len(actions)), bool),
        seed=np.arange(start, start + n),
    )
    tmp.replace(dest)


if __name__ == "__main__":
    collect("train", 10000, 2048)
    collect("variance", 92000, 256)
