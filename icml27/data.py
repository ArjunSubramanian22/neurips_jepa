"""Reset-state interventions. No target/action overlays, no state input to models."""

import sys
from pathlib import Path

import cv2
import gym_pusht  # noqa: F401 - registers the environment
import gymnasium as gym
import numpy as np

ROOT = Path("outputs/icml27")
SPLITS = dict(
    smoke=(91, 6),
    train=(10000, 4096),
    pilot=(20000, 64),
    evaluation=(30000, 512),
    replication=(40000, 512),
)


def collect(name, split):
    path = ROOT / f"{name}_{split}.npz"
    if path.exists():
        return
    push = name == "push"
    env = (
        gym.make("gym_pusht/PushT-v0", obs_type="pixels")
        if push
        else gym.make("Pendulum-v1", render_mode="rgb_array")
    )

    def view(x):
        if not push:
            env.unwrapped.last_u = None  # suppress torque arrow, rendering only
        return cv2.resize(
            x if push else env.render(), (24, 24), interpolation=cv2.INTER_AREA
        )

    def state(x, info):
        return np.r_[info["pos_agent"], info["block_pose"]] if push else x

    start, n = SPLITS[split]
    xs, us, ys, stops = [], [], [], []
    for seed in range(start, start + n):
        rng = np.random.default_rng(seed + 100000)
        d = 2 if push else 1
        # Each pair has its own axis. Training samples the same action range.
        u = rng.uniform(-1, 1, (1 if split == "train" else 2, d))
        if split != "train":
            u = np.stack([u, -u], axis=1).reshape(-1, d)
        images, states, end = [], [], []
        for a in u:
            x, info = env.reset(seed=seed)
            frames, track = [view(x)], [state(x, info)]
            done = False
            for _ in range(6):
                x, _, t, tr, info = env.step(
                    (256 + a * 200 if push else a * 2).astype("f")
                )
                done |= t or tr
                frames.append(view(x))
                track.append(state(x, info))
            images.append(frames)
            states.append(track)
            end.append(done)
        assert np.all(np.array(images)[:, 0] == images[0][0])
        assert np.all(np.array(states)[:, 0] == states[0][0])
        xs.append(images)
        ys.append(states)
        us.append(u)
        stops.append(end)
        if len(xs) % 512 == 0:
            print(name, split, len(xs))
    env.close()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, x=xs, u=us, y=ys, end=stops, seed=np.arange(start, start + n))
    tmp.replace(path)
    print(path, np.shape(xs), "any termination", np.any(stops, axis=1).sum())


if __name__ == "__main__":
    for split in sys.argv[1:]:
        for name in ("push", "pend_clean"):
            collect(name, split)
