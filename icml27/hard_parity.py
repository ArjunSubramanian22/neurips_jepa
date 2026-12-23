"""Validate action units and renderer on the contiguous training-file prefixes only."""

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from stable_worldmodel.envs.two_room.env import TwoRoomEnv


def run():
    torch.set_num_threads(1)
    for name, n in [("push", 17000), ("room", 4000)]:
        with h5py.File(f"/private/tmp/icml-{name}-part.h5") as f:
            a = f["action"][:n]
            assert np.nanstd(a.reshape(-1, 1000, 2), axis=1).min() > 0.05
            print(name, n, np.nanmean(a, 0), np.nanstd(a, 0))
            if name == "room":
                e = TwoRoomEnv()
                s = f["observation"][:100]
                images = f["pixels"][:100]
                errors = []
                for i in range(99):
                    e.reset(
                        seed=i,
                        options={
                            "variation": [],
                            "state": s[i, :2],
                            "target_state": s[i, 2:4],
                        },
                    )
                    errors.append(np.abs(e.render().astype(float) - images[i]).mean())
                    if f["step_idx"][i + 1] != 0:
                        e.step(a[i])
                        np.testing.assert_allclose(
                            e.agent_position.numpy(), s[i + 1, :2], atol=0.0001
                        )
                print(
                    "frames",
                    len(errors),
                    "mean_abs_rgb",
                    np.mean(errors),
                    "max_frame_mae",
                    max(errors),
                )


if __name__ == "__main__":
    run()
