"""DCS Reacher with static DAVIS backgrounds (benchmark go/no-go; docs/ICML_DIVERSITY_DCS_GONOGO_PROTOCOL.md).

Background handling is the official Distracting Control Suite wrapper, `distracting_control/background.py` of the PyPI
repackage distracting-control==0.1.1rc3 (Ge Yang; core files Copyright 2021 The Google Research Authors, Apache-2.0),
installed with --no-deps into PYDEPS and never modified. Its package __init__ imports gym (not installed), so the
submodules are loaded through a stub package object whose __path__ points at the installed directory: the __init__ is
never run, and background.py / mixins.py run as shipped. The repackage already replaces the original tf.io.gfile and
tf.image.resize calls with os.listdir and cv2 bilinear resizing (its own comments say so).

Per-episode frame choice: the wrapper draws (video, frame, start index, direction) from self._random_state.choice in
that order. We give it a scripted state that returns the bank's (video, frame) and 0 / +1, so the official code path
textures, blends and uploads exactly that frame. Static mode (dynamic=False): one frame for the whole episode.
Camera and colour distractions are off. ground_plane_alpha = 0.0 (DCS's Reacher setting), video_alpha = 1.0.

Unit = one background frame {"video": name, "frame": jpeg file name}. Episodes: reacher-easy, random initial pose and
target (dm_control task RNG seeded per episode), i.i.d. uniform actions in [-1, 1]^2, each held for ACTION_REPEAT
control steps; LENGTH data steps per episode (data.LENGTH). Render: 64 x 64, camera 0.
State (STATE_DIM = 8): shoulder angle, wrist angle, their velocities, fingertip x, y, target x, y.

DAVIS frames are local research data (CC BY-NC for DAVIS-owned sequences; third-party sources per SOURCES.md):
nothing here writes a DAVIS frame into the repository.
"""

import os
import sys
import types
from pathlib import Path

import numpy as np

PYDEPS = Path("/Users/Arjun/icml27_durable/pydeps/dcs")
DAVIS = Path("/Users/Arjun/icml27_durable/downloads/davis/extracted")
ACTION_REPEAT = 2


def official_background():
    """The installed distracting_control.background module, loaded without the package __init__."""
    if "distracting_control.background" in sys.modules:
        return sys.modules["distracting_control.background"]
    pkg = types.ModuleType("distracting_control")
    pkg.__path__ = [str(PYDEPS / "distracting_control")]
    sys.modules.setdefault("distracting_control", pkg)
    import importlib

    return importlib.import_module("distracting_control.background")


def training_videos():
    return list(official_background().DAVIS17_TRAINING_VIDEOS)


def frames_of(video):
    return sorted(os.listdir(DAVIS / video))  # same listing and order as the official wrapper (sorted listdir)


class _Scripted:
    """Stands in for the wrapper's RandomState for one reset: returns the given values in call order."""

    def __init__(self, video_path, frame):
        self.queue = [("video", video_path), ("frame", frame), ("index", 0), ("direction", 1)]

    def choice(self, a):
        kind, value = self.queue.pop(0)
        if kind in ("video", "frame"):
            assert value in list(a), (kind, value)
        elif kind == "index":
            assert a == 1, a  # static mode loads exactly one image
        else:
            assert list(a) == [-1, 1], a
        return value

    def shuffle(self, x):  # only used with shuffle_buffer_size, which is off
        raise AssertionError("shuffle buffer must be off")


class Env:
    """One dm_control reacher-easy instance wrapped by the official background wrapper (one per process)."""

    def __init__(self):
        from dm_control import suite

        bg = official_background()
        self.base = suite.load("reacher", "easy", task_kwargs={"random": 0})
        self.wrapped = bg.DistractingBackgroundEnv(self.base, dataset_path=str(DAVIS), dataset_videos="train",
                                                   video_alpha=1.0, ground_plane_alpha=0.0, dynamic=False, seed=0)
        self.physics = self.base.physics

    def reset(self, video, frame, episode_seed):
        self.base.task._random = np.random.RandomState(episode_seed)  # initial pose and target
        self.wrapped._video_paths = [str(DAVIS / video)]
        self.wrapped._random_state = _Scripted(str(DAVIS / video), frame)
        self.wrapped.reset()
        assert not self.wrapped._random_state.queue, "official wrapper did not consume the scripted choices"

    def sky(self):
        b = self.wrapped._background
        return self.physics.model.tex_rgb[b.address : b.address + b.size]

    def state(self):
        p = self.physics
        return np.array([p.named.data.qpos["shoulder"], p.named.data.qpos["wrist"], p.named.data.qvel["shoulder"],
                         p.named.data.qvel["wrist"], *p.named.data.geom_xpos["finger"][:2],
                         *p.named.data.geom_xpos["target"][:2]], np.float32)

    def render(self, size):
        return self.physics.render(height=size, width=size, camera_id=0)

    def step(self, action):
        for _ in range(ACTION_REPEAT):
            self.wrapped.step(action)


_ENV = None


def env():
    global _ENV
    if _ENV is None:
        _ENV = Env()
    return _ENV


class DCSReacher:
    name = "dcs_reacher"
    ACTION_DIM = 2
    STATE_DIM = 8

    @staticmethod
    def unit_from_spec(spec):
        return (spec["video"], spec["frame"])

    @staticmethod
    def collect(unit, episodes, length, rng, size=64):
        e = env()
        video, frame = unit
        S = np.empty((episodes, length + 1, DCSReacher.STATE_DIM), np.float32)
        A = rng.uniform(-1, 1, (episodes, length, DCSReacher.ACTION_DIM)).astype(np.float32)
        F = np.empty((episodes, length + 1, size, size, 3), np.uint8)
        for i in range(episodes):
            e.reset(video, frame, int(rng.integers(2 ** 31)))
            sky0 = e.sky().copy()
            S[i, 0], F[i, 0] = e.state(), e.render(size)
            for t in range(length):
                e.step(A[i, t])
                S[i, t + 1], F[i, t + 1] = e.state(), e.render(size)
            assert np.array_equal(e.sky(), sky0), "background changed within an episode"  # stop rule S0
        return S, A, F


def bank(K):
    """Frames evenly spaced within each video, over the 60 DCS training videos in the official list order.
    K = 4: the middle frame of each of the first 4 training videos (DCS 'easy' uses the first 4 videos).
    K >= 60: each video gets floor(K/60) frames, the first K mod 60 videos one more; frame indices
    round(linspace(0, F - 1, n)) within the video's sorted frame list."""
    vids = training_videos()
    out = []
    if K == 4:
        for v in vids[:4]:
            fr = frames_of(v)
            out.append({"video": v, "frame": fr[(len(fr) - 1) // 2]})
        return out
    assert K >= len(vids)
    base, extra = divmod(K, len(vids))
    for j, v in enumerate(vids):
        n = base + (j < extra)
        fr = frames_of(v)
        assert n <= len(fr), (v, n, len(fr))
        idx = np.unique(np.rint(np.linspace(0, len(fr) - 1, n)).astype(int))
        assert len(idx) == n
        out += [{"video": v, "frame": fr[k]} for k in idx]
    assert len(out) == K
    return out
