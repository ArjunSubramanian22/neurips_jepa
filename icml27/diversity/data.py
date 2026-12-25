"""Memory-mapped episode datasets and sequence sampling for M1 training."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from icml27.diversity import smoke

import numpy as np
import torch

DATA = Path("/Users/Arjun/icml27_durable/data")
LENGTH = 100
FRAMESKIP = 5
STEPS = 4  # three history frames plus one prediction target


def paths(name, write=False):
    root = DATA / name
    if smoke.on():
        sroot = smoke.path(DATA, "data") / name
        if write or sroot.exists() or not root.exists():
            root = sroot
    return {
        "root": root,
        "pixels": root / "pixels.u8",
        "actions": root / "actions.f32",
        "states": root / "states.f32",
        "units": root / "units.i32",
        "meta": root / "meta.json",
    }


def _fill(job):
    name, env_name, unit_specs, start, count, seed, size = job
    from icml27.diversity import envs

    env = envs.get(env_name)
    p = paths(name)
    episodes = sum(c for _, c in unit_specs)
    pix = np.memmap(p["pixels"], np.uint8, "r+", shape=(episodes, LENGTH + 1, size, size, 3))
    act = np.memmap(p["actions"], np.float32, "r+", shape=(episodes, LENGTH, env.ACTION_DIM))
    sta = np.memmap(p["states"], np.float32, "r+", shape=(episodes, LENGTH + 1, env.STATE_DIM))
    offset = 0
    for spec, n in unit_specs:
        lo, hi = max(start, offset), min(start + count, offset + n)
        if lo < hi:
            rng = np.random.default_rng([seed, offset, lo])
            unit = env.unit_from_spec(spec)
            states, actions, frames = env.collect(unit, hi - lo, LENGTH, rng, size)
            pix[lo:hi] = frames
            act[lo:hi] = actions
            sta[lo:hi] = states
        offset += n
    pix.flush(), act.flush(), sta.flush()
    return count


def build(name, env_name, unit_specs, seed, size=64, workers=10, chunk=64):
    """unit_specs: list of (unit spec dict, episode count). Idempotent."""
    from icml27.diversity import envs

    env = envs.get(env_name)
    p = paths(name, write=True)
    workers = smoke.pick(workers, 2)
    if p["meta"].exists():
        return json.loads(p["meta"].read_text())
    p["root"].mkdir(parents=True, exist_ok=True)
    episodes = sum(c for _, c in unit_specs)
    for key, dtype, shape in (
        ("pixels", np.uint8, (episodes, LENGTH + 1, size, size, 3)),
        ("actions", np.float32, (episodes, LENGTH, env.ACTION_DIM)),
        ("states", np.float32, (episodes, LENGTH + 1, env.STATE_DIM)),
    ):
        np.memmap(p[key], dtype, "w+", shape=shape).flush()
    units = np.concatenate([np.full(c, i, np.int32) for i, (_, c) in enumerate(unit_specs)])
    units.tofile(p["units"])
    jobs = [(name, env_name, unit_specs, s, min(chunk, episodes - s), seed, size) for s in range(0, episodes, chunk)]
    with ProcessPoolExecutor(workers) as pool:
        done = sum(pool.map(_fill, jobs))
    assert done == episodes
    act = np.memmap(p["actions"], np.float32, "r", shape=(episodes, LENGTH, env.ACTION_DIM))
    flat = np.asarray(act).reshape(-1, env.ACTION_DIM)
    meta = {
        "name": name, "env": env_name, "episodes": episodes, "length": LENGTH, "size": size,
        "seed": seed, "units": [s for s, _ in unit_specs], "counts": [c for _, c in unit_specs],
        "action_dim": env.ACTION_DIM, "state_dim": env.STATE_DIM,
        "action_mean": flat.mean(0).tolist(), "action_std": flat.std(0).tolist(),
    }
    tmp = p["meta"].with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(p["meta"])
    return meta


class Episodes:
    """Read-only view with LeWM-style sequence sampling."""

    def __init__(self, name):
        base, bg = (name.split("@bg") + [None])[:2]  # "<dataset>@bg<K>": item 3 backgrounds (default: none)
        p = paths(base)
        self.meta = m = json.loads(p["meta"].read_text())
        e, size, a, s = m["episodes"], m["size"], m["action_dim"], m["state_dim"]
        self.pixels = np.memmap(p["pixels"], np.uint8, "r", shape=(e, LENGTH + 1, size, size, 3))
        self.actions = np.memmap(p["actions"], np.float32, "r", shape=(e, LENGTH, a))
        self.states = np.memmap(p["states"], np.float32, "r", shape=(e, LENGTH + 1, s))
        self.units = np.fromfile(p["units"], np.int32)
        self.mean = np.array(m["action_mean"], np.float32)
        self.std = np.array(m["action_std"], np.float32)
        if bg is not None:
            from icml27.diversity import backgrounds

            self.meta = dict(m, name=name, backgrounds=int(bg))
            self.shape_units = self.units
            self.units = backgrounds.assignment(e, int(bg))  # groups = background identity
            self.pixels = backgrounds.Composited(self.pixels, self.units, backgrounds.bank(int(bg), size))

    def normalize(self, a):
        return (a - self.mean) / self.std

    def block_episodes(self, rng, batch, episodes, layouts):
        """G = `layouts` layouts drawn uniformly without replacement from those present in `episodes`,
        then batch / G distinct episodes of each, drawn uniformly without replacement within the layout.
        Output is grouped by layout (layout-major order)."""
        assert batch % layouts == 0, (batch, layouts)
        episodes = np.asarray(episodes)
        units = self.units[episodes]
        present = np.unique(units)
        chosen = rng.choice(present, size=layouts, replace=False)
        return np.concatenate([rng.choice(episodes[units == u], size=batch // layouts, replace=False) for u in chosen])

    def sample(self, rng, batch, episodes, layouts=None, return_eps=False):
        """Frames t, t+5, t+10, t+15 and the 5-action blocks that follow them.
        layouts=None (default): episodes drawn uniformly with replacement (unchanged LeWM-style draw).
        layouts=G: block batches, see block_episodes; the start times are then drawn exactly as before.
        return_eps=True also returns the episode ids (no extra random draws; item F per-layout SIGReg)."""
        span = FRAMESKIP * (STEPS - 1)
        ep = rng.choice(episodes, size=batch) if layouts is None else self.block_episodes(rng, batch, episodes, layouts)
        t = rng.integers(0, LENGTH - span - FRAMESKIP + 1, size=batch)
        frames = t[:, None] + FRAMESKIP * np.arange(STEPS)
        order = np.argsort(ep, kind="stable")  # sequential-ish memmap reads
        pix = np.empty((batch, STEPS) + self.pixels.shape[2:], np.uint8)
        act = np.empty((batch, STEPS, FRAMESKIP * self.actions.shape[-1]), np.float32)
        for i in order:
            pix[i] = self.pixels[ep[i], frames[i]]
            blocks = self.actions[ep[i], t[i] : t[i] + FRAMESKIP * STEPS]
            act[i] = self.normalize(blocks).reshape(STEPS, -1)
        if return_eps:
            return torch.from_numpy(pix), torch.from_numpy(act), ep
        return torch.from_numpy(pix), torch.from_numpy(act)
