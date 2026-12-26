"""Layout pools and splits for the diversity program.

Each training seed s has its own nested pool: K=1 is the first layout of the
K=8 pool, which is the first 8 of the K=64 pool. Total data is fixed at
10,000 episodes x 100 steps for every K (1M transitions), split evenly over
the K layouts (K=64: 156 or 157 episodes per layout).

Seed ranges (layout generator seeds):
  E1  train pool seed s: 310000 + 1000 s + i     validation: 316000+   sealed test: 317000+ (interp)
                                                   317500+ with 3 doors (extrap)
  E2  train pool seed s: 320000 + 1000 s + i     validation: 326000+   sealed test: 327000+ (interp)
                                                   327500+ with 13 open cells (extrap)
  E3  train pool seed s: 340000 + 1000 s + i     validation: 346000+   sealed test: 347000+ (interp, 4-8 cells)
                                                   347500+ with 9 cells (extrap)
Every unit is checked to be distinct from all other splits, from the nominal
single-layout unit and from development units used so far.
"""

import numpy as np

from icml27.diversity import e1, e2, e3, envs

KS = (1, 8, 64)
EPISODES = 10000


def _key(env_name, unit):
    if env_name == "e1":
        return (unit.axis, unit.center, unit.thickness, tuple(unit.doors))
    if env_name in ("e2", "e2r4"):
        return unit.key()
    return unit.cells  # e3 and e3b: shape identity (e3b only rescales the cell)


def _sampler(env_name, extrap=False):
    if env_name == "e1":
        return (lambda s: e1.sample_layout(s, doors=3)) if extrap else e1.sample_layout
    if env_name == "e2":
        def maze(s):
            if not extrap:
                return e2.sample_maze(s)
            rng = np.random.default_rng(s)
            while True:
                flat = np.ones(16, np.int8)
                flat[rng.choice(16, 13, replace=False)] = 0
                cells = flat.reshape(4, 4)
                if e2.connected(cells == 0):
                    return e2.Maze(tuple(tuple(int(c) for c in r) for r in cells))
        return maze
    if env_name == "e3b":
        base = _sampler("e3", extrap)
        return lambda s: e3.Shape(base(s).cells, cell=40.0)
    return (lambda s: e3.sample_shape(s, size=9)) if extrap else e3.sample_shape


# E3b reuses E3's shape seeds: the shapes are the same polyominoes at Push-T scale.
BASE = {"e1": 310000, "e2": 320000, "e3": 340000, "e3b": 340000}


def development_keys(env_name):
    """Units already evaluated during Phase 0 (never allowed in a sealed test)."""
    env = envs.get(env_name)
    keys = {_key(env_name, env.NOMINAL)}
    dev = {"e1": range(309000, 309100), "e2": list(range(319900, 320000)) + list(range(318000, 318800)),
           "e3": list(range(339900, 339920)) + [339990],
           "e3b": list(range(339900, 339920)) + [339990]}[env_name]  # E3: ceiling shapes and the smoke shape
    samp = _sampler(env_name)
    keys |= {_key(env_name, samp(s)) for s in dev}
    return keys


def distinct(env_name, first, count, exclude, extrap=False):
    samp = _sampler(env_name, extrap)
    out, s = [], first
    while len(out) < count:
        u = samp(s)
        k = _key(env_name, u)
        if k not in exclude:
            exclude.add(k)
            out.append((s, u))
        s += 1
        assert s < first + 100 * count + 1000, "generator ran out of distinct units"
    return out


def splits(env_name, seeds=(0, 1, 2), n_val=16, n_test=32):
    """Deterministic, mutually distinct splits. Returns dict of lists of (seed, unit)."""
    b = BASE[env_name]
    used = development_keys(env_name)
    out = {}
    # Sealed test first so that its units are fixed regardless of pool sizes.
    out["test_interp"] = distinct(env_name, b + 7000, n_test, used)
    out["test_extrap"] = distinct(env_name, b + 7500, n_test, used, extrap=True)
    out["val"] = distinct(env_name, b + 6000, n_val, used)
    for s in seeds:
        out[f"train_s{s}"] = distinct(env_name, b + 1000 * s, max(KS), used)
    return out


def pool(env_name, seed, k):
    """The K-layout training pool for a training seed, as (unit, episodes) specs."""
    # seeds beyond 2 (item F): draw every earlier seed first so all splits stay identical (checked: 0-2 unchanged)
    units = [u for _, u in splits(env_name, seeds=tuple(range(max(3, seed + 1))))[f"train_s{seed}"][:k]]
    per = [EPISODES // k + (i < EPISODES % k) for i in range(k)]
    return [(u.to_dict(), n) for u, n in zip(units, per)]


def dataset_name(env_name, seed, k):
    return f"{env_name}_K{k}_s{seed}"


def build(env_name, seed, k):
    from icml27.diversity import data

    return data.build(dataset_name(env_name, seed, k), env_name, pool(env_name, seed, k),
                      seed=BASE[env_name] + 900 + 10 * seed + KS.index(k), size=64)


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser()
    p.add_argument("op", choices=("check", "build"))
    p.add_argument("--env", default="e1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=64)
    a = p.parse_args()
    if a.op == "check":
        sp = splits(a.env)
        print(json.dumps({k: [s for s, _ in v][:5] + ["..."] for k, v in sp.items()}))
        keys = [(_key(a.env, u)) for v in sp.values() for _, u in v]
        assert len(keys) == len(set(keys)), "overlap between splits"
        print("distinct units:", len(keys))
    else:
        print(build(a.env, a.seed, a.k)["name"])
