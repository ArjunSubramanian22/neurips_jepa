"""Privileged ceiling for E3b (cell 40): true dynamics, true pose cost, 20 dev shapes x 3 goals."""
import time

import numpy as np
from concurrent.futures import ProcessPoolExecutor

from icml27.diversity import e3


def one(seed, cell=40.0):
    rng = np.random.default_rng(seed)
    sh = e3.Shape(e3.sample_shape(seed).cells, cell=cell)
    out = []
    for s, g, e, k in e3.goals(sh, 3, rng):
        ok, n = e3.privileged_rollout(sh, s, g, 50, rng)
        out.append((k, ok, n))
    return out


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(6) as p:
        res = [r for rr in p.map(one, range(339900, 339920)) for r in rr]
    ok = np.array([r[1] for r in res]); ks = np.array([r[0] for r in res])
    print("e3b ceiling", int(ok.sum()), "/", len(ok), [round(float(ok[ks == k].mean()), 3) for k in range(3)],
          "median steps", float(np.median([r[2] for r in res])), "s", round(time.time() - t0, 1))
