"""Item 3 (background test; docs/ICML_DIVERSITY_SIGREG_ITEMS.md): K static backgrounds composited at load time.

The simulation, states, actions and the stored pixels are unchanged. A frame's background replaces only its pure
floor pixels (exactly (255, 255, 255)); the block, the pusher and their anti-aliased edges are never covered, and
goals are frames of the same kind. Backgrounds are smooth pastel fields with every channel in [165, 250]: far from
the block (119, 136, 153) and the pusher (65, 105, 225).

assignment(E, K): a balanced random assignment of the E episodes to K backgrounds (each background gets
floor(E/K) or ceil(E/K) episodes), drawn independently of the shape, so shape and background are independent
by construction. Total data is unchanged.
"""

import numpy as np

BG_SEED = 515000


def bank(K, size=64):
    return bank_ids(range(K), size)


def bank_ids(ids, size=64):
    """Backgrounds with the given ids; bank(K) = bank_ids(range(K)). Ids >= K are backgrounds never used by a
    K-background pool (the B1024 planning test uses ids 1024 and above as new backgrounds)."""
    ids = list(ids)
    yy, xx = np.mgrid[0:size, 0:size] / size
    out = np.empty((len(ids), size, size, 3), np.uint8)
    for i, k in enumerate(ids):
        r = np.random.default_rng([BG_SEED, k])
        base = r.uniform(185, 235, 3)
        field = np.zeros((size, size, 3))
        for _ in range(3):
            fx, fy = r.uniform(0.5, 3.0, 2)
            ph = r.uniform(0, 2 * np.pi, 3)
            field += r.uniform(5, 12) * np.sin(2 * np.pi * (fx * xx + fy * yy))[..., None] * np.cos(ph)[None, None]
        out[i] = np.clip(np.rint(base + field), 165, 250).astype(np.uint8)
    return out


def assignment(E, K):
    perm = np.random.default_rng([BG_SEED, K, 1]).permutation(E)
    a = np.empty(E, np.int32)
    a[perm] = np.arange(E) % K
    return a


class Composited:
    """Read-only view of an (E, T, H, W, 3) uint8 pixel array with per-episode backgrounds composited in.
    Supports the index forms used in this code base: [e], [e, frames], [eps], [lo:hi], [eps][...]."""

    def __init__(self, raw, bg_of_episode, bank_):
        self.raw, self.bg, self.bank = raw, bg_of_episode, bank_
        self.shape, self.dtype = raw.shape, raw.dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        k0 = key[0] if isinstance(key, tuple) else key
        x = np.array(self.raw[key])
        if isinstance(k0, slice):
            eps = np.arange(self.shape[0])[k0]
        else:
            eps = np.asarray(k0)
        if eps.ndim == 0:
            b = self.bank[self.bg[int(eps)]]  # (H, W, 3), broadcasts over frames
            mask = (x == 255).all(-1, keepdims=True)
            return np.where(mask, b, x)
        b = self.bank[self.bg[eps]]  # (n, H, W, 3)
        b = b.reshape((len(eps),) + (1,) * (x.ndim - 4) + b.shape[1:])
        mask = (x == 255).all(-1, keepdims=True)
        return np.where(mask, b, x)
