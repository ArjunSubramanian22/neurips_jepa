"""Environment adapters with a shared interface for data collection and planning."""

import numpy as np

from icml27.diversity import e1, e2, e3


class E1:
    name = "e1"
    ACTION_DIM = 2
    STATE_DIM = 2
    SUCCESS = e1.SUCCESS

    @staticmethod
    def unit_from_spec(spec):
        return e1.Layout(spec["axis"], spec["center"], spec["thickness"], tuple(map(tuple, spec["doors"])))

    @staticmethod
    def collect(unit, episodes, length, rng, size=64, noise=0.9):
        assert size == e1.IMAGE
        states, actions = e1.collect(unit, episodes, length, rng, noise)
        back = e1.background(unit)
        frames = e1.render(back, states.reshape(-1, 2)).reshape(episodes, length + 1, size, size, 3)
        return states, actions, frames


    _backs = {}

    @classmethod
    def render_many(cls, units, positions):
        positions = np.asarray(positions, np.float64).reshape(len(units), -1)[:, :2]
        out = np.empty((len(units), e1.IMAGE, e1.IMAGE, 3), np.uint8)
        groups = {}
        for i, u in enumerate(units):
            groups.setdefault(u, []).append(i)
        for u, idx in groups.items():
            if u not in cls._backs:
                cls._backs[u] = e1.background(u)
            out[idx] = e1.render(cls._backs[u], positions[idx])
        return out

    @staticmethod
    def step(unit, pos, action):
        return e1.step(unit, pos, action)

    NOMINAL = e1.NOMINAL
    BUDGET = 100

    @staticmethod
    def success(pos, target, unit=None):
        return bool(np.linalg.norm(np.asarray(pos) - np.asarray(target)) < e1.SUCCESS)

    STRATA = ((40.0, 120.0), (120.0, 200.0), (200.0, np.inf))

    @staticmethod
    def goals(unit, count, rng):
        """Start-goal pairs balanced over geodesic-length strata (world pixels)."""
        per = [count // 3 + (i < count % 3) for i in range(3)]
        found = [[] for _ in range(3)]
        lo, hi = e1.BORDER + e1.RADIUS, e1.WORLD - e1.BORDER - e1.RADIUS
        while any(len(f) < n for f, n in zip(found, per)):
            s, g = rng.uniform(lo, hi, (2, 2))
            if not (e1.free(unit, s) and e1.free(unit, g)):
                continue
            d = float(e1.Geodesic(unit, g)(s)[0])
            for k, (a, b) in enumerate(E1.STRATA):
                if a <= d < b and len(found[k]) < per[k]:
                    found[k].append((s, g, d, k))
        return [x for f in found for x in f]


class E2:
    name = "e2"
    ACTION_DIM = 2
    STATE_DIM = 4
    NOMINAL = e2.sample_maze(319999)  # development maze, outside every pool
    _sims = {}

    @staticmethod
    def unit_from_spec(spec):
        return e2.Maze(tuple(tuple(r) for r in spec["cells"]))

    @staticmethod
    def collect(unit, episodes, length, rng, size=64):
        return e2.collect(unit, episodes, length, rng, size)

    @classmethod
    def sim(cls, unit):
        if unit not in cls._sims:
            cls._sims[unit] = e2.Sim(unit)
        return cls._sims[unit]

    @classmethod
    def render_many(cls, units, states):
        out = []
        for u, s in zip(units, states):
            sim = cls.sim(u)
            sim.set(np.asarray(s, np.float64))
            out.append(sim.image())
        return np.stack(out)

    @classmethod
    def step(cls, unit, state, action):
        sim = cls.sim(unit)
        sim.set(np.asarray(state, np.float64))
        return sim.step(action)

    BUDGET = 50

    @staticmethod
    def success(state, target, unit=None):
        return bool(np.linalg.norm(np.asarray(state)[:2] - np.asarray(target)[:2]) < e2.SUCCESS)

    @staticmethod
    def goals(unit, count, rng):
        return e2.goals(unit, count, rng)


class E2R4(E2):
    """E2 with PLDM's step: action repeat 4 (20 MuJoCo substeps per step)."""

    name = "e2r4"
    _sims = {}
    BUDGET = 200

    @staticmethod
    def collect(unit, episodes, length, rng, size=64):
        return e2.collect(unit, episodes, length, rng, size, substeps=4 * e2.SUBSTEPS)

    @classmethod
    def sim(cls, unit):
        if unit not in cls._sims:
            cls._sims[unit] = e2.Sim(unit, substeps=4 * e2.SUBSTEPS)
        return cls._sims[unit]


class E3:
    name = "e3"
    ACTION_DIM = 2
    STATE_DIM = 7
    NOMINAL = e3.Shape(e3.canonical({(0, 0), (1, 0), (2, 0), (1, 1), (1, 2)}))  # T pentomino
    SIZE = 64
    _sims = {}

    @staticmethod
    def unit_from_spec(spec):
        return e3.Shape(tuple(tuple(c) for c in spec["cells"]))

    @staticmethod
    def collect(unit, episodes, length, rng, size=64):
        return e3.collect(unit, episodes, length, rng, size)

    @classmethod
    def sim(cls, unit):
        if unit not in cls._sims:
            cls._sims[unit] = e3.Sim(unit)
        return cls._sims[unit]

    @classmethod
    def render_many(cls, units, states, pusher=True):
        return np.stack([e3.render(u, np.asarray(s), cls.SIZE, pusher) for u, s in zip(units, states)])

    @classmethod
    def step(cls, unit, state, action):
        sim = cls.sim(unit)
        sim.set(np.asarray(state, np.float64))
        return sim.step(action)

    BUDGET = 50

    @staticmethod
    def success(state, target, unit=None):
        return e3.pose_error(state, target, unit.symmetry if unit else 1) < 1

    @staticmethod
    def goals(unit, count, rng):
        return e3.goals(unit, count, rng)


class E3B(E3):
    """E3 at Push-T proportions: cell 40 px, so the T pentomino spans 120 px of the
    512 px arena, as Push-T's T does (pusher radius 15 in both). Physics, actions,
    tolerances (20 px, 20 deg) and budget are unchanged from E3 v1."""

    name = "e3b"
    CELL = 40.0
    NOMINAL = e3.Shape(E3.NOMINAL.cells, cell=40.0)
    _sims = {}

    @staticmethod
    def unit_from_spec(spec):
        return e3.Shape(tuple(tuple(c) for c in spec["cells"]), cell=float(spec.get("cell", 40.0)))


REGISTRY = {"e1": E1, "e2": E2, "e2r4": E2R4, "e3": E3, "e3b": E3B}


def get(name):
    if name == "dcs_reacher":  # imported lazily: needs dm_control and the DCS wrapper (benchmark go/no-go only)
        from icml27.diversity.dcs_env import DCSReacher

        return DCSReacher
    return REGISTRY[name]
