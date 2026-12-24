"""E3: Push-T with procedural polyomino blocks.

A fresh pymunk implementation of Push-T mechanics (written here, not copied
from the CC BY-NC jepa-wms environment): a 512-pixel arena, a kinematic disk
pusher of radius 15 driven by a PD controller (kp 100, kv 20) at 100 Hz with
10 Hz control. pymunk damping is 0, i.e. bodies keep no velocity between
substeps (quasi-static pushing, as in the original Push-T), so the 7-dim state
(pusher, block pose, pusher velocity) is a complete simulator state. Actions are relative pusher
targets in [-1, 1] scaled by 30 pixels. The block is a uniform-density union
of 24-pixel squares (one convex box per cell, unit mass). Only shape varies;
mass, friction and center of gravity stay fixed. Shape seeds start at 340000.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pymunk

WORLD, CELL, PUSHER = 512, 24.0, 15.0
SIM_HZ, CONTROL_HZ, KP, KV, ACTION_SCALE = 100, 10, 100.0, 20.0, 30.0
FIRST_SEED = 340000
POSITION_TOL, ANGLE_TOL = 20.0, np.deg2rad(20.0)  # 2612.07580's success scale


# ---------------------------------------------------------------- shapes


def canonical(cells):
    """Free-polyomino canonical form: minimum over 8 symmetries, translated to origin."""
    cells = np.array(sorted(cells))
    forms = []
    for k in range(4):
        for flip in (False, True):
            c = cells.copy()
            if flip:
                c[:, 0] = -c[:, 0]
            for _ in range(k):
                c = np.stack([-c[:, 1], c[:, 0]], 1)
            c -= c.min(0)
            forms.append(tuple(sorted(map(tuple, c.tolist()))))
    return min(forms)


def rotations(cells):
    """Order of rotational symmetry (1, 2 or 4) of a fixed polyomino."""
    base = tuple(sorted(map(tuple, (np.array(cells) - np.array(cells).min(0)).tolist())))
    order = 0
    c = np.array(cells)
    for k in range(4):
        r = c.copy()
        for _ in range(k):
            r = np.stack([-r[:, 1], r[:, 0]], 1)
        r -= r.min(0)
        order += tuple(sorted(map(tuple, r.tolist()))) == base
    return order


def sample_shape(seed, size=None, sizes=(4, 5, 6, 7, 8)):
    """Random connected polyomino by growth from a seed cell."""
    rng = np.random.default_rng(seed)
    n = int(size if size is not None else rng.choice(sizes))
    cells = {(0, 0)}
    while len(cells) < n:
        frontier = sorted({(x + dx, y + dy) for x, y in cells for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))} - cells)
        cells.add(frontier[rng.integers(len(frontier))])
    return Shape(canonical(cells))


@dataclass(frozen=True)
class Shape:
    cells: tuple
    cell: float = CELL  # side of one square in world pixels; E3 v1 uses 24, E3b (Push-T proportions) 40

    def to_dict(self):
        d = {"cells": [list(c) for c in self.cells]}
        if self.cell != CELL:
            d["cell"] = self.cell
        return d

    @property
    def local(self):
        """Cell centers in the body frame (centroid at origin), pixels."""
        c = (np.array(self.cells, float) + 0.5) * self.cell
        return c - c.mean(0)

    @property
    def symmetry(self):
        return rotations(self.cells)


def overlap(a, b):
    """Aligned shape overlap: max IoU over rotations and translations (cells)."""
    A = set(a.cells)
    best = 0.0
    for k in range(4):
        r = np.array(b.cells)
        for _ in range(k):
            r = np.stack([-r[:, 1], r[:, 0]], 1)
        for flip in (False, True):
            q = r.copy()
            if flip:
                q[:, 0] = -q[:, 0]
            q -= q.min(0)
            for dx in range(-8, 9):
                for dy in range(-8, 9):
                    B = {(x + dx, y + dy) for x, y in q.tolist()}
                    best = max(best, len(A & B) / len(A | B))
    return best


# ---------------------------------------------------------------- physics


class Sim:
    def __init__(self, shape):
        self.shape = shape
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        for a, b in (((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))):
            self.space.add(pymunk.Segment(self.space.static_body, a, b, 2))
        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.space.add(self.agent, pymunk.Circle(self.agent, PUSHER))
        h = shape.cell / 2
        boxes = [[(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)] for x, y in shape.local]
        polys = [pymunk.Poly(None, b) for b in boxes]
        moment = sum(pymunk.moment_for_poly(1.0 / len(boxes), b) for b in boxes)
        self.block = pymunk.Body(1.0, moment)
        for p in polys:
            p.body = self.block
        self.space.add(self.block, *polys)

    def set(self, state):
        """state: pusher x, y, block x, y, angle, pusher vx, vy."""
        self.agent.position = tuple(state[:2])
        self.agent.velocity = tuple(state[5:7])
        self.block.angle = float(state[4])
        self.block.position = tuple(state[2:4])
        self.block.velocity = (0, 0)
        self.block.angular_velocity = 0

    def get(self):
        return np.r_[self.agent.position, self.block.position, self.block.angle, self.agent.velocity]

    def step(self, action):
        target = self.agent.position + pymunk.Vec2d(*np.clip(action, -1, 1)) * ACTION_SCALE
        dt = 1.0 / SIM_HZ
        for _ in range(SIM_HZ // CONTROL_HZ):
            acc = KP * (target - self.agent.position) + KV * (pymunk.Vec2d(0, 0) - self.agent.velocity)
            self.agent.velocity += acc * dt
            self.space.step(dt)
        return self.get()


def pose_error(state, goal, symmetry):
    """(position error / 20 px, symmetry-aware angle error / 20 deg); success if max < 1."""
    pos = np.linalg.norm(np.asarray(state[2:4]) - np.asarray(goal[2:4]))
    period = 2 * np.pi / symmetry
    d = (state[4] - goal[4]) % period
    ang = min(d, period - d)
    return max(pos / POSITION_TOL, ang / ANGLE_TOL)


# ---------------------------------------------------------------- render


def render(shape, state, size=64, pusher=True, ss=4):
    """Anti-aliased top-down image: white floor, slate block, royal-blue pusher."""
    s = size * ss
    k = s / WORLD
    img = np.full((s, s, 3), 255, np.uint8)
    c, si = np.cos(state[4]), np.sin(state[4])
    rot = np.array([[c, -si], [si, c]])
    h = shape.cell / 2
    for x, y in shape.local:
        sq = np.array([(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]) @ rot.T + state[2:4]
        cv2.fillPoly(img, [np.rint(sq * k).astype(np.int32)], (119, 136, 153))
    if pusher:
        cv2.circle(img, tuple(np.rint(np.asarray(state[:2]) * k).astype(int)), int(round(PUSHER * k)), (65, 105, 225), -1)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- data


def initial_state(shape, rng):
    angle = rng.uniform(-np.pi, np.pi)
    pos = rng.uniform(180, 332, 2)
    extent = np.abs(shape.local).max() + shape.cell
    for _ in range(100):
        p = pos + rng.uniform(-1, 1, 2) * (extent + 40)
        if np.linalg.norm(p - pos) > extent * 0.8 + PUSHER:
            break
    return np.r_[p, pos, angle, 0.0, 0.0]


def scripted_policy(sim, rng, state_t):
    """Weak pushing policy: head to a random contact point, push through, repeat."""
    target, steps = state_t
    if target is None or steps <= 0:
        c, si = np.cos(sim.block.angle), np.sin(sim.block.angle)
        cell = sim.shape.local[rng.integers(len(sim.shape.local))]
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        contact = np.array(sim.block.position) + np.array([[c, -si], [si, c]]) @ cell - direction * (sim.shape.cell + PUSHER + 5)
        target, steps = (contact, direction), int(rng.integers(6, 14))
    contact, direction = target
    pos = np.array(sim.agent.position)
    to = contact - pos
    if np.linalg.norm(to) > 12 and steps > 4:
        a = to / max(np.linalg.norm(to), 1e-6) * min(1.0, np.linalg.norm(to) / ACTION_SCALE)
    else:
        a = direction * 0.7
    a = np.clip(a + rng.normal(0, 0.3, 2), -1, 1)
    return a, (target, steps - 1)


def collect(shape, episodes, length, rng, size=64):
    sim = Sim(shape)
    states = np.empty((episodes, length + 1, 7), np.float32)
    actions = np.empty((episodes, length, 2), np.float32)
    frames = np.empty((episodes, length + 1, size, size, 3), np.uint8)
    for e in range(episodes):
        s = initial_state(shape, rng)
        sim.set(s)
        policy_state = (None, 0)
        states[e, 0] = sim.get()
        frames[e, 0] = render(shape, states[e, 0], size)
        for t in range(length):
            if rng.random() < 0.15:
                a = rng.uniform(-1, 1, 2)
            else:
                a, policy_state = scripted_policy(sim, rng, policy_state)
            states[e, t + 1] = sim.step(a)
            actions[e, t] = a
            frames[e, t + 1] = render(shape, states[e, t + 1], size)
    return states, actions, frames


# ------------------------------------------------- goals and privileged MPC

STRATA = ((1.5, 3.0), (3.0, 5.0), (5.0, np.inf))
WITNESS = 25


def goals(shape, count, rng):
    """Goal = state after 25 scripted steps from a fresh start (LeWM-style
    future-frame goals). Stratified by initial pose error."""
    sim = Sim(shape)
    per = [count // 3 + (i < count % 3) for i in range(3)]
    found = [[] for _ in range(3)]
    tries = 0
    while any(len(f) < n for f, n in zip(found, per)) and tries < 20000:
        tries += 1
        s = initial_state(shape, rng)
        sim.set(s)
        start = sim.get()
        ps = (None, 0)
        for _ in range(WITNESS):
            a, ps = scripted_policy(sim, rng, ps)
            g = sim.step(a)
        e = pose_error(start, g, shape.symmetry)
        inside = (g[2:4] > 60).all() and (g[2:4] < WORLD - 60).all()
        for k, (a_, b_) in enumerate(STRATA):
            if inside and a_ <= e < b_ and len(found[k]) < per[k]:
                found[k].append((start, g, float(e), k))
    return [x for f in found for x in f]


def privileged_rollout(shape, start, goal, budget, rng, samples=96, horizon=5, iterations=3):
    """CEM with the true simulator and true pose cost; replans every step."""
    sim = Sim(shape)
    state = np.asarray(start, np.float64)
    mean = np.zeros((horizon, 2))
    for t in range(budget):
        std = np.full((horizon, 2), 0.7)
        for _ in range(iterations):
            acts = np.clip(mean + std * rng.normal(size=(samples, horizon, 2)), -1, 1)
            cost = np.empty(samples)
            for k in range(samples):
                sim.set(state)
                best = np.inf
                for h in range(horizon):
                    s = sim.step(acts[k, h])
                    pe = pose_error(s, goal, shape.symmetry)
                    best = min(best, pe + 0.002 * np.linalg.norm(s[:2] - s[2:4]))
                cost[k] = best
            elite = acts[np.argsort(cost)[:12]]
            mean, std = elite.mean(0), elite.std(0) + 0.05
        sim.set(state)
        state = sim.step(mean[0])
        mean = np.r_[mean[1:], np.zeros((1, 2))]
        if pose_error(state, goal, shape.symmetry) < 1:
            return True, t + 1
    return False, budget
