"""E1: procedural TwoRoom.

Geometry, collision rule, speed, agent radius and colors follow
stable_worldmodel's TwoRoom-v1 (224-pixel coordinates). One extension adds a
wall offset along its axis. Observations are rendered directly at 64 pixels.
A layout unit is (axis, wall center, thickness, doors). Layout seeds start
at 310000. Training and interpolation units have one or two doors.
Extrapolation units have three doors, a topology absent from training.
"""

import heapq
from dataclasses import asdict, dataclass

import numpy as np

WORLD, IMAGE = 224, 64
BORDER, RADIUS, SPEED, DOOR_MARGIN, SUCCESS = 14.0, 7.0, 5.0, 1.75, 16.0
SCALE = IMAGE / WORLD
FIRST_SEED = 310000
GRID = 2.0  # privileged search resolution in world pixels


@dataclass(frozen=True)
class Layout:
    axis: int  # 1: vertical wall at x = center, 0: horizontal wall at y = center
    center: int
    thickness: int
    doors: tuple  # ((position, half_size), ...)

    def to_dict(self):
        return asdict(self)


NOMINAL = Layout(axis=1, center=112, thickness=10, doors=((49, 14),))


def sample_layout(seed, doors=None):
    """Draw one layout from its seed. Three doors only when asked."""
    rng = np.random.default_rng(seed)
    axis = int(rng.integers(2))
    center = int(rng.choice(np.arange(84, 141, 4)))
    thickness = int(rng.choice(np.arange(8, 21, 2)))
    n = int(doors if doors is not None else rng.integers(1, 3))
    for _ in range(1000):
        sizes = rng.integers(9, 21, size=n)
        lo, hi = BORDER + sizes, WORLD - BORDER - sizes
        pos = np.array([rng.integers(int(a), int(b) + 1) for a, b in zip(lo, hi)])
        order = np.argsort(pos)
        pos, sizes = pos[order], sizes[order]
        gaps = pos[1:] - sizes[1:] - (pos[:-1] + sizes[:-1])
        if (gaps >= 12).all():
            return Layout(axis, center, thickness, tuple((int(p), int(s)) for p, s in zip(pos, sizes)))
    raise ValueError(seed)


# ---------------------------------------------------------------- dynamics


def step(layout, pos, action):
    """Vectorized TwoRoom transition with the released collision rule."""
    pos = np.asarray(pos, dtype=np.float64)
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    nxt = pos + a * SPEED
    lo, hi = BORDER + RADIUS, WORLD - BORDER - RADIUS
    nxt = np.clip(nxt, lo, hi)
    u_axis = 0 if layout.axis == 1 else 1
    v_axis = 1 - u_axis
    u1, u2, v2 = pos[..., u_axis], nxt[..., u_axis].copy(), nxt[..., v_axis]
    half = layout.thickness // 2
    c = float(layout.center)
    door = np.zeros(v2.shape, dtype=bool)
    for p, s in layout.doors:
        door |= (p - s - DOOR_MARGIN <= v2) & (v2 <= p + s + DOOR_MARGIN)
    low_side = u1 < c
    left = c - half - RADIUS
    right = c + half + RADIUS
    u2 = np.where(low_side & (u2 > left) & ~door, left - 0.5, u2)
    u2 = np.where(~low_side & (u2 < right) & ~door, right + 0.5, u2)
    nxt[..., u_axis] = u2
    return nxt


def passable(layout, pos):
    """Positions the dynamics can occupy, including inside a doorway."""
    pos = np.asarray(pos, dtype=np.float64)
    v = pos[..., 1 if layout.axis == 1 else 0]
    door = np.zeros(v.shape, dtype=bool)
    for p, s in layout.doors:
        door |= (p - s - DOOR_MARGIN <= v) & (v <= p + s + DOOR_MARGIN)
    lo, hi = BORDER + RADIUS, WORLD - BORDER - RADIUS
    return ((pos >= lo) & (pos <= hi)).all(-1) & (free(layout, pos) | door)


def free(layout, pos):
    """A start or goal position the released constraint would accept."""
    pos = np.asarray(pos, dtype=np.float64)
    u = pos[..., 0 if layout.axis == 1 else 1]
    half = layout.thickness // 2
    inside = (layout.center - half - RADIUS <= u) & (u <= layout.center + half + RADIUS)
    lo, hi = BORDER + RADIUS, WORLD - BORDER - RADIUS
    bounds = ((pos >= lo) & (pos <= hi)).all(-1)
    return bounds & ~inside


# ---------------------------------------------------------------- rendering

_CENTERS = (np.arange(IMAGE) + 0.5) / SCALE - 0.5


def background(layout):
    """Static walls at 224 pixels, area-averaged to 64 pixels."""
    g = np.arange(WORLD, dtype=np.float32)
    gx, gy = np.meshgrid(g, g)
    half = layout.thickness // 2
    coord = gx if layout.axis == 1 else gy
    along = gy if layout.axis == 1 else gx
    stripe = (coord >= layout.center - half) & (coord <= layout.center + half)
    span = np.zeros_like(stripe)
    for p, s in layout.doors:
        span |= (along >= p - s) & (along <= p + s)
    wall = stripe & ~span
    b, t = int(BORDER), 4
    wall[:, b - t : b] = True
    wall[:, WORLD - b : WORLD - b + t] = True
    wall[b - t : b, :] = True
    wall[WORLD - b : WORLD - b + t, :] = True
    img = np.where(wall, 0.0, 255.0).astype(np.float32)
    # 224 / 64 = 3.5: average over exact fractional pixel footprints.
    weights = _area_matrix()
    small = weights @ img @ weights.T
    return np.repeat(small[..., None], 3, axis=-1)


def _area_matrix():
    m = np.zeros((IMAGE, WORLD), dtype=np.float32)
    for i in range(IMAGE):
        a, b = i / SCALE, (i + 1) / SCALE
        for j in range(int(np.floor(a)), int(np.ceil(b))):
            m[i, j] = min(b, j + 1) - max(a, j)
    return m / m.sum(1, keepdims=True)


def render(back, pos):
    """Red Gaussian agent (std = radius) blended over the static layout.

    pos: (..., 2) world pixels. Returns (..., 64, 64, 3) uint8.
    """
    pos = np.asarray(pos, dtype=np.float32)
    dx = _CENTERS[None, :] - pos[..., 0, None]
    dy = _CENTERS[None, :] - pos[..., 1, None]
    ax = np.exp(-dx**2 / (2 * RADIUS**2))
    ay = np.exp(-dy**2 / (2 * RADIUS**2))
    alpha = ay[..., :, None] * ax[..., None, :]
    alpha = alpha / alpha.max(axis=(-2, -1), keepdims=True)
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    out = back * (1 - alpha[..., None]) + red * alpha[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------- privileged search


class Geodesic:
    """Shortest feasible path lengths, in world pixels, on a 2-pixel lattice.

    Edges connect neighboring lattice points when the true transition from
    one reaches the other, so the field respects the collision rule.
    """

    def __init__(self, layout, goal):
        self.layout = layout
        xs = np.arange(BORDER + RADIUS, WORLD - BORDER - RADIUS + 1e-6, GRID)
        self.xs = xs
        n = len(xs)
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        pts = np.stack([gx, gy], -1)
        ok = passable(layout, pts)
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        dist = np.full((n, n), np.inf)
        g = self.index(goal)
        dist[g] = 0.0
        heap = [(0.0, g)]
        # Reverse Dijkstra: p -> q is an edge if the true step from p toward q lands at q.
        while heap:
            d, (i, j) = heapq.heappop(heap)
            if d > dist[i, j]:
                continue
            for di, dj in moves:
                a, b = i - di, j - dj
                if not (0 <= a < n and 0 <= b < n) or not ok[a, b]:
                    continue
                cost = d + GRID * np.hypot(di, dj)
                if cost >= dist[a, b]:
                    continue
                landed = step(layout, pts[a, b], np.array([di, dj]) * GRID / SPEED)
                if np.abs(landed - pts[i, j]).max() < 1e-6:
                    dist[a, b] = cost
                    heapq.heappush(heap, (cost, (a, b)))
        self.dist = dist

    def index(self, p):
        i = int(np.clip(np.rint((p[0] - self.xs[0]) / GRID), 0, len(self.xs) - 1))
        j = int(np.clip(np.rint((p[1] - self.xs[0]) / GRID), 0, len(self.xs) - 1))
        return i, j

    def __call__(self, p):
        p = np.atleast_2d(p)
        return np.array([self.dist[self.index(q)] for q in p])


def privileged_action(layout, field, pos, samples=64, rng=None):
    """True dynamics, true shortest-path cost: best of sampled unit actions."""
    angles = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    acts = np.stack([np.cos(angles), np.sin(angles)], -1)
    acts = np.concatenate([acts, np.clip(acts * np.sqrt(2), -1, 1)])
    nxt = step(layout, np.broadcast_to(pos, acts.shape), acts)
    d = field(nxt)
    return acts[int(np.argmin(d))]


# ---------------------------------------------------------------- policy


def waypoint(layout, pos, goal):
    """Door-seeking target used by the noisy expert data policy."""
    ua = 0 if layout.axis == 1 else 1
    c = layout.center
    if (pos[ua] < c) == (goal[ua] < c):
        return goal
    v = pos[1 - ua]
    p, s = min(layout.doors, key=lambda d: abs(d[0] - v))
    half = layout.thickness // 2
    side = -1 if pos[ua] < c else 1
    target = np.empty(2)
    target[1 - ua] = p
    if abs(v - p) > max(s - RADIUS, 1):
        target[ua] = c + side * (half + RADIUS + 4)
    else:
        target[ua] = c - side * (half + RADIUS + 6)
    return target


def collect(layout, episodes, length, rng, noise=0.9):
    """Noisy door-seeking expert episodes, matching the released data style."""
    lo, hi = BORDER + RADIUS, WORLD - BORDER - RADIUS
    def draw(k):
        out = np.empty((0, 2))
        while len(out) < k:
            p = rng.uniform(lo, hi, size=(4 * k, 2))
            out = np.concatenate([out, p[free(layout, p)]])
        return out[:k]
    pos = draw(episodes)
    goal = draw(episodes)
    states = np.empty((episodes, length + 1, 2), dtype=np.float32)
    actions = np.empty((episodes, length, 2), dtype=np.float32)
    states[:, 0] = pos
    for t in range(length):
        targets = np.stack([waypoint(layout, p, g) for p, g in zip(pos, goal)])
        d = targets - pos
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        a = np.clip(d + rng.normal(0, noise, size=d.shape), -1, 1)
        reached = np.linalg.norm(goal - pos, axis=1) < SUCCESS
        if reached.any():
            goal[reached] = draw(int(reached.sum()))
        pos = step(layout, pos, a)
        actions[:, t] = a
        states[:, t + 1] = pos
    return states, actions
