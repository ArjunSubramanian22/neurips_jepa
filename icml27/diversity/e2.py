"""E2: diverse PointMaze in MuJoCo, following PLDM's public description.

PLDM (arXiv 2502.14819, Sec. 4.8 and App. C.2) builds on D4RL PointMaze:
layouts permute walls in a 4x4 interior grid with 50-75% open cells that are
all connected, observations are a top-down 64x64 RGB view, actions are 2-D
accelerations with action repeat 4 on top of D4RL's frame skip 5, episodes
last 100 steps and start/goal cells are at least three cells apart. The MJCF
below reproduces D4RL's point_maze model (as copied in jepa-wms, MIT header)
with the installed mujoco bindings. Layout seeds start at 320000.
"""

from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

INTERIOR = 4
SIZE = INTERIOR + 2
D4RL_FRAME_SKIP = 5
SUBSTEPS = 5  # one D4RL step (frame_skip 5); a 5-step action block ~ one PLDM step (repeat 4)
FIRST_SEED = 320000
SUCCESS = 0.5  # half a cell, in maze units; fixed before any result
IMAGE = 64


@dataclass(frozen=True)
class Maze:
    cells: tuple  # INTERIOR x INTERIOR tuple of 0 (open) / 1 (wall), row = x index

    def grid(self):
        g = np.ones((SIZE, SIZE), np.int8)
        g[1:-1, 1:-1] = np.array(self.cells, np.int8)
        return g

    def key(self):
        return "".join("#" if c else "O" for row in self.cells for c in row)

    def to_dict(self):
        return {"cells": [list(r) for r in self.cells]}


def connected(open_mask):
    cells = list(zip(*np.nonzero(open_mask)))
    if not cells:
        return False
    seen, queue = {cells[0]}, deque([cells[0]])
    while queue:
        i, j = queue.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + di, j + dj)
            if 0 <= n[0] < open_mask.shape[0] and 0 <= n[1] < open_mask.shape[1] and open_mask[n] and n not in seen:
                seen.add(n)
                queue.append(n)
    return len(seen) == len(cells)


def sample_maze(seed):
    rng = np.random.default_rng(seed)
    while True:
        k = int(rng.integers(8, 13))  # 50-75% of 16 cells open
        flat = np.ones(INTERIOR * INTERIOR, np.int8)
        flat[rng.choice(INTERIOR * INTERIOR, k, replace=False)] = 0
        cells = flat.reshape(INTERIOR, INTERIOR)
        if connected(cells == 0):
            return Maze(tuple(tuple(int(c) for c in r) for r in cells))


def distance(a, b):
    """Map edit distance: number of interior cells that differ."""
    return int((np.array(a.cells) != np.array(b.cells)).sum())


def cell_paths(maze, goal_cell):
    """BFS distances (in cells) over open cells to a goal cell."""
    g = maze.grid()
    dist = np.full(g.shape, np.inf)
    dist[goal_cell] = 0
    queue = deque([goal_cell])
    while queue:
        i, j = queue.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + di, j + dj)
            if g[n] == 0 and dist[n] == np.inf:
                dist[n] = dist[i, j] + 1
                queue.append(n)
    return dist


def xml(maze):
    walls = []
    g = maze.grid()
    for w in range(SIZE):
        for h in range(SIZE):
            if g[w, h]:
                walls.append(
                    f'<geom conaffinity="1" type="box" name="wall_{w}_{h}" material="wall" '
                    f'pos="{w + 1.0} {h + 1.0} 0" size="0.5 0.5 0.2"/>'
                )
    center = (SIZE + 1) / 2
    return f"""
<mujoco model="point_maze">
  <compiler inertiafromgeom="true" angle="radian" coordinate="local"/>
  <option timestep="0.01" gravity="0 0 0" iterations="20" integrator="Euler"/>
  <default>
    <joint damping="1" limited="false"/>
    <geom friction=".5 .1 .1" density="1000" margin="0.002" condim="1" contype="2" conaffinity="1"/>
  </default>
  <asset>
    <texture type="2d" name="groundplane" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="100" height="100"/>
    <material name="groundplane" texture="groundplane" texrepeat="20 20"/>
    <material name="wall" rgba=".7 .5 .3 1"/>
  </asset>
  <visual>
    <headlight ambient=".4 .4 .4" diffuse=".8 .8 .8" specular="0.1 0.1 0.1"/>
    <map znear="0.01"/>
    <global offwidth="{IMAGE}" offheight="{IMAGE}"/>
  </visual>
  <worldbody>
    <geom name="ground" size="40 40 0.25" pos="0 0 -0.1" type="plane" contype="1" conaffinity="0" material="groundplane"/>
    <camera name="top" pos="{center} {center} 9.2" xyaxes="1 0 0 0 1 0" fovy="40"/>
    <body name="particle" pos="1.2 1.2 0">
      <geom name="particle_geom" type="sphere" size="0.1" rgba="0 0 1 0" contype="1"/>
      <site name="particle_site" pos="0 0 0" size="0.2" rgba="0.3 0.6 0.3 1"/>
      <joint name="ball_x" type="slide" pos="0 0 0" axis="1 0 0"/>
      <joint name="ball_y" type="slide" pos="0 0 0" axis="0 1 0"/>
    </body>
    {''.join(walls)}
  </worldbody>
  <actuator>
    <motor joint="ball_x" ctrlrange="-1 1" ctrllimited="true" gear="100"/>
    <motor joint="ball_y" ctrlrange="-1 1" ctrllimited="true" gear="100"/>
  </actuator>
</mujoco>"""


class Sim:
    """One maze: physics plus a 64-pixel top-down renderer."""

    def __init__(self, maze, render=True, substeps=SUBSTEPS):
        self.maze = maze
        self.substeps = substeps
        self.model = mujoco.MjModel.from_xml_string(xml(maze))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, IMAGE, IMAGE) if render else None

    def set(self, state):
        self.data.qpos[:] = state[:2]
        self.data.qvel[:] = state[2:]
        mujoco.mj_forward(self.model, self.data)

    def step(self, action):
        self.data.ctrl[:] = np.clip(action, -1, 1)
        for _ in range(self.substeps // D4RL_FRAME_SKIP):
            # D4RL MazeEnv.step clips velocity to [-5, 5] before every frame-skip-5 step.
            self.data.qvel[:] = np.clip(self.data.qvel, -5.0, 5.0)
            mujoco.mj_step(self.model, self.data, nstep=D4RL_FRAME_SKIP)
        mujoco.mj_forward(self.model, self.data)  # refresh kinematics so images match qpos
        return np.r_[self.data.qpos, self.data.qvel].copy()

    def image(self):
        self.renderer.update_scene(self.data, camera="top")
        return self.renderer.render().copy()

    def free_cells(self):
        g = self.maze.grid()
        return [(i, j) for i in range(SIZE) for j in range(SIZE) if g[i, j] == 0]


BODY_OFFSET = 1.2  # the particle body sits at (1.2, 1.2); slide joints are relative


def cell_center(cell):
    """Joint coordinates (the state) of a cell center; walls sit at cell + 1."""
    return np.array([cell[0] + 1.0 - BODY_OFFSET, cell[1] + 1.0 - BODY_OFFSET])


def cell_of(qpos):
    return int(np.floor(qpos[0] + BODY_OFFSET - 0.5)), int(np.floor(qpos[1] + BODY_OFFSET - 0.5))


def collect(maze, episodes, length, rng, size=IMAGE, substeps=SUBSTEPS):
    """Random-action episodes from random open cells with small random velocity (PLDM)."""
    sim = Sim(maze, substeps=substeps)
    cells = sim.free_cells()
    states = np.empty((episodes, length + 1, 4), np.float32)
    actions = rng.uniform(-1, 1, size=(episodes, length, 2)).astype(np.float32)
    frames = np.empty((episodes, length + 1, size, size, 3), np.uint8)
    for e in range(episodes):
        c = cells[rng.integers(len(cells))]
        pos = cell_center(c) + rng.uniform(-0.3, 0.3, 2)
        speed = rng.uniform(0, 5)
        angle = rng.uniform(0, 2 * np.pi)
        sim.set(np.r_[pos, speed * np.cos(angle), speed * np.sin(angle)])
        states[e, 0] = np.r_[sim.data.qpos, sim.data.qvel]
        frames[e, 0] = sim.image()
        for t in range(length):
            states[e, t + 1] = sim.step(actions[e, t])
            frames[e, t + 1] = sim.image()
    return states, actions, frames


# ------------------------------------------------------- privileged search

FINE = 0.05


class Geodesic:
    """Shortest path length (joint units) to a goal, on a 0.05 lattice that
    keeps the 0.1 ball radius plus contact margin clear of every wall box."""

    def __init__(self, maze, goal):
        import heapq

        g = maze.grid()
        # Joint coordinates span walls at cell+1-1.2 +- 0.5.
        lo, hi = -0.7, SIZE - 0.7
        xs = np.arange(lo, hi + 1e-9, FINE)
        self.xs = xs
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        wx, wy = gx + BODY_OFFSET, gy + BODY_OFFSET  # world
        ok = np.ones(gx.shape, bool)
        clear = 0.1 + 0.02
        for w in range(SIZE):
            for h in range(SIZE):
                if g[w, h]:
                    ok &= ~((np.abs(wx - (w + 1)) < 0.5 + clear) & (np.abs(wy - (h + 1)) < 0.5 + clear))
        n = len(xs)
        dist = np.full((n, n), np.inf)
        start = self.index(goal)
        dist[start] = 0
        heap = [(0.0, start)]
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        while heap:
            d, (i, j) = heapq.heappop(heap)
            if d > dist[i, j]:
                continue
            for di, dj in moves:
                a, b = i + di, j + dj
                if 0 <= a < n and 0 <= b < n and ok[a, b] and ok[i, b] and ok[a, j]:
                    c = d + FINE * np.hypot(di, dj)
                    if c < dist[a, b]:
                        dist[a, b] = c
                        heapq.heappush(heap, (c, (a, b)))
        self.dist = dist
        self.ok = ok

    def index(self, p):
        return tuple(int(np.clip(np.rint((p[k] - self.xs[0]) / FINE), 0, len(self.xs) - 1)) for k in range(2))

    def __call__(self, p):
        d = self.dist[self.index(p)]
        if np.isfinite(d):
            return d
        # Contact can push the ball onto a cleared cell; use the nearest finite.
        i, j = self.index(p)
        w = self.dist[max(0, i - 3) : i + 4, max(0, j - 3) : j + 4]
        return float(w[np.isfinite(w)].min()) + 3 * FINE if np.isfinite(w).any() else 1e3


def privileged_rollout(maze, start, goal, budget, rng, samples=128, horizon=3):
    """MPC with true dynamics and true shortest-path cost (random shooting)."""
    sim = Sim(maze, render=False)
    field = Geodesic(maze, goal[:2])
    state = np.asarray(start, np.float64)
    for t in range(budget):
        best, best_cost = None, np.inf
        acts = rng.uniform(-1, 1, (samples, horizon, 2))
        acts[0] = 0
        for k in range(samples):
            sim.set(state)
            for h in range(horizon):
                s = sim.step(acts[k, h])
            c = field(s[:2]) + 0.05 * np.linalg.norm(s[2:])
            if c < best_cost:
                best, best_cost = acts[k, 0], c
        sim.set(state)
        state = sim.step(best)
        if np.linalg.norm(state[:2] - goal[:2]) < SUCCESS:
            return True, t + 1
    return False, budget


def goals(maze, count, rng):
    """Start and goal cells at least three cells apart (PLDM), stratified by
    BFS cell distance: 3-4, 5-6, 7+."""
    strata = ((3, 5), (5, 7), (7, 99))
    cells = Sim(maze, render=False).free_cells()
    per = [count // 3 + (i < count % 3) for i in range(3)]
    found = [[] for _ in range(3)]
    available = set()
    for gcell in cells:
        d = cell_paths(maze, gcell)
        for scell in cells:
            for k, (a, b) in enumerate(strata):
                if a <= d[scell] < b:
                    available.add(k)
    tries = 0
    while any(len(f) < n for k, (f, n) in enumerate(zip(found, per)) if k in available) and tries < 100000:
        tries += 1
        s, g = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        d = cell_paths(maze, g)[s]
        for k, (a, b) in enumerate(strata):
            if a <= d < b and len(found[k]) < per[k]:
                sp = cell_center(s) + rng.uniform(-0.25, 0.25, 2)
                gp = cell_center(g) + rng.uniform(-0.25, 0.25, 2)
                found[k].append((np.r_[sp, 0.0, 0.0], np.r_[gp, 0.0, 0.0], float(d), k))
    return [x for f in found for x in f]
