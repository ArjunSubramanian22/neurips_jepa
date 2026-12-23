"""Held-out maze layouts for geometry and learned scoring under contact."""

import argparse
import json
from collections import deque
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from icml27.hard_room import MOVES
from icml27.layout_diagnosis import ImageRoute, fitted, image_rollout
from icml27.stage5 import budget
from icml27.stage5_domains import Benchmark, Task, pix
from icml27.stage5_followup import Comparison
from icml27.stage5_protocol import THRESHOLD, digest, write_json
from icml27.stage5_report import validate_trace

OUT = Path("/private/tmp/icml-maze-scoring")
REPORT = Path("reports/icml27/maze_scoring")
DOC = Path("docs/ICML_MAZE_SCORING_PROTOCOL.md")
FIRST = 160000
SEEDS = range(FIRST, FIRST + 240)
SMOKE = range(FIRST - 8, FIRST)
ARMS = (
    "anytime",
    "geometry",
    "geometry_anytime",
    "clearance",
    "clearance_anytime",
    "contact_geometry",
)
DIRECT = ("geometry", "clearance", "contact_geometry")
SIZE = 224
RADIUS = 7
UNIT = 5
MACRO = 25
GRID = np.arange(0, SIZE, UNIT)
SIDE = len(GRID)
MOVES_INT = MOVES.numpy().astype(int)
# (left barrier x, right barrier x, first wide/narrow opening, second opening,
#  decoy opening, opening half-height). Each entry is transposed on odd indices.
LAYOUTS = (
    (82, 143, 65, 150, 105, 15),
    (83, 141, 75, 155, 110, 17),
    (86, 137, 70, 150, 115, 16),
    (79, 145, 145, 65, 105, 18),
    (81, 142, 155, 75, 110, 16),
    (87, 138, 150, 70, 100, 17),
    (83, 143, 75, 140, 110, 12),
    (81, 142, 70, 145, 110, 12),
    (85, 139, 85, 155, 120, 12),
    (82, 142, 150, 75, 110, 12),
    (80, 145, 155, 85, 115, 12),
    (86, 140, 145, 65, 95, 12),
)
SMOKE_LAYOUTS = ((84, 144, 80, 145, 105, 15), (80, 141, 80, 140, 115, 12))
ROW, COL = np.indices((SIZE, SIZE), sparse=True)


def layout_id(seed):
    if seed < FIRST:
        return -2 + seed % 2
    return (seed - FIRST) % len(LAYOUTS)


def family(index):
    return "shortcut" if index == -2 or 0 <= index < 6 else "offset"


@cache
def occupancy(index):
    left, right, first, second, decoy, width = (
        SMOKE_LAYOUTS[index + 2] if index < 0 else LAYOUTS[index]
    )
    solid = np.zeros((SIZE, SIZE), dtype=bool)
    solid[:14] = solid[-14:] = True
    solid[:, :14] = solid[:, -14:] = True
    for x, opening in ((left, first), (right, second)):
        solid[:, x - 5 : x + 6] = True
        solid[opening - width : opening + width + 1, x - 5 : x + 6] = False
        if family(index) == "shortcut":
            # The five-pixel opening is a shortcut for a point agent.
            solid[decoy - 2 : decoy + 3, x - 5 : x + 6] = False
    if family(index) == "offset":
        # The staggered baffles expose collisions that change lattice phase.
        baffle = 100 if first < second else 125
        solid[baffle - 3 : baffle + 4, left + 5 : left + 21] = True
        other = 120 if first < second else 105
        solid[other - 3 : other + 4, right - 18 : right - 4] = True
    return solid.T.copy() if index % 2 else solid


def valid_centers(solid):
    return distance_transform_edt(~solid) > RADIUS


def transition_table(free):
    """Macro-action contact, with x before y if diagonal motion hits a wall."""
    gx, gy = np.meshgrid(GRID, GRID, indexing="xy")
    x0, y0 = gx.ravel(), gy.ravel()
    result = []
    for dx, dy in MOVES_INT * UNIT:
        x, y = x0.copy(), y0.copy()
        for _ in range(5):
            xt = (x + dx).clip(0, SIZE - 1)
            yt = (y + dy).clip(0, SIZE - 1)
            diagonal = free[yt, xt]
            x = np.where(diagonal | free[y, xt], xt, x)
            y = np.where(diagonal | free[yt, x], yt, y)
        # All initially free nodes remain on the primitive five-pixel lattice.
        result.append((y // UNIT) * SIDE + x // UNIT)
    return np.stack(result, axis=-1)


@cache
def simulator_table(index):
    return transition_table(valid_centers(occupancy(index)))


@cache
def image_table(mask):
    return transition_table(
        valid_centers(np.frombuffer(mask, dtype=bool).reshape(SIZE, SIZE))
    )


def vertex(x, y):
    return (int(y) // UNIT) * SIDE + int(x) // UNIT


def xy(v):
    return np.array([v % SIDE * UNIT, v // SIDE * UNIT], dtype=np.float32)


def path(table, start, target, cap=14):
    wave = deque([(start, 0)])
    history = {start: (-1, -1)}
    goal_x, goal_y = target
    radius2 = THRESHOLD["room"] ** 2
    while wave:
        v, depth = wave.popleft()
        if (v % SIDE * UNIT - goal_x) ** 2 + (v // SIDE * UNIT - goal_y) ** 2 < radius2:
            result = []
            while v != start:
                v, a = history[v]
                result.append(a)
            return result[::-1]
        if depth == cap:
            continue
        for a, w in enumerate(table[v]):
            w = int(w)
            if w not in history:
                history[w] = (v, a)
                wave.append((w, depth + 1))
    return None


def render(mask, state):
    x, y = state
    alpha = np.exp(-((COL - x) ** 2 + (ROW - y) ** 2) / (2 * RADIUS**2))
    gray = np.where(mask, 0, 255 * (1 - alpha)).astype(np.uint8)
    return pix(np.stack((np.where(mask, 0, 255).astype(np.uint8), gray, gray), axis=-1))


class MazeBenchmark(Benchmark):
    def task(self, seed):
        index = layout_id(seed)
        table, mask = simulator_table(index), occupancy(index)
        rng = np.random.default_rng(seed)
        flip = seed % 2 if seed < FIRST else ((seed - FIRST) // len(LAYOUTS)) % 2
        for attempt in range(512):
            left = (int(rng.integers(6, 12)) * UNIT, int(rng.integers(12, 31)) * UNIT)
            right = (int(rng.integers(34, 40)) * UNIT, int(rng.integers(12, 31)) * UNIT)
            start, goal = (right, left) if flip else (left, right)
            if index % 2:
                start, goal = start[::-1], goal[::-1]
            origin = vertex(*start)
            witness = path(table, origin, goal)
            if witness is not None and len(witness) >= 7:
                break
        else:
            raise ValueError(f"No feasible hard task for {seed}")
        current = origin
        target = np.asarray(goal, dtype=np.float32)

        def reset():
            nonlocal current
            current = origin
            return render(mask, xy(current))

        def move(command):
            nonlocal current
            a = int(torch.where((MOVES == command).all(1))[0].item())
            current = int(table[current, a])
            pos = xy(current)
            return render(mask, pos), pos

        return Task(
            reset,
            move,
            MOVES,
            render(mask, target),
            target,
            xy(origin),
            witness,
            lambda y, g: float(np.linalg.norm(y - g)),
        )


def peak(rgb):
    a = np.asarray(rgb, dtype=np.int16)
    y, x = np.unravel_index(np.argmax(a[..., 0] - a[..., 1]), a.shape[:2])
    return x, y


class ClearanceRoute(ImageRoute):
    def __init__(self, task):
        super().__init__("room", task)
        self.blocked = ~valid_centers(self.blocked)

    def distances(self, image):
        permitted, straight, connected = super().distances(image)
        if connected:
            return permitted, straight, connected
        # With no complete macro-lattice route, compare a local support of
        # collision-free moves within one nominal step of the best one.
        from icml27.layout_diagnosis import centroid

        loc = centroid(image)
        points = (
            loc
            + np.asarray(self.offsets)[:, None, :]
            * MACRO
            * np.linspace(0, 1, 11)[None, :, None]
        )
        x, y = np.moveaxis(np.rint(points).astype(int), -1, 0)
        inside = (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)
        legal = np.all(
            inside & ~self.blocked[y.clip(0, SIZE - 1), x.clip(0, SIZE - 1)], axis=1
        )
        if legal.any():
            best = np.where(legal, straight, np.inf).min()
            permitted = legal & (straight <= best + MACRO)
        return permitted, straight, connected


def rollout(plan, arm):
    task, seed = plan.task, plan.seed
    obs = task.restart()
    if arm == "contact_geometry":
        table = image_table((task.goal[0].max(2) < 40).tobytes())
        target = peak(task.goal[0])
    else:
        router = ClearanceRoute(task)
    steps, connected = [], []
    for stage in range(budget("room", seed)):
        tick = perf_counter()
        if arm == "contact_geometry":
            source = vertex(*peak(obs[0]))
            route = path(table, source, target)
            connected.append(route is not None)
            # If an anomalous camera frame disconnects the contact graph, use
            # the same image-distance surrogate rather than simulator state.
            if route:
                action = route[0]
            else:
                action = int(
                    np.argmin([np.linalg.norm(xy(v) - target) for v in table[source]])
                )
            n = 0
        else:
            permit, straight, full_path = router.distances(obs[0])
            connected.append(bool(full_path))
            if arm == "clearance":
                action = int(np.argmin(np.where(permit, straight, np.inf)))
                n = 0
            else:
                ids, costs = plan.from_model(plan.key(obs), stage)
                support = torch.from_numpy(permit)[ids[:, 0]]
                assert support.any()
                action = int(
                    ids[costs["anytime"].masked_fill(~support, torch.inf).argmin(), 0]
                )
                n = len(ids)
        seconds = perf_counter() - tick
        obs, state = task.move(task.commands[action])
        error = task.error(state, task.target)
        steps.append([action, error, n, seconds, state.tolist()])
        if error < THRESHOLD["room"]:
            break
    return steps, connected


def freeze():
    assert not (OUT / "freeze.json").exists() and not list(
        (OUT / "test").glob("[0-9]*.json")
    )
    bench = MazeBenchmark("room", load_model=False)
    witness = [len(bench.task(seed).witness) for seed in SEEDS]
    lock = {
        "runner": digest(Path(__file__)),
        "protocol": digest(DOC),
        "seeds": list(SEEDS),
        "layouts": LAYOUTS,
        "arms": ARMS,
        "witness_lengths": witness,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "freeze.json", lock)
    write_json(OUT / "freeze.json", lock)


@torch.inference_mode()
def run(smoke, offset, stride):
    if not smoke:
        lock = json.loads((OUT / "freeze.json").read_text())
        assert lock["runner"] == digest(Path(__file__)) and lock["protocol"] == digest(
            DOC
        )
        assert lock["seeds"] == list(SEEDS)
    out = OUT / ("smoke" if smoke else "test")
    out.mkdir(parents=True, exist_ok=True)
    bench = MazeBenchmark("room")
    fit, precision = fitted(bench)
    for seed in (SMOKE if smoke else SEEDS)[offset::stride]:
        file = out / f"{seed}.json"
        if file.exists():
            continue
        task = bench.task(seed)
        plan = Comparison(bench, task, seed, fit, precision)
        runs, connected = {}, {}
        for arm in np.roll(ARMS, seed % len(ARMS)):
            if arm == "anytime":
                runs[arm] = plan.rollout_arm(arm)
            elif arm in ("geometry", "geometry_anytime"):
                runs[arm], connected[arm] = image_rollout(plan, arm)
            else:
                runs[arm], connected[arm] = rollout(plan, arm)
        plan.close()
        index = layout_id(seed)
        write_json(
            file,
            {
                "panel": "room",
                "seed": seed,
                "layout": index,
                "family": family(index),
                "witness": task.witness,
                "budget": budget("room", seed),
                "threshold": THRESHOLD["room"],
                "start": task.start.tolist(),
                "target": task.target.tolist(),
                "runs": runs,
                "route_available": connected,
            },
        )
        print(seed, flush=True)


def verify(smoke, offset, stride):
    folder = OUT / ("smoke" if smoke else "test")
    bench = MazeBenchmark("room", load_model=False)
    selected = list((SMOKE if smoke else SEEDS)[offset::stride])
    errors = []
    for seed in selected:
        case = json.loads((folder / f"{seed}.json").read_text())
        assert case["seed"] == seed and case["layout"] == layout_id(seed)
        errors.append(
            validate_trace(bench, case, seed, expected_arms=ARMS, direct_arms=DIRECT)
        )
    write_json(
        folder / f"replay-{offset}-of-{stride}.json",
        {
            "seeds": selected,
            "episodes": len(selected) * len(ARMS),
            "max_abs_error": max(errors),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("freeze", "run", "verify"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.operation == "freeze":
        freeze()
    else:
        {"run": run, "verify": verify}[a.operation](a.smoke, a.offset, a.stride)


if __name__ == "__main__":
    main()
