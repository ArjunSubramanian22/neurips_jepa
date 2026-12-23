"""Diagnose latent layout transfer and test navigation with image-derived geometry."""

import argparse
import json
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from icml27 import heldout_layouts as earlier
from icml27.path_c import net
from icml27.stage5 import Fitted, budget
from icml27.stage5_followup import OUT as FIT_ROOT
from icml27.stage5_followup import ROOT, Comparison, check_original
from icml27.stage5_protocol import THRESHOLD, digest, write_json
from icml27.stage5_report import validate_trace

OUT = Path("/private/tmp/icml-layout-diagnosis")
REPORT = Path("reports/icml27/layout_diagnosis")
DOC = Path("docs/ICML_LAYOUT_DIAGNOSIS_PROTOCOL.md")
CONFIG = {
    "room": ((1, 74), (1, 149), (0, 74), (0, 149)),
    "wall": ((26, 24), (26, 36), (38, 24), (38, 36)),
}
ARMS = (*earlier.ARMS, "geometry", "geometry_anytime")
# Both tasks use a 224 pixel RGB observation. Each action is held for five steps.
SCALE = {"room": 25.0, "wall": 10 * 224 / 65}


def seeds(panel, smoke=False):
    first = 154000 if panel == "room" else 156000
    return range(first - 16, first, 5) if smoke else range(first, first + 64)


def layout_index(panel, seed):
    return ((seed - seeds(panel).start) // 4) % 4


class TransferBenchmark(earlier.LayoutBenchmark):
    def task(self, seed):
        geometry = CONFIG[self.name][layout_index(self.name, seed)]
        if self.name == "room":
            return earlier.room_task(self.env, seed, geometry)
        return earlier.wall_task(self, seed, geometry)


def centroid(image):
    rgb = np.asarray(image, dtype=np.float32)
    weight = (rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2]) - 24).clip(0)
    if weight.sum() <= 0:
        raise ValueError("The rendered red agent is absent")
    row, col = np.indices(weight.shape, sparse=True)
    return np.array([(weight * col).sum(), (weight * row).sum()]) / weight.sum()


class ImageRoute:
    def __init__(self, panel, task):
        self.blocked = np.asarray(task.goal[0]).max(2) < 40
        self.goal = centroid(task.goal[0])
        self.step = float(np.abs(task.commands.numpy()).max()) * SCALE[panel]
        self.offsets = [
            tuple(v)
            for v in np.rint(task.commands.numpy() * SCALE[panel] / self.step).astype(
                int
            )
        ]
        factor = 1.0 if panel == "room" else 224 / 65
        self.threshold = THRESHOLD[panel] * factor * 0.92

    def distances(self, image):
        origin = centroid(image)
        # Construct the action lattice around the current observed position.
        # Keep edges only if the entire straight movement lies in free pixels.
        n = int(np.ceil(max(self.blocked.shape) / self.step))
        work = np.arange(-n, n + 1)
        grid = np.stack(np.meshgrid(work, work, indexing="ij"), axis=-1)
        pixels = origin + self.step * grid
        m = len(self.offsets)
        tiles = tuple(map(int, self.blocked.shape))
        successor = [np.zeros(grid.shape[:2], dtype=bool) for _ in range(m)]
        for a, d in enumerate(self.offsets):
            points = (
                pixels[..., None, :]
                + self.step * np.asarray(d) * np.linspace(0, 1, 11)[:, None]
            )
            x, y = np.moveaxis(np.rint(points).astype(np.int64), -1, 0)
            inside = (x >= 0) & (x < tiles[1]) & (y >= 0) & (y < tiles[0])
            solid = self.blocked[y.clip(0, tiles[0] - 1), x.clip(0, tiles[1] - 1)]
            successor[a][...] = np.all(inside & ~solid, axis=-1)
        cost = np.full(grid.shape[:2], np.inf)
        closer = np.linalg.norm(pixels - self.goal, axis=-1)
        good = closer < self.threshold
        free = np.logical_or.reduce(successor)
        good &= free
        if not good.any() and free.any():
            closest = closer.copy()
            closest[~free] = np.inf
            good[np.unravel_index(np.argmin(closest), closest.shape)] = True
        wave = deque(map(tuple, np.argwhere(good)))
        cost[good] = 0
        while wave:
            i, j = wave.popleft()
            for a, (dx, dy) in enumerate(self.offsets):
                u, v = i - dx, j - dy
                if (
                    0 <= u < len(work)
                    and 0 <= v < len(work)
                    and successor[a][u, v]
                    and not np.isfinite(cost[u, v])
                ):
                    cost[u, v] = cost[i, j] + 1
                    wave.append((u, v))
        choices = np.array(
            [
                cost[n + dx, n + dy] if successor[a][n, n] else np.inf
                for a, (dx, dy) in enumerate(self.offsets)
            ]
        )
        straight = np.array([closer[n + dx, n + dy] for dx, dy in self.offsets])
        if not np.isfinite(choices).any():
            local = np.array([successor[a][n, n] for a in range(m)])
            priority = np.where(local, straight, np.inf)
            if not np.isfinite(priority).any():
                priority = straight
            return np.isclose(priority, priority.min()), straight, False
        return choices == choices.min(), straight, True


def fitted(bench):
    panel = bench.name
    folder = ROOT / panel
    check_original(panel, folder)
    fit = Fitted(folder, panel, False)
    precision = net(fit.mean.numel(), 1).eval()
    precision.load_state_dict(
        torch.load(FIT_ROOT / "fit" / f"{panel}.pt", weights_only=True)
    )
    return fit, precision


def image_rollout(planner, arm):
    bench, task, seed = planner.bench, planner.task, planner.seed
    route = ImageRoute(bench.name, task)
    current = task.restart()
    trace, connected = [], []
    for stage in range(budget(bench.name, seed)):
        begin = perf_counter()
        valid, straight, has_path = route.distances(current[0])
        connected.append(bool(has_path))
        if arm == "geometry":
            action = int(np.argmin(np.where(valid, straight, np.inf)))
            n = 0
        else:
            ids, values = planner.from_model(planner.key(current), stage)
            use = torch.from_numpy(valid)[ids[:, 0]]
            assert use.any()
            action = int(
                ids[values["anytime"].masked_fill(~use, torch.inf).argmin(), 0]
            )
            n = len(ids)
        sec = perf_counter() - begin
        current, state = task.move(task.commands[action])
        error = task.error(state, task.target)
        trace.append([action, error, n, sec, state.tolist()])
        if error < THRESHOLD[bench.name]:
            break
    return trace, connected


def check_seal(panel):
    lock = json.loads((OUT / "freeze.json").read_text())
    assert lock["runner"] == digest(Path(__file__)) and lock["protocol"] == digest(DOC)
    assert lock["layout_adapter"] == digest(Path(earlier.__file__))
    assert lock["seeds"][panel] == list(seeds(panel))


@torch.inference_mode()
def run(panel, part, offset, stride):
    if part == "test":
        check_seal(panel)
    bench = (
        earlier.LayoutBenchmark(panel, device=earlier.DEVICES[panel])
        if part == "diagnostic"
        else TransferBenchmark(panel, device=earlier.DEVICES[panel])
    )
    fit, precision = fitted(bench)
    folder = OUT / part / panel
    folder.mkdir(parents=True, exist_ok=True)
    selected = (
        [
            earlier.seeds(panel).start + k * 4 + r * 16 + q
            for k in range(4)
            for r, q in ((0, 0), (1, 2), (2, 3))
        ]
        if part == "diagnostic"
        else seeds(panel, part == "smoke")
    )
    for seed in selected[offset::stride]:
        target = folder / f"{seed}.json"
        if target.exists():
            continue
        task = bench.task(seed)
        plan = Comparison(bench, task, seed, fit, precision)
        case = {
            "panel": panel,
            "seed": seed,
            "threshold": THRESHOLD[panel],
            "budget": budget(panel, seed),
            "start": task.start.tolist(),
            "target": task.target.tolist(),
            "witness": task.witness,
        }
        if part == "diagnostic":
            case["probes"] = probe(plan)
        else:
            case["layout"] = layout_index(panel, seed)
            case["runs"], case["route_available"] = {}, {}
            for arm in np.roll(
                ARMS if part == "test" else ("anytime", "geometry", "geometry_anytime"),
                seed % 7,
            ):
                if arm in ("geometry", "geometry_anytime"):
                    trace, path = image_rollout(plan, arm)
                    case["runs"][arm] = trace
                    case["route_available"][arm] = path
                else:
                    case["runs"][arm] = plan.rollout_arm(arm)
        plan.close()
        write_json(target, case)
        print(panel, part, seed, flush=True)


def probe(plan):
    task, bench, seed = plan.task, plan.bench, plan.seed
    route = ImageRoute(bench.name, task)
    part = []
    end = budget(bench.name, seed)
    # Root and the witness decision immediately before its first divider crossing.
    calibration = earlier.CONFIG[bench.name][earlier.config_index(bench.name, seed)]
    axis = (1 - calibration[0]) if bench.name == "room" else 0
    divider = 112 if bench.name == "room" else calibration[0]
    task.restart()
    crossing = 0
    for j, a in enumerate(task.witness):
        _, state = task.move(task.commands[a])
        if (state[axis] - divider) * (task.target[axis] - divider) > 0:
            crossing = j
            break
    for stage in (0, crossing):
        beginning = task.restart()
        for a in task.witness[:stage]:
            beginning, _ = task.move(task.commands[a])
        key = plan.key(beginning)
        ids, z, imagined, raw = plan.predict(key, stage)
        _, policy = plan.decide(key)
        images = []
        for row in ids:
            task.restart()
            for a in task.witness[:stage]:
                task.move(task.commands[a])
            for a in row:
                image, _ = task.move(task.commands[a])
                images.append(image)
        truth = torch.cat(
            [bench.latent(*images[i : i + 8]) for i in range(0, len(images), 8)]
        )
        observed = bench.project(truth).reshape_as(imagined)
        _, estimated = plan.values(ids, z, imagined, raw, policy, end - stage)
        _, counterfactual = plan.values(ids, z, observed, raw, policy, end - stage)
        allowed, _, ok = route.distances(beginning[0])
        a = int(ids[estimated["anytime"].argmin(), 0])
        b = int(ids[counterfactual["anytime"].argmin(), 0])
        part.append(
            {
                "stage": stage,
                "at_crossing": bool(stage == crossing),
                "witness": task.witness[stage],
                "witness_present": bool((ids[:, 0] == task.witness[stage]).any()),
                "predicted_action": a,
                "simulator_action": b,
                "route_exists": bool(ok),
                "predicted_route_action": bool(allowed[a]),
                "simulator_route_action": bool(allowed[b]),
                "witness_route_action": bool(allowed[task.witness[stage]]),
            }
        )
    return part


def freeze():
    assert not (OUT / "freeze.json").exists() and not list(OUT.glob("test/*/*.json"))
    REPORT.mkdir(parents=True, exist_ok=True)
    entry = {
        "runner": digest(Path(__file__)),
        "protocol": digest(DOC),
        "layout_adapter": digest(Path(earlier.__file__)),
        "layouts": CONFIG,
        "seeds": {p: list(seeds(p)) for p in CONFIG},
        "arms": ARMS,
    }
    write_json(OUT / "freeze.json", entry)
    write_json(REPORT / "freeze.json", entry)


def verify(panel, part):
    bench = TransferBenchmark(panel, load_model=False)
    folder = OUT / part / panel
    selected = list(seeds(panel, part == "smoke"))
    arms = ARMS if part == "test" else ("anytime", "geometry", "geometry_anytime")
    errors = []
    for seed in selected:
        case = json.loads((folder / f"{seed}.json").read_text())
        errors.append(
            validate_trace(
                bench,
                case,
                seed,
                expected_arms=arms,
                direct_arms=("bc", "retrieval", "geometry"),
            )
        )
    write_json(
        folder / "replay.json",
        {
            "seeds": selected,
            "episodes": len(selected) * len(arms),
            "max_abs_error": max(errors),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("freeze", "run", "verify"))
    p.add_argument("panel", choices=CONFIG, nargs="?")
    p.add_argument(
        "part", choices=("diagnostic", "smoke", "test"), nargs="?", default="test"
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.operation == "freeze":
        freeze()
    elif a.operation == "run":
        run(a.panel, a.part, a.offset, a.stride)
    else:
        verify(a.panel, a.part)


if __name__ == "__main__":
    main()
