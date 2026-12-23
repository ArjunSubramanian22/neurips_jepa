"""Evaluate the frozen Stage 5 planners on withheld doorway geometries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from icml27.hard_room import MOVES, move
from icml27.stage5 import Fitted, budget
from icml27.stage5_domains import Benchmark, Task, pix
from icml27.stage5_followup import OUT as FIT_ROOT
from icml27.stage5_followup import ROOT, Comparison, check_original
from icml27.stage5_protocol import THRESHOLD, digest, write_json
from icml27.stage5_report import validate_trace

OUT = Path("/private/tmp/icml-heldout-layouts")
REPORT = Path("reports/icml27/heldout_layouts")
DOC = Path("docs/ICML_HELDOUT_LAYOUTS_PROTOCOL.md")
CONFIG = {
    "room": ((1, 99), (1, 174), (0, 99), (0, 174)),
    "wall": ((28, 18), (28, 42), (36, 18), (36, 42)),
}
ARMS = ("anytime", "reach", "bc", "retrieval", "graph")
DEVICES = {"room": "cpu", "wall": "mps"}


def seeds(panel, smoke=False):
    first = 144000 if panel == "room" else 146000
    return range(first - 16, first, 5) if smoke else range(first, first + 96)


def config_index(panel, seed):
    return ((seed - seeds(panel).start) // 4) % 4


def room_task(env, seed, layout=None):
    axis, door = (
        CONFIG["room"][config_index("room", seed)] if layout is None else layout
    )
    rng = np.random.default_rng(seed)
    direction = 1 if seed % 2 else -1
    side = 1 if door < 112 else -1
    offset = int(rng.integers(2, 4))
    x = 112 - direction * rng.uniform(41, 55)
    y = door + side * offset * 25 + rng.uniform(-2, 2)
    steps = 4
    start = np.array([x, y])
    goal = np.array([x + direction * steps * 25, y])
    commands = MOVES
    if axis == 0:
        start, goal = start[::-1].copy(), goal[::-1].copy()
    lookup = {tuple(v.tolist()): i for i, v in enumerate(MOVES)}
    path = [(0, -side)] * offset + [(direction, 0)] * steps + [(0, side)] * offset
    witness = [lookup[a if axis else a[::-1]] for a in path]

    def reset():
        env.reset(
            seed=seed, options={"variation": [], "state": start, "target_state": goal}
        )
        env.variation_space["wall"]["axis"].set_value(axis)
        env.variation_space["door"]["position"].set_value([door] * 3)
        env._cache_params()
        env._set_goal_state(goal)
        if env.wall_axis != axis or int(env.door_positions[0]) != door:
            raise ValueError("The withheld TwoRoom geometry was not applied")
        return pix(env.render())

    def step(command):
        pos = move(env, command)
        return pix(env.render()), pos

    reset()
    for i in witness:
        target, y = step(commands[i])
    np.testing.assert_allclose(y, goal, rtol=0, atol=1e-3)
    return Task(
        reset,
        step,
        commands,
        target,
        goal,
        start,
        witness,
        lambda y, g: float(np.linalg.norm(y - g)),
    )


def wall_task(bench, seed, layout=None):
    env = bench.env
    x, door = CONFIG["wall"][config_index("wall", seed)] if layout is None else layout
    env.wall_x = torch.tensor(x)
    env.hole_y = torch.tensor(door)
    env.left_wall_x = env.wall_x - env.wall_config.wall_width // 2
    env.right_wall_x = env.wall_x + env.wall_config.wall_width // 2
    rng = np.random.default_rng(seed)
    signed = 1 if seed % 2 else -1
    far = seed % 4 >= 2
    end_y = door + rng.uniform(-1, 1)
    side_y = 1 if (seed // 16) % 2 else -1
    y = end_y + 12 * side_y if far else end_y
    start = np.array([x - signed * rng.uniform(10, 14), y], dtype=np.float32)
    commands = torch.tensor([[-0.6, 0], [0, -0.6], [0, 0.6], [0.6, 0]])
    hor = 3 if signed == 1 else 0
    vert = 1 if side_y == 1 else 2
    witness = [vert] * 2 + [hor] * 5 + [3 - vert] * 2 if far else [hor] * 4

    def reset():
        return bench.observe(env.reset(location=torch.tensor(start))[0])

    def step(command):
        for _ in range(5):
            obs, _, _, info = env.step(command)
        return bench.observe(obs), info["state"].numpy().copy()

    reset()
    for a in witness:
        goal, target = step(commands[a])
    if not np.isfinite(target).all() or (target[0] - x) * signed <= 0:
        raise ValueError(f"Wall witness failed for {seed}")
    return Task(
        reset,
        step,
        commands,
        goal,
        target,
        start,
        witness,
        lambda y, g: float(np.linalg.norm(y - g)),
    )


class LayoutBenchmark(Benchmark):
    def task(self, seed):
        return (
            room_task(self.env, seed) if self.name == "room" else wall_task(self, seed)
        )


def freeze():
    target = OUT / "freeze.json"
    if target.exists() or list(OUT.glob("test/*/*.json")):
        raise FileExistsError("Layouts have already been sealed")
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    upstream = json.loads((FIT_ROOT / "freeze.json").read_text())
    entry = {
        "runner": digest(Path(__file__)),
        "protocol": digest(DOC),
        "comparison": digest(Path("icml27/stage5_followup.py")),
        "source_freeze": digest(FIT_ROOT / "freeze.json"),
        "seeds": {p: list(seeds(p)) for p in CONFIG},
        "layouts": CONFIG,
        "precision_fits": upstream["precision_fits"],
        "devices": DEVICES,
    }
    write_json(REPORT / "freeze.json", entry)
    write_json(target, entry)


@torch.inference_mode()
def run(panel, smoke, offset, stride):
    if not smoke:
        lock = json.loads((OUT / "freeze.json").read_text())
        assert lock["runner"] == digest(Path(__file__)) and lock["protocol"] == digest(
            DOC
        )
        assert lock["comparison"] == digest(Path("icml27/stage5_followup.py"))
        assert lock["source_freeze"] == digest(FIT_ROOT / "freeze.json")
        assert lock["seeds"][panel] == list(seeds(panel))
        assert lock["precision_fits"][panel] == digest(FIT_ROOT / "fit" / f"{panel}.pt")
    bench = LayoutBenchmark(panel, device=DEVICES[panel])
    original = ROOT / panel
    check_original(panel, original)
    fit = Fitted(original, panel, False)
    from icml27.path_c import net

    precision = net(fit.mean.numel(), 1).eval()
    precision.load_state_dict(
        torch.load(FIT_ROOT / "fit" / f"{panel}.pt", weights_only=True)
    )
    folder = OUT / ("smoke" if smoke else "test") / panel
    folder.mkdir(parents=True, exist_ok=True)
    for seed in seeds(panel, smoke)[offset::stride]:
        p = folder / f"{seed}.json"
        if p.exists():
            continue
        task = bench.task(seed)
        plan = Comparison(bench, task, seed, fit, precision)
        runs = {a: plan.rollout_arm(a) for a in np.roll(ARMS, seed % len(ARMS))}
        plan.close()
        write_json(
            p,
            {
                "seed": seed,
                "panel": panel,
                "layout": config_index(panel, seed),
                "start": task.start.tolist(),
                "target": task.target.tolist(),
                "witness": task.witness,
                "threshold": THRESHOLD[panel],
                "budget": budget(panel, seed),
                "runs": runs,
            },
        )
        print(panel, seed, flush=True)


def verify(panel, smoke):
    bench = LayoutBenchmark(panel, load_model=False)
    folder = OUT / ("smoke" if smoke else "test") / panel
    cases = [
        json.loads((folder / f"{s}.json").read_text()) for s in seeds(panel, smoke)
    ]
    deviations = [
        validate_trace(bench, c, c["seed"], expected_arms=ARMS) for c in cases
    ]
    write_json(
        folder / "replay.json",
        {
            "seeds": [c["seed"] for c in cases],
            "episodes": len(cases) * len(ARMS),
            "max_abs_error": max(deviations),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("freeze", "run", "verify"))
    p.add_argument("panel", choices=CONFIG, nargs="?")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.operation == "freeze":
        freeze()
    elif args.operation == "run":
        run(args.panel, args.smoke, args.offset, args.stride)
    else:
        verify(args.panel, args.smoke)


if __name__ == "__main__":
    main()
