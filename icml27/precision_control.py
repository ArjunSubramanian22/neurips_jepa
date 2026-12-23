"""Image-conditioned action-to-pose forecasting for precise closed-loop control."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from icml27.hard import marks
from icml27.path_c import net
from icml27.stage5 import Fitted, budget, optimize, proposal
from icml27.stage5_domains import Benchmark
from icml27.stage5_followup import OUT as PRECISION_ROOT
from icml27.stage5_followup import ROOT, Comparison, check_original, normalize
from icml27.stage5_protocol import HORIZON, THRESHOLD, digest, split, write_json
from icml27.stage5_report import validate_trace

OUT = Path("/private/tmp/icml-precision-control")
REPORT = Path("reports/icml27/precision_control")
DOC = Path("docs/ICML_PRECISION_CONTROL_PROTOCOL.md")
PANELS = ("push", "reacher")
METHODS = ("pose", "pose_anytime", "pose_graph")
BASE = ("reach", "anytime", "graph", "precision_reach", "precision_only")
RNG = 273470


def seeds(panel, dev):
    if dev:
        start = split(panel)[1].start + 80
        return range(start, start + 24)
    start = 148000 if panel == "push" else 149000
    return range(start, start + 128)


def physical(panel, state):
    if panel == "push":
        return np.stack([marks(s).ravel() for s in state]).astype(np.float32)
    return np.asarray(state, dtype=np.float32)


def source_actions(task, seed):
    witness = task.witness
    rng = np.random.default_rng(seed + 259107)
    paths = [witness, None]
    for t in rng.choice(len(witness), 4, replace=False):
        edit = list(witness)
        others = [a for a in range(len(task.commands)) if a != edit[t]]
        edit[t] = int(rng.choice(others))
        paths.append(edit)
    paths.extend(rng.integers(len(task.commands), size=(2, len(witness))).tolist())
    return paths


def context(now, prev, prev_action, controls, m, horizon):
    codes = torch.full((len(controls), horizon + 1), m, dtype=torch.long)
    codes[:, 0] = prev_action
    codes[:, 1 : controls.shape[1] + 1] = controls
    actions = nn.functional.one_hot(codes, m + 1).flatten(1)
    return torch.cat(
        (
            now.expand(len(controls), -1),
            (now - prev).expand(len(controls), -1),
            actions,
        ),
        dim=1,
    )


def network(width, outputs):
    return nn.Sequential(
        nn.Linear(width, 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Linear(256, 128),
        nn.SiLU(),
        nn.Linear(128, outputs),
    )


def training_data(panel):
    source = ROOT / panel
    bench = Benchmark(panel, load_model=False)
    h = HORIZON[panel]
    latent, states, design, future = [], [], [], []
    for seed in split(panel)[0]:
        task = bench.task(seed)
        m = len(task.commands)
        with np.load(source / f"{seed}_data.npz") as data:
            state = data["states"]
            obs = torch.from_numpy(data["obs"])
            paths = [v[v >= 0].tolist() for v in data["paths"]]
            np.testing.assert_allclose(
                state[paths[0][-1]],
                task.target,
                atol=0.05 if panel == "push" else 1e-4,
                rtol=0,
            )
            targets = [task.target]
            for path in paths:
                y = state[path[-1]]
                if not any(np.array_equal(y, prior) for prior in targets):
                    targets.append(y)
            assert len(targets) == len(data["goals"])
            latent.extend((obs, torch.from_numpy(data["goals"])))
            states.extend((physical(panel, state), physical(panel, targets)))
            source_rows = {}
            for path, commands in zip(paths, source_actions(task, seed)):
                if commands is None:
                    continue
                assert len(path) == len(commands) + 1
                for i in range(len(commands)):
                    previous = path[max(0, i - 1)]
                    action = commands[i - 1] if i > 0 else m
                    for span in range(1, min(h, len(commands) - i) + 1):
                        key = path[i], previous, action, tuple(commands[i : i + span])
                        successor = path[i + span]
                        if key in source_rows:
                            assert source_rows[key] == successor
                        source_rows[key] = successor
            current, previous, action, sequence = zip(*source_rows)
            encoded = torch.full((len(current), h + 1), m, dtype=torch.long)
            encoded[:, 0] = torch.tensor(action)
            for i, s in enumerate(sequence):
                encoded[i, 1 : len(s) + 1] = torch.tensor(s)
            x = torch.cat(
                (
                    obs[list(current)],
                    obs[list(current)] - obs[list(previous)],
                    nn.functional.one_hot(encoded, m + 1).flatten(1),
                ),
                dim=1,
            )
            design.append(x)
            future.append(physical(panel, state[list(source_rows.values())]))
    return (
        torch.cat(latent),
        torch.from_numpy(np.concatenate(states)),
        torch.cat(design),
        torch.from_numpy(np.concatenate(future)),
    )


def standardize(x):
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    return mean, scale


def fit(panel):
    check_original(panel, ROOT / panel)
    z, q, x, nxt = training_data(panel)
    z_mean, z_scale = standardize(z)
    x_mean, x_scale = standardize(x)
    y_mean, y_scale = standardize(q)
    out = OUT / "fits"
    out.mkdir(parents=True, exist_ok=True)
    fitted = {}
    for name, records, labels in (
        ("readout", (z - z_mean) / z_scale, (q - y_mean) / y_scale),
        ("dynamics", (x - x_mean) / x_scale, (nxt - y_mean) / y_scale),
    ):
        torch.manual_seed(RNG)
        model = network(records.shape[1], labels.shape[1])
        records = records.clamp(-6, 6)
        log = optimize(
            model,
            len(records),
            lambda m, i, a=records, b=labels: nn.functional.smooth_l1_loss(
                m(a[i]), b[i], beta=0.15
            ),
            2560,
            0.01,
        )
        fitted[name] = (model.state_dict(), len(records), log)
        print(panel, name, len(records), log[-1], flush=True)
    weights = out / f"{panel}.pt"
    torch.save(
        {
            "z_mean": z_mean,
            "z_scale": z_scale,
            "x_mean": x_mean,
            "x_scale": x_scale,
            "y_mean": y_mean,
            "y_scale": y_scale,
            "nets": {name: values[0] for name, values in fitted.items()},
        },
        weights,
    )
    write_json(
        out / f"{panel}.json",
        {
            "sha256": digest(weights),
            "seeds": list(split(panel)[0]),
            "rows": {name: values[1] for name, values in fitted.items()},
            "loss": {name: values[2] for name, values in fitted.items()},
        },
    )


class Pose:
    def __init__(self, panel):
        self.panel = panel
        d = torch.load(OUT / "fits" / f"{panel}.pt", weights_only=True)
        self.weights = d
        self.readout = network(len(d["z_mean"]), len(d["y_mean"])).eval()
        self.dynamics = network(len(d["x_mean"]), len(d["y_mean"])).eval()
        self.readout.load_state_dict(d["nets"]["readout"])
        self.dynamics.load_state_dict(d["nets"]["dynamics"])

    def target(self, z):
        d = self.weights
        return self.readout(((z - d["z_mean"]) / d["z_scale"]).clamp(-6, 6))

    def score(self, now, previous, last_action, ids, goal, m):
        y = []
        h = HORIZON[self.panel]
        d = self.weights
        for t in range(1, ids.shape[1] + 1):
            x = context(now, previous, last_action, ids[:, :t], m, h)
            expected = self.dynamics(((x - d["x_mean"]) / d["x_scale"]).clamp(-6, 6))
            delta = (expected - goal) * d["y_scale"]
            if self.panel == "push":
                dist = delta.reshape(len(ids), 3, 2).norm(dim=-1).mean(1)
            else:
                dist = delta.abs().max(1).values
            y.append(dist / THRESHOLD[self.panel] + 0.06 * t)
        return torch.stack(y, dim=1).min(1).values


def rollout(planner, pose, arm):
    task, seed, panel = planner.task, planner.seed, planner.bench.name
    obs = task.restart()
    goal = pose.target(planner.g)
    old_z = None
    m = len(task.commands)
    action = m
    traces = []
    for stage in range(budget(panel, seed)):
        begin = perf_counter()
        key = planner.key(obs)
        z, _ = planner.decide(key)
        ids = proposal(panel, seed, m, stage)
        cost = pose.score(z, z if old_z is None else old_z, action, ids, goal, m)
        if arm != "pose":
            _, scores = planner.from_model(key, stage)
            other = scores["anytime" if arm == "pose_anytime" else "graph"]
            cost = 0.72 * normalize(cost) + 0.28 * normalize(other)
        if not torch.isfinite(cost).all():
            raise ValueError("Nonfinite calibrated score")
        action = int(ids[cost.argmin(), 0])
        old_z = z
        seconds = perf_counter() - begin
        obs, state = task.move(task.commands[action])
        error = task.error(state, task.target)
        traces.append([action, error, len(ids), seconds, state.tolist()])
        if error < THRESHOLD[panel]:
            break
    return traces


@torch.inference_mode()
def run(panel, dev, offset, stride):
    folder = OUT / ("dev" if dev else "test") / panel
    folder.mkdir(parents=True, exist_ok=True)
    if not dev:
        lock = json.loads((OUT / "freeze.json").read_text())
        assert lock["runner"] == digest(Path(__file__)) and lock["protocol"] == digest(
            DOC
        )
        assert lock["fits"][panel] == digest(OUT / "fits" / f"{panel}.pt")
        assert lock["seeds"][panel] == list(seeds(panel, False))
    check_original(panel, ROOT / panel)
    fit_old = Fitted(ROOT / panel, panel, False)
    precision = net(fit_old.mean.numel(), 1).eval()
    precision.load_state_dict(
        torch.load(PRECISION_ROOT / "fit" / f"{panel}.pt", weights_only=True)
    )
    bench = Benchmark(panel)
    pose = Pose(panel)
    for seed in seeds(panel, dev)[offset::stride]:
        file = folder / f"{seed}.json"
        if file.exists():
            continue
        task = bench.task(seed)
        planner = Comparison(bench, task, seed, fit_old, precision)
        traces = {
            arm: rollout(planner, pose, arm)
            if arm in METHODS
            else planner.rollout_arm(arm)
            for arm in np.roll((*BASE, *METHODS), seed % (len(BASE) + len(METHODS)))
        }
        planner.close()
        write_json(
            file,
            {
                "seed": seed,
                "panel": panel,
                "start": task.start.tolist(),
                "target": task.target.tolist(),
                "witness": task.witness,
                "threshold": THRESHOLD[panel],
                "budget": budget(panel, seed),
                "runs": traces,
            },
        )
        print(panel, seed, flush=True)


def verify(panel):
    folder = OUT / "test" / panel
    bench = Benchmark(panel, load_model=False)
    cases = [
        json.loads((folder / f"{seed}.json").read_text())
        for seed in seeds(panel, False)
    ]
    errors = [
        validate_trace(bench, c, c["seed"], expected_arms=(*BASE, *METHODS))
        for c in cases
    ]
    write_json(
        folder / "replay.json",
        {
            "seeds": [c["seed"] for c in cases],
            "episodes": len(cases) * (len(BASE) + len(METHODS)),
            "max_abs_error": max(errors),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("fit", "run", "verify"))
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.operation == "fit":
        fit(a.panel)
    elif a.operation == "run":
        run(a.panel, a.dev, a.offset, a.stride)
    else:
        verify(a.panel)


if __name__ == "__main__":
    main()
