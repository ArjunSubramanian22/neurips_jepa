"""Controlled replay and fresh-goal evaluation of a reachability planner repair."""

import argparse
import json
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from icml27.hard import marks
from icml27.hard_room import layout
from icml27.path_c import feature, net
from icml27.stage5 import Fitted, Planner, budget, optimize
from icml27.stage5_domains import Benchmark
from icml27.stage5_protocol import PANELS, THRESHOLD, digest, split, write_json

ROOT = Path("/private/tmp/icml-stage5-data")
OUT = Path("/private/tmp/icml-followup")
DOC = Path("docs/ICML_STAGE5_FOLLOWUP_PROTOCOL.md")
BASE = ("reach", "bc", "retrieval", "graph")
MECHANISMS = (
    "direct_min",
    "direct_terminal",
    "anytime",
    "prior",
    "combined",
    "no_prior",
    "precision_only",
    "precision_with_prior",
    "precision_reach",
    "precision_prior",
)
TRIALS = 128


def seeds(panel, part):
    p = PANELS.index(panel)
    if part == "dev":
        start = split(panel)[1].start
        return range(start + 32, start + 64)
    start = 134000 + p * 1000
    return range(start, start + TRIALS)


def fit_precision(panel):
    folder = ROOT / panel
    features, errors = [], []
    push_simulator = Benchmark("push", load_model=False) if panel == "push" else None
    for seed in split(panel)[0]:
        with np.load(folder / f"{seed}_data.npz") as d:
            states = d["states"]
            leaves = [states[path[path >= 0][-1]] for path in d["paths"]]
            if panel == "room":
                original = np.asarray(layout(seed, True)[1])
            elif panel == "push":
                original = push_simulator.task(seed).target
            else:
                original = leaves[0]
            np.testing.assert_allclose(
                leaves[0], original, rtol=0, atol=0.05 if panel == "push" else 1e-4
            )
            targets = [original]
            for leaf in leaves:
                if not any(np.array_equal(leaf, other) for other in targets):
                    targets.append(leaf)
            target = np.asarray(targets)
            if len(target) != len(d["goals"]):
                raise ValueError(
                    f"Cannot align original and hindsight targets for {seed}"
                )
            if panel == "push":
                a, b = (np.stack(list(map(marks, z))) for z in (states, target))
                dist = np.linalg.norm(a[:, None] - b[None], axis=-1).mean(-1)
            else:
                delta = states[:, None] - target[None]
                if panel == "reacher":
                    dist = np.abs(delta).max(-1)
                else:
                    dist = np.linalg.norm(delta, axis=-1)
            goal = torch.from_numpy(d["goals"])
            for name, start in (("obs", 0), ("imagined", 1)):
                z = torch.from_numpy(d[name][start:])
                g = goal.expand(len(z), -1, -1)
                features.append(feature(z[:, None].expand_as(g), g).flatten(0, 1))
                errors.append(
                    torch.from_numpy(
                        np.log1p(dist[start:] / THRESHOLD[panel])
                        .astype(np.float32)
                        .ravel()
                    )
                )
    x, distance = torch.cat(features), torch.cat(errors)
    with np.load(folder / "normalize.npz") as d:
        mean, scale = (torch.from_numpy(d[k]) for k in ("mean", "scale"))
    x = ((x - mean) / scale).clamp(-5, 5)
    torch.manual_seed(27122027)
    model = net(x.shape[-1], 1)
    log = optimize(
        model,
        len(x),
        lambda m, i: (m(x[i])[:, 0] - distance[i]).square().mean(),
        2560,
        0.01,
    )
    out = OUT / "fit"
    out.mkdir(parents=True, exist_ok=True)
    weight = out / f"{panel}.pt"
    torch.save(model.state_dict(), weight)
    write_json(
        out / f"{panel}.json",
        {
            "panel": panel,
            "seed_range": list(split(panel)[0]),
            "rows": len(x),
            "schedule": log,
            "sha256": digest(weight),
        },
    )
    print(panel, "precision fit", len(x), log[-1], flush=True)


def normalize(cost):
    return (cost - cost.min()) / (cost.max() - cost.min()).clamp_min(1e-6)


class Comparison(Planner):
    def __init__(self, bench, task, seed, fit, precision):
        super().__init__(bench, task, seed)
        self.fit = fit
        self.precision = precision
        self.from_model = cache(self._from_model)
        self.decide = cache(self._decide)

    def close(self):
        super().close()
        self.from_model.cache_clear()
        self.decide.cache_clear()

    def _decide(self, key):
        z = self.bench.project(self.encode(*key))
        policy = self.fit.learned("bc", z[None], self.g)[0].softmax(0)
        return z, policy

    def _from_model(self, key, stage):
        ids, z, pred, raw = self.predict(key, stage)
        _, policy = self.decide(key)
        count = budget(self.bench.name, self.seed) - stage
        return self.values(ids, z, pred, raw, policy, count)

    def values(self, ids, z, pred, raw, policy, count):
        size, h, dim = pred.shape
        r = self.fit.score("reach", z, pred, self.g, raw, count - h)
        c = self.fit.learned("reach", pred.reshape(-1, dim), self.g)
        survival = (1 - c.softmax(-1).cumsum(-1)).clamp_min(0).reshape(size, h, -1)
        steps = torch.arange(1, h + 1)
        use = torch.arange(survival.shape[-1])[None, :] <= (count - steps[:, None])
        anytime = ((survival * use).sum(-1) + steps).min(1).values
        graph = self.fit.score("graph", z, pred, self.g, raw, count - h)
        mse = (pred - self.g).square().mean(-1)
        # Both evidence terms are scalars for the same proposed sequence.
        blend = 0.25 * normalize(anytime) + 0.75 * normalize(graph)
        # Keep the confidence of the policy prior on its natural scale.
        prior_bonus = 3 * policy.max().square() * policy[ids[:, 0]]
        costs = {
            "reach": r,
            "graph": graph,
            "direct_min": mse.min(1).values,
            "direct_terminal": mse[:, -1],
            "anytime": anytime,
            "prior": normalize(anytime) - prior_bonus,
            "combined": blend - prior_bonus,
            "no_prior": blend,
        }
        distance = self.precision(self.fit.normalized(pred.reshape(-1, dim), self.g))
        local_cost = distance.reshape(size, h).min(1).values.clamp_min(0)
        local_weight = torch.exp(-local_cost.min())
        calibrated = (1 - local_weight) * normalize(anytime) + local_weight * normalize(
            local_cost
        )
        costs.update(
            precision_only=local_cost,
            precision_with_prior=normalize(local_cost) - prior_bonus,
            precision_reach=calibrated,
            precision_prior=calibrated - (1 - local_weight) * prior_bonus,
        )
        if not all(torch.isfinite(v).all() for v in costs.values()):
            raise FloatingPointError((self.bench.name, self.seed))
        return ids, costs

    def rollout_arm(self, arm):
        observations = self.task.restart()
        traces = []
        direct = arm in ("bc", "retrieval")
        for step in range(budget(self.bench.name, self.seed)):
            begin = perf_counter()
            key = self.key(observations)
            if direct:
                z, policy = self.decide(key)
                action = (
                    int(policy.argmax())
                    if arm == "bc"
                    else self.fit.action(arm, z[None], self.g)
                )
                n = 0
            else:
                ids, scores = self.from_model(key, step)
                action = int(ids[scores[arm].argmin(), 0])
                n = len(ids)
            seconds = perf_counter() - begin
            observations, position = self.task.move(self.task.commands[action])
            error = self.task.error(position, self.task.target)
            traces.append([action, error, n, seconds, position.tolist()])
            if error < THRESHOLD[self.bench.name]:
                break
        return traces

    def intervention(self):
        # Each candidate starts at the same root; the scorer and candidate set
        # are identical when predicted states are replaced by observed states.
        obs = self.task.restart()
        key = self.key(obs)
        ids, z, preds, raw = self.predict(key, 0)
        _, policy = self.decide(key)
        images = []
        for candidate in ids:
            self.task.restart()
            for action in candidate:
                observed, _ = self.task.move(self.task.commands[action])
                images.append(observed)
        encoded = torch.cat(
            [self.bench.latent(*images[i : i + 8]) for i in range(0, len(images), 8)]
        )
        actual = self.bench.project(encoded).reshape_as(preds)
        count = budget(self.bench.name, self.seed)
        _, guessed = self.values(ids, z, preds, raw, policy, count)
        _, oracle = self.values(ids, z, actual, raw, policy, count)
        active = not torch.equal(self.fit.graph.anchor(z, self.g), self.g)
        return {
            "witness_first": self.task.witness[0],
            "num_candidates": len(ids),
            "graph_uses_waypoint": active,
            "predicted_action": {
                arm: int(ids[c.argmin(), 0]) for arm, c in guessed.items()
            },
            "actual_action": {
                arm: int(ids[c.argmin(), 0]) for arm, c in oracle.items()
            },
            "bc_action": int(policy.argmax()),
        }


def check_original(panel, folder):
    lock = json.loads((ROOT / "freeze.json").read_text())
    if lock["fits"][panel] != digest(folder / "fit.json"):
        raise ValueError("Original fit changed")
    for p, sha in (lock["code"] | lock["input_files"]).items():
        if digest(Path(p)) != sha:
            raise ValueError(f"Original model input changed: {p}")


@torch.inference_mode()
def run(panel, part, device, offset, stride):
    folder = ROOT / panel
    check_original(panel, folder)
    fit = Fitted(folder, panel, False)
    bench = Benchmark(panel, device=device)
    out = OUT / part / panel
    out.mkdir(parents=True, exist_ok=True)
    if part == "test":
        lock = json.loads((OUT / "freeze.json").read_text())
        if lock["protocol"] != digest(DOC) or lock["runner"] != digest(Path(__file__)):
            raise ValueError(
                "The follow-up is not using its sealed protocol and runner"
            )
        if set(lock["seeds"][panel]) != set(seeds(panel, part)):
            raise ValueError("Fresh test split changed")
        if device != lock["devices"][panel]:
            raise ValueError("Test backend differs from the lock")
        arms = (*BASE, *lock["repair_arms"])
    else:
        arms = (*BASE, *MECHANISMS)
    weight = OUT / "fit" / f"{panel}.pt"
    if part == "test" and digest(weight) != lock["precision_fits"][panel]:
        raise ValueError("Frozen precision weights changed")
    precision = net(fit.mean.numel(), 1).eval()
    precision.load_state_dict(torch.load(weight, weights_only=True))
    for i, seed in enumerate(seeds(panel, part)[offset::stride]):
        path = out / f"{seed}.json"
        prior_case = json.loads(path.read_text()) if path.exists() else None
        completed = prior_case["runs"] if prior_case else {}
        if all(arm in completed for arm in arms):
            continue
        begin = perf_counter()
        task = bench.task(seed)
        planner = Comparison(bench, task, seed, fit, precision)
        order = np.roll(arms, seed % len(arms)).tolist()
        traces = {
            **completed,
            **{arm: planner.rollout_arm(arm) for arm in order if arm not in completed},
        }
        if part == "dev" and (i * stride + offset) < 8:
            probe = planner.intervention()
        else:
            probe = None
        planner.close()
        write_json(
            path,
            {
                "panel": panel,
                "seed": seed,
                "backend": device,
                "target": task.target.tolist(),
                "start": task.start.tolist(),
                "witness": task.witness,
                "budget": budget(panel, seed),
                "threshold": THRESHOLD[panel],
                "runs": traces,
                "intervention": probe,
                "seconds": perf_counter()
                - begin
                + (prior_case["seconds"] if prior_case else 0),
            },
        )
        print(panel, part, seed, round(perf_counter() - begin, 2), flush=True)


def validate(panel, part):
    from icml27.stage5_report import validate_trace

    root = OUT / part / panel
    bench = Benchmark(panel, load_model=False)
    start = perf_counter()
    selected = tuple(seeds(panel, part))
    deviations = []
    if part == "test":
        lock = json.loads((OUT / "freeze.json").read_text())
        arms = (*BASE, *lock["repair_arms"])
    else:
        arms = (*BASE, *MECHANISMS)
    for seed in selected:
        case = json.loads((root / f"{seed}.json").read_text())
        # The Stage 5 replayer accepts any subset as long as arms with MPC
        # names use the same candidate menu and direct policies use none.
        assert case["seed"] == seed and case["panel"] == panel
        deviations.append(validate_trace(bench, case, seed, expected_arms=arms))
    write_json(
        root / "replay.json",
        {
            "panel": panel,
            "seeds": selected,
            "policy_episodes": len(selected) * len(arms),
            "max_abs_error": max(deviations),
            "seconds": perf_counter() - start,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("run", "verify", "fit"))
    p.add_argument("panel", choices=PANELS)
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.operation == "run":
        run(a.panel, a.part, a.device, a.offset, a.stride)
    elif a.operation == "verify":
        validate(a.panel, a.part)
    else:
        fit_precision(a.panel)


if __name__ == "__main__":
    main()
