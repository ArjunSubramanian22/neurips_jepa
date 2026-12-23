"""Larger fresh paired comparison of two frozen Reacher planners."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import torch

from icml27.path_c import net
from icml27.stage5 import Fitted, Planner, budget
from icml27.stage5_domains import Benchmark
from icml27.stage5_followup import OUT as FIT_ROOT
from icml27.stage5_followup import ROOT, check_original
from icml27.stage5_protocol import THRESHOLD, digest, write_json
from icml27.stage5_report import validate_trace

OUT = Path("/private/tmp/icml-reacher-confirmation")
REPORT = Path("reports/icml27/reacher_confirmation")
DOC = Path("docs/ICML_REACHER_CONFIRMATION_PROTOCOL.md")
SEEDS = range(151000, 151512)
ARMS = ("precision_only", "graph")


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "freeze.json").exists() and not list(OUT.glob("*_eval.json"))
    check_original("reacher", ROOT / "reacher")
    weight = digest(FIT_ROOT / "fit" / "reacher.pt")
    origin = json.loads((FIT_ROOT / "freeze.json").read_text())
    assert weight == origin["precision_fits"]["reacher"]
    seal = {
        "protocol": digest(DOC),
        "runner": digest(Path(__file__)),
        "precision": weight,
        "arms": ARMS,
        "seeds": list(SEEDS),
    }
    write_json(OUT / "freeze.json", seal)
    write_json(REPORT / "freeze.json", seal)


@torch.inference_mode()
def run(offset, stride):
    seal = json.loads((OUT / "freeze.json").read_text())
    weight = FIT_ROOT / "fit" / "reacher.pt"
    assert seal["runner"] == digest(Path(__file__)) and seal["protocol"] == digest(DOC)
    assert seal["seeds"] == list(SEEDS) and digest(weight) == seal["precision"]
    check_original("reacher", ROOT / "reacher")
    fit = Fitted(ROOT / "reacher", "reacher", False)
    precision = net(fit.mean.numel(), 1).eval()
    precision.load_state_dict(torch.load(weight, weights_only=True))
    bench = Benchmark("reacher")
    for seed in SEEDS[offset::stride]:
        path = OUT / f"{seed}_eval.json"
        if path.exists():
            continue
        task = bench.task(seed)
        planner = Planner(bench, task, seed)

        @cache
        def scores(key, stage, planner=planner):
            ids, z, features, raw = planner.predict(key, stage)
            _, h, width = features.shape
            value = precision(fit.normalized(features.reshape(-1, width), planner.g))
            cost = value.reshape(len(features), h).min(1).values.clamp_min(0)
            graph = fit.score("graph", z, features, planner.g, raw, 0)
            return ids, cost, graph

        traces = {}
        for arm in np.roll(ARMS, seed % len(ARMS)):
            obs = task.restart()
            trace = []
            for stage in range(budget("reacher", seed)):
                ids, p, g = scores(planner.key(obs), stage)
                cost = p if arm == "precision_only" else g
                assert torch.isfinite(cost).all()
                action = int(ids[cost.argmin(), 0])
                obs, state = task.move(task.commands[action])
                error = task.error(state, task.target)
                trace.append([action, error, len(ids), 0.0, state.tolist()])
                if error < THRESHOLD["reacher"]:
                    break
            traces[arm] = trace
        scores.cache_clear()
        planner.close()
        write_json(
            path,
            {
                "seed": seed,
                "panel": "reacher",
                "start": task.start.tolist(),
                "target": task.target.tolist(),
                "witness": task.witness,
                "threshold": THRESHOLD["reacher"],
                "budget": budget("reacher", seed),
                "runs": traces,
            },
        )
        print(seed, flush=True)


def verify(offset, stride):
    bench = Benchmark("reacher", load_model=False)
    chosen = list(SEEDS[offset::stride])
    errors = []
    for seed in chosen:
        case = json.loads((OUT / f"{seed}_eval.json").read_text())
        assert case["seed"] == seed
        errors.append(validate_trace(bench, case, seed, expected_arms=ARMS))
    write_json(
        OUT / f"replay-{offset}-of-{stride}.json",
        {
            "seeds": chosen,
            "episodes": 2 * len(chosen),
            "max_abs_error": max(errors),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("freeze", "run", "verify"))
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.operation == "freeze":
        freeze()
    else:
        {"run": run, "verify": verify}[a.operation](a.offset, a.stride)


if __name__ == "__main__":
    main()
