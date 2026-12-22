"""Exploratory v2 validation only. No edits to frozen search or final seeds."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.run_planning_benchmark_v2 import (
    _execute,
    _goal,
    _SimWorld,
    cem_from,
    load_protocol,
    verify_consistency,
)
from src.mpc import oracle_propose
from src.planning_tasks import task_distance
from src.planning_v2_learned import planner_rng


def trial(job):
    task, seed, mode = job
    path = Path("reports/icml27/oracle") / f"{task}_{seed}_{mode}.json"
    if path.exists():
        return
    p = load_protocol()
    assert seed in p["splits"]["validation"]
    spec = verify_consistency(p)[1]
    g = _goal(p, spec, task, seed)
    cem = cem_from(p, p["cem_grid"][0])
    rng = planner_rng(seed, task, 6)
    if mode == "random":
        cem.update(population=72, n_iterations=1)
    if mode == "small":
        cem.update(population=12, n_iterations=2)
    trace = []

    def propose(warm):
        remaining = 6 - len(trace)
        h = 6 if mode == "fixed" else remaining
        if mode == "cold":
            warm = None
        a, seq, cost = oracle_propose(
            _SimWorld(g["sim"]),
            lambda w: task_distance(task, w.sim.x, g["goal_positions"], g["region"]),
            dict(cem, horizon=h),
            rng,
            None if warm is None else warm[:h],
        )
        assert np.all((seq >= cem["lower"]) & (seq <= cem["upper"]))
        trace.append(dict(horizon=h, cost=cost, sequence=seq.tolist()))
        return a, seq, cost

    result = _execute(g, propose, p)
    if result["error"]:
        raise RuntimeError(result)
    row = dict(task=task, seed=seed, mode=mode, trace=trace, **result)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(path)
    print(task, seed, mode, result["status"], result["normalized_progress"], flush=True)


if __name__ == "__main__":
    Path("reports/icml27/oracle").mkdir(exist_ok=True)
    p = load_protocol()
    with ProcessPoolExecutor(4) as pool:
        list(
            pool.map(
                trial,
                [
                    (t, s, m)
                    for m in ("remaining", "random", "cold", "small", "fixed")
                    for s in p["splits"]["validation"]
                    for t in p["tasks"]
                ],
            )
        )
