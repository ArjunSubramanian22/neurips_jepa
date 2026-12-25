"""T3 step-4 predictions (docs/ICML_DIVERSITY_THEORY_PREREG.md, T3), computed from latents only, before any
step-4 planning output is opened. CPU, one process.

  python3.13 -m icml27.diversity.t3 --env e2 --N 8 --tag tv3idm   (pairs whose latents exist are measured;
  the prediction is written once all three pairs exist)
Output: reports/icml27/diversity/theory/t3_step4.jsonl (one row per pair, then one prediction row per env).
"""

import argparse
import json
from pathlib import Path

import torch

from icml27.diversity import coverage as C
from icml27.diversity import explore as X
from icml27.diversity.train import RUNS

OUT = Path("reports/icml27/diversity/theory/t3_step4.jsonl")
TAU = json.loads(Path("reports/icml27/diversity/theory/tests_pilot_e3b.json").read_text())["tau"]  # 0.5 * min pilot E3b gap (T3)


def done_pairs():
    if not OUT.exists():
        return {}
    return {(r["env"], r["tag"], r["seed"], r["pair"]): r for r in map(json.loads, OUT.read_text().splitlines()) if "pair" in r}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--tag", default="tv3idm")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    e, N, s, t = a.env, a.N, a.seed, a.tag
    pairs = {f"E{N}_D{N}": (N, N), f"E64_D{N}": (64, N), "E64_D64": (64, 64)}
    have = done_pairs()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    for name, (ke, kd) in pairs.items():
        if (e, t, s, name) in have:
            continue
        enc, dyn = X.r_enc(e, ke, s, t), X.r_dyn(e, ke, kd, s, t)
        if not ((RUNS / dyn / "DONE").exists() and (RUNS / enc / "DONE").exists()):
            print(f"{name}: latents not ready ({dyn})", flush=True)
            continue
        row = dict(C.measure(e, enc, dyn, cache), pair=name, tag=t, seed=s, N=N)
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
        have[(e, t, s, name)] = row
    if all((e, t, s, n) in have for n in pairs):
        u = {n: have[(e, t, s, n)]["U"] for n in pairs}
        dU = u[f"E64_D{N}"] - u[f"E{N}_D{N}"]
        pred = {"env": e, "tag": t, "seed": s, "N": N, "tau": TAU, "dU": dU,
                "harm_prediction": "HARM" if dU >= TAU else "NO HARM",
                "rescue_prediction": "RESCUE" if u["E64_D64"] < u[f"E64_D{N}"] else "NO RESCUE", "U": u}
        with open(OUT, "a") as f:
            f.write(json.dumps(pred) + "\n")
        print(json.dumps(pred), flush=True)


if __name__ == "__main__":
    main()
