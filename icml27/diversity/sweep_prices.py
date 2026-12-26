"""Prices for item 2 (sweep; docs/ICML_DIVERSITY_SIGREG_ITEMS.md). CPU only, same procedures as sigreg_prices.py.

  python3.13 -m icml27.diversity.sweep_prices --part i --parts n     (parallel parts)
  python3.13 -m icml27.diversity.sweep_prices --merge --parts n
Output: reports/icml27/diversity/sigreg/sweep_prices.json
"""

import argparse
import json
from pathlib import Path

import torch

from icml27.diversity import sigreg_prices as P

OUT = Path("reports/icml27/diversity/sigreg/sweep_prices.json")
COLLAPSE = [(64, 128, 64), (64, 128, 4), (64, 32, 8), (64, 64, 8), (64, 256, 8), (64, 64, 32), (64, 256, 32),
            (32, 128, None), (16, 32, None), (16, 64, None)]
CACHED = [("e2_enc_K64_s0_tv3idm", "e2_K64_s0",
           ((128, 64), (128, 4), (32, 8), (64, 8), (256, 8), (64, 32), (256, 32))),
          ("e3b_enc_K64_s0", "e3b_K64_s0",
           ((128, 64), (128, 4), (32, 8), (64, 8), (256, 8), (64, 32), (256, 32))),
          ("e2_enc_K8_s0", "e2_K8_s0", ((32, None), (64, None), (256, None)))]


def tasks():
    out = [("collapse", K, N, G, s) for K, N, G in COLLAPSE for s in (0, 1)]
    out += [("cached", run, ds, N, G) for run, ds, cells in CACHED for N, G in cells]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(argv)
    if a.merge:
        rows = [json.loads(l) for i in range(a.parts)
                for l in (OUT.parent / f"sweep_prices_part{i}.jsonl").read_text().splitlines()]
        OUT.write_text(json.dumps({"collapse": [r for r in rows if "S_c" in r],
                                   "healthy_cached": [r for r in rows if "S" in r]}, indent=1))
        return
    torch.set_num_threads(2)
    part = OUT.parent / f"sweep_prices_part{a.part}.jsonl"
    for i, t in enumerate(tasks()):
        if i % a.parts != a.part:
            continue
        if t[0] == "collapse":
            _, K, N, G, s = t
            m, se = P.collapse_price(K, N, G, s)
            row = {"K": K, "N": N, "G": G, "seed": s, "S_c": m, "se": se}
        else:
            _, run, ds, N, G = t
            m, se = P.cached_price(run, ds, N, G)
            row = {"run": run, "dataset": ds, "N": N, "G": G, "S": m, "se": se}
        print(json.dumps(row), flush=True)
        with open(part, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
