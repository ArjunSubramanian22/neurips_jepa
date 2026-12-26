"""EXPLORATORY: planning on E3b with 1,024 backgrounds (user request 26 December 2026; development goals only).

Protocol: docs/ICML_DIVERSITY_SIGREG_ITEMS.md, "B1024 planning". Prediction and goals committed before training
(reports/icml27/diversity/sigreg/b1024plan/{goals.json, prediction.json}).

Encoders: item 3's B1024 (random batches) and B1024G32 (32 backgrounds x 4 episodes), seeds 0 and 1, resumed from
their saved 5,000-step state (copied; the item 3 runs are never written) to 20,000 steps on the same 20,000-step
schedule. Joint recipe (pilot J cells): the encoder run's own jointly trained predictor (final.pt) and a temporal
cost head fit with pilot.COST on the run's own data (e3b_K64_s{seed}@bg1024).

Goals: the 96 E3b pilot validation goals (development; val shapes), each planned twice with the start and the goal
images sharing one background:
  train  a background used in training (ids 0-1023; one per goal, rng 516100, without replacement)
  new    a background never used in training (ids 1024-1119; one per goal, rng 516101 permutation)
Every encoder and seed plans the same 96 (goal, background) pairs.

  python3.13 -m icml27.diversity.b1024_plan goals            (writes goals.json; once, before training)
  python3.13 -m icml27.diversity.b1024_plan chain --arm block --seed 0
  python3.13 -m icml27.diversity.b1024_plan compare
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from icml27.diversity import backgrounds, pilot, smoke
from icml27.diversity import bg_test as BG
from icml27.diversity import step4_analysis as S4
from icml27.diversity import train as T

OUT = smoke.path(Path("reports/icml27/diversity/sigreg/b1024plan"), "b1024plan")
GOALS = Path("reports/icml27/diversity/sigreg/b1024plan/goals.json")  # committed; read in smoke mode too
ARMS = {"random": "B1024", "block": "B1024G32"}
CONDS = ("train", "new")
N_GOALS = 96


def run_name(arm, seed):
    return BG.run_name(ARMS[arm], seed) + "_20k"


def dataset(seed):
    return f"e3b_K64_s{seed}@bg1024"


def make_goals():
    assert not GOALS.exists(), "goals.json is frozen"
    rows = pilot.val_goals("e3b")
    assert len(rows) == N_GOALS
    bg_train = np.random.default_rng(516100).choice(1024, N_GOALS, replace=False)
    bg_new = 1024 + np.random.default_rng(516101).permutation(N_GOALS)
    out = [{"goal_index": i, "unit": int(r[0]), "unit_seed": int(r[1]), "start": np.asarray(r[3]).tolist(),
            "target": np.asarray(r[4]).tolist(), "difficulty": r[5], "stratum": r[6],
            "bg_train": int(bg_train[i]), "bg_new": int(bg_new[i])} for i, r in enumerate(rows)]
    GOALS.parent.mkdir(parents=True, exist_ok=True)
    GOALS.write_text(json.dumps(out, indent=1))


def goal_rows(cond):
    """val_goals format, with the unit replaced by (unit, background id)."""
    rows = pilot.val_goals("e3b")
    G = json.loads(GOALS.read_text())
    assert len(G) == len(rows) == N_GOALS
    out = []
    for r, g in zip(rows, G):
        assert g["unit"] == r[0] and np.allclose(g["start"], r[3]) and np.allclose(g["target"], r[4])
        out.append((r[0], r[1], (r[2], g["bg_" + cond]), r[3], r[4], r[5], r[6]))
    return out


class BgEnv:
    """The base environment with a static background composited onto every rendered frame (floor pixels exactly
    (255, 255, 255), as backgrounds.Composited does for the stored data). Units are (unit, background id)."""

    def __init__(self, base):
        self.base, self.ACTION_DIM, self.BUDGET = base, base.ACTION_DIM, base.BUDGET
        self._bank = {}

    def bg(self, k):
        if k not in self._bank:
            self._bank[k] = backgrounds.bank_ids([k])[0]
        return self._bank[k]

    def render_many(self, units, states):
        x = self.base.render_many([u for u, _ in units], states)
        b = np.stack([self.bg(k) for _, k in units])
        return np.where((x == 255).all(-1, keepdims=True), b, x)

    def step(self, unit, state, action):
        return self.base.step(unit[0], state, action)

    def success(self, state, target, unit=None):
        return self.base.success(state, target, None if unit is None else unit[0])


def prepare(arm, seed):
    src, dst = T.RUNS / BG.run_name(ARMS[arm], seed), T.RUNS / run_name(arm, seed)
    assert (src / f"PAUSED_{smoke.pick(5000, 20)}").exists(), f"{src} is not paused"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "state.pt").exists():
        return
    for f in ("log.jsonl", "state.pt"):  # state.pt last: its presence marks a complete copy
        tmp = dst / (f + ".tmp")
        shutil.copyfile(src / f, tmp)
        os.replace(tmp, dst / f)


def chain(arm, seed, device="mps"):
    from icml27.diversity.cost import fit_temporal

    K, G = BG.CELLS[ARMS[arm]]
    assert K == 1024
    run = run_name(arm, seed)
    prepare(arm, seed)
    T.train(run, dataset(seed), smoke.pick(20000, 30), seed=seed, layouts_per_batch=G, stop_at=None,
            ckpt_steps=smoke.pick((10000, 20000), (30,)))
    assert (T.RUNS / run / "DONE").exists()
    ck = smoke.pick(20000, 30)  # class at 20,000 steps (item 3 rule; reported, does not change item 3's score)
    cls = OUT / "class_20k.jsonl"
    if not (cls.exists() and any(json.loads(l)["run"] == run for l in cls.read_text().splitlines())):
        row = dict(BG.measure(run, ck, device), arm=arm, seed=seed)
        cls.parent.mkdir(parents=True, exist_ok=True)
        with open(cls, "a") as f:
            f.write(json.dumps(row) + "\n")
    fit_temporal(run + "_C", run, dataset(seed), seed=seed, **pilot.COST)
    for cond in CONDS:
        pilot.evaluate("e3b", seed, ("J", 1024), device=device, override=(run, run + "_C", f"{arm}_{cond}", OUT),
                       goal_rows=goal_rows(cond), env_wrap=BgEnv)


def plan_file(arm, cond, seed):
    return OUT / "e3b" / f"{arm}_{cond}_s{seed}.jsonl"


def compare():
    """Committed before any output exists. Prediction: block > random on training backgrounds in both seeds."""
    rows = {}
    for arm in ARMS:
        for cond in CONDS:
            for s in (0, 1):
                p = plan_file(arm, cond, s)
                r = [json.loads(l) for l in p.read_text().splitlines()]
                assert len({x["goal_index"] for x in r}) == N_GOALS, f"{p} incomplete"
                rows[(arm, cond, s)] = r
    res = {"exploratory": True}
    for cond in CONDS:
        per = {f"s{s}": {"block": S4.raw(rows[("block", cond, s)]), "random": S4.raw(rows[("random", cond, s)]),
                         "block_minus_random": S4.contrast({"a": rows[("block", cond, s)], "b": rows[("random", cond, s)]},
                                                           {"a": 1.0, "b": -1.0})} for s in (0, 1)}
        both = {f"{a}{s}": rows[(a, cond, s)] for a in ARMS for s in (0, 1)}
        mean = S4.contrast(both, {"block0": .5, "block1": .5, "random0": -.5, "random1": -.5})
        res[cond] = {"per_seed": per, "two_seed_mean_block_minus_random": mean}
    res["prediction_block_above_random_train_backgrounds_both_seeds"] = all(
        res["train"]["per_seed"][f"s{s}"]["block"]["S_unit_mean"] > res["train"]["per_seed"][f"s{s}"]["random"]["S_unit_mean"]
        for s in (0, 1))
    res["new_minus_train"] = {f"{a}_s{s}": S4.contrast({"n": rows[(a, "new", s)], "t": rows[(a, "train", s)]},
                                                     {"n": 1.0, "t": -1.0}) for a in ARMS for s in (0, 1)}
    (OUT / "compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["goals", "chain", "compare"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    if a.op == "goals":
        make_goals()
    elif a.op == "chain":
        chain(a.arm, a.seed, a.device)
    else:
        compare()


if __name__ == "__main__":
    main()
