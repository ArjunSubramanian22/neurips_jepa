"""Planning follow-up of the SIGReg kill test (docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md, "Planning follow-up").
Runs only if the kill test verdict is PASS. Exploratory: the validation goals are development data.

Block-batch encoders (8 layouts x 16 episodes per batch, full K = 64 pool, original loss, 20,000 steps):
  E2:  the kill-test cell-2 runs kill_e2_c2_s{s}
  E3b: kill_e3b_block_s{s}, trained here with the same settings on e3b_K64_s{s}
Then, the pilot way (pilot.train_dynamics / train_cost / evaluate settings): D64 = frozen-encoder dynamics on
the K64 pool, C64 = temporal cost head on the K64 pool, and E64_D64_C64 planned on the pilot validation goals
(CEM 300/10/30, horizon 5, context 2, pilot CEM seed).

  python3.13 -m icml27.diversity.kill_followup chain   --env e2 --seed 0
  python3.13 -m icml27.diversity.kill_followup compare
Comparison per seed: S(block) - S(pilot E64_D64_C64, same seed), paired on goals, unit-weighted, 95% CI by the
step-4 bootstrap (units, then goals within units; 10,000 draws, rng 0).
Predictions: E2 block > pilot (difference > 0); E3b block >= pilot - 10 points.
"""

import argparse
import json
from pathlib import Path

from icml27.diversity import explore as X
from icml27.diversity import pilot, smoke
from icml27.diversity import step4_analysis as S4
from icml27.diversity import train as T

OUT = smoke.path(Path("reports/icml27/diversity/sigreg"), "sigreg")
LABEL = "kill_block_E64_D64_C64"


def enc_name(e, s):
    return f"kill_e2_c2_s{s}" if e == "e2" else f"kill_e3b_block_s{s}"


def chain(e, s):
    from icml27.diversity.cost import fit_temporal

    enc, ds = enc_name(e, s), f"{e}_K64_s{s}"
    if e == "e3b":
        T.train(enc, ds, pilot.STEPS, seed=s, layouts_per_batch=8)
    assert (T.RUNS / enc / "DONE").exists(), f"{enc} not finished"
    dyn, cst = f"{enc}_D64", f"{enc}_C64"
    T.train(dyn, ds, pilot.STEPS, seed=s, frozen_encoder=enc)
    fit_temporal(cst, enc, ds, seed=s, **pilot.COST)
    X.plan_eval(e, s, dyn, cst, LABEL, goals="val")


def compare():
    from icml27.diversity import verify

    missing = [verify.status(n) for n in verify.FOLLOWUP if not verify.complete(n)]
    if missing:  # user rule: no comparison until all four plan files are complete (76 goals E2, 96 goals E3b)
        raise SystemExit("follow-up incomplete, not comparing: " + json.dumps(missing))
    res = {}
    for e, rule in (("e2", "block > pilot"), ("e3b", "block >= pilot - 10")):
        for s in (0, 1):
            p = X.OUT / e / f"plan_{LABEL}_val_s{s}.jsonl"
            if not p.exists():
                res[f"{e}_s{s}"] = "not run"
                continue
            block = [json.loads(l) for l in p.read_text().splitlines()]
            ref = [json.loads(l) for l in (pilot.OUT / e / f"E64_D64_C64_s{s}.jsonl").read_text().splitlines()]
            d = S4.contrast({"block": block, "pilot": ref}, {"block": 1.0, "pilot": -1.0})
            ok = d["est"] > 0 if e == "e2" else d["est"] >= -10
            res[f"{e}_s{s}"] = {"block": S4.raw(block), "pilot": S4.raw(ref), "difference": d,
                                "prediction": rule, "prediction_holds": bool(ok)}
            if e == "e2":  # added 25 Dec at the user's request, after the PASS and before any follow-up output
                extra = {}  # was opened; no prediction attached
                for cell in ("J8", "E8_D8_C8"):
                    other = [json.loads(l) for l in (pilot.OUT / e / f"{cell}_s{s}.jsonl").read_text().splitlines()]
                    extra[cell] = {"pilot": S4.raw(other),
                                   "difference_block_minus": S4.contrast({"block": block, cell: other},
                                                                         {"block": 1.0, cell: -1.0})}
                res[f"{e}_s{s}"]["also_vs_pilot_no_prediction"] = extra
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kill_followup.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


JBLOCK = smoke.path(Path("reports/icml27/diversity/sigreg/jblock"), "jblock")


def jblock(s, env="e2"):
    """Exploratory (user request 25 Dec): E2 J64 with block batches, J8 recipe exactly (pilot.evaluate): the block
    encoder's own joint predictor (kill_e2_c2_s{s}/final.pt) and its C64 temporal cost (pilot.COST on D64).
    env="e3b" (same recipe on kill_e3b_block_s{s}): development input to item F's recipe rule only."""
    run = f"kill_e2_c2_s{s}" if env == "e2" else f"kill_e3b_block_s{s}"
    assert (T.RUNS / run / "DONE").exists() and (T.RUNS / f"{run}_C64").exists()
    pilot.evaluate(env, s, ("J", 64), override=(run, f"{run}_C64", "Jblock64", JBLOCK))


def compare_jblock():
    """Committed before any Jblock64 output was opened. No prediction (exploratory, development goals)."""
    res = {}
    rows = {}
    for s in (0, 1):
        p = JBLOCK / "e2" / f"Jblock64_s{s}.jsonl"
        assert p.exists() and len(p.read_text().splitlines()) == 76, f"Jblock64 s{s} incomplete"
        rows[s] = {"Jblock64": [json.loads(l) for l in p.read_text().splitlines()],
                   "J8": [json.loads(l) for l in (pilot.OUT / "e2" / f"J8_s{s}.jsonl").read_text().splitlines()],
                   "J64": [json.loads(l) for l in (pilot.OUT / "e2" / f"J64_s{s}.jsonl").read_text().splitlines()],
                   "block_E64_D64_C64": [json.loads(l) for l in (X.OUT / "e2" / f"plan_{LABEL}_val_s{s}.jsonl").read_text().splitlines()]}
    for ref in ("J8", "J64", "block_E64_D64_C64"):  # primary descriptive comparison: J8; the other two are context
        per = {f"s{s}": {"Jblock64": S4.raw(rows[s]["Jblock64"]), ref: S4.raw(rows[s][ref]),
                         "difference": S4.contrast({"a": rows[s]["Jblock64"], "b": rows[s][ref]}, {"a": 1.0, "b": -1.0})}
               for s in (0, 1)}
        both = {f"{c}{s}": rows[s][c] for c in ("Jblock64", ref) for s in (0, 1)}
        mean = S4.contrast(both, {"Jblock640": .5, "Jblock641": .5, f"{ref}0": -.5, f"{ref}1": -.5})
        res[f"Jblock64 - {ref}"] = {"per_seed": per, "two_seed_mean": mean}
    (OUT / "jblock_compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["chain", "compare", "jblock", "compare_jblock"])
    ap.add_argument("--env")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    {"chain": lambda: chain(a.env, a.seed), "compare": compare, "jblock": lambda: jblock(a.seed, a.env or "e2"),
     "compare_jblock": compare_jblock}[a.op]()


if __name__ == "__main__":
    main()
