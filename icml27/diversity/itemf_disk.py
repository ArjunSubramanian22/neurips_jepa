"""Item F disk plan (user decision 25 December 2026).

Deletion is allowed ONLY for new training pools built for item F's final runs ({e2,e3b}_K{64,8}_s{3..7}), ONLY after
every final run that uses the pool is verified done (verify.py), and ONLY after the rebuild check has passed: one
new pool is rebuilt under another name and every file's SHA-256 must match exactly (meta.json compared without its
"name" field). If the check fails, nothing is ever deleted. Never: pools for seeds 0-2, trained models, results, or
anything sealed.

  python3.13 -m icml27.diversity.itemf_disk rebuild_check --env e2 --seed 3 --k 8
  python3.13 -m icml27.diversity.itemf_disk delete --name e2_K64_s3
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from icml27.diversity import data, pools, smoke

DATA = smoke.path(Path("/Users/Arjun/icml27_durable/data"), "data")
RECORD = smoke.path(Path("reports/icml27/diversity/itemf"), "itemf") / "disk_rebuild_check.json"
LOG = smoke.path(Path("reports/icml27/diversity/itemf"), "itemf") / "disk_deletions.jsonl"
DELETABLE = re.compile(r"^(e2|e3b)_K(64|8)_s([3-7])$")
FILES = ("pixels", "actions", "states", "units")


def checksums(name):
    p = data.paths(name)
    out = {f: hashlib.sha256(Path(p[f]).read_bytes()).hexdigest() for f in FILES}
    meta = json.loads(Path(p["meta"]).read_text())
    meta.pop("name", None)
    out["meta_without_name"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return out


def rebuild_check(env, seed, k):
    name = pools.dataset_name(env, seed, k)
    assert DELETABLE.match(name), name
    if not Path(data.paths(name)["meta"]).exists():
        pools.build(env, seed, k)
    twin = name + "_rebuildcheck"
    data.build(twin, env, pools.pool(env, seed, k), seed=pools.BASE[env] + 900 + 10 * seed + pools.KS.index(k), size=64)
    a, b = checksums(name), checksums(twin)
    ok = a == b
    res = {"pool": name, "twin": twin, "match": ok, "original": a, "rebuilt": b}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(res, indent=1))
    if ok:  # the twin is itself an item F copy whose content is verified identical; remove only it
        shutil.rmtree(data.paths(twin)["root"])
    print(json.dumps({"pool": name, "match": ok}))
    return ok


def users_done(name):
    """Every item F final job on this pool is verified done (script in queue/done AND complete output)."""
    from icml27.diversity import itemf, verify

    env, k, seed = DELETABLE.match(name).groups()
    k, seed = int(k), int(seed)
    arms = ["g"] if k == 8 else [a for a in "abcdefh" if seed in itemf.final_seeds(env, a)]
    jobs = [f"260_itemf_final_{env}_{a}_s{seed}.sh" for a in arms]
    return all(verify.complete(j) for j in jobs), jobs


def delete(name):
    m = DELETABLE.match(name)
    assert m, f"{name}: not an item F final pool; never deleted"
    assert int(m.group(3)) >= 3
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    assert rec.get("match") is True, "rebuild check has not passed; nothing is deleted"
    ok, jobs = users_done(name)
    assert ok, f"{name}: not every run using it is verified done: {jobs}"
    target = Path(data.paths(name)["root"]).resolve()
    assert target.name == name and target.parent.name == "data"
    sums = checksums(name)
    shutil.rmtree(target)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"deleted": name, "checksums": sums, "users": jobs}) + "\n")
    print("deleted", name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["rebuild_check", "delete", "checksums"])
    ap.add_argument("--env")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    if a.op == "rebuild_check":
        rebuild_check(a.env, a.seed, a.k)
    elif a.op == "delete":
        delete(a.name)
    else:
        print(json.dumps(checksums(a.name), indent=1))


if __name__ == "__main__":
    main()
