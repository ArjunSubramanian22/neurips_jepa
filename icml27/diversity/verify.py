"""Completion check for queued jobs (user rule, 25 December 2026).

A job counts as DONE only if its script is in queue/done AND its output exists with the expected number of
rows (plan files: one row per goal, distinct goal indices). Anything else is reported by state: deferred, held
(including jobs the RAM guard stopped), pending, running, failed, or done-but-incomplete.

  python3.13 -m icml27.diversity.verify followup        # the four planning follow-up runs
  python3.13 -m icml27.diversity.verify all             # every item job in the queue
"""

import json
import re
import sys
from pathlib import Path

Q = Path("/Users/Arjun/icml27_durable/queue")
REPO = Path(__file__).resolve().parents[2]
SIG = REPO / "reports/icml27/diversity/sigreg"
DATA = Path("/Users/Arjun/icml27_durable/data")
GOALS = {"e2": 76, "e3b": 96}
STATES = ("done", "running", "pending", "held", "deferred", "failed")


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def metric_count(path, run, ckpts):
    got = {r["checkpoint"] for r in rows(path) if r.get("run") == run}
    return len(got & set(ckpts)), len(ckpts)


def output_check(name):
    """(complete, description) for a job script name like 211_follow_e2_s1.sh."""
    m = re.match(r"\d+_follow_(e2|e3b)_s(\d)\.sh$", name)
    if m:
        e, s = m.group(1), int(m.group(2))
        r = rows(REPO / f"reports/icml27/diversity/explore/{e}/plan_kill_block_E64_D64_C64_val_s{s}.jsonl")
        n = len({x["goal_index"] for x in r})
        return n == GOALS[e] and len(r) == GOALS[e], f"plan file {n}/{GOALS[e]} goals"
    m = re.match(r"\d+_item1_c(\d+)_s(\d)\.sh$", name)
    if m:
        from icml27.diversity import kill_test as KT

        c, s = int(m.group(1)), int(m.group(2))
        k, n = metric_count(SIG / "kill_metrics.jsonl", KT.run_name(c, s), KT.ckpts(c))
        return k == n, f"kill_metrics {k}/{n} checkpoints"
    m = re.match(r"\d+_sweep_\d+_(S\d+)_s(\d)\.sh$", name)
    if m:
        from icml27.diversity import sweep

        k, n = metric_count(SIG / "sweep_metrics.jsonl", sweep.run_name(m.group(1), int(m.group(2))), sweep.CKPTS)
        return k == n, f"sweep_metrics {k}/{n} checkpoints"
    m = re.match(r"\d+_b1024plan_(random|block)_s(\d)\.sh$", name)
    if m:
        from icml27.diversity import b1024_plan as BP
        ns = [len({x["goal_index"] for x in rows(BP.plan_file(m.group(1), c, int(m.group(2))))}) for c in BP.CONDS]
        return all(n == BP.N_GOALS for n in ns), "b1024 plan files " + "/".join(f"{n}/{BP.N_GOALS}" for n in ns) + " goals"
    if re.match(r"\d+_analysis_bgprobe\.sh$", name):
        from icml27.diversity import bg_probe
        r = rows(bg_probe.OUT)
        n = len({(x["run"], x["checkpoint"]) for x in r})
        want = len(bg_probe.RUNS) * len(bg_probe.CKPTS)
        return n == want, f"bg_probe rows {n}/{want}"
    m = re.match(r"\d+_sweep_ext_(S\d+)_s(\d)\.sh$", name)
    if m:
        from icml27.diversity import sweep_ext
        k, n = metric_count(sweep_ext.METRICS, sweep_ext.run_name(m.group(1), int(m.group(2))), sweep_ext.CKPTS)
        return k == n, f"sweep_ext_metrics {k}/{n} checkpoints"
    m = re.match(r"\d+_bg_(B\w+)_s(\d)\.sh$", name)
    if m:
        from icml27.diversity import bg_test

        k, n = metric_count(SIG / "bg_metrics.jsonl", bg_test.run_name(m.group(1), int(m.group(2))), bg_test.CKPTS)
        return k == n, f"bg_metrics {k}/{n} checkpoints"
    m = re.match(r"\d+_jblock64_(?:(e3b)_)?s(\d)\.sh$", name)
    if m:
        env = m.group(1) or "e2"
        r = rows(SIG / "jblock" / env / f"Jblock64_s{m.group(2)}.jsonl")
        n = len({x["goal_index"] for x in r})
        return n == GOALS[env] and len(r) == GOALS[env], f"Jblock64 {env} plan file {n}/{GOALS[env]} goals"
    m = re.match(r"\d+_itemf_tune_(e2|e3b)_([a-h]\d?|frx?)\.sh$", name)
    if m:
        env, tag = m.groups()
        r = rows(REPO / f"reports/icml27/diversity/itemf/{env}/{tag}_joint_val_s0.jsonl") or \
            rows(REPO / f"reports/icml27/diversity/itemf/{env}/{tag}_staged_val_s0.jsonl")
        n = len({x["goal_index"] for x in r})
        return n == GOALS[env] and len(r) == GOALS[env], f"itemf tuning plan {n}/{GOALS[env]} goals"
    m = re.match(r"\d+_itemf_final_(e2|e3b)_([a-h])_s(\d)\.sh$", name)
    if m:
        env, arm, seed = m.group(1), m.group(2), int(m.group(3))
        base = REPO / "reports/icml27/diversity/itemf"
        sel, goals, rec = base / "selected.json", base / env / "sealed_goals.json", base / "recipe.json"
        if not (sel.exists() and goals.exists() and rec.exists()):
            return False, "not run (selection, recipe or sealed goals missing)"
        cfg = json.loads(sel.read_text())["arms"].get(arm, {}).get("selected")
        tag = f"{arm}{cfg}" if cfg is not None else arm
        recipe = "joint" if arm == "g" else json.loads(rec.read_text())["recipe"]
        want = len(json.loads(goals.read_text()))
        r = rows(base / env / f"{tag}_{recipe}_sealed_s{seed}.jsonl")
        n = len({x["goal_index"] for x in r})
        return n == want and len(r) == want, f"itemf final {n}/{want} sealed goals"
    m = re.match(r"\d+_item6_ext_(E2R|E2B)_s(\d)\.sh$", name)
    if m:  # item 6 amendment B1: resume to 10,000 steps
        from icml27.diversity import item6
        c = item6.CKPTS + item6.EXT_CKPTS
        k, n = metric_count(REPO / item6.METRICS, item6.run_name(m.group(1), int(m.group(2))), c)
        return k == n, f"item6 metrics {k}/{n} checkpoints (to 10,000)"
    if re.match(r"\d+_item6_E2K8R_s0\.sh$", name):
        from icml27.diversity import item6
        c = item6.CKPTS + item6.EXT_CKPTS
        k, n = metric_count(REPO / item6.METRICS, item6.run_name("E2K8R", 0), c)
        return k == n, f"item6 K8 control metrics {k}/{n} checkpoints"
    m = re.match(r"\d+_item6_(gate5k|gate10k|score)\.sh$", name)
    if m:
        f = REPO / "reports/icml27/diversity/item6" / {"gate5k": "gate_5k.json", "gate10k": "gate_10k.json", "score": "score.json"}[m.group(1)]
        return f.exists(), f.name
    if re.match(r"\d+[a-z]?_sadl_check1\.sh$", name):
        r = rows(REPO / "reports/icml27/diversity/sadl/check1.jsonl")
        return len(r) == 12, f"check1 rows {len(r)}/12"
    m = re.match(r"\d+_sadl2_(LR|LB)_s(\d)\.sh$", name)
    if m:
        from icml27.diversity import sadl_check2 as C2
        k, n = metric_count(REPO / C2.METRICS, C2.run_name(m.group(1), int(m.group(2))), C2.CKPTS)
        return k == n, f"sadl2 metrics {k}/{n} checkpoints"
    if re.match(r"\d+z?_sadl2_score\.sh$", name):
        f = REPO / "reports/icml27/diversity/sadl/check2_score.json"
        return f.exists(), f.name
    m = re.match(r"\d+_vicreg_(?:tune_w([\d.]+)|(VR|VB)_s(\d))\.sh$", name)
    if m:  # item 5, VICReg in place of SIGReg
        from icml27.diversity import vicreg_test as VT
        run = VT.run_name("T", 0, float(m.group(1))) if m.group(1) else VT.run_name(m.group(2), int(m.group(3)))
        k, n = metric_count(REPO / VT.METRICS, run, VT.CKPTS)
        return k == n, f"vicreg metrics {k}/{n} checkpoints"
    if re.match(r"\d+_vicreg_select\.sh$", name):
        return (REPO / "reports/icml27/diversity/sigreg/vicreg_selected.json").exists(), "vicreg_selected.json"
    if re.match(r"\d+_vicreg_score\.sh$", name):
        return (REPO / "reports/icml27/diversity/sigreg/vicreg_score.json").exists(), "vicreg_score.json"
    m = re.match(r"\d+_item6_(E2R|E2B|E3bR|E3bB)_s(\d)\.sh$", name)
    if m:  # item 6, official LeWM model and loss (docs/ICML_DIVERSITY_ITEM6_PROTOCOL.md)
        from icml27.diversity import item6
        k, n = metric_count(REPO / item6.METRICS, item6.run_name(m.group(1), int(m.group(2))), item6.CKPTS)
        return k == n, f"item6 metrics {k}/{n} checkpoints"
    m = re.match(r"\d+_dcs_(similarity|build_K(\d+)|train_(\w+)_s(\d)|gate|score)\.sh$", name)
    if m:  # public-benchmark go/no-go (docs/ICML_DIVERSITY_DCS_GONOGO_PROTOCOL.md)
        from icml27.diversity import dcs_gonogo as DG
        if m.group(1) == "similarity":
            ok = (REPO / DG.OUT / "similarity.json").exists()
            return ok, f"similarity.json {'ok' if ok else 'missing'}"
        if m.group(2):
            meta = DATA / DG.dataset(int(m.group(2))) / "meta.json"
            ok = meta.exists() and json.loads(meta.read_text()).get("episodes") == DG.EPISODES
            return ok, f"dcs pool meta {'ok' if ok else 'missing'}"
        if m.group(3):
            k, n = metric_count(REPO / DG.METRICS, DG.run_name(m.group(3), int(m.group(4))), DG.CKPTS)
            return k == n, f"dcs metrics {k}/{n} checkpoints"
        f = REPO / DG.OUT / f"{m.group(1)}.json"
        return f.exists(), f"{m.group(1)}.json {'ok' if f.exists() else 'missing'}"
    m = re.match(r"\d+_build_(\w+)\.sh$", name)
    if m:
        meta = DATA / m.group(1) / "meta.json"
        ok = meta.exists() and json.loads(meta.read_text()).get("episodes") == 10000
        return ok, f"dataset meta {'ok' if ok else 'missing'}"
    return None, "no output rule"


def state(name):
    for d in STATES:
        if (Q / d / name).exists():
            return d
    return "absent"


def status(name):
    st = state(name)
    ok, desc = output_check(name)
    stopped = (Q / "held" / (name + ".stopped")).exists()
    verdict = "DONE" if st == "done" and ok else ("DONE-INCOMPLETE" if st == "done" else st.upper())
    return {"job": name, "verdict": verdict, "queue_state": st, "output": desc, "guard_stopped": stopped}


def complete(name):
    return status(name)["verdict"] == "DONE"


FOLLOWUP = [f"210_follow_e3b_s{s}.sh" for s in (0, 1)] + [f"211_follow_e2_s{s}.sh" for s in (0, 1)]
ITEM_RE = re.compile(r"\d+[a-z]?_(follow|item\d|sweep|bg|build|jblock64|itemf|analysis|b1024plan|dcs|item6|vicreg|sadl|sadl2)_")


def all_jobs():
    return sorted({p.name for d in STATES for p in (Q / d).glob("*.sh") if ITEM_RE.match(p.name)})


def main(argv=None):
    which = (argv or sys.argv[1:] or ["all"])[0]
    names = FOLLOWUP if which == "followup" else all_jobs()
    out = [status(n) for n in names]
    for r in out:
        print(f"{r['verdict']:16s} {r['job']:34s} {r['output']}{'  (guard-stopped)' if r['guard_stopped'] else ''}")
    return 0 if all(r["verdict"] == "DONE" for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
