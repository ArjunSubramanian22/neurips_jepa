"""Public-benchmark go/no-go on DCS Reacher (docs/ICML_DIVERSITY_DCS_GONOGO_PROTOCOL.md; predictions in
reports/icml27/diversity/dcs/predictions.json, committed before any training).

Ops (one queue job each; smoke mode via ICML_SMOKE):
  similarity   S0 checks + frame similarity of the two banks at 64 x 64 as rendered (descriptive; changes nothing)
  build --K    pool dcs_reacher_K{K}: 10,000 episodes balanced over the K bank frames (E3b pool size)
  train --cell --seed ; metrics --cell --seed
  gate         after R4 and R1024 (both seeds): release B1024G32 or stop (frozen rule S1)
  score        frozen GO rule
Cells: R4 (K=4, random batches), R1024 (K=1024, random), B1024G32 (K=1024, block: 32 backgrounds x 4 episodes).
M1 model and SIGReg loss (lambda 0.09, batch 128, lr 3e-4), 20,000-step schedule paused at 5,000; checkpoints
500 / 1,000 / 2,000 / 5,000 (item 3's recipe; only the dataset differs).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import data, smoke
from icml27.diversity import kill_test as KT
from icml27.diversity import train as T
from icml27.diversity.model import WorldModel

OUT = smoke.path(Path("reports/icml27/diversity/dcs"), "dcs")
METRICS = OUT / "metrics.jsonl"
PRED = Path("reports/icml27/diversity/dcs/predictions.json")
CELLS = {"R4": (4, None), "R1024": (1024, None), "B1024G32": (1024, 32)}
CKPTS = (500, 1000, 2000, 5000)
EPISODES = 10000
DATA_SEED = 528000
FPS_FLOOR = 500.0
CAP_HOURS = 6.0
STAMP = OUT / "start_stamp.json"
LOCAL = smoke.path(Path("/Users/Arjun/icml27_durable/dcs_local"), "dcs_local")  # rendered bank frames: never committed


def dataset(K):
    return f"dcs_reacher_K{K}"


def run_name(cell, seed):
    return f"dcs_{cell}_s{seed}"


def bank(K):
    from icml27.diversity import dcs_env

    b = dcs_env.bank(K)
    return smoke.pick(b, b[: min(len(b), 64)])


def specs(K):
    b = bank(K)
    n = smoke.pick(EPISODES, 8 * len(b))
    base, extra = divmod(n, len(b))
    return [(u, base + (i < extra)) for i, u in enumerate(b)]


def video_ids(ds):
    vids = sorted({u["video"] for u in ds.meta["units"]})
    return np.array([vids.index(ds.meta["units"][k]["video"]) for k in ds.units])


def cap_ok():
    """No go/no-go job starts more than CAP_HOURS after the first one (the similarity job) started."""
    if not STAMP.exists():
        return True
    return time.time() - json.loads(STAMP.read_text())["t"] < CAP_HOURS * 3600


def similarity():
    from icml27.diversity import dcs_env

    OUT.mkdir(parents=True, exist_ok=True)
    if not STAMP.exists():
        STAMP.write_text(json.dumps({"t": time.time(), "iso": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    e = dcs_env.env()
    res = {}
    # S0a: throughput and within-episode constancy on full episodes (the background check is asserted inside collect)
    rng = np.random.default_rng(DATA_SEED + 1)
    t0 = time.time()
    n_ep = smoke.pick(20, 2)
    dcs_env.DCSReacher.collect(("bear", dcs_env.frames_of("bear")[0]), n_ep, data.LENGTH, rng, 64)
    fps = n_ep * (data.LENGTH + 1) / (time.time() - t0)
    res["S0"] = {"frames_per_second_single_process": fps, "floor": FPS_FLOOR, "background_constant_within_episode": True,
                 "pass": fps >= FPS_FLOOR}
    # bank frames rendered with one fixed arm pose and target (episode seed fixed), 64 x 64, camera 0
    LOCAL.mkdir(parents=True, exist_ok=True)
    for K in (4, 1024):
        b = bank(K)
        imgs = []
        for u in b:
            e.reset(u["video"], u["frame"], 12345)
            imgs.append(e.render(64))
        X = np.stack(imgs).astype(np.float32)
        np.save(LOCAL / f"bank_K{K}_rendered.npy", X.astype(np.uint8))  # local only (DAVIS-derived)
        vid = np.array([u["video"] for u in b])
        flat = X.reshape(len(X), -1)
        sq = (flat ** 2).sum(1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * flat @ flat.T, 0) / flat.shape[1])  # RMS difference, 0-255 scale
        same = vid[:, None] == vid[None]
        off = ~np.eye(len(X), dtype=bool)
        w, btw = D[same & off], D[~same]
        nn = np.where(off, D, np.inf).argmin(1)
        stats = {"K": K, "videos": int(len(set(vid))),
                 "rms_within_video": {"median": float(np.median(w)) if w.size else None, "mean": float(w.mean()) if w.size else None,
                                      "pairs": int(w.size // 2)},
                 "rms_between_videos": {"median": float(np.median(btw)), "mean": float(btw.mean()), "pairs": int(btw.size // 2)},
                 "nearest_neighbour_same_video_fraction": float((vid[nn] == vid).mean()),
                 "nearest_neighbour_rms": {"median": float(np.median(D[np.arange(len(X)), nn])),
                                           "p10": float(np.quantile(D[np.arange(len(X)), nn], 0.1))}}
        if w.size:
            stats["within_over_between_median"] = stats["rms_within_video"]["median"] / stats["rms_between_videos"]["median"]
        # adjacent frames of the same video in the bank (evenly spaced picks)
        adj = [D[i, i + 1] for i in range(len(X) - 1) if vid[i] == vid[i + 1]]
        if adj:
            stats["rms_adjacent_bank_frames_same_video"] = {"median": float(np.median(adj)), "p10": float(np.quantile(adj, 0.1))}
        res[f"K{K}"] = stats
    # arm-only reference: same background frame, 64 different arm poses / targets (what the state changes in pixels)
    u = bank(1024)[0]
    poses = []
    for s in range(64):
        e.reset(u["video"], u["frame"], 1000 + s)
        poses.append(e.render(64).astype(np.float32).ravel())
    P = np.stack(poses)
    sq = (P ** 2).sum(1)
    Dp = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * P @ P.T, 0) / P.shape[1])
    res["arm_only_reference_rms_median"] = float(np.median(Dp[~np.eye(64, dtype=bool)]))
    (OUT / "similarity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("S0_OK" if res["S0"]["pass"] else "S0_STOP")


def build(K):
    t0 = time.time()
    meta = data.build(dataset(K), "dcs_reacher", specs(K), DATA_SEED + K, size=64, workers=6)
    print(json.dumps({"dataset": dataset(K), "episodes": meta["episodes"], "seconds": time.time() - t0}))


def do_train(cell, seed):
    K, G = CELLS[cell]
    T.train(run_name(cell, seed), dataset(K), smoke.pick(20000, 30), seed=seed, layouts_per_batch=G,
            stop_at=smoke.pick(5000, 20), ckpt_steps=smoke.pick(CKPTS, (10, 20)))


def split(z, groups):
    g = z.reshape(-1, z.shape[-1]).mean(0)
    tot = ((z - g) ** 2).sum(-1).mean()
    epm = z.mean(1)
    gm = np.stack([epm[groups == v].mean(0) for v in groups])
    we = float(((z - epm[:, None]) ** 2).sum(-1).mean() / tot)
    be = float(((epm - gm) ** 2).sum(-1).mean() / tot)
    bg = float(((gm - g) ** 2).sum(-1).mean() / tot)
    return {"within_episode": we, "between_episodes_within_group": be, "between_groups": bg, "within_group_share": we + be}


@torch.no_grad()
def encode(model, ds, eps, device, frames=slice(None)):
    out = []
    for i in range(0, len(eps), 16):
        pix = torch.from_numpy(np.ascontiguousarray(ds.pixels[eps[i : i + 16]][:, frames])).to(device)
        out.append(model.encode(pix).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def probe_targets(states):
    q0, q1 = states[..., 0], states[..., 1]
    return np.stack([np.sin(q0), np.cos(q0), np.sin(q1), np.cos(q1), states[..., 4], states[..., 5]], -1)


PROBE_NAMES = ["sin_shoulder", "cos_shoulder", "sin_wrist", "cos_wrist", "finger_x", "finger_y"]


@torch.no_grad()
def measure(run, which, device):
    ck = torch.load(T.RUNS / run / f"ckpt_{which}.pt", map_location=device, weights_only=False)
    cfg = ck["config"]
    ds = data.Episodes(cfg["dataset"])
    K = len(ds.meta["units"])
    model = WorldModel(cfg["encoder"], size=ds.meta["size"], action_dim=5 * ds.meta["action_dim"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    rng = np.random.default_rng(515200 + K)
    per = min(max(2, 2048 // K), int(np.bincount(ds.units).min()))  # item 3's rule; the cap only binds in smoke pools
    bal = np.concatenate([rng.choice(np.flatnonzero(ds.units == b), per, replace=False) for b in range(K)])
    z = encode(model, ds, bal, device, slice(None, None, 5))
    by_frame = split(z, ds.units[bal])  # official grouping (item 3)
    by_video = split(z, video_ids(ds)[bal])  # disclosed second grouping
    _, val = T.split_episodes(ds.meta["episodes"], cfg["seed"])
    val = smoke.pick(val, val[:40])
    zv = encode(model, ds, val, device)
    y = probe_targets(np.asarray(ds.states[val]))
    fit = np.arange(len(val)) % 2 == 0
    d, k = zv.shape[-1], y.shape[-1]
    r2 = KT.ridge_r2(zv[fit].reshape(-1, d), y[fit].reshape(-1, k), zv[~fit].reshape(-1, d), y[~fit].reshape(-1, k))
    share = by_frame["within_group_share"]
    # Amendment A1 (26 December 2026, before any go/no-go run): the class uses position only, as item 3 did
    # (bg_test.py: position x and y). r2_min = min over fingertip x and y; all six targets are still reported.
    r2d = dict(zip(PROBE_NAMES, r2))
    r2_pos = min(r2d["finger_x"], r2d["finger_y"])
    r2_ang = min(r2d[k] for k in PROBE_NAMES[:4])
    cls = "collapsed" if share < 0.05 else ("healthy" if share >= 0.30 and r2_pos >= 0.80 else "partial")
    return {"run": run, "checkpoint": which, "K": K, "balanced_episodes": int(len(bal)), "held_out_episodes": int(len(val)),
            "by_frame": by_frame, "by_video": by_video, "within_frame_share": share,
            "within_video_share": by_video["within_group_share"], "r2": r2d, "r2_min": float(r2_pos),
            "r2_min_all6": float(min(r2)), "r2_min_angles": float(r2_ang), "angles_poorly_decoded": bool(r2_ang < 0.80),
            "class": cls, **{f"train_{k_}": v for k_, v in KT.log_window(run, which).items()}}


def do_metrics(cell, seed, device):
    run = run_name(cell, seed)
    done = set()
    if METRICS.exists():
        done = {(r["run"], r["checkpoint"]) for r in map(json.loads, METRICS.read_text().splitlines())}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in smoke.pick(CKPTS, (10, 20)):
        if (run, which) in done:
            continue
        row = dict(measure(run, which, device), cell=cell, seed=seed)
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def classes():
    last = smoke.pick(5000, 20)
    rows = [json.loads(l) for l in METRICS.read_text().splitlines()] if METRICS.exists() else []
    return {(r["cell"], r["seed"]): r["class"] for r in rows if r["checkpoint"] == last}


def gate():
    """Frozen S1: stop if R4 is not healthy in both seeds, or if R1024 is healthy in both seeds; otherwise run
    both seeds of B1024G32. (A single healthy R1024 seed already makes GO impossible; B1024G32 still runs.)"""
    c = classes()
    need = [("R4", 0), ("R4", 1), ("R1024", 0), ("R1024", 1)]
    missing = [x for x in need if x not in c]
    if missing:
        res = {"decision": "INCOMPLETE", "missing": missing}
    elif not all(c[("R4", s)] == "healthy" for s in (0, 1)):
        res = {"decision": "STOP", "reason": "R4 not healthy in both seeds: not a valid testbed at this budget"}
    elif all(c[("R1024", s)] == "healthy" for s in (0, 1)):
        res = {"decision": "STOP", "reason": "R1024 healthy in both seeds: no loss to prevent (NO-GO)"}
    else:
        res = {"decision": "RELEASE", "reason": "run B1024G32 seeds 0 and 1"}
    res["classes"] = {f"{k[0]}_s{k[1]}": v for k, v in c.items()}
    res["cap_ok"] = cap_ok()
    (OUT / "gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("GATE_" + res["decision"])


def score():
    c = classes()
    rows = [json.loads(l) for l in METRICS.read_text().splitlines()] if METRICS.exists() else []
    last = smoke.pick(5000, 20)
    runs = {f"{r['cell']}_s{r['seed']}": {k: r[k] for k in ("class", "within_frame_share", "within_video_share", "r2_min",
                                                            "r2_min_all6", "r2_min_angles", "angles_poorly_decoded")}
            for r in rows if r["checkpoint"] == last}
    get = lambda cell, s: c.get((cell, s))  # noqa: E731
    conds = {"R4_healthy_both": all(get("R4", s) == "healthy" for s in (0, 1)),
             "R1024_not_healthy_both": all(get("R1024", s) in ("partial", "collapsed") for s in (0, 1)),
             "B1024G32_healthy_both": all(get("B1024G32", s) == "healthy" for s in (0, 1))}
    out = {"runs": runs, "conditions": conds, "GO": all(conds.values()),
           "R1024_strictly_collapsed": {f"s{s}": get("R1024", s) == "collapsed" for s in (0, 1)},
           "not_run": [f"{cell}_s{s}" for cell in CELLS for s in (0, 1) if (cell, s) not in c],
           "note": "partial is never called collapsed; GO requires R1024 not healthy (partial or collapsed); class R2min is "
                   "fingertip x and y (amendment A1); angles_poorly_decoded = min angle R2 < 0.80, reported, not scored"}
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["similarity", "build", "train", "metrics", "gate", "score", "cap"])
    ap.add_argument("--K", type=int)
    ap.add_argument("--cell")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    if a.op == "cap":
        raise SystemExit(0 if cap_ok() else 3)
    {"similarity": similarity, "gate": gate, "score": score}.get(a.op, lambda: None)()
    if a.op == "build":
        build(a.K)
    elif a.op == "train":
        do_train(a.cell, a.seed)
    elif a.op == "metrics":
        do_metrics(a.cell, a.seed, a.device)


if __name__ == "__main__":
    main()
