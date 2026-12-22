"""Integrity check of the completed matched queue and selective studies."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def main():
    reports = Path("reports/icml27")
    out = Path("outputs/icml27")
    learn = reports / "learning"
    queue = json.loads((reports / "queue.json").read_text())
    assert len(queue) == 15 and all(
        v["complete"] and v["epoch"] == 200 for v in queue.values()
    )
    history = pd.read_csv(learn / "history.csv")
    assert (
        set(history.name) == set(queue)
        and len(history) == 3000
        and np.isfinite(history.train).all()
    )
    for _, g in history.groupby("name"):
        assert sorted(g.epoch) == list(range(1, 201))
    check = pd.read_csv(learn / "cpu_validation.csv")
    trajectories = pd.read_csv(learn / "matched_trajectories.csv")
    keys = ["loss", "seed", "epoch"]
    assert (
        len(check)
        == len(trajectories)
        == len(check.merge(trajectories, on=keys, validate="1:1"))
        == 90
    )
    assert (
        check.n.eq(2700).all()
        and np.isfinite(check[["cpu_inv", "cpu_loss"]]).all().all()
    )
    for row in check.itertuples():
        name = f"{row.loss}_{row.seed}"
        ck = out / name / ("last.pt" if row.epoch == 200 else f"epoch{row.epoch}.pt")
        assert digest(ck) == row.sha256
        snap = pd.read_csv(learn / f"snap_{name}_{row.epoch}.csv")
        assert (
            sorted(snap.episode) == list(range(1440, 1504))
            and snap.sha256.eq(row.sha256).all()
        )
    for name, expected in [
        ("jepa", 240),
        ("mse", 240),
        ("pusher", 1024),
        ("block", 1024),
        ("pendulum", 1024),
    ]:
        t = pd.read_csv(reports / "reliability" / f"{name}_thresholds.csv")
        assert len(t) == 10 and t.n.eq(238 if expected == 240 else 2048).all()
    files = set()
    for glob in [
        "icml27/*.py",
        "icml27/*.md",
        "icml27/wmhs/*",
        "tests/test_reliability.py",
        "reports/icml27/planning_test.csv",
        "reports/icml27/sign/control_*.csv.gz",
        "reports/icml27/endpoint_mechanism.csv",
        "reports/icml27/learning/validation/*.json",
        "reports/icml27/learning/*.csv",
        "reports/icml27/reliability/*",
        "reports/icml27/*.pdf",
        "reports/icml27/queue.json",
        "reports/icml27/transport/*.csv",
        "outputs/icml27/*_selective.npz",
        "outputs/icml27/*_mlp_*.pt",
        "outputs/icml27/*_basis.pt",
        "outputs/icml27/*_evaluation.npz",
        "outputs/icml27/candidate_bank/7[35]0*.npz",
        "outputs/mpm_high_runs/*_s4[2-6]/last.pt",
    ]:
        files.update(p for p in Path(".").glob(glob) if p.is_file())
    result = {
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "wmhs": "7b2f68d5a54275bb95d64eed22013e10acd43cee",
        "worktree": "Uncommitted changes included by digest. See manifest.json for host and software.",
        "runs": len(queue),
        "epochs": len(history),
        "verified": len(check),
        "invalid_validation": int(history.validation.isna().sum()),
        "invalid_at_milestones": int(check.mps_loss.isna().sum()),
        "training_epoch_hours": float(history.seconds.sum() / 3600),
    }
    print(result)
    result["sha256"] = {str(path): digest(path) for path in sorted(files)}
    (reports / "final_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Hashed",
        len(files),
        "files and verified 90 milestone digests against cpu_validation.csv",
    )


if __name__ == "__main__":
    main()
