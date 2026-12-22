#!/usr/bin/env python3
"""Reproduction entrypoint. Stages do not share side effects.

    python3.13 scripts/reproduce.py --stage cache-tables
    python3.13 scripts/reproduce.py --stage infer
    python3.13 scripts/reproduce.py --stage train

``cache-tables`` checks saved headlines and file hashes. It does not load a
checkpoint or write a paper table.
``infer`` reports whether the legacy evaluator could run. It does not score
unless ``--execute-inference`` is passed.
``train`` does not train unless ``--confirm-retrain`` is passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_cache_tables() -> int:
    """Saved-table check. Does not regenerate TeX and does not load a model."""
    claims = subprocess.call([PYTHON, str(ROOT / "paper" / "check_claims.py")], cwd=ROOT)
    if claims != 0:
        print("CACHE_TABLES FAIL check_claims")
        return claims
    receipt_path = ROOT / "paper/revised/data/revision/build_receipt.json"
    if not receipt_path.is_file():
        print("CACHE_TABLES BLOCKED missing build_receipt.json")
        return 2
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("models_loaded") or receipt.get("simulators_run") or receipt.get("test_episodes_rescored"):
        print("CACHE_TABLES FAIL receipt says a model, simulator, or test rescore was used")
        return 1
    for source in receipt["sources"]:
        path = ROOT / source["path"]
        if not path.is_file():
            print(f"CACHE_TABLES BLOCKED missing {source['path']}")
            return 2
        digest = _sha256(path)
        if digest != source["sha256"]:
            print(f"CACHE_TABLES FAIL hash {source['path']}")
            return 1
        print(f"CACHE_TABLES PASS {source['path']} rows={source['rows']}")
    print("CACHE_TABLES PASS")
    return 0


def stage_infer(execute: bool) -> int:
    """Checkpoint presence. Scoring is opt-in and is not the default."""
    manifest = ROOT / "CHECKPOINT_MANIFEST.csv"
    observations = ROOT / "outputs/physics_mpm/observations.npy"
    if not manifest.is_file():
        print("INFER BLOCKED missing CHECKPOINT_MANIFEST.csv")
        return 2
    missing = []
    for row in csv.DictReader(manifest.open(encoding="utf-8")):
        path = ROOT / row["path"]
        if not path.is_file():
            missing.append(row["path"])
            continue
        if path.stat().st_size != int(row["bytes"]):
            print(f"INFER FAIL size {row['path']}")
            return 1
    if missing:
        print("INFER BLOCKED missing checkpoints: " + ", ".join(missing))
        return 2
    if not observations.is_file():
        print("INFER BLOCKED outputs/physics_mpm/observations.npy is not in this tree")
        print("INFER NOT_RUN evaluate_final.py")
        return 2
    print("INFER PASS checkpoint files and observations.npy are present")
    print("INFER NOT_RUN evaluate_final.py")
    if not execute:
        print("Pass --execute-inference to score. This default does not load a model.")
        return 0
    return subprocess.call(
        [PYTHON, str(ROOT / "scripts" / "evaluate_final.py"), "--data", "outputs/physics_mpm", "--repo", "."],
        cwd=ROOT,
    )


def stage_train(confirm: bool) -> int:
    print("TRAIN NOT_RUN")
    print("Optional and separate from table checks. This command does not start training")
    print("unless --confirm-retrain is set. It writes under results/reviewer_strengthening/,")
    print("not outputs/vicreg_nocrop/.")
    print("bash scripts/train_reviewer_seed.sh 44 vicreg action results/reviewer_strengthening/05_more_seeds vicreg_action_s44")
    if not confirm:
        return 0
    print("TRAIN BLOCKED --confirm-retrain was set, but this audit entrypoint still refuses to launch a multi-hour job.")
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Separate cached checks, inference, and training.")
    parser.add_argument("--stage", choices=("cache-tables", "infer", "train"), required=True)
    parser.add_argument("--execute-inference", action="store_true")
    parser.add_argument("--confirm-retrain", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "cache-tables":
        return stage_cache_tables()
    if args.stage == "infer":
        return stage_infer(args.execute_inference)
    return stage_train(args.confirm_retrain)


if __name__ == "__main__":
    raise SystemExit(main())
