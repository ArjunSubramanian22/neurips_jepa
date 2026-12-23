"""Shared fixed Stage 5 design and artifact helpers."""

import hashlib
import json
import os

BUDGET = {"room": 14, "push": 8, "wall": 13, "reacher": 10}
HORIZON = {"room": 2, "push": 3, "wall": 1, "reacher": 2}
THRESHOLD = {"room": 16.0, "push": 10.0, "wall": 4.5, "reacher": 0.05}

PANELS = ("room", "push", "wall", "reacher")
ARMS = (
    "reach",
    "temporal",
    "trm",
    "graph",
    "raw",
    "bc",
    "retrieval",
    "observed",
    "uncensored",
)
PRIMARY = ("temporal", "trm", "graph")
SEED = 27122027


def split(name, pilot=False):
    offset = 1000 * PANELS.index(name)
    train, test = 120000 + offset, 124000 + offset
    if pilot:
        return range(train - 2, train), range(test - 2, test)
    return range(train, train + 128), range(test, test + 320)


def write_json(path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wall_device(seed):
    # Each four-seed block contains both distances and both directions.
    return "mps" if (seed // 4) % 2 else "cpu"
