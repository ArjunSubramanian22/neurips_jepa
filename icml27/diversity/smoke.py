"""Smoke-test switch. Active only when the environment variable ICML_SMOKE names a directory.

With ICML_SMOKE unset (every real queue job), every helper returns its real default unchanged.
With it set: run directories, explore results, newly built datasets and the queue directory
used by job guards live under $ICML_SMOKE; training uses 30 steps, cost heads 30 steps on
200 episodes, latent caches encode the first 256 episodes, planning uses the first 2 goals,
the 5%-mix dataset has 200 episodes (40 mix). Real datasets and pilot goal caches are read only.
"""

import os
from pathlib import Path

ROOT = os.environ.get("ICML_SMOKE") or None


def on():
    return ROOT is not None


def path(default, sub):
    return Path(ROOT) / sub if ROOT else default


def pick(real, smoke):
    return smoke if ROOT else real
