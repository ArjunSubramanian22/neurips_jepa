"""Snapshot reproducibility information without environment variables or credentials."""

import importlib.metadata as md
import json
import platform
import subprocess
from pathlib import Path

from icml27.audit import sha
from icml27.visual import OUT, ROOT


def main():
    packages = {}
    for lib in "torch torchvision numpy scipy scikit-learn pandas matplotlib pyyaml gymnasium gym-pusht pygame pymunk shapely scikit-image opencv-python einops cffi cloudpickle farama-notifications lazy-loader".split():
        try:
            packages[lib] = md.version(lib)
        except md.PackageNotFoundError:
            print("Version not found", lib)
    paths = [
        p
        for p in ROOT.rglob("*")
        if p.suffix in (".npz", ".pt")
        and not (
            p.name.startswith("tmp")
            or (p.name.startswith("pend_") and not p.name.startswith("pend_clean"))
        )
        and p.name != "last.pt"
    ]
    paths.extend(Path("icml27").glob("*.py"))
    paths.extend(Path("icml27").glob("*.md"))
    paths.extend(Path("/private/tmp").glob("icml27-*.*"))
    record = dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        working_tree="Modified before the study. Original inventory.csv gives content hashes.",
        platform=platform.platform(),
        python=platform.python_version(),
        machine="Mac17,9, 15 CPU cores, 25769803776 bytes RAM",
        device="CPU for evaluation, MPS for 200-epoch training",
        packages=packages,
        files={str(p): sha(p) for p in paths if p.is_file()},
    )
    (OUT / "manifest.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
