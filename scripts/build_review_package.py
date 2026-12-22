#!/usr/bin/env python3
"""Write a local anonymous review bundle and scan it.

The bundle is gitignored. Putting it in the author-named public repository
would not make the submission anonymous. This script does not upload anything.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "review_package"
PYTHON = sys.executable

PAPER_FILES = (
    "revised/appendix.tex",
    "revised/campaign_appendix.tex",
    "revised/checklist.tex",
    "revised/references.bib",
    "revised/neurips_2026.sty",
)
FIGURES = (
    "counterfactual_overview.pdf",
    "visibility_action_control.pdf",
    "high_test_direction.pdf",
    "simulator_examples.pdf",
    "observability_probes.pdf",
)


def _anonymize_main(text: str) -> str:
    text = text.replace(
        r"\usepackage[dblblindworkshop,preprint,nonanonymous]{neurips_2026}",
        r"\usepackage[dblblindworkshop]{neurips_2026}",
    )
    text = re.sub(r"\\hypersetup\{[^}]*\}", r"\\hypersetup{hidelinks}", text)
    text = re.sub(
        r"\\author\{.*?\n\\begin\{document\}",
        "\\author{Anonymous submission}\n\\begin{document}",
        text,
        count=1,
        flags=re.S,
    )
    return text


def _readme() -> str:
    return """# Anonymous review bundle

This directory is a local manuscript bundle. It is not a git remote and it
does not include checkpoints or the observation dump.

Cached headline checks belong to the full repository:

```bash
python3.13 scripts/reproduce.py --stage cache-tables
```

That command does not train and does not load a model. Inference and training
are separate commands and are not run by the line above.

The style option in `paper/main.tex` does not select the non-anonymous mode.
Author, email, and PDF author fields are omitted.
"""


def main() -> int:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    paper = PACKAGE / "paper"
    (paper / "revised" / "figures").mkdir(parents=True)
    source = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    (paper / "main.tex").write_text(_anonymize_main(source), encoding="utf-8")
    for relative in PAPER_FILES:
        shutil.copy2(ROOT / "paper" / relative, paper / relative)
    for name in FIGURES:
        shutil.copy2(ROOT / "paper" / "revised" / "figures" / name, paper / "revised" / "figures" / name)
    (PACKAGE / "README.md").write_text(_readme(), encoding="utf-8")
    scanner = ROOT / "anonymous_release" / "scripts" / "check_anonymity.py"
    return subprocess.call([PYTHON, str(scanner), "--root", str(PACKAGE)], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
