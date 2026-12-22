"""Release checks that do not train and do not load a checkpoint."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable


class ReleaseInvariantTests(unittest.TestCase):
    def test_root_readme_exists(self) -> None:
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("scripts/reproduce.py", text)
        self.assertIn("cache-tables", text)
        self.assertIn("NOT_RUN", text)

    def test_cache_tables_do_not_train(self) -> None:
        completed = subprocess.run(
            [PYTHON, str(ROOT / "scripts" / "reproduce.py"), "--stage", "cache-tables"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("CACHE_TABLES PASS", completed.stdout)
        self.assertNotIn("TRAIN", completed.stdout)

    def test_train_stage_does_not_start(self) -> None:
        completed = subprocess.run(
            [PYTHON, str(ROOT / "scripts" / "reproduce.py"), "--stage", "train"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("TRAIN NOT_RUN", completed.stdout)

    def test_review_package_scanner_passes(self) -> None:
        completed = subprocess.run(
            [PYTHON, str(ROOT / "scripts" / "build_review_package.py")],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("ANONYMITY: PASS", completed.stdout)
        main = (ROOT / "review_package" / "paper" / "main.tex").read_text(encoding="utf-8")
        self.assertNotIn("nonanonymous", main)
        self.assertNotIn("pdfauthor", main)
