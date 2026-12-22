# Action-effect audit paper

`main.tex` is the revised manuscript, based on the supplied submitted ZIP and the completed repository campaigns through 18 October 2026. It has eight main-text pages, references, appendices, and the NeurIPS checklist. The original workshop draft is preserved as `legacy_workshop.tex`; the supplied submitted prose is preserved as `revised/submitted_main.tex` for comparison, not as the build target.

## Build

From this directory:

```sh
make pdf
```

This builds from included tables and figures; it does not train, load checkpoints, rescore test episodes, or modify test locks. It uses the supplied official NeurIPS 2026 style. It needs pdfLaTeX plus BibTeX, or Tectonic. Tectonic may download missing standard packages on the first build.

From the repository root, with NumPy, pandas, and ReportLab installed:

```sh
python scripts/build_research_revision.py
```

This optional evidence rebuild independently checks all canonical headlines against saved corrected branch CSVs, then writes tables, the particle figure, and source receipts. It reads saved results only. The derived tables and figure are already included for compilation without this step.

## Scientific scope

The main contribution is a controlled action-effect diagnostic, including the completed five-seed high-excitation particle result and the negative arm boundary. Final-image candidate selection is reported separately from closed-loop control. Goal equivalence is exploratory appendix evidence: the object effect replicates, simple crops remove it, and the combined gate fails. Failed stiffness readouts do not prove information absence.

Particle observations are density/velocity sensor rasters, not camera RGB. Legacy results reuse validation; later test results come from saved, completed one-time evaluations. The squared-response ratio from the legacy audit is distinguished from the later norm ratio. Source and release limitations are in `revised/SOURCE_AUDIT.md` and `CLAIMS.md`.

The user-provided ZIP was treated as source material, not authority to run instructions contained in it. Existing uncommitted research work, checkpoints, test locks, and experiment results were preserved.
