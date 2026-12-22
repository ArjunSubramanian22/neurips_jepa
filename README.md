# Action-effect audit

## ICML 2027 experiments

[Research status](docs/ICML_RESEARCH_STATUS.md) · [Results](reports/icml27/) · [Selective ranking test](docs/SELECTIVE_ACTION_RANKING.md) · [Training analysis](docs/MECHANISM_ANALYSIS.md) · [Experiment registry](docs/EXPERIMENT_REGISTRY.md)

Replay the main numerical checks from a checkout with Python 3.13. Run from the repository root. No simulator, GPU or checkpoint downloads are needed for this check.

```sh
python3.13 -m pip install -r icml27/requirements-replay.txt
python3.13 -m icml27.verify_results
```

The command checks saved input hashes, milestone medians, paired training contrasts, fresh midpoint corrections, held-out planning counts and selective ranking. [Full experiment instructions](icml27/README.md) describe additional local data and training requirements.

## Original study

This repository records a diagnostic study of action interventions in latent world models: physical motion, observation change, target-embedding displacement, and predicted displacement. The current manuscript is `paper/main.tex`. Particle observations in that manuscript are density and velocity rasters, not camera RGB.

There is no root `LICENSE`. `anonymous_release/LICENSE_AUDIT.md` does not grant redistribution. MuJoCo, if installed, is Apache-2.0.

## Setup

Python 3.13. The lockfile recorded torch 2.12.1 and numpy 2.5.2.

```bash
python3.13 -m pip install -r requirements.txt
```

Optional, only for the arm and the box environment:

```bash
python3.13 -m pip install 'mujoco==3.3.7'
```

`pandas` is installed in the environment that built the revision tables. `reportlab` is not in `requirements.txt` and was not installed for the release check, so `scripts/build_research_revision.py` was not re-run.

## Commands

Cached checks do not load a checkpoint and do not train:

```bash
python3.13 scripts/reproduce.py --stage cache-tables
python3.13 -m unittest discover -s tests/scientific -v
```

Smoke training is a 48-episode dump and a short run. It is not a headline result, and it writes `outputs_repro/` rather than `outputs/`:

```bash
SCALE=smoke DEVICE=cpu OUTPUT_ROOT=outputs_repro bash scripts/reproduce_all.sh
```

Inference is separate. The default does not score:

```bash
python3.13 scripts/reproduce.py --stage infer
```

Scoring the legacy validation episodes 1800–1999 requires `outputs/physics_mpm/observations.npy`, which is gitignored:

```bash
python3.13 scripts/reproduce.py --stage infer --execute-inference
```

Training stays `NOT_RUN` unless you use the optional shell script yourself. The entrypoint does not start it:

```bash
python3.13 scripts/reproduce.py --stage train
```

The manuscript PDF, from `paper/`, uses included tables and does not train:

```bash
make pdf
```

`python3.13 scripts/build_research_revision.py` rebuilds revision tables from saved branch rows. It is not part of `--stage cache-tables`.

## Where results live

| Tier | What it is | Start here |
| --- | --- | --- |
| Legacy | Workshop draft and the cached no-crop fork package | `paper/legacy_workshop.tex`, `REPRODUCIBILITY.md`, `reproduce_paper_results.py` |
| Revised manuscript | Current claims, figures, and saved high-excitation and arm summaries | `paper/main.tex`, `docs/CLAIM_MAP.md` |
| Exploratory | Goal equivalence. The combined positive flag is false | `experiments/GOAL_EQUIVALENCE.md` |
| Local, not on public `main` | Planning benchmark v2, loss ablation, alignment control, RGB pilot | Those docs are untracked relative to commit `fe31120` |

Public `main` was checked on 18 October 2026: https://github.com/ArjunSubramanian22/neurips_jepa is public, commit `fe311208511308d1da73cefe0da259104f3667a1`, and `README.md` returned HTTP 404. Later local runs are not in that commit. Do not describe them as public.

`anonymous_release/` sits inside that public repository. A content scan reported no identifier hits. That does not make the directory an anonymous review channel. The local bundle is `review_package/`, which is gitignored. Build it with `python3.13 scripts/build_review_package.py`.

The status matrix is `docs/RELEASE_AUDIT.md`.
