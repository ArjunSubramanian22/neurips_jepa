# Release audit, 18 October 2026

Public repository: https://github.com/ArjunSubramanian22/neurips_jepa. `gh repo view` reported `visibility: PUBLIC`. `origin/main` and local `HEAD` were both `fe311208511308d1da73cefe0da259104f3667a1`. The contents API for `README.md` on that commit returned HTTP 404. The root listing returned by the Git trees API had no `README.md`.

Hashes below were computed in this working tree with SHA-256. Checkpoint and dump hashes were compared with `CHECKPOINT_MANIFEST.csv` and `DATA_MANIFEST.csv`. Branch-row hashes were compared with `paper/revised/data/revision/build_receipt.json`. No model was loaded. `scripts/build_research_revision.py` was not executed. `evaluate_final.py` was not executed. No training was started.

`reportlab` does not import in the Python 3.13 environment used for this check, and it is not listed in `requirements.txt`. A full evidence rebuild is blocked on that dependency. The saved receipt still matches the two CSVs on disk.

## Matrix

| Check | Status | Evidence |
| --- | --- | --- |
| Public root README on `fe31120` | FAIL | GitHub contents API 404. Local `README.md` is new and was not on that commit |
| Root LICENSE | FAIL | No `LICENSE` at the repository root. `anonymous_release/LICENSE_AUDIT.md` does not grant redistribution |
| Cached headline check, local tree | PASS | `paper/check_claims.py` printed the verification line. Cosine 0.618 / 0.308 and norm ratio 1.138 match `experiments/runs/canonical_counterfactual/headline.json` |
| Branch CSV hashes versus the revision receipt | PASS | `mpm_high_multih` `5ba655ccbdd8c7deb81e149b403fcd95b8d166fc63a84b8b77b676be20778cc4` (194400 rows). `mpm_high_test_final` `4a225fa8951d9560de49aaa75d474fc79db037991a4997cc8bddad2f401b6c8c` (129600 rows). Both paths are in commit `fe31120` |
| Full `build_research_revision.py` rebuild | NOT_RUN | `reportlab` is not installed. Running it would also rewrite revision tables |
| Legacy checkpoint SHA-256 versus `CHECKPOINT_MANIFEST.csv` | PASS | All 12 listed `last.pt` files matched hash and byte size, including two obsolete cropped checkpoints marked unused |
| Those checkpoints in the public commit | PASS | `outputs/vicreg_nocrop/last.pt` is in `fe31120`. This was a local object check of that commit, not a second download |
| `outputs/physics_mpm/observations.npy` hash | PASS locally, BLOCKED for a fresh clone | Local file matches `ee3fe0fedfc65b690c5de5526a4a434a5dc3a44ee9f9064da7317b5f4cb0759f` (393216128 bytes). `.gitignore` excludes it, so it is not in the public commit |
| Actions, labels, stiffness, geometry, dump metadata | PASS | Hashes match `DATA_MANIFEST.csv` |
| Linux replay observations | BLOCKED | `DATA_MANIFEST.csv` records the paper hash and states the file is not in this workspace. The hash cell is empty. It was not found here |
| Legacy evaluator `scripts/evaluate_final.py` | NOT_RUN | Checkpoints and `observations.npy` are present locally, so the command is not blocked on missing inputs here. It was not started. A clone without the gitignored dump is BLOCKED |
| Optional training | NOT_RUN | `scripts/reproduce.py --stage train` prints the command and does not launch it |
| `anonymous_release/` content scan | PASS | `anonymous_release/scripts/check_anonymity.py` reported `hits=0` |
| `anonymous_release/` as a blind channel | FAIL | The directory is inside the public author-named repository. A clean tree is not an anonymous distribution |
| Current `paper/main.tex` anonymity | FAIL for review use | The working copy sets `nonanonymous` and contains the author name, affiliation, and email. That is appropriate for a preprint and not for a blind upload |
| Local review bundle | PASS after `scripts/build_review_package.py` | `review_package/` is gitignored. The scanner must print `ANONYMITY: PASS` for that directory. It was not uploaded |
| Planning v2, loss ablation, alignment control, RGB pilot | NOT_RUN as release objects | The result files exist locally and are not in `fe31120`. They are not manuscript tables |
| Goal-equivalence confirmation JSON | NOT_RUN on the public commit | `experiments/runs/goal_equivalence_v1/confirmation.json` is not in `fe31120`. The manuscript checker reads `paper/revised/data/revision/goal_equivalence_v1.json`, which is also absent from that commit |
| Historical `REPRODUCIBILITY_MATRIX.md` | Kept | It describes an older phase-0 freeze and says `paper/main.tex` was not the submission. The current manuscript is `paper/main.tex`. That older file is not deleted |

## Release readiness

Not ready for a blind public release. The missing root license, the author-named public remote, the identified preprint options in `paper/main.tex`, and the gitignored observation dump are separate blockers. Cached headline hashes for the revised particle table do match the files in the public commit. That is a narrower statement than "the paper reproduces on a fresh clone."

Do not treat `anonymous_release/` as already anonymous to a reviewer who can see the repository URL. Build `review_package/` locally and upload that directory, or a zip of it, only through the conference system. Do not push `review_package/` to this remote.
