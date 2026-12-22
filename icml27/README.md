# Reproducing the ICML study

**Offline replay from Git.** Install requirements-replay.txt in a Python 3.13 environment and run `python3.13 -m icml27.verify_results` from the root. The model-free check uses the stored per-episode outputs, predictions, calibration labels and physical costs. For the visual transfer it replays frozen thresholds on the stored scores. It verifies digests of the shipped inputs against the study snapshot. A changed source file will trigger a mismatch. Original training, model forward passes and simulator rendering are outside this check. The local-only `python3.13 -m icml27.final_manifest` rechecks the actual model files, then writes the study manifest. Its outputs/ hashes document ignored source artifacts.

Use the repository root and Python 3.13.2. The study used the packages pinned in [manifest.json](../reports/icml27/manifest.json) with the original repository dependencies. The numerical results require the pre-existing particle dump and historical checkpoints identified in [inventory.csv](../reports/icml27/inventory.csv). The full experiment cannot be reproduced from the public base commit alone. Use a fresh output tree to rerun without mixing existing checkpoints. Scripts skip completed external runs by filename. Do not modify a configuration and reuse its output filenames.

The local add-on environment is under /private/tmp/icml27gym. To recreate it from a fresh checkout, install the versions in the manifest. For example, in an isolated Python 3.13 environment:

```sh
python3.13 -m pip install -r requirements.txt
python3.13 -c 'import json; print("\n".join(k+"=="+v for k,v in json.load(open("reports/icml27/manifest.json"))["packages"].items()))' > /private/tmp/icml27-requirements.txt
python3.13 -m pip install -r /private/tmp/icml27-requirements.txt
mkdir -p reports/icml27 outputs/icml27
export PYTHONPATH=/private/tmp/icml27gym:.
export MPLCONFIGDIR=/private/tmp/icml27plot
export SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
```

The pretrained adapter reads the following public resources. The weights are independent downloads. Extract source archives under /private/tmp/icml27ref and rename the extracted folders to jepa-wms-main and dinov2-main. Source archives based on commit rather than branch have different ZIP metadata. The weight digests are recorded in the manifest.

| Resource | Destination |
|---|---|
| [JEPA-WMs](https://github.com/facebookresearch/jepa-wms/archive/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0.zip) | jepa-wms-main |
| [DINOv2](https://github.com/facebookresearch/dinov2/archive/7764ea0f912e53c92e82eb78a2a1631e92725fc8.zip) | dinov2-main |
| [Push-T predictor](https://dl.fbaipublicfiles.com/jepa-wms/pt_dino-wm.pth.tar) | /private/tmp/icml27-dino.pth.tar |
| [DINOv2 encoder](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) | /private/tmp/icml27-enc.pt |

Execute from the root. The audit scans the existing tree, so its inventory will reflect files present at invocation. The final dataset generator emits only clean Pendulum frames.

```sh
python3.13 -m icml27.audit
python3.13 -m icml27.data smoke train pilot evaluation
python3.13 -m icml27.visual pilot evaluation
python3.13 -m icml27.dino 50000 6 0.2
python3.13 -m icml27.dino 51000 128 0.2
python3.13 -m icml27.dino 51000 128 0.6
python3.13 -m icml27.transfer
python3.13 -m icml27.transfer --geometry
python3.13 -m icml27.oracle
python3.13 -m icml27.control
python3.13 -m icml27.mechanism
python3.13 -m icml27.confirm
python3.13 -m icml27.geometry
python3.13 -m icml27.statistics
python3.13 -m icml27.failure
python3.13 -m icml27.report
python3.13 -m icml27.report transfer
python3.13 -m icml27.figures
python3.13 -m unittest tests.test_icml27 tests.test_metric_planning_incremental tests.test_loss_ablation tests.test_planning_benchmark_v2 tests.test_planning_benchmark_v2_learned
```

The 15-run MPS queue is separate. After an interruption, rerun the first command only if there is no existing trainer. Start the monitor once after training has logged a step and the validation cache is present. The trainer atomically replaces last.pt after validation, saving model, optimizer, scheduler, scaler, history, step and RNG states. Intermediate snapshots are hard links. No claim of bitwise MPS reproducibility. The monitor consumes saved snapshots. Both commands run in their own terminal sessions.

```sh
python3.13 -u -m icml27.matched >> reports/icml27/matched.log 2>&1
python3.13 -u -m icml27.monitor >> reports/icml27/monitor.log 2>&1
```

Compile with `tectonic -X compile main.tex` from paper/icml27. Figures are read from reports/icml27. The workshop target is separate.

## Continuation study

All commands run from the repository root with the local dependencies above. The original holdout and training paths contain completed records. For reproduction use a separate workspace to keep the sealed evaluations intact. Run training at most once. Never start another trainer while the queue is alive. Each experiment in this study uses existing local weights. The temporal and object scripts also need the upstream sources, weights and gym compatibility setup in the earlier instructions.

```sh
python3.13 -m icml27.temporal
python3.13 -m icml27.temporal_visual
python3.13 -m icml27.temporal_dino
python3.13 -m icml27.account particles
python3.13 -m icml27.account visual
python3.13 -m icml27.account dino
python3.13 -m icml27.cancellation
python3.13 -m icml27.sign
python3.13 -m icml27.object
python3.13 -m icml27.holdout
python3.13 -c 'from icml27.holdout import trial; [trial((m,s)) for s in range(42,47) for m in ("mse","jepa","noaction") if s==42 or m!="noaction"]'
python3.13 -m icml27.panels plan cancellation sign visual dino
python3.13 -m icml27.evidence
python3.13 -m icml27.data replication
python3.13 -m icml27.timing
python3.13 -m icml27.pool_data
python3.13 -m icml27.pool
python3.13 -c 'from icml27.pool_data import collect, ProcessPoolExecutor; p=ProcessPoolExecutor(2); list(p.map(collect,range(74000,74128))); p.shutdown()'
python3.13 -m icml27.decision
python3.13 -m icml27.switch
python3.13 -m icml27.continuation_figures
python3.13 -m unittest tests.test_temporal tests.test_icml27 icml27.test_order_sensitivity icml27.test_identity_null
```

The completed queue has read-only verification scripts. Use one copy of each. With all 15 done markers and milestones present they can also run post hoc. The summary deliberately requires the complete 90-snapshot validation grid.

```sh
python3.13 -m icml27.learning
python3.13 -m icml27.check_milestones
python3.13 -m icml27.training_summary
```

The CPU check compares each milestone hash against its trajectory table and scores the 2,700 validation transitions. Option --watch polls until completion. The primary result paths and one-time protocol notes are in docs/EXPERIMENT_REGISTRY.md. The ICML source and figures depend on the run artifacts, which are larger than the manuscript package.

For the released model switch transfer use `python3.13 -m icml27.dino_switch`. Monitor the existing training history without opening checkpoints with `python3.13 -m icml27.progress`. All protocols and new evaluation seeds are recorded in the adjacent Markdown files. The optional validation tests depend on the generated tables and frozen evaluator checksum.

Use `python3.13 -m icml27.turn` for the post hoc fixed-radius control after the particle switch bank has been built, then `python3.13 -m icml27.switch_figure` for the timing panels.

## Selective action ranking

[Results](../docs/SELECTIVE_ACTION_RANKING.md) and [WMHS provenance](wmhs/README.md). The standalone metric module needs NumPy, pandas and scikit-learn. Each split below is a dictionary with scores shaped models × tasks × candidates, costs shaped tasks × candidates, resets with one globally unique group ID per independent reset repeated across its tasks, and optional positive scale per task. Use lower costs for better choices. Keep model order and pool size fixed. Calibration and evaluation resets must be disjoint. At least two models and two choices are required. The method assumes all outcomes in each pool can be evaluated. It does not identify unobserved counterfactual outcomes from logged actions alone.

```python
from icml27.selective import audit, estimate
thresholds, curves, choices = audit(calibration, evaluation)
summary = estimate(choices.assign(family="example", condition="clean"))
```

To reconstruct the experiments after the earlier calibration banks, MLPs and historical particle weights are present, use the commands below. Use the same simulator environment described above. A new bank needs a new output name. Cached score tensors use task order in the fixed protocol. The check at the end uses only saved predictions and outcomes.

```sh
python3.13 -m icml27.transport
python3.13 -c 'from icml27.pool_data import collect,ProcessPoolExecutor; p=ProcessPoolExecutor(2); list(p.map(collect,range(75000,75064))); p.shutdown()'
python3.13 -m icml27.reliability
python3.13 -c 'from icml27 import data; data.SPLITS["selective"]=(88000,256); [data.collect(name,"selective") for name in ("push","pend_clean")]'
python3.13 -m icml27.reliability_transfer
python3.13 -m icml27.reliability_report
python3.13 -m icml27.export_labels
python3.13 -m icml27.verify_selective
python3.13 -m unittest tests.test_reliability
```

The masked input uses training context means. Frozen coverage in curves.csv and transfer_curves.csv is the achieved fraction. The rank_only column uses evaluation sorting solely as a diagnostic. Read saved CSV thresholds with float_precision="round_trip" in pandas before comparing tied ranks.
