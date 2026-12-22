"""Run the repository's fixed probes on the identified recorded-action replay.
Exploratory revision analysis; no hyperparameter selection on validation data.
"""
import argparse,sys
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.repo.resolve()))
import scripts.run_stiffness_observability as run
run.DUMP=a.data.resolve();run.OUT=a.out.resolve()
torch.set_num_threads(2);torch.set_num_interop_threads(1)
run.main()
