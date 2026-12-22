"""Confirm the shared error effect at a prespecified injection on independent trajectory draws."""
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from icml27.temporal import OUT,new_data,score,load_model_from_checkpoint,save
from icml27.cancellation import evaluate

def run():
    torch.set_num_threads(1)
    folder=OUT/"sign"
    folder.mkdir(exist_ok=True)
    x,a=new_data(3182,128)
    for seed in range(42,47):
        for family in ("jepa","mse"):
            path=folder/f"{family}_{seed}.csv.gz"
            controls=folder/f"control_{family}_{seed}.csv.gz"
            if path.exists() and controls.exists():
                continue
            m,_=load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/{family}_s{seed}/last.pt"),torch.device("cpu"))
            if not path.exists():
                data=score(m,x,a,np.arange(len(x)),steps=[5])
                save(data,path)
                print(path,len(data),data.valid.mean())
            if not controls.exists():
                save(evaluate(m,x,a,seed),controls)

if __name__=="__main__":
    run()
