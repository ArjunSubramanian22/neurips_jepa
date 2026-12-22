"""No training. Cross the temporal audit with existing visual checkpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from icml27.visual import SEEDS,MODES,OUT,ROOT,read,basis,fit
from icml27.temporal import variants,record,save

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    folder=OUT/"temporal_visual"
    folder.mkdir(exist_ok=True)
    for name in ("push","pend_clean"):
        x,u,ids,_=read(name,"evaluation")
        assert len(ids)==512
        mu,v,s=torch.load(ROOT/f"{name}_basis.pt",weights_only=True)
        for mode in MODES:
            dim=16 if mode=="dim16" else 48
            scale=s[:dim].clamp_min(.0001) if mode=="white" else s[:48].mean()
            truth=(((x-mu)@v[:,:dim])/scale).reshape(-1,2,7,dim)
            a=(u*(.1 if mode=="weak" else 1)).reshape(len(truth),2,-1)
            def step(z):
                return z+model(torch.cat([z,a.expand(*z.shape[:-1],a.shape[-1])],-1))
            for seed in SEEDS:
                out=folder/f"{name}_{mode}_{seed}.csv.gz"
                if out.exists():
                    continue
                ck=torch.load(ROOT/f"{name}_{mode}_{seed}.pt",weights_only=True)
                assert ck["epoch"]==30
                model=fit(name,mode,seed,truth,a)
                rows=[]
                for t in range(1,7):
                    pred=step(truth[:,:,t-1])
                    state,valid,flip=variants(truth[:,:,t],pred)
                    for h in range(t,7):
                        if h>t:
                            state=step(state)
                        df=record(np.repeat(ids,2),t,h,state,truth[:,:,h],valid,flip)
                        df["pair"]=np.tile([0,1],len(ids))
                        rows.append(df)
                df=pd.concat(rows)
                save(df,out)
                print(out,df.valid.mean(),flush=True)
if __name__=="__main__":
    main()
