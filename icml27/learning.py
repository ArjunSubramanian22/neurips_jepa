"""Read-only companion to the active queue. Track the same validation states at every milestone."""
import time
import hashlib
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from icml27.mechanism import cache,ROOT,OUT,load_model_from_checkpoint
from icml27.visual import metrics
from icml27.account import ci

DIR=OUT/"learning"
EPOCHS=(8,25,50,100,150,200)
LOSSES=("vicreg_no_var","vicreg_no_cov","vicreg_inv","vicreg","mse")

@torch.inference_mode()
def measure(path,loss,seed,epoch,x,a):
    m,c=load_model_from_checkpoint(path,torch.device("cpu"))
    assert c.training.seed==seed and c.training.loss_type==loss and c.training.epochs==200
    def encode(t,ema=False):
        return torch.cat([m.encode(q,target=ema) for q in x[:,t].split(32)])
    def pair(z):
        return z.reshape(-1,2,z.shape[-1])
    z=encode(0)
    pred=m.rollout(z,a)
    one=m.predictor(encode(4),a[:,4])
    center=pair(encode(5)-one).mean(1,keepdim=True)
    correct=(pair(one)+center).flatten(0,1)
    target=pair(encode(10,True))
    cols={}
    for name,value,truth in [
        ("h1",pred[:,0],pair(encode(1,True))),
        ("h10",pred[:,9],target),
        ("local",m.rollout(one,a[:,5:])[:,-1],target),
        ("repair",m.rollout(correct,a[:,5:])[:,-1],target)]:
        for k,v in metrics(pair(value),truth).items():
            cols[name+"_"+k]=v.numpy()
    df=pd.DataFrame(cols)
    df["repair_harm"]=df.repair_nve-df.local_nve
    df["decline"]=df.h1_cos-df.h10_cos
    df["episode"]=np.arange(1440,1504)
    df["epoch"]=epoch
    df["seed"]=seed
    df["loss"]=loss
    df["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    return df

def aggregate():
    d=pd.concat([pd.read_csv(p) for p in DIR.glob("snap_*.csv")])
    assert not d.duplicated(["loss","seed","epoch","episode"]).any()
    by=d.groupby(["loss","seed","epoch"])
    panels=by[["h1_cos","h10_cos","h1_ratio","h10_ratio","h10_nve","decline","repair_harm"]].median()
    panels["band"]=panels.h1_ratio.between(.75,1.25)&panels.h10_ratio.between(.75,1.25)&((panels.h1_cos-panels.h10_cos)>=.2)
    panels.to_csv(DIR/"trajectory.csv")
    summaries=[]
    for (loss,epoch),q in d.groupby(["loss","epoch"]):
        for k in ("decline","h10_cos","repair_harm","h10_nve"):
            v=q.pivot(index="episode",columns="seed",values=k).dropna()
            if len(v):
                summaries.append([loss,epoch,k,*v.shape,*ci(v)])
    pd.DataFrame(summaries,columns=["loss","epoch","metric","episodes","seeds","mean","lo","hi","min_seed","max_seed","median_episode"]).to_csv(DIR/"summary.csv",index=False)
    print(panels.tail(2).to_string(),flush=True)

def watch():
    DIR.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    x,a=cache()
    while True:
        count=0
        for seed in (42,43,44):
            for loss in LOSSES:
                folder=ROOT/f"{loss}_{seed}"
                for ep in EPOCHS:
                    output=DIR/f"snap_{loss}_{seed}_{ep}.csv"
                    if output.exists():
                        count+=1
                        continue
                    if ep==200 and not (folder/"done").exists():
                        continue
                    path=folder/("last.pt" if ep==200 else f"epoch{ep}.pt")
                    if not path.exists():
                        continue
                    df=measure(path,loss,seed,ep,x,a)
                    temp=output.with_suffix(".tmp")
                    df.to_csv(temp,index=False)
                    temp.replace(output)
                    print(output,flush=True)
                    aggregate()
                    count+=1
        if count==90:
            break
        if time.time()-max(p.stat().st_mtime for p in ROOT.glob("*/metrics.jsonl"))>1800:
            raise RuntimeError("Queue stale. No automatic training restart.")
        time.sleep(60)

if __name__=="__main__":
    watch()
