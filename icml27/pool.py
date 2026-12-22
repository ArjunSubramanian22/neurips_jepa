"""Compare candidate rankings with shared terminal mean exactly restored."""
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import torch
from icml27.pool_data import BANK, SEEDS, load_protocol
from icml27.visual import OUT
from src.train import load_model_from_checkpoint

DEST=OUT/"candidate_test"

def center(z):
    return z.mean(-2,keepdim=True)

def match(z,truth):
    return z-center(z)+center(truth)

def quality(z,target,goal,cost,initial):
    z=z.double()
    residual=z-center(z)
    d=target.double()-center(target.double())
    scores=(z-goal.double()).square().mean(-1)
    selected=scores.argmin(-1)
    i,j=torch.triu_indices(len(cost),len(cost),1)
    valid=cost[i]!=cost[j]
    product=(scores[:,i]-scores[:,j])*(cost[i]-cost[j])
    accuracy=(.5+.5*product.sign())[:,valid].mean(1)
    assert d.square().sum()>1e-12 and valid.any() and initial>0
    return pd.DataFrame(dict(selected=selected.numpy(),pair_accuracy=accuracy.numpy(),
        regret=((cost[selected]-cost.min())/initial).numpy(),
        cloud_loss=((residual-d).square().sum((1,2))/d.square().sum()).numpy(),
        ratio=(residual.norm(dim=(1,2))/d.norm()).numpy(),
        cosine=torch.nn.functional.cosine_similarity(residual.flatten(1),d.flatten()[None],dim=1).numpy()))

def scale_swaps(y):
    first,last=y[:2].double()
    d0=first-center(first)
    d1=last-center(last)
    ratio=d1.norm()/d0.norm()
    return torch.stack([d0*ratio+center(first),d1/ratio+center(last)])

@torch.inference_mode()
def trial(model,g,decompose=False):
    x=torch.tensor(np.concatenate([g["x"][None],g["goal"][None],g["images"]])).float()
    assert x.max()>1.5
    x/=255
    init=model.encode(x[:1])
    goal=model.encode(x[1:2],target=True)
    mid=model.encode(x[2::2])
    truth=model.encode(x[3::2],target=True)
    a=torch.tensor((g["actions"]-g["mu"])/g["std"]).float()
    z=model.rollout(init.expand(len(a),-1),a[:,:3])[:,-1]
    q=center(mid-z)
    rng=torch.Generator().manual_seed(int(g["seed"])*10+list(load_protocol()["tasks"]).index(str(g["task"])))
    noise=torch.randn(q.shape,generator=rng)
    noise=noise/noise.norm()*q.norm()
    variants=dict(base=z,center=z+q,reverse=z-q,random=z+noise,contrast=mid-q,both=mid)
    stacked=torch.stack(list(variants.values()))
    y=model.rollout(stacked.flatten(0,1),a[:,3:].repeat(len(variants),1,1))[:,-1].reshape_as(stacked)
    names=list(variants)+["observed"]
    y=torch.cat([y,truth[None]]).double()
    if decompose:
        names+=["radius","shape"]
        y=torch.cat([y,scale_swaps(y)])
    restored=match(y,truth.double())
    torch.testing.assert_close(center(restored),center(truth.double()).expand_as(center(restored)))
    table=quality(torch.cat([y,restored]),truth,goal,torch.tensor(g["cost"]),float(g["initial"]))
    table["mode"]=names*2
    table["matched"]=np.repeat([False,True],len(names))
    assert np.isfinite(table.select_dtypes(include="number")).all().all()
    return table

def aggregate():
    d=pd.concat([pd.read_csv(DEST/f"{s}.csv") for s in SEEDS])
    keys=["family","train","state","task","matched"]
    assert not d.duplicated(keys+["mode"]).any()
    assert d.groupby(["state","task"]).size().eq(140).all()
    rows=[]
    for (family,matched),q in d.groupby(["family","matched"]):
        for metric in ["regret","pair_accuracy","cloud_loss","ratio","cosine"]:
            scores=q.pivot(index=["state","task","train"],columns="mode",values=metric)
            for mode in scores:
                for ref in (["none","base","random","reverse"] if mode=="center" else ["none"]):
                    diff=scores[mode]-(0 if ref=="none" else scores[ref])
                    mat=diff.groupby(["state","train"]).agg(["sum","size"]).unstack()
                    count=mat["size"].values[:,0]
                    vals=mat["sum"].values
                    rng=np.random.default_rng(2708)
                    i=rng.integers(len(vals),size=(5000,len(vals)))
                    j=rng.integers(vals.shape[1],size=(5000,vals.shape[1]))
                    bs=vals[i[:,:,None],j[:,None,:]].mean(2).sum(1)/count[i].sum(1)
                    seeds=vals.sum(0)/count.sum()
                    rows.append([family,matched,metric,mode,ref,len(count),count.sum(),seeds.mean(),
                                 *np.quantile(bs,[.025,.975]),seeds.min(),seeds.max()])
    table=pd.DataFrame(rows,columns=["family","matched","metric","mode","reference","starts","tasks","estimate","lo","hi","min_seed","max_seed"])
    table.to_csv(DEST/"estimates.csv",index=False)
    d.groupby(["family","train","matched","mode","task"])[["regret","cloud_loss","pair_accuracy","cosine","ratio"]].mean().to_csv(DEST/"by_task.csv")
    print(table.query("mode=='center' and reference=='base'").round(5).to_string(index=False))

def run():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    tasks=load_protocol()["tasks"]
    models={(f,s):load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/{f}_s{s}/last.pt"),torch.device("cpu"))[0].eval()
            for f in ("jepa","mse") for s in range(42,47)}
    for state in SEEDS:
        path=DEST/f"{state}.csv"
        if path.exists():
            continue
        results=[]
        for task in tasks:
            source=BANK/f"{state}_{task}.npz"
            while not source.exists():
                if time.time()-BANK.stat().st_mtime>300:
                    raise RuntimeError("Inspect candidate generation")
                time.sleep(5)
            with np.load(source) as archive:
                g=dict(archive)
            if str(g["status"])!="ready":
                print("excluded",source,g["status"])
                continue
            for (f,s),model in models.items():
                results.append(trial(model,g).assign(family=f,train=s,state=state,task=task))
        temp=path.with_suffix(".tmp")
        pd.concat(results).to_csv(temp,index=False)
        temp.replace(path)
        print(state,len(results),flush=True)
    aggregate()

if __name__=="__main__":
    run()
