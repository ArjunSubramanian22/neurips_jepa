"""Calibration uses other initializations on the earlier bank. No training."""
import numpy as np
import pandas as pd
import torch
from icml27.visual import OUT,ROOT,read,fit,MODES,SEEDS
from icml27.account import ci

DEST=OUT/"timing"
EPS=1e-5

def choose(values):
    v=np.asarray(values)
    return int(v.argmax()+1) if v.max()>EPS else 0

def center(z,true):
    return z+(true-z).mean(-2,keepdim=True)

def errors(z,goal):
    return ((z[...,1,:]-z[...,0,:])-(goal[...,1,:]-goal[...,0,:])).double().square().sum(-1)

@torch.inference_mode()
def score(model,truth,act,ids,cal):
    def step(x):
        return x+model(torch.cat((x,act.expand(*x.shape[:-1],act.shape[-1])),-1))
    norms=(truth[:,1]-truth[:,0]).double().square().sum(-1)
    valid=(norms[:,1:]>1e-16).all(1)
    scale=norms[:,-1]
    rows=dict(state=np.repeat(ids,2),pair=np.tile([0,1],len(ids)),valid=valid.numpy(),power=scale.numpy())
    z=truth[:,:,0]
    for t in range(1,6):
        z=step(z)
        x=torch.stack([z,center(z,truth[:,:,t])])
        if not cal:
            y=step(truth[:,:,t-1])
            valid&=errors(y,torch.zeros_like(y))>1e-16
            x=torch.cat((x,torch.stack([y,center(y,truth[:,:,t])])))
        for h in range(t+1,7):
            x=step(x)
            if not cal and t==3 and h==4:
                e=errors(x,truth[:,:,h])/norms[:,h]
                rows["go"]=((e[2]-e[3])>EPS).numpy()
        e=errors(x,truth[:,:,6])/scale
        rows[f"open{t}"]=(e[0]-e[1]).numpy()
        if not cal:
            rows[f"local{t}"]=(e[2]-e[3]).numpy()
    df=pd.DataFrame(rows)
    return df[df.valid].copy()

def analyze():
    data=pd.concat([pd.read_csv(DEST/f"{env}_{m}_{s}.csv.gz").assign(env=env,mode=m,seed=s)
                    for env in ("push","pend_clean") for m in MODES for s in SEEDS])
    data.groupby(["env","mode","seed","state"]).size().groupby(level=[0,1,2]).agg(["size","sum"]).to_csv(DEST/"coverage.csv")
    rows=[]
    for env,q in data.groupby("env"):
        for family in MODES+["nonlinear"]:
            g=q[q["mode"]==family] if family!="nonlinear" else q[q["mode"]!="linear"]
            for proc in ("open","local"):
                d=g.copy()
                cols=["never","mid","late","probe","budget","simple","direct"]
                if proc=="local":
                    cols+=["gate"]
                v=d[[proc+str(t) for t in range(1,6)]].to_numpy()
                v=np.column_stack([np.zeros(len(v)),v])
                for name in cols:
                    d[name]=v[np.arange(len(v)),g["t_"+name].to_numpy(dtype=int)]
                for name,ref in [(k,"never") for k in cols[1:]]+[("budget",k) for k in ["probe","mid","late","simple","direct"]]+([("gate","mid")] if proc=="local" else []):
                    diff=d[name]-d[ref]
                    diff_df=d.assign(diff=diff,weighted=diff*d.power)
                    by=diff_df.groupby(["state","seed","mode"])[["diff","weighted","power"]].mean()
                    a=by.groupby(level=[0,1]).mean()["diff"].unstack().dropna()
                    # Ratio within setting/seed before averaging across different feature scales.
                    b=by.groupby(level=[1,2]).mean()
                    alt=(b.weighted/b.power).mean()
                    primary=(family=="nonlinear" and proc=="open" and name=="budget" and ref=="probe")
                    rows.append([env,family,proc,name,ref,len(a),*ci(a,.025 if primary else .05),alt])
    table=pd.DataFrame(rows,columns=["env","mode","prefix","policy","reference","starts","mean","lo","hi","min_seed","max_seed","median_start","power_weighted"])
    table.to_csv(DEST/"estimates.csv",index=False)
    print(table.query("mode=='nonlinear' and (policy=='budget' or policy=='gate')").round(5).to_string(index=False))

def run():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    timing=[]
    for env in ("push","pend_clean"):
        mu,v,s=torch.load(ROOT/f"{env}_basis.pt",weights_only=True)
        for mode in MODES:
            dim=16 if mode=="dim16" else 48
            scale=s[:dim].clamp_min(.0001) if mode=="white" else s[:48].mean()
            stages=pd.read_csv(OUT/f"account/{env}_{mode}/stages.csv")
            frames={}
            for split in ("evaluation","replication"):
                x,u,ids,_=read(env,split)
                truth=(((x-mu)@v[:,:dim])/scale).reshape(-1,2,7,dim)
                act=(u*(.1 if mode=="weak" else 1)).reshape(len(truth),2,-1)
                for seed in SEEDS:
                    path=DEST/f"{env}_{mode}_{seed}.csv.gz"
                    if split=="replication" and path.exists():
                        continue
                    ck=torch.load(ROOT/f"{env}_{mode}_{seed}.pt",weights_only=True)
                    assert ck["epoch"]==30
                    model=fit(env,mode,seed,truth,act)
                    g=score(model,truth,act,ids,split=="evaluation")
                    if split=="evaluation":
                        frames[seed]=g.groupby("state")[[f"open{t}" for t in range(1,6)]].mean().mean()
                        continue
                    a=stages[(stages.seed!=seed)&(stages.step<6)].groupby("step").mean()
                    direct=pd.DataFrame(frames).drop(columns=seed).mean(axis=1)
                    picks=dict(never=0,mid=3,late=5,probe=3*int(a.center_gain.loc[3]>EPS),
                               budget=choose(a.center),simple=choose(a.center_gain),direct=choose(direct))
                    for k,t in picks.items():
                        g["t_"+k]=t
                    g["t_gate"]=3*g.go.astype(int)
                    tmp=path.with_suffix(".tmp")
                    g.to_csv(tmp,compression="gzip",index=False)
                    tmp.replace(path)
                    print(env,mode,seed,len(g),picks,flush=True)
    analyze()

if __name__=="__main__":
    run()
