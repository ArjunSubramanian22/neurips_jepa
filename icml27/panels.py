"""Summarize paired controls and held-out planning. One cell per start x training seed."""
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from icml27.account import ci,OUT,MODES,SEEDS

def summarize(df,fields):
    result=[]
    for field in fields:
        mat=df.groupby(["state","seed"])[field].mean().unstack().dropna()
        result.append([field,len(mat),len(mat.columns),*ci(mat)])
    return pd.DataFrame(result,columns=["metric","starts","seeds","mean","low","high","min_seed","max_seed","median_start"])

def controls(kind,fam):
    frames=[]
    for s in range(42,47):
        prefix="control_" if kind=="sign" else ""
        d=pd.read_csv(OUT/kind/f"{prefix}{fam}_{s}.csv.gz")
        d["seed"]=s
        frames.append(d)
    q=pd.concat(frames)
    keys=["seed","policy","reference","state"]
    main=q[q["mode"]=="base"].set_index(keys)
    effects=q.set_index(keys).join(main[["response_error","ratio","cos"]],rsuffix="_base").reset_index()
    effects["harm"]=effects.response_error-effects.response_error_base
    effects["harmful"]=(effects.harm>1e-5).astype(float)
    effects["gain_length"]=effects.ratio-effects.ratio_base
    effects["gain_cos"]=effects.cos-effects.cos_base
    np.testing.assert_allclose(effects.harm,effects.energy+effects.signed,atol=5e-5,rtol=1e-4)
    out=[]
    effects.groupby(["seed","policy","reference","mode"])[["harm","harmful","gain_length","gain_cos"]].mean().to_csv(OUT/f"{kind}_{fam}_seed_effects.csv")
    for (policy,ref,mode),g in effects.groupby(["policy","reference","mode"]):
        if mode=="donor":
            g=g.assign(state=g.state%(g.state.nunique()//2))
        results=summarize(g,["harm","harmful","gain_length","gain_cos","energy","signed","radial_fraction","donor_cos","response_error"])
        out.append(results.assign(policy=policy,ref=ref,mode=mode))
    tab=pd.concat(out)
    tab.to_csv(OUT/f"{kind}_{fam}_effects.csv",index=False)
    print(kind,fam,tab.query("ref=='online' and policy=='local' and metric=='harm'")[["mode","mean","low","high"]].round(5).to_string(index=False))

def rule(d,t):
    d=d[d.step==t].copy()
    if "pair" not in d:
        d["pair"]=0
    index=["state","pair"]
    d=d[d.groupby(index).valid.transform("all")]
    first=d[d.h==t+1].set_index(index)
    last=d[d.h==d.h.max()].set_index(index)
    go=first.e6-first.e7 < -1e-5
    diff=last.e6-last.e7
    g=pd.DataFrame(dict(harm=diff,frequency=(diff>1e-5).astype(float),go=go.astype(float),
                        vs_never=-diff*go,vs_always=diff*(~go),chosen=last.e7+diff*go,
                        never=last.e7,always=last.e6))
    g["hit"]=np.where(diff.abs()<=1e-5,.5,(go==(diff<0)).astype(float))
    return g.reset_index()

def panel(name):
    if name=="sign":
        groups={k:[(s,OUT/"sign"/f"{k}_{s}.csv.gz") for s in range(42,47)] for k in ("jepa","mse")}
        t=5
    elif name=="dino":
        groups={"dino":[(0,None)]}
        t=1
    else:
        groups={f"{env}_{m}":[(s,OUT/"temporal_visual"/f"{env}_{m}_{s}.csv.gz") for s in SEEDS] for env in ("push","pend_clean") for m in MODES}
        t=3
    frames=[]
    for family,runs in groups.items():
        data=[]
        for seed,path in runs:
            if path:
                d=pd.read_csv(path)
            else:
                d=pd.concat([pd.read_csv(OUT/f"temporal_dino/{j}.csv.gz") for j in range(54000,54128)])
            data.append(rule(d,t).assign(seed=seed))
        g=pd.concat(data)
        tab=summarize(g,["harm","frequency","go","vs_never","vs_always","chosen","never","always","hit"])
        frames.append(tab.assign(family=family))
    table=pd.concat(frames)
    print(table.pivot(index="family",columns="metric",values="mean").round(4).to_string())
    table.to_csv(OUT/f"{name}_rule.csv",index=False)

def plan():
    folder=OUT/"test_goals"
    data=pd.DataFrame([json.loads(p.read_text()) for p in folder.glob("*.json") if p.name!="freeze.json"])
    assert len(data)==1040 and not data.duplicated(["controller","task","seed","training_seed"]).any()
    assert data.groupby(["task","seed"]).goal_status.nunique().eq(1).all()
    assert data.loc[data.scored,"status"].isin(["success","timeout"]).all()
    data["panel"]=np.where(data.seed<124,"reserved","extension")
    data[["panel","controller","task","seed","training_seed","goal_status","status","success","normalized_progress","final_distance"]].to_csv(OUT/"planning_test.csv",index=False)
    results=[]
    for k in ("reserved","extension","combined"):
        g=data if k=="combined" else data[data.panel==k]
        g=g[g.scored].copy()
        g["success"]=g.success.astype(float)
        print(k,g.groupby("controller").success.agg(["sum","size","mean"]))
        for metric in ("success","normalized_progress"):
            v={}
            for ctrl,subset in g.groupby("controller"):
                v[ctrl]=subset.groupby(["seed","training_seed"])[metric].agg(["sum","size"]).unstack()
            for left,right in [(c,None) for c in v]+[("remaining","fixed"),("mse","jepa"),("jepa","noaction"),("mse","noaction")]:
                a=v[left]["sum"].values
                b=0 if not right else v[right]["sum"].values
                z=a-b
                denom=v[left]["size"].values[:,0]
                rng=np.random.default_rng(2027)
                i=rng.integers(len(z),size=(5000,len(z)))
                j=rng.integers(z.shape[1],size=(5000,z.shape[1]))
                boot=z[i[:,:,None],j[:,None,:]].mean(2).sum(1)/denom[i].sum(1)
                estimates=z.sum(0)/denom.sum()
                results.append([k,metric,left,right or "none",len(z),denom.sum(),estimates.mean(),
                                *np.quantile(boot,[.025,.975]),estimates.min(),estimates.max()])
    pd.DataFrame(results,columns=["panel","metric","left","right","seeds","ready","value","lo","hi","min_training","max_training"]).to_csv(OUT/"planning_estimates.csv",index=False)

if __name__=="__main__":
    for cmd in sys.argv[1:]:
        if cmd=="plan":
            plan()
        elif cmd in ("sign","cancellation"):
            for fam in ("jepa","mse"):
                controls(cmd,fam)
            if cmd=="sign":
                panel(cmd)
        else:
            panel(cmd)
