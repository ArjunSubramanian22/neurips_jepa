"""Paired reanalyses. Read only frozen tables. No simulator calls or training."""
from pathlib import Path
import pandas as pd
import numpy as np
from icml27.account import ci, OUT, MODES, SEEDS
from icml27.panels import summarize

def objects():
    d=pd.concat([pd.read_csv(OUT/f"object/{s}.csv") for s in range(56000,56128)])
    assert len(d)==256 and not d.duplicated(["seed","aligned"]).any()
    assert d.closure.max()<1e-5
    a,b=[d[d.aligned==v].drop(columns="aligned").set_index("seed").sort_index() for v in (True,False)]
    np.testing.assert_allclose(a.distance,b.distance)
    stats=[]
    def append(name,x):
        x=x.dropna()
        stats.append([name,len(x),*ci(x.values[:,None])])
    for field in ["shift","cos1","cos3","ratio3","nve3"]:
        for group,x in [("along",a),("orthogonal",b),("difference",a-b)]:
            append(group+"_"+field,x[field])
    for label,x in [("along",a),("orthogonal",b)]:
        append(label+"_moving",(x["shift"]>1).astype(float))
        append(label+"_decline",x.cos1-x.cos3)
    g=a[(a["shift"]>1)&(a.residual>=.01)&a.p_gain.notna()&a.b_gain.notna()]
    for col in ["p_gain","b_gain","residual","p_share","cos3"]:
        append("visible_"+col,g[col])
    append("visible_p_minus_b",g.p_gain-g.b_gain)
    for label,x in [("near",a.distance<=200),("far",a.distance>200)]:
        append(label+"_delta",(a.nve3-b.nve3)[x])
    d.to_csv(OUT/"object_test.csv",index=False)
    q=pd.DataFrame(stats,columns=["metric","n","mean","lo","hi","min","max","median"])
    q.to_csv(OUT/"object_effects.csv",index=False)
    print(q.iloc[:,:5].round(4).to_string(index=False))

def signed():
    tables=[]
    for family in ["jepa","mse"]:
        q=pd.concat([pd.read_csv(OUT/f"sign/control_{family}_{s}.csv.gz").assign(seed=s)
                     for s in range(42,47)])
        q=q[(q.reference=="online")&(q.policy=="local")]
        d=q.pivot(index=["state","seed"],columns="mode",values=["cos","ratio","response_error"])
        r=d.ratio.base
        c=d.cos.base
        t=d.ratio.center
        v=d.cos.center
        e=d.response_error
        g=pd.DataFrame(index=d.index)
        g["harm"]=e.center-e.base
        g["random"]=e.center-e.random
        g["reverse"]=e.center-e.reverse
        g["full"]=e.center-e.observed
        g["radius"]=(t-r)*(r+t-c-v)
        g["cosine"]=-(r+t)*(v-c)
        g["radius_up"]=(t>r).astype(float)
        g["over"]=(r>c).astype(float)
        g["r"]=r
        g["c"]=c
        np.testing.assert_allclose(g.harm,g.radius+g.cosine,atol=3e-5)
        g=g.reset_index()
        tab=summarize(g,g.columns[2:])
        donor=(e.center-e.donor).rename("donor").reset_index()
        donor.state%=64
        tables.append(pd.concat([tab,summarize(donor,["donor"])]).assign(family=family))
    q=pd.concat(tables)
    q.to_csv(OUT/"endpoint_mechanism.csv",index=False)
    print(q[["family","metric","mean","low","high"]].round(5).to_string(index=False))

def stage():
    # Test an often implicit extrapolation from midpoint repair to the whole budget.
    tables=[]
    paths=[]
    for name in ["jepa","mse","dino"]+[f"{e}_{m}" for e in ("pend_clean","push") for m in MODES]:
        root=OUT/"account"/name
        d=pd.read_csv(root/"states.csv.gz")
        q=pd.read_csv(root/"stages.csv")
        h=int(q.step.max())
        early=q[q.step<h]
        a=early.groupby(["step","seed"]).mean().groupby(level=0).mean()
        # Positive contribution means inclusion of error increases terminal loss.
        mid=max(1,h//2)
        table={"family":name,"aggregate":d.center.mean(),"single":a.loc[mid,"center_gain"],
               "min_center":a.center.min(),"max_center":a.center.max(),
               "min_gain":a.center_gain.min(),"max_gain":a.center_gain.max(),
               "net":d.net.mean(),"angle":d.angle.mean(),"length":d.length.mean(),
               "starts":d.state.nunique(),"models":d.seed.nunique(),
               "mean_abs_closure":d.closure.mean(),"max_abs_closure":d.closure.max()}
        tables.append(table)
        paths.append(q.assign(family=name))
    v=pd.DataFrame(tables)
    print(v.iloc[:,:7].round(4).to_string(index=False))
    v.to_csv(OUT/"stage_comparison.csv",index=False)
    pd.concat(paths).to_csv(OUT/"stage_profile.csv",index=False)

if __name__=="__main__":
    objects()
    signed()
    stage()
