"""Signed temporal attribution with paired crossed bootstrap over states and seeds."""
from itertools import combinations
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from icml27.visual import OUT,MODES,SEEDS

NAMES={1:"center",2:"length",4:"angle"}
DEST=OUT/"account"

def shapley(d):
    y=d.copy()
    for bit,name in NAMES.items():
        a,b=[j for j in NAMES if j!=bit]
        y[name]=sum(w*(d[f"e{s+bit}"]-d[f"e{s}"]) for s,w in [(0,1/3),(a,1/6),(b,1/6),(a+b,1/3)])
        y[name+"_gain"]=d.e7-d[f"e{7-bit}"]
        y[name+"_harm"]=(y[name+"_gain"] < -1e-5).astype(float)
        y[name+"_control"]=d[f"e{8+list(NAMES).index(bit)}"]-d[f"e{7-bit}"]
    y["interaction"]=d.e7-d.e1-d.e2-d.e4+2*d.e0
    y["net"]=d.e7-d.e0
    y["negative"]=(-y.net).clip(lower=0)
    y["total"]=d.e7.where(d.step==1,0.)
    y["primary"]=y.angle-y.length
    y["flip"]=d.radial_cross.astype(float)
    np.testing.assert_allclose(y.center+y.length+y.angle,y.net,rtol=2e-6,atol=1e-8)
    return y

def attribution(df):
    H=df.h.max()
    keys=["state","pair"]
    if "pair" not in df:
        df["pair"]=0
    assert not df.duplicated(keys+["step","h"]).any()
    assert df.groupby(keys).size().eq(H*(H+1)//2).all()
    # Complete trajectories only. Report exclusions including very small targets.
    eligible=df.groupby(keys).valid.transform("all")
    count=len(df[keys].drop_duplicates())
    df=df[eligible].copy()
    end=shapley(df[df.h==H].sort_values(keys+["step"]))
    next_open=end.groupby(keys).e7.shift(-1).fillna(0)
    closure=(end.e0-next_open).abs()/(1+next_open)
    assert closure.max()<.002,closure.max()
    cols=list(NAMES.values())+["primary","negative","net","total","interaction"]
    totals=end.groupby(keys)[cols].sum()
    totals["closure"]=abs(totals.net-totals.total)
    totals["reversal"]=(totals.primary>0).astype(float)
    # Compare direction and center repair policies for the same continuation.
    early=end[end.step<=H-2].copy().set_index(keys+["step"])
    for lag,label in [(0,"now"),(1,"next")]:
        g=df[df.h==df.step+lag].set_index(keys+["step"]).loc[early.index]
        # Positive favors direction. Resolve roundoff at immediate center invariance.
        diff=g.e6-g.e3
        choice=np.where(diff.abs()<=1e-5,.5,(diff>0).astype(float))
        early[label+"_risk"]=choice*early.e3+(1-choice)*early.e6
        delta=early.e6-early.e3
        early[label+"_accuracy"]=np.where(delta.abs()<=1e-5,.5,np.where(delta>0,choice,1-choice))
    early["improve"]=early.now_risk-early.next_risk
    early["accuracy"]=early.next_accuracy-early.now_accuracy
    early["better_fixed"]=early.next_risk-np.minimum(early.e6,early.e3)
    early["vs_center"]=early.e6-early.next_risk
    early["vs_angle"]=early.e3-early.next_risk
    early["vs_length"]=early.e5-early.next_risk
    early["vs_none"]=early.e7-early.next_risk
    early["angle_best"]=((early.e6-early.e3)>1e-5).astype(float)
    variables=["improve","accuracy","angle_best","now_accuracy","next_accuracy","now_risk","next_risk",
               "vs_center","vs_angle","vs_length","vs_none","better_fixed","flip"]
    variables += [k+"_"+s for k in NAMES.values() for s in ("harm","gain","control")]
    totals=totals.join(early.groupby(level=keys)[variables].mean())
    perstep=end.groupby("step")[cols+["angle_gain","center_gain","length_gain"]].mean().reset_index()
    return totals.groupby(level="state").mean(),perstep,dict(n=count,complete=len(totals),residual=closure.max())

def ci(a,alpha=.05):
    a=np.asarray(a)
    n,k=a.shape
    assert np.isfinite(a).all()
    rng=np.random.default_rng(202712)
    # Multinomial counts avoid materializing all state x seed draws.
    weights=rng.multinomial(n,np.full(n,1/n),size=5000)/n
    models=rng.multinomial(k,np.full(k,1/k),size=5000)/k
    bs=((weights@a)*models).sum(1)
    return [a.mean(),*np.quantile(bs,[alpha/2,1-alpha/2]),*np.percentile(a.mean(0),[0,100]),np.median(a.mean(1))]

def summarize(runs,key):
    all_states,steps,coverage=[],[],[]
    for seed,d in runs:
        frame,st,info=attribution(d)
        all_states.append(frame.reset_index().assign(seed=seed))
        steps.append(st.assign(seed=seed))
        coverage.append(dict(seed=seed,**info))
    data=pd.concat(all_states)
    (DEST/key).mkdir(exist_ok=True,parents=True)
    folder=DEST/key
    pd.concat(steps).to_csv(folder/"stages.csv",index=False)
    pd.DataFrame(coverage).to_csv(folder/"coverage.csv",index=False)
    data.to_csv(folder/"states.csv.gz",index=False)
    data.groupby("seed").mean().to_csv(folder/"seeds.csv")
    table={}
    for col in data.columns.difference(["state","seed"]):
        sample=data.pivot(index="state",columns="seed",values=col).dropna()
        table[col]=ci(sample,.025 if col=="primary" and key in ("jepa","mse") else .05)+[len(sample)]
    summary=pd.DataFrame.from_dict(table,orient="index",columns=["mean","low","high","seed_min","seed_max","median_start","starts"])
    summary.to_csv(folder/"summary.csv")
    print(key,summary.loc[["primary","improve","accuracy","angle_harm","center_harm","total"],"mean"].round(5).to_dict())
    return summary

def main(group):
    reports={}
    if group=="particles":
        for family in ("jepa","mse"):
            reports[family]=summarize(((s,pd.read_csv(OUT/f"temporal/{family}_{s}.csv.gz")) for s in range(42,47)),family)
    elif group=="visual":
        for name in ("push","pend_clean"):
            for m in MODES:
                key=f"{name}_{m}"
                reports[key]=summarize(((s,pd.read_csv(OUT/f"temporal_visual/{key}_{s}.csv.gz")) for s in SEEDS),key)
    elif group=="dino":
        df=pd.concat([pd.read_csv(OUT/f"temporal_dino/{s}.csv.gz") for s in range(54000,54128)],ignore_index=True)
        reports[group]=summarize([(0,df)],group)
    pd.concat(reports,names=["family","metric"]).to_csv(DEST/f"{group}.csv")
if __name__=="__main__":
    main(sys.argv[1])
