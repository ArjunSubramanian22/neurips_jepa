"""Matched ID factorial over saved trajectories. No writes in the training tree."""
import numpy as np
import pandas as pd
from icml27.learning import DIR,EPOCHS,LOSSES
from icml27.account import ci
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES={"vicreg_inv":"25 × MSE","vicreg_no_cov":"+ variance","vicreg_no_var":"+ covariance",
       "vicreg":"Both penalties","mse":"MSE"}
COLORS=["#465771","#b44525","#207687","#77275c","#78746e"]
COEFS={"variance":[-.5,.5,-.5,.5,0],"covariance":[-.5,-.5,.5,.5,0],
       "interaction":[1,-1,-1,1,0],"weight":[1,0,0,0,-1],"joint_vs_mse":[0,0,0,1,-1]}

def trajectory_plot(q):
    fig,axes=plt.subplots(1,3,figsize=(8.1,2.85))
    for ax,metric,title in zip(axes,["h10_cos","h10_ratio","repair_harm"],
                              ["A   Response cosine","B   Response size ratio","C   Loss after repair minus before"]):
        for (name,label),color in zip(NAMES.items(),COLORS):
            d=q[q.loss==name].pivot(index="epoch",columns="seed",values=metric)
            ax.plot(d.index,d.values,color=color,lw=.65,alpha=.35)
            ax.plot(d.index,d.mean(axis=1),color=color,label=label,marker="o",markersize=3,lw=1.5)
        ax.set_title(title,loc="left",fontsize=8,fontweight="bold")
        ax.set_xlabel("Training epoch",fontsize=8)
        ax.set_xticks([8,50,100,150,200])
        if metric=="repair_harm":
            ax.set_yscale("symlog",linthresh=.1)
            ax.set_yticks([0,.1,.3,1,3,6],["0",".1",".3","1","3","6"])
        if metric!="h10_cos":
            ax.axhline(1 if metric=="h10_ratio" else 0,ls="--",lw=.65,color="black")
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(labelsize=7)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,loc="lower center",frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.105,1,1))
    for ext in ("png","pdf"):
        fig.savefig(DIR.parent/f"trajectories.{ext}",dpi=230,bbox_inches="tight")

def report():
    d=pd.concat([pd.read_csv(f) for f in DIR.glob("snap_*.csv")])
    assert len(d)==90*64 and d.groupby(["loss","seed","epoch"]).episode.nunique().eq(64).all()
    assert set(d.epoch)==set(EPOCHS) and set(d.loss)==set(LOSSES)
    check=pd.read_csv(DIR/"cpu_validation.csv")
    assert len(check)==90 and set(check.sha256)==set(d.sha256)
    assert check.n.eq(2700).all() and np.isfinite(check.cpu_loss).all()
    print("nonfinite validation epochs",check[check.epoch==200].invalid_validation.sum(),
          "nonfinite validation milestones",check.mps_loss.isna().sum())
    fields=["h1_cos","h10_cos","h1_ratio","h10_ratio","decline","repair_harm","h10_nve"]
    assert np.isfinite(d[fields]).all().all()
    g=d.groupby(["loss","seed","epoch"])[fields].median().reset_index()
    g["drop"]=g.h1_cos-g.h10_cos
    g["joint"]=g.h1_ratio.between(.75,1.25)&g.h10_ratio.between(.75,1.25)&(g["drop"]>=.2)
    g["excess"]=g.h10_ratio>1.25
    g["harm"]=g.repair_harm>.01
    g["decay"]=g["drop"]>=.2
    g.to_csv(DIR/"matched_trajectories.csv",index=False)
    hits=[]
    for (loss,seed),group in g.groupby(["loss","seed"]):
        for k in ["joint","excess","harm","decay"]:
            hits.append([loss,seed,k,group.loc[group[k],"epoch"].min(),group[k].sum(),group[k].iloc[-1]])
    pd.DataFrame(hits,columns=["loss","seed","criterion","first","count","last"]).to_csv(DIR/"thresholds.csv",index=False)
    agg=g.groupby(["loss","epoch"])[fields+["drop","joint","excess","harm","decay"]].mean()
    agg.to_csv(DIR/"training_means.csv")
    print(agg[["h10_cos","h10_ratio","repair_harm","joint"]].round(4).to_string())
    out=[]
    for field in fields:
        panel=d.pivot(index=["episode","seed","epoch"],columns="loss",values=field)[list(NAMES)]
        for name,weights in COEFS.items():
            v=(panel@np.array(weights)).unstack("seed")
            initial=v.xs(8,level="epoch")
            for epoch in EPOCHS:
                x=v.xs(epoch,level="epoch")
                for delta in (False,True):
                    z=x-initial if delta else x
                    out.append([name,field,epoch,delta,*ci(z),*z.mean().tolist()])
    tab=pd.DataFrame(out,columns=["contrast","metric","epoch","change_since_8","mean","lo","hi","min","max","median","s42","s43","s44"])
    tab.to_csv(DIR/"paired_effects.csv",index=False)
    print(tab.query("metric=='repair_harm' and not change_since_8 and epoch==200").round(4).to_string(index=False))
    trajectory_plot(g)

if __name__=="__main__":
    report()
