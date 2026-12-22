"""Figures read the checked study tables, independent of training."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from icml27.visual import OUT

NAVY="#273e5d"
TEAL="#10756f"
RUST="#bd4924"
GOLD="#ae790d"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":8,
                     "axes.titleweight":"bold","axes.titlesize":9,"axes.labelsize":8,
                     "legend.frameon":False,"axes.labelcolor":NAVY,"text.color":NAVY,
                     "axes.edgecolor":"#99a5b3","xtick.color":NAVY,"ytick.color":NAVY,"pdf.fonttype":42})

def save(fig,file):
    for kind in ["pdf","png"]:
        fig.savefig(OUT/f"{file}.{kind}",dpi=250,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)

def stages():
    fig,axes=plt.subplots(1,3,figsize=(8.4,2.8),width_ratios=(1.3,1,1.1),layout="constrained")
    q=pd.read_csv(OUT/"stage_profile.csv")
    a,b,c=axes
    for ax,k,title in [(a,"jepa","A   Particle VICReg"),(b,"mse","B   Particle MSE")]:
        d=q[q.family==k].groupby("step").mean(numeric_only=True)
        ax.axhline(0,color="0.5",linewidth=.7)
        for col,label,color,mark in [("center","Center",RUST,"o"),("angle","Direction",TEAL,"^"),("length","Length",GOLD,"s")]:
            ax.plot(d.index,d[col],marker=mark,ms=3,lw=1.4,color=color,label=label)
        ax.set(title=title,xlabel="Step of error insertion",xticks=[1,3,5,7,9,10])
    a.set_ylabel("Signed contribution to H10 error")
    a.legend(loc="lower right",fontsize=7,handlelength=1)
    g=pd.read_csv(OUT/"sign_jepa_effects.csv")
    names=["center","half","donor","random","observed","reverse"]
    z=g[(g.metric=="harm")&(g.policy=="local")&(g.ref=="online")].set_index("mode").loc[names]
    c.axvline(0,color="0.5",lw=.65)
    for i,(_,r) in enumerate(z.iterrows()):
        c.errorbar(r["mean"],i,xerr=[[r["mean"]-r.low],[r.high-r["mean"]]],fmt="o",ms=4,
                   color=RUST if r.low>0 else TEAL if r.high<0 else NAVY,capsize=2)
    c.set(yticks=range(6),yticklabels=["Center","Half shift","Donor","Random","Full state","Reverse"],
          xlabel="Change in H10 error",title="C   Fresh VICReg test",ylim=(5.7,-.7),xlim=(-.36,.44))
    save(fig,"propagation")

def generalization():
    fig,(a,b,c)=plt.subplots(1,3,figsize=(8.5,2.65),width_ratios=[1,1.03,1.32],layout="constrained")
    d=pd.read_csv(OUT/"object_test.csv")
    v=d.pivot(index="seed",columns="aligned",values="nve3")
    m=d[d.aligned].set_index("seed").loc[v.index,"shift"]>1
    a.plot([0,1.35],[0,1.35],color="0.6",ls="--",lw=.7)
    for mask,color,label in [(~m,NAVY,"Little motion"),(m,RUST,"Block moves")]:
        a.scatter(v.loc[mask,False],v.loc[mask,True],s=10,c=color,label=label,alpha=.7,edgecolor="none")
    a.set(title="A   DINO-WM",xlabel="Orthogonal error",ylabel="Aligned error",xlim=(0,1.35),ylim=(0,1.35))
    a.legend(loc="upper right",fontsize=7,handlelength=1)
    q=d[d.aligned&(d["shift"]>1)&(d.residual>=.01)]
    b.plot([0,1],q[["p_gain","b_gain"]].values.T,color=TEAL,lw=.7,alpha=.25)
    b.plot([0,1],q[["p_gain","b_gain"]].mean(),color=NAVY,lw=2,marker="o")
    b.axhline(1,color="0.6",lw=.65,ls="--")
    b.set(title="B   Visual recovery",xticks=[0,1],xticklabels=["Pusher","Block residual"],xlim=(-.36,1.36),ylabel="Predicted / true projection")
    q=pd.read_csv(OUT/"timing/estimates.csv")
    q=q[(q["mode"]=="nonlinear")&(q.prefix=="open")&(q.policy=="budget")]
    c.axvline(0,color="0.5",lw=.7)
    for i,(env,color,name,mark) in enumerate([("push",RUST,"Push-T","o"),("pend_clean",TEAL,"Pendulum","^")]):
        z=q[q.env==env].set_index("reference").loc[["probe","simple","direct"]]
        c.errorbar(z["mean"],np.arange(3)+(i-.5)*.26,xerr=[z["mean"]-z.lo,z.hi-z["mean"]],fmt=mark,
                   color=color,capsize=2,label=name,ms=4)
    c.set(yticks=[0,1,2],yticklabels=["Midpoint","Local sweep","Open sweep"],title="C   Timing on fresh starts",
          ylim=(3.2,-.45),xlabel="Gain from signed allocation")
    c.legend(loc="lower left",ncol=2,fontsize=7,columnspacing=.5,handlelength=1)
    save(fig,"transfer_test")

if __name__=="__main__":
    stages()
    generalization()
