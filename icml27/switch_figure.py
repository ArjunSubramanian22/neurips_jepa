"""Show the full temporal contrast between a held command and three switch schedules."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from icml27.continuation_figures import OUT,save,TEAL,RUST,NAVY

def plot():
    fig,axes=plt.subplots(1,2,figsize=(7.5,2.65),layout="constrained")
    for ax,k,name in zip(axes,["jepa","mse"],["A   Particle VICReg","B   Particle MSE"]):
        frame=pd.read_csv(OUT/f"switch/{k}_profile.csv")
        q=frame.pivot(index=["step","seed"],columns="arm",values="angle")
        ax.axhline(0,color="#a6b2bf",lw=.8)
        for t,color,marker in [(5,TEAL,"o"),(7,NAVY,"s"),(9,RUST,"^")]:
            v=(q[f"swap{t}"]-q.hold).unstack("seed")
            a=v.mean(1)
            ax.plot(a.index,a,label=f"Switch at {t}",color=color,marker=marker,ms=3,lw=1.3)
            ax.fill_between(a.index,v.min(1),v.max(1),color=color,alpha=.10,lw=0)
            ax.scatter(t,a.loc[t],s=60,facecolor="none",edgecolor=color,linewidth=1)
        ax.set(title=name,xlabel="Step of error insertion",xticks=range(1,11))
    axes[0].set_ylabel("Change in directional contribution")
    axes[0].legend(loc="upper left",fontsize=7)
    save(fig,"switch_effects")
if __name__=="__main__":
    plot()
