"""Post hoc matching of the DINO turn angle on the same particle starts."""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from icml27.switch import (CACHE,DEST,ROOT,score,ci,save,load_model_from_checkpoint,
    replay_episode,yaml,environment_from_dict,MLSMPM2D,apply_action_frames,render_rgb,
    _intervene,shapley)
from icml27.account import attribution

def generate(i,spec):
    r=replay_episode(i,dump_seed=3659,episode_length=16,mpm=spec.mpm,hold=8)
    a=r["actions"][0].copy()
    a[2:]=np.array([-a[3],a[2]])*(-1 if i%2 else 1)
    with np.load(CACHE/f"{i}.npz") as f:
        x,actions=f["x"][0].copy(),f["a"][0].copy()
    for j,act in enumerate([a,_intervene(a,"force_reversal")]):
        sim=MLSMPM2D(spec.mpm)
        sim.restore(r["snapshots"][0])
        before=actions[j,0]
        np.testing.assert_allclose(act[:2],before[:2])
        np.testing.assert_allclose(np.linalg.norm(act[2:]),np.linalg.norm(before[2:]),rtol=1e-6)
        actions[j,8:]=act
        for k,u in enumerate(actions[j]):
            apply_action_frames(sim,u,1)
            image=render_rgb(sim.x,sim.v,spec.mpm.img_size,spec.mpm.render_sigma)
            if k<8:
                assert np.array_equal(image,x[j,k+1])
            else:
                x[j,k+1]=image
    return x,actions

def analyze():
    rows=[]
    for family in ["jepa","mse"]:
        data=[]
        for seed in range(42,47):
            old=pd.read_csv(DEST/f"{family}_{seed}.csv.gz")
            new=pd.read_csv(DEST/f"turn_{family}_{seed}.csv.gz")
            g=shapley(pd.concat([old[old.arm=="hold"],new]))
            g=g.sort_values(["arm","state","step"])
            nxt=g.groupby(["arm","state"]).e7.shift(-1).fillna(0)
            assert ((g.e0-nxt).abs()/(1+nxt)).max()<.002
            data.append(g.assign(seed=seed))
        d=pd.concat(data)
        d=d[d.groupby("state").valid.transform("all")].copy()
        d["weighted"]=d.angle*d.power/d.power.mean()
        for metric in ["angle","weighted","center","length","immediate","total","angle_gain"]:
            f=d[d.step==(1 if metric=="total" else 9)]
            q=f.pivot(index=["state","seed"],columns="arm",values=metric)
            v=(q.turn-q.hold).unstack("seed")
            rows.append([family,metric,len(v),q.hold.mean(),q.turn.mean(),*ci(v)])
    table=pd.DataFrame(rows,columns=["family","metric","n","hold","turn","mean","lo","hi","min_seed","max_seed","median_start"])
    table.to_csv(DEST/"turn_estimates.csv",index=False)
    print(table.round(5).to_string(index=False))

def run():
    torch.set_num_threads(1)
    path=ROOT/"turn3659.npz"
    if not path.exists():
        spec=environment_from_dict(yaml.safe_load(Path("configs/environments/mpm_high_excitation.yaml").read_text()))
        x,a=zip(*(generate(i,spec) for i in range(128)))
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,x=x,a=a)
        temp.replace(path)
    with np.load(path) as f:
        x=torch.tensor(f["x"]).float()/255
        a=torch.tensor(f["a"])
    train=torch.tensor(np.load("outputs/physics_mpm_high/actions.npy",mmap_mode="r")[:1440]).reshape(-1,4).float()
    a=(a-train.mean(0))/train.std(0,unbiased=False)
    for seed in range(42,47):
        for family in ["jepa","mse"]:
            dest=DEST/f"turn_{family}_{seed}.csv.gz"
            if dest.exists():
                continue
            model,_=load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/{family}_s{seed}/last.pt"),torch.device("cpu"))
            frames=[score(model,x[i:i+32],a[i:i+32],np.arange(i,i+32)) for i in range(0,128,32)]
            save(pd.concat(frames).assign(arm="turn"),dest)
            print(dest)
    analyze()
if __name__=="__main__":
    run()
