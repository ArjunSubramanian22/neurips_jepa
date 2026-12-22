"""Shift the first changed command while holding both values fixed within start."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import pandas as pd
import numpy as np
from icml27.temporal import (ROOT,OUT,yaml,replay_episode,environment_from_dict,_intervene,
    MLSMPM2D,apply_action_frames,render_rgb,variants,record,save,load_model_from_checkpoint)
from icml27.account import shapley,ci

ARMS=["hold","swap5","swap7","swap9","force7","point7"]
CACHE=ROOT/"switch"
DEST=OUT/"switch"

def commands(a,b,arm):
    seq=np.tile(a,(10,1))
    if arm!="hold":
        k=int(arm[-1])-1
        if not arm.startswith("force"):
            seq[k:,:2]=b[:2]
        if not arm.startswith("point"):
            seq[k:,2:]=b[2:]
    return np.stack([seq,np.stack([_intervene(v,"force_reversal") for v in seq])])

def collect(i):
    path=CACHE/f"{i}.npz"
    if path.exists():
        return
    spec=environment_from_dict(yaml.safe_load(Path("configs/environments/mpm_high_excitation.yaml").read_text()))
    r=replay_episode(i,dump_seed=3659,episode_length=16,mpm=spec.mpm,hold=8)
    acts,frames=[],[]
    for arm in ARMS:
        pair=commands(r["actions"][0],r["actions"][8],arm)
        imgs=[]
        for seq in pair:
            sim=MLSMPM2D(spec.mpm)
            sim.restore(r["snapshots"][0])
            img=[r["frames"][0]]
            for a in seq:
                apply_action_frames(sim,a,1)
                img.append(render_rgb(sim.x,sim.v,spec.mpm.img_size,spec.mpm.render_sigma))
            imgs.append(img)
        imgs=np.array(imgs)
        if arm=="swap9":
            assert np.array_equal(imgs[0],r["frames"][:11])
        if arm!="hold":
            k=int(arm[-1])
            assert np.array_equal(imgs[:,:k],frames[0][:,:k])
        frames.append(imgs)
        acts.append(pair)
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,x=frames,a=acts)
    temp.replace(path)
    if i%8==7:
        print("generated",i+1,flush=True)

@torch.inference_mode()
def score(m,x,a,ids):
    z=torch.cat([m.encode(batch) for batch in x.flatten(0,2).split(48)]).reshape(len(x),2,11,-1)
    target=z[:,:,10]
    power=(target[:,1]-target[:,0]).square().sum(-1)
    eligible=((z[:,1,1:]-z[:,0,1:]).norm(dim=-1)>1e-8).all(1)
    rows=[]
    for t in range(1,11):
        pred=m.predictor(z[:,:,t-1].flatten(0,1),a[:,:,t-1].flatten(0,1)).reshape_as(target)
        state,ok,flip=variants(z[:,:,t],pred)
        current=record(ids,t,t,state,z[:,:,t],ok,flip)
        for h in range(t,10):
            act=a[:,:,h].repeat(len(state),1,1,1).reshape(-1,4)
            state=m.predictor(state.flatten(0,2),act).reshape_as(state)
        y=record(ids,t,10,state,target,eligible&ok,flip)
        y["immediate"]=current.e7
        y["power"]=power.numpy()
        rows.append(y)
    return pd.concat(rows)

def analyze():
    all_effects=[]
    for family in ["jepa","mse"]:
        d=pd.concat([pd.read_csv(DEST/f"{family}_{s}.csv.gz").assign(seed=s) for s in range(42,47)])
        assert len(d)==128*5*6*10
        d=shapley(d[d.groupby("state").valid.transform("all")])
        new=d.sort_values(["arm","seed","state","step"])
        nxt=new.groupby(["arm","seed","state"]).e7.shift(-1).fillna(0)
        assert ((new.e0-nxt).abs()/(1+nxt)).max()<.002
        for k in ["angle","center","length","angle_gain","total"]:
            d[k+"_weighted"]=d[k]*d.power/d.power.mean()
        d.groupby(["arm","step","seed"]).mean(numeric_only=True).to_csv(DEST/f"{family}_profile.csv")
        keys=["state","seed"]
        f=d.set_index(keys+["step","arm"])
        rows=[]
        def effect(name,metric,x):
            v=x.unstack("seed")
            main=metric=="angle" and name=="pooled"
            rows.append([family,name,metric,len(v),*ci(v,.025 if main else .05),*v.mean().values])
        for metric in ["angle","center","length","angle_gain","immediate","angle_weighted","total",
                       "center_weighted","length_weighted","angle_gain_weighted","total_weighted"]:
            pooled=[]
            local=[]
            table=f[metric].unstack("arm")
            for t in [5,7,9]:
                diff=table[f"swap{t}"]-table.hold
                y=diff.xs(t if not metric.startswith("total") else 1,level="step")
                effect(f"swap{t}",metric,y)
                pooled.append(y)
                if not metric.startswith("total"):
                    neighbors=sum(diff.xs(i,level="step") for i in [t-1,t+1])*.5
                    local.append(y-neighbors)
                    effect(f"peak{t}",metric,local[-1])
            effect("pooled",metric,sum(pooled)/3)
            if local:
                effect("peak",metric,sum(local)/3)
            q=table.xs(7 if not metric.startswith("total") else 1,level="step")
            effect("force7",metric,(q.force7-q.hold+q.swap7-q.point7)*.5)
            effect("point7",metric,(q.point7-q.hold+q.swap7-q.force7)*.5)
            effect("interaction7",metric,q.swap7-q.force7-q.point7+q.hold)
        all_effects.extend(rows)
    stats=pd.DataFrame(all_effects,columns=["family","comparison","metric","starts","mean","lo","hi",
                                            "min","max","median","s42","s43","s44","s45","s46"])
    stats.to_csv(DEST/"estimates.csv",index=False)
    print(stats.query("metric=='angle' or comparison=='pooled'").iloc[:,:7].round(5).to_string(index=False))

def main():
    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as executor:
        list(executor.map(collect,range(128)))
    train=torch.tensor(np.load("outputs/physics_mpm_high/actions.npy",mmap_mode="r")[:1440]).reshape(-1,4).float()
    data=[]
    for i in range(128):
        with np.load(CACHE/f"{i}.npz") as f:
            data.append((f["x"],f["a"]))
    for s in range(42,47):
        for family in ("jepa","mse"):
            path=DEST/f"{family}_{s}.csv.gz"
            if path.exists():
                continue
            m,_=load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/{family}_s{s}/last.pt"),torch.device("cpu"))
            frames=[]
            for index,arm in enumerate(ARMS):
                x=torch.tensor(np.stack([v[index] for v,a in data])).float()/255
                a=(torch.tensor(np.stack([a[index] for v,a in data]))-train.mean(0))/train.std(0,unbiased=False)
                for i in range(0,128,32):
                    frames.append(score(m,x[i:i+32],a[i:i+32],np.arange(i,i+32)).assign(arm=arm))
            save(pd.concat(frames),path)
            print("scored",path,flush=True)
    analyze()

if __name__=="__main__":
    main()
