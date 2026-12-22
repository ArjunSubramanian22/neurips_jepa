"""Exact finite interventions on paired states. Bits 1/2/4 insert center/length/direction errors."""
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from icml27.mechanism import (environment_from_dict, replay_episode, _intervene, MLSMPM2D,
    apply_action_frames, render_rgb, yaml, load_model_from_checkpoint, ROOT, OUT)

def components(pair):
    center=pair.mean(1)
    chord=(pair[:,1]-pair[:,0])/2
    length=chord.norm(dim=-1,keepdim=True)
    return center,length,chord/length.clamp_min(1e-12)

def variants(true,pred):
    m,r,u=components(true)
    n,s,v=components(pred)
    def make(c,a,b):
        return torch.stack([c-a*b,c+a*b],1)
    variants=[make(n if k&1 else m,s if k&2 else r,v if k&4 else u) for k in range(8)]
    variants[0]=true
    variants[7]=pred
    variants += [make(2*n-m,s,v),make(n,2*s-r,v),make(n,s,2*(u*v).sum(1,keepdim=True)*v-u)]
    return torch.stack(variants), ((r>1e-8)&(s>1e-8)).flatten(), (2*s<r).flatten()

def measure(outputs,goal):
    # interventions x starts x branches x dimensions
    d=outputs[:,:,1]-outputs[:,:,0]
    target=goal[:,1]-goal[:,0]
    scale=target.square().sum(1)
    return ((d-target).square().sum(-1)/scale.clamp_min(1e-16)).T,scale>1e-16

def record(ids,step,h,outputs,goal,valid,flip):
    errors,visible=measure(outputs,goal)
    df=pd.DataFrame(errors.cpu().numpy(),columns=[f"e{k}" for k in range(11)])
    df["step"]=step
    df["h"]=h
    df["state"]=ids
    df["valid"]=(valid&visible).cpu().numpy()
    df["radial_cross"]=flip.cpu().numpy()
    return df

def new_data(dump=3141,n=192):
    assert (dump,n) in ((3141,192),(3182,128),(9713,128))
    path=ROOT/f"temporal{dump}.npz"
    if not path.exists():
        spec=environment_from_dict(yaml.safe_load(Path("configs/environments/mpm_high_excitation.yaml").read_text()))
        frames,actions=[],[]
        for i in range(n):
            r=replay_episode(i,dump_seed=dump,episode_length=16,mpm=spec.mpm,hold=8)
            a=r["actions"][:10].astype(np.float32)
            b=np.stack([_intervene(f,"force_reversal") for f in a])
            sim=MLSMPM2D(spec.mpm)
            sim.restore(r["snapshots"][0])
            other=[r["frames"][0]]
            for act in b:
                apply_action_frames(sim,act,1)
                other.append(render_rgb(sim.x,sim.v,spec.mpm.img_size,spec.mpm.render_sigma))
            frames.append([r["frames"][:11],np.stack(other)])
            actions.append([a,b])
            if (i+1)%32==0:
                print("generated",i+1)
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,x=frames,a=actions)
        tmp.replace(path)
    data=np.load(path)
    train=torch.tensor(np.load("outputs/physics_mpm_high/actions.npy",mmap_mode="r")[:1440]).reshape(-1,4).float()
    a=(torch.tensor(data["a"]).float()-train.mean(0))/train.std(0,unbiased=False)
    return torch.tensor(data["x"]).float()/255,a

@torch.inference_mode()
def score(m,x,a,ids,steps=None):
    n=len(x)
    z=torch.cat([m.encode(b,target=False) for b in x.flatten(0,2).split(48)]).reshape(n,2,11,-1)
    rows=[]
    for t in steps or range(1,11):
        pred=m.predictor(z[:,:,t-1].flatten(0,1),a[:,:,t-1].flatten(0,1)).reshape(n,2,-1)
        state,valid,flip=variants(z[:,:,t],pred)
        for h in range(t,11):
            if h>t:
                act=a[:,:,h-1].repeat(11,1,1,1).reshape(-1,4)
                state=m.predictor(state.flatten(0,2),act).reshape_as(state)
            rows.append(record(ids,t,h,state,z[:,:,h],valid,flip))
    return pd.concat(rows,ignore_index=True)

def save(frame,path):
    tmp=path.with_suffix(".tmp")
    frame.to_csv(tmp,index=False,compression="gzip")
    tmp.replace(path)

def main():
    torch.set_num_threads(2)
    directory=OUT/"temporal"
    directory.mkdir(exist_ok=True)
    x,a=new_data()
    for seed in range(42,47):
        for fam in ("jepa","mse"):
            path=directory/f"{fam}_{seed}.csv.gz"
            if path.exists():
                continue
            m,_=load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/{fam}_s{seed}/last.pt"),torch.device("cpu"))
            df=pd.concat([score(m,x[i:i+32],a[i:i+32],np.arange(i,i+32)) for i in range(0,len(x),32)])
            assert np.isfinite(df.filter(regex="^e[0-9]+$")).all().all()
            save(df,path)
            print(path,len(df),df.valid.mean())
if __name__=="__main__":
    main()
