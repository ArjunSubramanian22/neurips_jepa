"""Frozen released predictor. Compare holding versus turning commands in block two."""
import numpy as np
import pandas as pd
import torch
from icml27.dino import setup, OUT
from icml27.temporal import record,variants,save
from icml27.account import shapley,ci
from icml27.visual import metrics

FOLDER=OUT/"dino_switch"

def sample(env,seed):
    u=np.random.default_rng(seed+89000).normal(size=2)
    u=.2*u/np.linalg.norm(u)
    rotated=np.array([-u[1],u[0]])*(-1 if seed%2 else 1)
    result=[]
    for alt in (u,rotated):
        actions=np.array([np.zeros(2),u,alt,alt])
        commands=np.stack([actions,-actions],axis=1)
        frames,states,props=[],[],[]
        for i in (0,1):
            env.seed(seed)
            x,y=env.reset()
            branch=[(x,y)]
            for a in commands[:,i]:
                for _ in range(5):
                    x,_,_,info=env.step(a)
                branch.append((x,info["state"]))
            frames.append([x["visual"] for x,y in branch])
            props.append([x["proprio"] for x,y in branch])
            states.append([y for x,y in branch])
        result.append((np.array(frames),np.array(states),np.array(props),commands))
    for a,b in zip(result[0][:3],result[1][:3]):
        assert np.array_equal(a[:,:3],b[:,:3]) and np.array_equal(a[0,:2],a[1,:2])
    return result

@torch.inference_mode()
def run():
    enc,pred,act,prop,env=setup()
    torch.set_num_threads(2)
    FOLDER.mkdir(exist_ok=True)
    for seed in range(58000,58128):
        path=FOLDER/f"{seed}.csv.gz"
        if path.exists():
            continue
        frames=[]
        for turn,(images,states,p,u) in enumerate(sample(env,seed)):
            frames.append(evaluate(seed,enc,pred,act,prop,images,states,p,u).assign(turn=turn))
        df=pd.concat(frames)
        save(df,path)
        print(seed,df.valid.sum(),flush=True)
    analyze()

def evaluate(seed,enc,pred,act,prop,images,states,p,u):
    pix=torch.tensor(images).permute(0,1,4,2,3).float()/127.5-1
    z=enc.forward_features(pix.flatten(0,1))["x_norm_patchtokens"].reshape(2,5,256,384)
    pp=prop((torch.tensor(p).float()-torch.tensor([236.615494,264.567413,-2.93032,2.543079]))/
            torch.tensor([101.120201,87.0112,74.845558,74.140091]))
    truth=torch.cat([z,pp.unsqueeze(2).expand(-1,-1,256,-1)],-1)
    def inp(o,a):
        v=act(((a-torch.tensor([-.0087,.0068]))/torch.tensor([.2019,.2002])).repeat(1,5))
        return torch.cat([o,v[:,None].expand(-1,256,-1).repeat(len(o)//2,1,1)],-1)
    def step(l,r):
        data=torch.cat([l,r],1)
        return torch.cat([pred(b)[:,-256:,:404] for b in data.split(4)])
    a=torch.tensor(u).float()
    rows=[]
    for t in (1,2,3):
        prev=inp(truth[:,t-1],a[t-1])
        current=inp(truth[:,t],a[t])
        predicted=step(prev,current)
        v,valid,flip=variants(truth[:,t+1].reshape(1,2,-1),predicted.reshape(1,2,-1))
        state=v.reshape(-1,256,404)
        prev=current.repeat(len(v),1,1)
        for h in range(t,4):
            if h>t:
                current=inp(state,a[h])
                state=step(prev,current)
                prev=current
            row=record([seed],t,h,state[:,:,:384].reshape(len(v),1,2,-1),
                       z[:,h+1].reshape(1,2,-1),valid,flip)
            row["block_motion"]=np.linalg.norm(states[0,h+1,2:4]-states[1,h+1,2:4])
            row["motion_at_t"]=np.linalg.norm(states[0,t+1,2:4]-states[1,t+1,2:4])
            stats=metrics(state[:,:,:384].reshape(len(v),1,2,-1)[7],z[:,h+1].reshape(1,2,-1))
            for k in ("cos","ratio","target_norm"):
                row[k]=stats[k].item()
            rows.append(row)
    return pd.concat(rows)

def analyze():
    data=pd.concat([pd.read_csv(FOLDER/f"{s}.csv.gz") for s in range(58000,58128)])
    q=data[data.groupby("state").valid.transform("all")]
    d=shapley(q[q.h==3].sort_values(["state","turn","step"]))
    following=d.groupby(["state","turn"]).e7.shift(-1).fillna(0)
    assert ((d.e0-following).abs()/(1+following)).max()<.002
    d["power"]=d.target_norm**2
    d["weighted"]=d.angle*d.power/d.power.mean()
    d["weighted_loss"]=d.e7*d.power/d.power.mean()
    d["immediate"]=q[q.step==q.h].set_index(["state","turn","step"]).e7.reindex(pd.MultiIndex.from_frame(d[["state","turn","step"]])).values
    rows=[]
    for t,g in d.groupby("step"):
        for k in ["angle","weighted","weighted_loss","center","length","cos","ratio","power","e7","immediate","block_motion","angle_gain","center_gain"]:
            v=g.pivot(index="state",columns="turn",values=k).dropna()
            rows.append([t,k,len(v),v[0].mean(),v[1].mean(),*ci((v[1]-v[0]).values[:,None])[:3]])
    results=pd.DataFrame(rows,columns=["step","metric","n","hold","turn","effect","lo","hi"])
    results.to_csv(FOLDER/"differences.csv",index=False)
    print(results.round(5).to_string(index=False))

if __name__=="__main__":
    run()
