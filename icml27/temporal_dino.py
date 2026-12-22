"""Teacher reset of entire history up to the intervention. Visual endpoint scores only."""
import numpy as np
import pandas as pd
import torch
from icml27.dino import setup,pair,OUT
from icml27.temporal import record,variants,save

@torch.inference_mode()
def main():
    enc,pred,act,prop,env=setup()
    torch.set_num_threads(3)
    folder=OUT/"temporal_dino"
    folder.mkdir(exist_ok=True)
    for seed in range(54000,54128):
        path=folder/f"{seed}.csv.gz"
        if path.exists():
            continue
        images,states,p,u=pair(env,seed,.2)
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
            prev=inp(truth[:,t-1],a*0 if t==1 else a)
            current=inp(truth[:,t],a)
            predicted=step(prev,current)
            v,valid,flip=variants(truth[:,t+1].reshape(1,2,-1),predicted.reshape(1,2,-1))
            state=v.reshape(-1,256,404)
            prev=current.repeat(len(v),1,1)
            for h in range(t,4):
                if h>t:
                    current=inp(state,a)
                    state=step(prev,current)
                    prev=current
                row=record([seed],t,h,state[:,:,:384].reshape(len(v),1,2,-1),
                           z[:,h+1].reshape(1,2,-1),valid,flip)
                row["block_motion"]=np.linalg.norm(states[0,h+1,2:4]-states[1,h+1,2:4])
                row["motion_at_t"]=np.linalg.norm(states[0,t+1,2:4]-states[1,t+1,2:4])
                rows.append(row)
        df=pd.concat(rows)
        save(df,path)
        print(seed,df.valid.sum(),df.e7.max(),flush=True)
if __name__=="__main__":
    main()
