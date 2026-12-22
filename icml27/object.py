"""Finite visual object attribution on new aligned and perpendicular PushT pairs."""
import numpy as np
import pandas as pd
import torch
from icml27.dino import setup,OUT

def attribution(z,forecast):
    # layout (pusher, block)
    p=(z[1]-z[0]).mean(0)
    b=(z[:,1]-z[:,0]).mean(0)
    d=z[1,1]-z[0,0]
    r=b-p*(p@b)/(p@p).clamp_min(1e-12)
    y=forecast[1]-forecast[0]
    assert torch.allclose(p+b,d,atol=1e-5)
    def divide(a,b):
        return float(a/b) if b>1e-8 else np.nan
    return dict(p_share=divide(p@p,d@d),residual=divide(r@r,d@d),
                p_gain=divide(y@p,d@p),b_gain=divide(y@r,r@r),
                closure=float((p+b-d).abs().max()))

def sample(env,seed,aligned):
    frames=[]
    for i in range(2):
        env.seed(seed)
        first,_=env.reset()
        for _ in range(5):
            ctx,_,_,info=env.step(np.zeros(2))
        s=info["state"]
        if not i:
            v=s[2:4]-s[:2]
            dist=np.linalg.norm(v)
            a=.2*v.astype(float)/dist
            if not aligned:
                a=np.array([-a[1],a[0]])
            agent0=tuple(env.agent.position)
            first0=first
            ctx0=ctx
        else:
            assert np.array_equal(ctx["visual"],ctx0["visual"])
            assert tuple(env.agent.position)==agent0
        for j in range(15):
            x,_,_,info=env.step(a*(-1)**i)
            if j==4:
                frames.append(x["visual"])
        if i==0:
            pos0=tuple(env.agent.position)
            block0=tuple(env.block.position)
            angle0=env.block.angle
            z00=x["visual"]
        else:
            z11=x["visual"]
            pos1=tuple(env.agent.position)
            shift=np.linalg.norm(np.subtract(env.block.position,block0))
            def render():
                env.space.reindex_shapes_for_body(env.agent)
                env.space.reindex_shapes_for_body(env.block)
                return env.render("rgb_array")
            assert np.array_equal(z11,render())
            env.agent.position=pos0
            z01=render()
            # Replay instead of teleporting the block. Reconstructing the rotated
            # body's center of mass can change rasterization at pixel boundaries.
            env.seed(seed)
            env.reset()
            for cmd in [np.zeros(2)]*5+[a]*15:
                env.step(cmd)
            assert np.array_equal(z00,render())
            env.agent.position=pos1
            z10=render()
    images=[first0["visual"],ctx0["visual"],*frames,z00,z01,z10,z11]
    return np.stack(images),np.stack([first0["proprio"],ctx0["proprio"]]),np.stack([a,-a]),dist,shift

@torch.inference_mode()
def trial(env,enc,pred,act,prop,seed,aligned):
    frames,p,u,dist,shift=sample(env,seed,aligned)
    pixels=torch.tensor(frames).permute(0,3,1,2).float()/127.5-1
    z=enc.forward_features(pixels)["x_norm_patchtokens"]
    pp=prop((torch.tensor(p).float()-torch.tensor([236.615494,264.567413,-2.93032,2.543079]))/
            torch.tensor([101.120201,87.0112,74.845558,74.140091]))
    obs=torch.cat([z[:2],pp[:,None].expand(-1,256,-1)],-1)
    def inputs(cur,a):
        v=act(((a-torch.tensor([-.0087,.0068]))/torch.tensor([.2019,.2002])).repeat(1,5))
        return torch.cat([cur.expand(2,-1,-1),v[:,None].expand(-1,256,-1)],-1)
    a=torch.tensor(u).float()
    prev=inputs(obs[0],a*0)
    cur=obs[1]
    stats=dict(seed=seed,aligned=aligned,distance=dist,shift=shift)
    for h in (1,2,3):
        q=inputs(cur,a)
        cur=pred(torch.cat([prev,q],1))[:,-256:,:404]
        prev=q
        if h!=2:
            goal=z[2:4] if h==1 else z[[4,7]]
            d=(goal[1]-goal[0]).flatten().double()
            y=(cur[1,:,:384]-cur[0,:,:384]).flatten().double()
            stats[f"cos{h}"]=float(torch.nn.functional.cosine_similarity(y,d,dim=0)) if d.norm()>1e-8 and y.norm()>1e-8 else np.nan
            stats[f"ratio{h}"]=float(y.norm()/d.norm()) if d.norm()>1e-8 else np.nan
            stats[f"nve{h}"]=float((y-d).square().sum()/(d@d)) if d.norm()>1e-8 else np.nan
    stats.update(attribution(z[4:].reshape(2,2,-1).double(),cur[:,:,:384].flatten(1).double()))
    return stats

def main():
    enc,pred,act,prop,env=setup()
    torch.set_num_threads(2)
    folder=OUT/"object"
    folder.mkdir(exist_ok=True)
    for seed in range(56000,56128):
        path=folder/f"{seed}.csv"
        if path.exists():
            continue
        d=pd.DataFrame([trial(env,enc,pred,act,prop,seed,b) for b in (True,False)])
        temp=path.with_suffix(".tmp")
        d.to_csv(temp,index=False)
        temp.replace(path)
        print(seed,d.nve3.tolist(),flush=True)
if __name__=="__main__":
    main()
