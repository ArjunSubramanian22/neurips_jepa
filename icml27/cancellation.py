"""New screen: compare center correction, realized target swaps and matched shams."""
from icml27.temporal import new_data, OUT, torch, pd, np, Path, save,load_model_from_checkpoint

def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-10)

@torch.inference_mode()
def evaluate(m,x,a,seed):
    n=len(x)
    def enc(t,target=False):
        return torch.cat([m.encode(q,target=target) for q in x[:,:,t].flatten(0,1).split(32)]).reshape(n,2,-1)
    def advance(z,left,right):
        for t in range(left,right):
            z=m.predictor(z.reshape(-1,z.size(-1)),a[:,:,t].expand(*z.shape[:-1],4).reshape(-1,4)).reshape_as(z)
        return z
    true=enc(5)
    ema=enc(5,True)
    goal=enc(10)
    goal_ema=enc(10,True)
    result=[]
    for policy,z in [("local",advance(enc(4),4,5)),("open",advance(enc(0),0,5))]:
        delta=(true-z).mean(1,keepdim=True)
        size=delta.norm(dim=-1,keepdim=True)
        axis=unit(z.mean(1,keepdim=True))
        radial=axis*(axis*delta).sum(-1,keepdim=True)
        random=torch.randn(delta.shape,generator=torch.Generator().manual_seed(2027+seed))
        mods=dict(base=z,center=z+delta,ema_center=z+(ema-z).mean(1,keepdim=True),
            half=z+.5*delta,reverse=z-delta,
            radial=z+radial,tangent=z+(delta-radial),random=z+unit(random)*size,
            donor=z+unit(delta.roll(n//2,0))*size,
            observed=true)
        rolled=advance(torch.stack(list(mods.values())),5,10)
        for ref,target in [("online",goal),("ema",goal_ema)]:
            d=target[:,1]-target[:,0]
            y=rolled[:,:,1]-rolled[:,:,0]
            error=y-d
            move=y-y[0:1]
            scale=d.square().sum(-1)
            for j,key in enumerate(mods):
                frame=pd.DataFrame(dict(
                    state=np.arange(n),response_error=error[j].square().sum(-1)/scale,
                    ratio=y[j].norm(dim=1)/scale.sqrt(),cos=(unit(y[j])*unit(d)).sum(1),
                    signed=2*(error[0]*move[j]).sum(-1)/scale,
                    energy=move[j].square().sum(-1)/scale,
                    step5_size=size.flatten(),radial_fraction=(radial.norm(dim=-1,keepdim=True)/size).flatten()**2,
                    donor_cos=(unit(delta)*unit(delta.roll(n//2,0))).sum(-1).flatten()))
                result.append(frame.assign(policy=policy,reference=ref,mode=key))
    return pd.concat(result)

if __name__=="__main__":
    torch.set_num_threads(1)
    folder=OUT/"cancellation"
    folder.mkdir(exist_ok=True)
    x,a=new_data()
    for seed in range(42,47):
        for fam in ("jepa","mse"):
            path=folder/f"{fam}_{seed}.csv.gz"
            if path.exists():
                continue
            m,_=load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/{fam}_s{seed}/last.pt"),torch.device("cpu"))
            df=evaluate(m,x,a,seed)
            save(df,path)
            print(path,df.query("reference=='online' and policy=='local'").groupby("mode").response_error.mean().round(3).to_dict())
