"""Independent physical replication on a separate reset bank."""
from icml27.pool import trial,load_model_from_checkpoint,load_protocol,torch,pd,np,BANK,OUT,time,Path

DEST=OUT/"decision"
STATES=range(74000,74128)

def aggregate():
    d=pd.concat([pd.read_csv(DEST/f"{s}.csv") for s in STATES])
    keys=["state","task","train","matched","mode"]
    assert not d.duplicated(keys).any()
    assert d.groupby(["state","task"]).size().eq(90).all()
    rows=[]
    for matched,g in d.groupby("matched"):
        for metric in ["regret","pair_accuracy","cloud_loss","cosine","ratio"]:
            scores=g.pivot(index=["state","task","train"],columns="mode",values=metric)
            effects={k:scores.center-scores[k] for k in ("base","random","reverse")}
            effects.update(dict(radius=(scores.radius-scores.base+scores.center-scores["shape"])*.5,
                                shape=(scores["shape"]-scores.base+scores.center-scores.radius)*.5,
                                raw=scores.base,observed=scores.observed))
            np.testing.assert_allclose(effects["radius"]+effects["shape"],effects["base"],atol=1e-10)
            for key,series in effects.items():
                primary=matched and metric=="regret" and key in ("base","random","reverse")
                mat=series.groupby(["state","train"]).agg(["sum","size"]).unstack()
                n=mat["size"].values[:,0]
                x=mat["sum"].values
                rng=np.random.default_rng(74000)
                vals=[]
                for i in range(20):
                    ids=rng.integers(len(x),size=(1000,len(x)))
                    models=rng.integers(5,size=(1000,5))
                    vals.append(x[ids[:,:,None],models[:,None,:]].mean(2).sum(1)/n[ids].sum(1))
                seeds=x.sum(0)/n.sum()
                tail=.025/3 if primary else .025
                rows.append([matched,metric,key,len(n),n.sum(),seeds.mean(),*np.quantile(np.concatenate(vals),[tail,1-tail]),1-2*tail,*seeds])
    q=pd.DataFrame(rows,columns=["matched","metric","effect","starts","tasks","estimate","lo","hi","level","s42","s43","s44","s45","s46"])
    q.to_csv(DEST/"estimates.csv",index=False)
    print(q.query("matched and metric in ('regret','pair_accuracy','cloud_loss')").round(5).to_string(index=False))
    d.groupby(["train","matched","mode","task"])[["regret","cloud_loss","pair_accuracy","cosine","ratio"]].mean().to_csv(DEST/"by_task.csv")

def run():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    models={s:load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/jepa_s{s}/last.pt"),torch.device("cpu"))[0].eval() for s in range(42,47)}
    for state in STATES:
        dest=DEST/f"{state}.csv"
        if dest.exists():
            continue
        frames=[]
        for task in load_protocol()["tasks"]:
            path=BANK/f"{state}_{task}.npz"
            while not path.exists():
                if time.time()-BANK.stat().st_mtime>300:
                    raise RuntimeError("Stale candidate bank")
                time.sleep(5)
            with np.load(path) as file:
                g=dict(file)
            if str(g["status"])!="ready":
                print("excluded",state,task,g["status"])
                continue
            for seed,m in models.items():
                frames.append(trial(m,g,True).assign(state=state,task=task,train=seed))
        tmp=dest.with_suffix(".tmp")
        pd.concat(frames).to_csv(tmp,index=False)
        tmp.replace(dest)
        print(state,len(frames),flush=True)
    aggregate()

if __name__=="__main__":
    run()
