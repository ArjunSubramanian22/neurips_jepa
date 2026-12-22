"""Read-only independent CPU validation at saved epochs, including MPS NaN checks."""
import hashlib
import json
import sys
import time
import torch
import pandas as pd
import numpy as np
from src.train import build_dataloaders,prediction_objective
from icml27.learning import DIR,ROOT,load_model_from_checkpoint

@torch.no_grad()
def validate(m,c,loader):
    t=c.training
    values=[]
    for x,a,y in loader:
        out=m(x,a,y)
        loss,terms=prediction_objective(out.z_hat_tp1,out.z_tp1,loss_type=t.loss_type,
                sim_coeff=t.vicreg_sim_coeff,std_coeff=t.vicreg_std_coeff,cov_coeff=t.vicreg_cov_coeff)
        values.append([len(x),float(loss),float(terms["invariance"])])
    n,loss,inv=np.array(values).T
    assert np.isfinite(loss).all() and np.isfinite(inv).all()
    return dict(n=int(n.sum()),cpu_loss=np.average(loss,weights=n),cpu_inv=np.average(inv,weights=n))

def main(watch=False):
    torch.set_num_threads(1)
    output=DIR/"validation"
    output.mkdir(exist_ok=True)
    loader=None
    while True:
        for f in sorted(DIR.glob("snap_*.csv")):
            dest=output/(f.stem+".json")
            if dest.exists():
                continue
            df=pd.read_csv(f)
            loss,s,ep=df.iloc[0][["loss","seed","epoch"]]
            path=ROOT/f"{loss}_{s}"/("last.pt" if ep==200 else f"epoch{ep}.pt")
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert df.sha256.eq(digest).all()
            ck=torch.load(path,map_location="cpu",weights_only=False)
            assert ck["epoch"]==ep
            assert all(torch.isfinite(x).all() for x in ck["model"].values())
            m,c=load_model_from_checkpoint(path,torch.device("cpu"))
            m.eval()
            assert c.data.split_version=="fresh_pool_v2" and c.training.loss_type==loss
            if loader is None:
                c.training.num_workers=0
                _,loader,dataset=build_dataloaders(c.data,c.training)
                assert tuple(dataset.split_sizes())==(1440,180)
            fields=validate(m,c,loader)
            history=ck["history"]
            assert len(history)==ep and all(np.isfinite(item["train"]["loss"]) for item in history)
            val=history[-1]["validation"]["loss"]
            record=dict(loss=loss,seed=int(s),epoch=int(ep),mps_loss=val if np.isfinite(val) else None,
                        invalid_validation=sum(int(not np.isfinite(i["validation"]["loss"])) for i in history),
                        sha256=digest,**fields)
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(record,allow_nan=False))
            tmp.replace(dest)
            print(f.stem,record,flush=True)
        data=pd.DataFrame([json.loads(p.read_text()) for p in output.glob("*.json")])
        data.to_csv(DIR/"cpu_validation.csv",index=False)
        if len(data)==90 or not watch:
            break
        if time.time()-max(p.stat().st_mtime for p in ROOT.glob("*/metrics.jsonl"))>2700:
            raise RuntimeError("No new training log for 45 minutes")
        time.sleep(120)

if __name__=="__main__":
    main("--watch" in sys.argv)
