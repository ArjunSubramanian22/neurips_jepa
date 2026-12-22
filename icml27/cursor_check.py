"""Check IDE snapshot against the earlier audit and score a fixed spatial comparator."""
from pathlib import Path
import hashlib
import subprocess
import pandas as pd
import numpy as np
from icml27.account import ci,OUT
from icml27.contact_advection import score,credit

BASE=OUT/"parallel_pairs_20261221"

def provenance():
    inventory=pd.read_csv(OUT/"inventory.csv").set_index("path")
    keys=["src","scripts","configs","experiments","tests","reports"]
    paths=subprocess.check_output(["git","diff","--no-renames","--name-only","fe31120","7046fcc","--",*keys]).decode().splitlines()
    result=[]
    for p in paths:
        if p.startswith("reports/icml27/"):
            continue
        old=inventory.loc[p,"sha256"] if p in inventory.index else None
        current=hashlib.sha256(Path(p).read_bytes()).hexdigest()
        result.append([p,old,current,current==old])
    table=pd.DataFrame(result,columns=["path","prior","local","unchanged"])
    table.to_csv(OUT/"cursor_provenance.csv",index=False)
    print("matched",table.unchanged.sum(),"of",len(table),"unmatched",table.loc[~table.unchanged,"path"].tolist())

def contacts():
    results=[]
    paired=[]
    for dump,n in [(20261222,60),(20261224,120)]:
        cache=BASE/f"contact_reversal_main/cache_{dump}_n{n}.npz"
        with np.load(cache) as data:
            x,a,ids,gaps=[data[k] for k in ("frames","suffix","episode","physical_gap")]
        np.testing.assert_array_equal(ids,np.arange(n))
        np.testing.assert_array_equal(a[:,0,:,2:],a[:,1,:,2:])
        np.testing.assert_array_equal(a[:,0,:,:2],a[:,1,::-1,:2])
        for family in ["jepa","mse"]:
            draws=[]
            for s in range(42,47):
                q=pd.read_csv(BASE/f"match_contact_reversal/{dump}_{family}_s{s}.csv")
                np.testing.assert_allclose(q[q.kind=="error"].sort_values("episode").physical_gap,gaps)
                m=q.groupby(["episode","kind"]).match_credit.mean().unstack()
                assert len(m)==n and m.force_centroid.eq(.5).all()
                draws.append(m.assign(seed=s).reset_index())
            all_rows=pd.concat(draws)
            for initial in (False,True):
                f=x.copy()
                if initial:
                    f[:,1]=x[:,0]
                # Report the existing default and both sensitivity points. Never select radius.
                for r in (.10,.05,.20):
                    c=credit(score(f,a,r))
                    for key in ("error","true"):
                        mat=all_rows.pivot(index="episode",columns="seed",values=key).values
                        diff=mat-c[:,None]
                        results.append([dump,n,family,key,"initial" if initial else "five",r,c.mean(),(c==.5).sum(),mat.mean(),*ci(diff)])
                        if not initial and r==.1:
                            paired.append(pd.DataFrame({"dump":dump,"episode":ids,"family":family,"kind":key,
                                "baseline":c,"model_mean":mat.mean(1),"gap":gaps}))
    table=pd.DataFrame(results,columns=["dump","n","family","kind","frame","radius","baseline","ties","model","delta","lo","hi","min_seed","max_seed","median_episode"])
    pd.concat(paired).to_csv(OUT/"cursor_contact_pairs.csv",index=False)
    table.to_csv(OUT/"cursor_contact.csv",index=False)
    print(table.query("radius==0.1").round(5).to_string(index=False))

if __name__=="__main__":
    provenance()
    contacts()
