"""Snapshot of milestones. Only read immutable checkpoints or atomic log lines."""
from datetime import datetime,timezone
from pathlib import Path
import json
import statistics
import numpy as np
import pandas as pd

OUT=Path("reports/icml27")
ROOT=Path("outputs/icml27")

def run():
    rows={}
    for line in (OUT/"matched.log").read_text().splitlines():
        if ' {"epoch":' not in line:
            continue
        name,payload=line.split(" ",1)
        try:
            row=json.loads(payload)
        except json.JSONDecodeError:
            continue
        rows[name,row["epoch"]]=dict(name=name,epoch=row["epoch"],seconds=row["seconds"],
            train=row["train"]["loss"],validation=row["validation"]["loss"])
    d=pd.DataFrame(rows.values())
    assert np.isfinite(d.train).all()
    outputs=[]
    val=OUT/"learning/validation"
    for seed in (42,43,44):
        for loss in ("vicreg_no_var","vicreg_no_cov","vicreg_inv","vicreg","mse"):
            name=f"{loss}_{seed}"
            f=ROOT/name
            g=d[d.name==name]
            snap=list((OUT/"learning").glob(f"snap_{name}_*.csv"))
            cpu=list(val.glob(f"snap_{name}_*.json"))
            status="completed" if (f/"done").exists() else "incomplete" if f.exists() else "queued"
            outputs.append(dict(name=name,status=status,epochs=len(g),snapshots=len(snap),verified=len(cpu),
                                nonfinite_validation=int(g.validation.isna().sum())))
    table=pd.DataFrame(outputs)
    last20=float(d.tail(20).seconds.median())
    summary=dict(asof=datetime.now(timezone.utc).isoformat(),epochs=len(d),
                 completed=int((table.status=="completed").sum()),latest=d.iloc[-1]["name"],
                 latest_epoch=int(d.iloc[-1].epoch),snapshots=int(table.snapshots.sum()),verified=int(table.verified.sum()),
                 nonfinite_validation=int(table.nonfinite_validation.sum()),seconds_per_epoch=last20,
                 estimated_active_hours_left=(3000-len(d))*last20/3600)
    d.to_csv(OUT/"learning/history.csv",index=False)
    table.to_csv(OUT/"learning/status.csv",index=False)
    (OUT/"learning/status.json").write_text(json.dumps(summary,indent=2))
    print(summary)
    return summary

if __name__=="__main__":
    run()
