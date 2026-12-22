"""Log training status and synthesize complete validation results once available."""
import time
from icml27.progress import run,OUT,ROOT
from icml27.training_summary import report

if __name__=="__main__":
    while True:
        summary=run()
        done=summary["completed"]==15
        if done and summary["verified"]==90 and summary["snapshots"]==90:
            assert summary["epochs"]==3000
            report()
            print("Verified full trajectory grid",flush=True)
            break
        if time.time()-max(p.stat().st_mtime for p in ROOT.glob("*/metrics.jsonl"))>2700:
            raise RuntimeError("Inspect trainer and monitors. No automatic training restart.")
        time.sleep(240 if not done else 60)
