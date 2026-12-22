"""Score atomic milestones on validation until the full local queue finishes or stalls."""

import json
import time

from icml27.mechanism import OUT, ROOT, cache, evaluate, torch

if __name__ == "__main__":
    torch.set_num_threads(2)
    x, a = cache()
    previous = None
    while True:
        status = {}
        for folder in ROOT.glob("*_*/"):
            if not folder.is_dir() or not (folder / "metrics.jsonl").exists():
                continue
            for path in sorted(folder.glob("epoch*.pt")):
                evaluate(path, x, a)
            done = (folder / "done").exists()
            path = folder / "last.pt"
            if done:
                evaluate(path, x, a)
            epoch = 0
            if path.exists():
                epoch = torch.load(path, map_location="meta", weights_only=False)[
                    "epoch"
                ]
            status[folder.name] = dict(epoch=epoch, complete=done)
        if status != previous:
            print(time.time(), status, flush=True)
            tmp = OUT / "queue.tmp"
            tmp.write_text(json.dumps(status, indent=2))
            tmp.replace(OUT / "queue.json")
            previous = status
        if sum(s["complete"] for s in status.values()) == 15:
            break
        if (
            time.time() - max(p.stat().st_mtime for p in ROOT.glob("*/metrics.jsonl"))
            > 1800
        ):
            raise RuntimeError(
                "No training updates for 30 minutes. Inspect matched.log before resuming."
            )
        time.sleep(45)
