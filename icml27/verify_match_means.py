"""Independent point-estimate parity check; does not verify bootstrap intervals."""
import sys
import numpy as np
import pandas as pd
assert len(sys.argv) > 1
count = 0
worst = 0.0
for audit in sys.argv[1:]:
    summary = pd.read_csv(audit)
    for source, rows in summary.groupby("source"):
        raw = pd.read_csv(source)
        per = raw.groupby(["episode", "kind"])[["match_credit", "match_regret"]].mean().unstack("kind")
        for r in rows.itertuples(index=False):
            other = r.comparison.removeprefix("error-minus-")
            delta = per[r.metric]["error"] - per[r.metric][other]
            assert len(delta) == r.n and np.isfinite(delta).all(), (source, r)
            difference = abs(delta.mean() - r.mean)
            assert difference < 1e-12, (source, r, difference)
            worst = max(worst, difference)
            count += 1
print("verified", count, "point estimates; max absolute difference", worst)
