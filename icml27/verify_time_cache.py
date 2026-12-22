"""Validate temporal-order cache invariants; report degenerate pairs."""
import sys
import numpy as np
assert len(sys.argv) == 2
z = np.load(sys.argv[1], allow_pickle=False)
a = z["suffix"]
assert a.ndim == 4 and a.shape[1:3] == (2, 5) and np.isfinite(a).all()
assert str(z["family"]) == "time_reversal"
assert np.array_equal(a[:, 1], a[:, 0, ::-1])
integral = a.astype("float64").sum(axis=2)
assert np.array_equal(integral[:, 0], integral[:, 1])
physical, pixel = z["physical_gap"], z["pixel_gap"]
assert len(physical) == len(pixel) == len(a) and np.isfinite(physical).all() and (physical >= 0).all()
print("n", len(a), "identical actions", int((a[:, 0] == a[:, 1]).all(axis=(1, 2)).sum()), "identical pixels", int((pixel == 0).sum()), "zero physical gaps", int((physical == 0).sum()))
