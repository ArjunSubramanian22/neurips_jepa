"""Check contact-reversal cache invariants and count degeneracies."""
import sys
import numpy as np
from icml27.force_match import force_score, credit
from icml27.temporal_force_baseline import weighted_score
for path in sys.argv[1:]:
    with np.load(path, allow_pickle=False) as z:
        a = z["suffix"].copy()
        frames = z["frames"].copy()
        gap = z["physical_gap"].copy()
        pix = z["pixel_gap"].copy()
        assert str(z["family"]) == "contact_reversal"
    assert a.ndim == 4 and a.shape[1:] == (2, 5, 4)
    assert np.array_equal(a[:, 1, :, :2], a[:, 0, ::-1, :2])
    assert np.array_equal(a[:, 1, :, 2:4], a[:, 0, :, 2:4])
    assert np.isfinite(gap).all() and np.all(gap >= 0)
    for s in (force_score(frames, a), weighted_score(frames, a)):
        assert np.all(s == 0) and np.all(credit(s) == .5)
    same = np.all(a[:, 0] == a[:, 1], axis=(1, 2))
    print(path, "n", len(a), "identical actions", same.sum(), "identical pixels", (pix == 0).sum(), "zero gaps", (gap == 0).sum(), "gap range", gap.min(), gap.max(), flush=True)
