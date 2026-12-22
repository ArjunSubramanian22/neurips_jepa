"""Check the force-centroid baseline ties on an equal-integral cache."""
import sys
import numpy as np
from icml27.force_match import force_score, credit
z = np.load(sys.argv[1], allow_pickle=False)
score = force_score(z["frames"], z["suffix"])
assert np.array_equal(score, np.zeros_like(score))
assert (credit(score) == 0.5).all()
print("force baseline ties", len(score), "episodes")
