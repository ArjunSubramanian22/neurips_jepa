"""Audit original cache shapes, state matching, and optimization starts."""

import numpy as np
import pandas as pd
import torch

from icml27.released_control import OUT, TEST, TRAIN, bank


def run():
    torch.set_num_threads(1)
    rows = []
    for seed in [95100, 95101, *TRAIN, *TEST]:
        models = [bank(n, seed) for n in ["dino", "jepa"]]
        for key in ["y", "u"]:
            np.testing.assert_array_equal(
                models[0][key].numpy(), models[1][key].numpy()
            )
        for name, b in zip(["dino", "jepa"], models):
            assert (
                b["out"].shape
                == b["z"][2:].shape
                == (14, 256, 404 if name == "dino" else 400)
            )
            assert all(torch.isfinite(b[k]).all() for k in ["out", "z", "y", "u"])
            rows.append([seed, name, *b["out"].shape, b["out"].std().item()])
    pd.DataFrame(
        rows, columns=["seed", "model", "edges", "tokens", "channels", "prediction_sd"]
    ).to_csv(OUT / "integrity.csv", index=False)
    for name in ["dino", "jepa"]:
        a, b = [
            pd.read_csv(OUT / f"{name}_{arm}_updates.csv") for arm in ["mse", "unit"]
        ]
        assert len(a) == len(b) == 24
        np.testing.assert_allclose(a.iloc[0, :4], b.iloc[0, :4], atol=1e-6)
        assert np.isfinite(a.values).all() and np.isfinite(b.values).all()
        print(
            name,
            "initial MSE and hinge",
            a.iloc[0, 1:3].values,
            "final 8 mean hinge",
            a.hinge.tail(8).mean(),
            b.hinge.tail(8).mean(),
        )
    print(len(rows), "model-reset pairs with all patches, matching states and commands")


if __name__ == "__main__":
    run()
