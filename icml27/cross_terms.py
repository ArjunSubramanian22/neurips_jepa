"""Secondary loss factorial on frozen features and the same 128 starts."""

import pandas as pd
import torch

from icml27.account import ci
from icml27.cross import EXTRA, FAMS, OUT, source
from icml27.predict_harm import new_data, trial


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    x, a = new_data(9713, 128)
    records = []
    comparisons = []
    for enc in FAMS:
        parts = []
        for seed in [42, 43, 44]:
            m, _ = source(enc, seed)
            z = torch.cat(
                [m.encode(q) for q in x[:, :, [4, 5, 10]].flatten(0, 2).split(48)]
            ).reshape(len(x), 2, 3, -1)
            original = pd.read_csv(OUT / f"particle_{enc}_{seed}_test.csv")
            parts.append(
                original.query("head=='vicreg'")[["seed", "state", "head", "harm"]]
            )
            for head in EXTRA:
                ck = torch.load(OUT / f"head_{enc}_{head}_{seed}.pt", weights_only=True)
                m.predictor.load_state_dict(ck["model"])
                g = trial(
                    m.predictor, *z.unbind(2), a[:, :, 4:10], range(len(x))
                ).assign(seed=seed, head=head, encoder=enc)
                assert g.valid.all()
                records.append(g)
                parts.append(g[["seed", "state", "head", "harm"]])
        panel = pd.concat(parts).pivot(
            index=["state", "seed"], columns="head", values="harm"
        )
        A, B, C, D = [panel[h] for h in [*EXTRA, "vicreg"]]
        for name, v in {
            "weighted": A,
            "variance_only": B,
            "covariance_only": C,
            "both": D,
            "variance_effect": (B - A + D - C) / 2,
            "covariance_effect": (C - A + D - B) / 2,
            "interaction": D - C - B + A,
        }.items():
            mat = v.unstack()
            comparisons.append([enc, name, *ci(mat), *mat.mean()])
    pd.concat(records).to_csv(OUT / "terms_rows.csv", index=False)
    tab = pd.DataFrame(
        comparisons,
        columns=[
            "encoder",
            "term",
            "mean",
            "lo",
            "hi",
            "min",
            "max",
            "median",
            "s42",
            "s43",
            "s44",
        ],
    )
    tab.to_csv(OUT / "terms.csv", index=False)
    print(tab.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
