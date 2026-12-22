"""Validation-frozen selective action ranking, adapted from WMHS."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from icml27.selective import calibrate, decision, estimate, frozen
from icml27.transport import (
    BANK,
    OUT,
    forecast,
    load_model_from_checkpoint,
    load_protocol,
)
from icml27.wmhs.perturbations import block_length, fit_train_context_stats

DEST = OUT / "reliability"


def panel(start):
    data = []
    tasks = load_protocol()["tasks"]
    for state in range(start, start + 64):
        for task in tasks:
            with np.load(BANK / f"{state}_{task}.npz") as g:
                if str(g["status"]) == "ready":
                    data.append(
                        (
                            state,
                            task,
                            g["x"],
                            g["goal"],
                            (g["actions"] - g["mu"]) / g["std"],
                            g["cost"],
                            float(g["initial"]),
                        )
                    )
    return data


def mask(x, stats):
    z = x.clone()
    width = block_length(x.shape[-1], 0.5)
    left = (x.shape[-1] - width) // 2
    z[:, :, :, left : left + width] = torch.tensor(stats.fill_value()).view(1, 3, 1, 1)
    return z


@torch.inference_mode()
def predict(m, data, stats, condition):
    _ids, _tasks, x, goal, a, _cost, _scale = zip(*data)
    x = torch.tensor(np.stack(x)).float() / 255
    if condition == "masked":
        x = mask(x, stats)
    goal = torch.tensor(np.stack(goal)).float() / 255
    a = torch.tensor(np.stack(a)).float()
    start = m.encode(x)
    target = m.encode(goal, target=True)
    preds, _ = forecast(m.predictor, start, a)
    return torch.stack(
        [
            (preds[name].double() - target.double()[:, None]).square().mean(-1)
            for name in ("base", "bounded")
        ]
    ).numpy()


def evaluate(data, outputs):
    scores = outputs[:, 0]
    best, d, g, ensemble = decision(scores)
    truth = np.array([row[5] for row in data])
    loss = (truth - truth.min(1, keepdims=True)) / np.array([row[6] for row in data])[
        :, None
    ]
    ids = np.arange(len(data))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "state": [row[0] for row in data],
                    "task": [row[1] for row in data],
                    "seed": s + 42,
                    "regret": loss[ids, best[s]],
                    "bounded": loss[ids, outputs[s, 1].argmin(-1)],
                    "ensemble": loss[ids, ensemble],
                    "disagreement": d[s],
                    "gap": g[s],
                    "choice": best[s],
                    "consensus": ensemble,
                }
            )
            for s in range(len(best))
        ]
    )


def main():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    raw = np.load("outputs/physics_mpm_high/observations.npy", mmap_mode="r")[:1440, 0]
    stats = fit_train_context_stats(
        np.moveaxis(raw, 1, -1).reshape(1440, -1, 3).astype("f") / 255
    )
    calibration = panel(73000)
    fresh = panel(75000)
    assert not {s[0] for s in calibration} & {s[0] for s in fresh}
    curves = []
    records = []
    for family in ["jepa", "mse"]:
        models = []
        for seed in range(42, 47):
            m, _ = load_model_from_checkpoint(
                Path(f"outputs/mpm_high_runs/{family}_s{seed}/last.pt"),
                torch.device("cpu"),
            )
            models.append(m.eval())
        for label, data in [
            ("calibration", calibration),
            ("clean", fresh),
            ("masked", fresh),
        ]:
            path = DEST / f"{family}_{label}.npz"
            if not path.exists():
                scores = np.stack(
                    [
                        np.concatenate(
                            [
                                predict(m, data[i : i + 24], stats, label)
                                for i in range(0, len(data), 24)
                            ],
                            axis=1,
                        )
                        for m in models
                    ]
                )
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, scores=scores)
                temp.replace(path)
            scores = np.load(path)["scores"]
            assert scores.shape == (5, 2, len(data), 24)
            table = evaluate(data, scores)
            if label == "calibration":
                cal = calibrate(table)
                cal.to_csv(DEST / f"{family}_thresholds.csv", index=False)
            else:
                curves.append(frozen(table, cal).assign(family=family, condition=label))
                records.append(table.assign(family=family, condition=label))
            print(family, label, len(data), flush=True)
    full = pd.concat(records)
    full.to_csv(DEST / "outcomes.csv", index=False)
    pd.concat(curves).to_csv(DEST / "curves.csv", index=False)
    summary = estimate(full)
    summary.to_csv(DEST / "estimates.csv", index=False)
    print(summary.query("method=='disagreement'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
