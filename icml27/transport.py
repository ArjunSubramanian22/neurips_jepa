"""Unprivileged mean-action intervention on candidate spread. No updates to weights."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from icml27.pool import BANK, OUT, load_model_from_checkpoint, load_protocol

DEST = OUT / "transport"
SCALES = (0.25, 0.5, 0.75, 1.0, 1.25)


def center(x):
    return x - x.mean(-2, keepdim=True)


def clamp_spread(q, p):
    scale = p.norm(dim=(-2, -1), keepdim=True) / q.norm(
        dim=(-2, -1), keepdim=True
    ).clamp_min(1e-12)
    return q * scale.clamp(max=1.0)


def adjust(z, y, common):
    q = center(common)
    return y + (clamp_spread(q, center(z)) - q)


def forecast(step, start, actions):
    # Leading dimensions batch tasks and methods. Never read candidate outcomes.
    z = start[:, None].expand(-1, actions.shape[1], -1)

    def predict(x, u):
        return step(x.flatten(0, -2), u.flatten(0, -2)).reshape_as(x)

    y = predict(z, actions[:, :, 0])
    z = y.expand(4, *y.shape)
    activity = []
    for a in actions.transpose(1, 2)[:, 1:].unbind(1):
        raw = predict(z, a.expand(4, *a.shape))
        common = predict(z[1:3], a.mean(1, keepdim=True).expand(2, *a.shape))
        proposed = adjust(z[1], raw[1], common[0])
        shortcut = raw[2] + center(z[2]) - center(common[1])
        cap = raw[3].mean(1, keepdim=True) + clamp_spread(center(raw[3]), center(z[3]))
        activity.append(
            (
                center(common[0]).norm(dim=(-2, -1)) > center(z[1]).norm(dim=(-2, -1))
            ).float()
        )
        z = torch.stack([raw[0], proposed, shortcut, cap])
    results = {"base": z[0], "bounded": z[1], "identity": z[2], "cap": z[3]}
    for v in SCALES:
        results[f"scale{v}"] = z[0].mean(1, keepdim=True) + v * center(z[0])
    return results, torch.stack(activity).mean(0)


def batches():
    groups = []
    for state in range(73000, 73064):
        for task in load_protocol()["tasks"]:
            with np.load(BANK / f"{state}_{task}.npz") as g:
                if str(g["status"]) != "ready":
                    continue
                groups.append(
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
    assert len(groups) == 238
    return groups


@torch.inference_mode()
def evaluate(model, data):
    ids, tasks, x, goal, a, cost, initial = zip(*data)

    def enc(obs, target):
        return torch.cat(
            [
                model.encode(v, target=target)
                for v in (torch.tensor(np.stack(obs)).float() / 255).split(32)
            ]
        )

    start = enc(x, False)
    goals = enc(goal, True)
    a = torch.tensor(np.stack(a)).float()
    costs = np.stack(cost)
    pred, activity = forecast(model.predictor, start, a)
    rows = []
    for name, v in pred.items():
        losses = (v.double() - goals.double()[:, None]).square().mean(-1)
        indices = losses.argmin(-1).numpy()
        regret = (costs[np.arange(len(ids)), indices] - costs.min(1)) / np.array(
            initial
        )
        rows.append(
            pd.DataFrame(
                {
                    "state": ids,
                    "task": tasks,
                    "mode": name,
                    "selected": indices,
                    "regret": regret,
                    "activity": activity.numpy(),
                }
            )
        )
    return pd.concat(rows)


def run():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    bank = batches()
    allframes = []
    for family in ("jepa", "mse"):
        for seed in range(42, 47):
            path = DEST / f"{family}_{seed}.csv"
            if not path.exists():
                model, _ = load_model_from_checkpoint(
                    Path(f"outputs/mpm_high_runs/{family}_s{seed}/last.pt"),
                    torch.device("cpu"),
                )
                df = pd.concat(
                    [
                        evaluate(model.eval(), bank[i : i + 16])
                        for i in range(0, len(bank), 16)
                    ]
                )
                tmp = path.with_suffix(".tmp")
                df.to_csv(tmp, index=False)
                tmp.replace(path)
            g = pd.read_csv(path)
            allframes.append(g.assign(family=family, seed=seed))
            print(family, seed, g.groupby("mode").regret.mean().round(5).to_dict())
    data = pd.concat(allframes)
    base = pd.concat(
        [pd.read_csv(OUT / f"candidate_test/{i}.csv") for i in range(73000, 73064)]
    )
    original = base[(base["mode"] == "base") & (~base.matched)].rename(
        columns={"train": "seed"}
    )
    joint = original.merge(
        data[data["mode"] == "base"],
        on=["family", "seed", "state", "task"],
        validate="one_to_one",
    )
    assert len(joint) == 2380
    print("original choice agreement", (joint.selected_x == joint.selected_y).mean())
    assert (joint.selected_x == joint.selected_y).mean() > 0.999
    analyze(data)


def analyze(data):
    out = []
    for f, g in data.groupby("family"):
        y = g.pivot(index=["state", "task", "seed"], columns="mode", values="regret")
        best = y.filter(regex="^scale").mean().idxmin()
        print(f, best, y.mean().round(5).to_dict())
        for mode in ["base", "cap", "identity", best]:
            diff = y.bounded - y[mode]
            a = diff.groupby(["state", "seed"]).agg(["sum", "size"]).unstack()
            n = a["size"].values[:, 0]
            z = a["sum"].values
            rng = np.random.default_rng(70080)
            i = rng.integers(len(n), size=(5000, len(n)))
            j = rng.integers(5, size=(5000, 5))
            boot = z[i[:, :, None], j[:, None, :]].mean(2).sum(1) / n[i].sum(1)
            out.append(
                [
                    f,
                    mode,
                    y.bounded.mean(),
                    y[mode].mean(),
                    diff.mean(),
                    *np.quantile(boot, [0.025, 0.975]),
                    *diff.groupby(level="seed").mean().tolist(),
                    g.activity.mean(),
                ]
            )
    q = pd.DataFrame(
        out,
        columns=[
            "family",
            "reference",
            "bounded",
            "baseline",
            "delta",
            "lo",
            "hi",
            "s42",
            "s43",
            "s44",
            "s45",
            "s46",
            "active",
        ],
    )
    q.to_csv(DEST / "screen.csv", index=False)
    print(q.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
