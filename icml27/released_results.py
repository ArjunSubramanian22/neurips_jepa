"""Paired controller evaluation. Recompute every decision from stored cost arrays."""

import numpy as np
import pandas as pd

from icml27.released_control import ARMS, OUT, TEST, bank, chase


def verify(name, seed):
    cache = bank(name, seed)
    y = cache["y"].numpy()
    pos = y[:, 2:4].astype(float)
    dist = np.linalg.norm(pos[:, None] - pos[None, 8:], axis=-1)
    raw = pd.read_csv(OUT / name / f"{seed}.csv")
    assert len(raw) == 152 and not raw.duplicated(["arm", "policy", "goal"]).any()
    rows = []
    errors = []
    with np.load(OUT / name / f"{seed}.npz") as scores:
        methods = {
            arm: (scores["first"][i], scores["second"][i]) for i, arm in enumerate(ARMS)
        }
    methods["oracle"] = dist[2:], dist[4:]
    if seed in TEST[-32:]:
        for arm in ["mse", "unit"]:
            with np.load(OUT / f"{name}_tuned_{arm}" / f"{seed}.npz") as scores:
                methods["tuned_" + arm] = scores["first"], scores["second"]
                errors.append([name, seed, arm, *scores["errors"]])
    for arm, (first, second) in methods.items():
        assert first.shape == (14, 8) and second.shape == (12, 8)
        for policy in ["mpc", "greedy", "commit"]:
            leaves = chase(first, second, policy)
            # Independent scalar online replay. Only score children of the reached history.
            for g, leaf in enumerate(leaves):
                node = 1
                for t in range(3):
                    if t < 2 and policy != "greedy":
                        j = second[4 * node - 4 : 4 * node, g].argmin()
                        if policy == "commit" and t == 0:
                            locked = j % 2
                        bit = j // 2 if t == 0 or policy == "mpc" else locked
                    else:
                        bit = first[2 * node - 2 : 2 * node, g].argmin()
                    node = 2 * node + bit
                assert leaf == node
                rows.append(
                    [
                        seed,
                        arm,
                        policy,
                        8 + g,
                        leaf,
                        dist[leaf, g] / 512,
                        float(dist[leaf, g] < 10),
                        dist[1, g] / 512,
                    ]
                )
    d = pd.DataFrame(rows, columns=raw.columns)
    pd.testing.assert_frame_equal(
        raw[raw.arm != "random"].reset_index(drop=True),
        d[~d.arm.str.startswith("tuned")].reset_index(drop=True),
        check_dtype=False,
    )
    return pd.concat([d, raw[raw.arm == "random"]]).assign(model=name), errors, y


def interval(v, alpha=0.05):
    rng = np.random.default_rng(202712)
    v = np.asarray(v)
    bs = v[rng.integers(len(v), size=(5000, len(v)))].mean(1)
    return [v.mean(), *np.quantile(bs, [alpha / 2, 1 - alpha / 2])]


def summarize(d):
    result = []
    for (name, policy), q in d.groupby(["model", "policy"]):
        idx = ["seed", "goal"]
        for metric in ["error", "success"]:
            baseline = q.pivot(index=idx, columns="arm", values=metric)
            for arm in baseline.columns:
                ref = "tuned_mse" if arm.startswith("tuned") else "mse"
                vals = baseline[[arm]].dropna().iloc[:, 0]
                paired = vals - baseline.loc[vals.index, ref]
                diff = paired.groupby(level=0).mean()
                primary = arm == "unit" and policy == "mpc" and metric == "error"
                alpha = 0.025 if primary else 0.05
                result.append(
                    [
                        name,
                        policy,
                        metric,
                        arm,
                        ref,
                        len(diff),
                        vals.mean(),
                        *interval(diff, alpha),
                        1 - alpha,
                    ]
                )
    return pd.DataFrame(
        result,
        columns=[
            "model",
            "policy",
            "metric",
            "arm",
            "ref",
            "resets",
            "mean",
            "delta",
            "lo",
            "hi",
            "level",
        ],
    )


def run():
    all_rows = []
    errors = []
    states = []
    for seed in TEST:
        for name in ["dino", "jepa"]:
            d, e, y = verify(name, seed)
            if name == "dino":
                first = y
                states.append(y)
            else:
                np.testing.assert_array_equal(first, y)
            all_rows.append(d)
            errors.extend(e)
    np.savez_compressed(OUT / "physical.npz", states=states, seeds=list(TEST))
    table = pd.concat(all_rows, ignore_index=True)
    table.to_csv(OUT / "choices.csv.gz", index=False)
    errors = pd.DataFrame(
        errors,
        columns=["model", "seed", "arm", "mse1", "response1", "mse2", "response2"],
    )
    assert np.isfinite(errors.iloc[:, 3:]).all().all()
    errors.to_csv(OUT / "transfer.csv", index=False)
    print(errors.groupby(["model", "arm"]).mean().round(6))
    result = summarize(table)
    result.to_csv(OUT / "summary.csv", index=False)
    print(result.query("policy=='mpc'").round(6).to_string(index=False))
    rows = []
    for (model, arm), g in table[table.arm != "random"].groupby(["model", "arm"]):
        leaf = g.pivot(index=["seed", "goal"], columns="policy", values="leaf")
        loss = g.pivot(index=["seed", "goal"], columns="policy", values="error")
        # Commit and MPC have identical first actions. Differences at action two are feedback revisions.
        assert (leaf.mpc // 4 == leaf.commit // 4).all()
        rows.append(
            [
                model,
                arm,
                (leaf.mpc // 2 != leaf.commit // 2).mean(),
                *interval((loss.mpc - loss.commit).groupby(level=0).mean()),
            ]
        )
    extras = pd.DataFrame(
        rows, columns=["model", "arm", "revised", "change", "lo", "hi"]
    )
    extras.to_csv(OUT / "replanning.csv", index=False)
    print(extras.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
