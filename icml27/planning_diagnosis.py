"""Development experiments separating proposal, dynamics and goal-cost effects."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from icml27.decision_calibration import OUT as CAL
from icml27.decision_calibration import Domain, Trial, save_csv
from icml27.hard_results import estimate

OUT = Path("reports/icml27")
ENVIRONMENTS = ("room", "push")
HORIZONS = (1, 2, 3)
BUDGET = 24
TUNING = {"room": range(97600, 97624), "push": range(98800, 98824)}
DIAGNOSIS = {"room": range(97700, 97732), "push": range(98900, 98932)}
PROPOSERS = ("model", "empirical", "random", "mixed")


def sequences(moves, horizon, rng):
    full = np.array(list(product(range(moves), repeat=horizon)), dtype=int)
    order = rng.permutation(len(full))
    if len(full) > BUDGET:
        # Put a representative of every possible first move in the proposal budget.
        first = np.array(
            [order[np.flatnonzero(full[order, 0] == i)[0]] for i in range(moves)]
        )
        order = np.r_[first, order[~np.isin(order, first)]]
    return full[order[:BUDGET]]


def mean_square(x, y):
    return (x - y).square().mean(-1)


class MatchedSearch:
    def __init__(self, domain, seed):
        self.trial = Trial(domain, seed)
        self.domain = domain
        commands = self.trial.commands
        self.alignment = 0.0
        if domain.name == "push":
            self.alignment = (domain.bank_commands - commands).square().mean(
                (1, 2)
            ) / commands.square().mean()
        self.cache = {}
        self.history = {}

    def state(self, obs):
        key = obs.tobytes()
        if key not in self.history:
            self.history[key] = self.domain.embed([obs])[0]
        return key, self.history[key]

    def imagined(self, z, actions):
        domain = self.domain
        hist = z[None, None, None].expand(len(actions), 1, 1, -1)
        zero = torch.zeros_like(actions[:, :1])
        for t in range(actions.shape[1]):
            if t == 0:
                context = hist.expand(-1, 2, -1, -1)
                step_actions = torch.cat([zero, actions[:, :1]], 1)
            else:
                context = hist[:, -3:]
                step_actions = actions[:, max(t - 2, 0) : t + 1]
            hist = torch.cat([hist, domain.step(context, step_actions)[:, None]], 1)
        return hist[:, 1:, 0]

    def measured_memory(self, z, ids):
        domain = self.domain
        current = z[None].expand(len(ids), -1)
        path = []
        for t in range(ids.shape[1]):
            d = torch.cdist(current, domain.keys).square() / (len(z) * domain.scale)
            idx = (d + self.alignment).argmin(1)
            current = domain.outcomes[idx, ids[:, t]]
            path.append(current)
        return torch.stack(path, 1)

    def goal(self, z, mode):
        if mode == "global":
            return self.trial.goal
        domain = self.domain
        node = int(mean_square(domain.keys, z).argmin())
        j = domain.routes[self.trial.destination, node]
        a = int(domain.edges[node, j]) if j >= 0 else -1
        return domain.outcomes[node, a] if a >= 0 else self.trial.goal

    def scores(self, obs, ids, mode="global"):
        _, state = self.state(obs)
        goal = self.goal(state, mode)
        model = self.imagined(state, self.trial.commands[ids])
        empirical = self.measured_memory(state, ids)
        return [mean_square(z[:, -1], goal).numpy() for z in (model, empirical)]

    def fixed_policy(self, name, horizon, seed, prefix=()):
        trial = self.trial
        obs = trial.restart()
        moves = list(prefix)
        total = 0
        for a in prefix:
            obs, _ = trial.step(a)
        for t in range(len(prefix), trial.budget):
            h = min(horizon, trial.budget - t)
            rng = np.random.default_rng(np.random.SeedSequence([seed, t, h, 2027]))
            ids = sequences(len(trial.commands), h, rng)
            key = (obs.tobytes(), h, t)
            if key not in self.cache:
                self.cache[key] = self.scores(obs, ids)
            i = self.cache[key][int(name == "empirical")].argmin()
            total += len(ids)
            a = int(ids[i, 0])
            moves.append(a)
            obs, state = trial.step(a)
            err = trial.loss(state)
            if err < trial.threshold:
                break
        return err, total, moves


def make_domain(name):
    return Domain(name, CAL / name)


@torch.no_grad()
def tune(name, limit=None):
    folder = OUT / "stage1" / "search" / name
    folder.mkdir(parents=True, exist_ok=True)
    domain = make_domain(name)
    seeds = list(TUNING[name])[:limit]
    for seed in seeds:
        path = folder / f"{seed}.csv"
        if path.exists():
            continue
        experiment = MatchedSearch(domain, seed)
        rows = []
        for horizon in HORIZONS:
            for arm in ["model", "empirical"]:
                before = perf_counter()
                err, budget, trace = experiment.fixed_policy(arm, horizon, seed)
                rows.append(
                    [
                        name,
                        seed,
                        arm,
                        horizon,
                        err,
                        int(err < experiment.trial.threshold),
                        budget,
                        len(trace),
                        perf_counter() - before,
                        " ".join(map(str, trace)),
                    ]
                )
        save_csv(
            path,
            pd.DataFrame(
                rows,
                columns=[
                    "environment",
                    "seed",
                    "arm",
                    "horizon",
                    "error",
                    "success",
                    "candidates",
                    "decisions",
                    "seconds",
                    "actions",
                ],
            ),
        )
        print(name, "tuning", seed, flush=True)
    if limit is None:
        data = pd.concat(
            [pd.read_csv(folder / f"{s}.csv") for s in seeds], ignore_index=True
        )
        summary = (
            data.groupby(["arm", "horizon"])[
                ["success", "error", "candidates", "seconds"]
            ]
            .mean()
            .reset_index()
        )
        summary = summary.sort_values(
            ["arm", "success", "error", "horizon"], ascending=[1, 0, 1, 1]
        )
        save_csv(folder / "summary.csv", summary)
        print(summary.to_string(index=False))


def true_futures(experiment, prefix, ids):
    trial = experiment.trial
    rows = []
    for sequence in ids:
        obs = trial.restart()
        for i in prefix:
            obs, _ = trial.step(i)
        path = []
        for i in sequence:
            obs, state = trial.step(int(i))
            path.append(trial.loss(state))
        rows.append([tuple(path), experiment.state(obs)[1].numpy()])
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def rows_for(experiment, name, seed, prefix, horizon):
    trial = experiment.trial
    obs = trial.restart()
    for a in prefix:
        obs, _ = trial.step(a)
    _, z = experiment.state(obs)
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, len(prefix), horizon, 1209])
    )
    ids = sequences(len(trial.commands), horizon, rng)
    wm, memory = experiment.scores(obs, ids)
    errors, emb = true_futures(experiment, prefix, ids)
    goal_err = np.square(emb - trial.goal.numpy()).mean(1)
    density = float(
        mean_square(experiment.domain.keys, z).min() / experiment.domain.scale
    )
    return pd.DataFrame(
        {
            "environment": name,
            "seed": seed,
            "stage": len(prefix),
            "horizon": horizon,
            "master_index": np.arange(len(ids)),
            "sequence": [" ".join(map(str, a)) for a in ids],
            "model": wm,
            "empirical": memory,
            "perfect_latent": goal_err,
            "physical": errors[:, -1],
            "oracle": errors.min(1),
            "threshold": trial.threshold,
            "success": (errors.min(1) < trial.threshold).astype(int),
            "density": density,
            "start_goal_latent": float(mean_square(trial.goal, z)),
        }
    )


def switch_oracles(experiment, seed):
    trial = experiment.trial
    horizons = pd.read_csv(
        OUT / "stage1" / "search" / trial.domain.name / "summary.csv"
    )
    horizons = horizons.groupby("arm", sort=False).horizon.first().to_dict()

    def rollout(arm, prefix=()):
        if arm in horizons:
            error, _, actions = experiment.fixed_policy(
                arm, horizons[arm], seed, prefix
            )
        else:
            error, trace = trial.rollout("retrieval", prefix=prefix)
            actions = list(prefix) + [row[0] for row in trace]
        return error, actions

    arms = ("model", "empirical", "retrieval")
    records = {arm: rollout(arm) for arm in arms}
    best = min(entry[0] for entry in records.values())
    within = best
    for a in arms:
        for b in arms:
            if a == b:
                continue
            trace = records[a][1]
            for t in range(1, len(trace)):
                err, _ = rollout(b, trace[:t])
                within = min(err, within)
    return [seed, *[records[arm][0] for arm in arms], best, within, trial.threshold]


@torch.no_grad()
def diagnose(name, limit=None, start=None, stop=None):
    folder = OUT / "stage3" / name
    folder.mkdir(parents=True, exist_ok=True)
    domain = make_domain(name)
    seeds = [
        s
        for s in DIAGNOSIS[name]
        if (start is None or s >= start) and (stop is None or s < stop)
    ][:limit]
    for seed in seeds:
        output = folder / f"{seed}_candidates.csv"
        oracle = folder / f"{seed}_oracle.csv"
        if (
            output.exists()
            and oracle.exists()
            and "empirical" in pd.read_csv(oracle, nrows=0)
        ):
            continue
        experiment = MatchedSearch(domain, seed)
        trial = experiment.trial
        _, ref = trial.rollout("retrieval")
        prefix = [r[0] for r in ref[:2]] if len(ref) > 2 else []
        prefixes = [[], prefix] if prefix else [[]]
        if not output.exists():
            df = pd.concat(
                [
                    rows_for(experiment, name, seed, p, h)
                    for p in prefixes
                    for h in HORIZONS
                ]
            )
            save_csv(output, df)
        row = switch_oracles(experiment, seed)
        save_csv(
            oracle,
            pd.DataFrame(
                [row],
                columns=[
                    "seed",
                    "model",
                    "empirical",
                    "retrieval",
                    "per_goal",
                    "single_switch",
                    "threshold",
                ],
            ),
        )
        print(name, "diagnosis", seed, flush=True)


def comparison_table(master):
    result = []
    for (name, seed, stage, h), g in master.groupby(
        ["environment", "seed", "stage", "horizon"]
    ):
        k = min(8, max(2, len(g) // 2))
        a = np.argsort(g.model.to_numpy(), kind="stable")
        b = np.argsort(g.empirical.to_numpy(), kind="stable")
        mix = list(dict.fromkeys(x for pair in zip(a, b) for x in pair))[:k]
        pools = [a[:k], b[:k], list(range(k)), mix]
        for proposal, indices in zip(PROPOSERS, pools):
            bank = g.iloc[indices]
            assert len(bank) == k
            for scorer in (
                "model",
                "empirical",
                "perfect_latent",
                "physical",
                "oracle",
            ):
                r = bank.loc[bank[scorer].idxmin()]
                result.append(
                    [
                        name,
                        seed,
                        stage,
                        h,
                        proposal,
                        scorer,
                        k,
                        int(bank.success.max()),
                        int(r.success),
                        r.oracle - bank.oracle.min(),
                        r.oracle,
                        r.density,
                    ]
                )
    return pd.DataFrame(
        result,
        columns=[
            "environment",
            "seed",
            "stage",
            "horizon",
            "proposal",
            "scorer",
            "count",
            "has_success",
            "selected_success",
            "regret",
            "error",
            "density",
        ],
    )


def analyze():
    graphs = []
    for name in ENVIRONMENTS:
        folder = OUT / "stage3" / name
        master = pd.concat(
            [pd.read_csv(folder / f"{s}_candidates.csv") for s in DIAGNOSIS[name]],
            ignore_index=True,
        )
        cross = comparison_table(master)
        save_csv(folder / "crossover.csv", cross)
        summary = (
            cross.groupby(["stage", "horizon", "proposal", "scorer"])[
                ["has_success", "selected_success", "regret", "error"]
            ]
            .mean()
            .reset_index()
        )
        save_csv(folder / "crossover_summary.csv", summary)
        oracles = pd.concat(
            [pd.read_csv(folder / f"{s}_oracle.csv") for s in DIAGNOSIS[name]],
            ignore_index=True,
        )
        y = oracles.drop(columns=["seed", "threshold"]).lt(oracles.threshold, axis=0)
        idx = y[["model", "empirical", "retrieval"]].mean().idxmax()
        print(name, "oracles", y.sum().to_dict(), "best", idx)
        for kind in ["per_goal", "single_switch"]:
            graphs.append(
                [
                    name,
                    kind,
                    idx,
                    int(y[kind].sum()),
                    int(y[idx].sum()),
                    *estimate(y[kind].astype(float) - y[idx]),
                ]
            )
        order = []
        for (seed, stage, h), g in master.groupby(["seed", "stage", "horizon"]):
            for n in sorted({min(3, len(g)), min(8, len(g)), len(g)}):
                pool = g.head(n)
                a = pool.loc[pool.model.idxmin()]
                p = pool.loc[pool.perfect_latent.idxmin()]
                b = pool.loc[pool.oracle.idxmin()]
                order.append(
                    [
                        seed,
                        stage,
                        h,
                        n,
                        a.model,
                        a.oracle,
                        p.oracle,
                        b.oracle,
                        a.oracle - b.oracle,
                        p.oracle - b.oracle,
                        a.density,
                    ]
                )
        z = pd.DataFrame(
            order,
            columns=[
                "seed",
                "stage",
                "horizon",
                "search",
                "model_score",
                "physical_model",
                "physical_latent",
                "physical_oracle",
                "model_regret",
                "cost_regret",
                "density",
            ],
        )
        save_csv(folder / "search_strength.csv", z)
        z["dynamics_excess"] = z.model_regret - z.cost_regret
        density_cut = z.drop_duplicates(["seed", "stage"]).density.median()
        z["density_group"] = np.where(z.density > density_cut, "far", "near")
        diagnostic = (
            z.groupby(["horizon", "search", "density_group"])[
                ["model_regret", "cost_regret", "dynamics_excess", "model_score"]
            ]
            .mean()
            .reset_index()
        )
        save_csv(folder / "regret_by_density.csv", diagnostic)
        progress = []
        for (seed, stage, h), g in master.groupby(["seed", "stage", "horizon"]):
            for scorer in ["model", "empirical", "perfect_latent"]:
                pairs = np.triu_indices(len(g), k=1)
                x, y = g[scorer].to_numpy(), g.physical.to_numpy()
                criterion = np.sign(y[pairs[0]] - y[pairs[1]])
                predicted = np.sign(x[pairs[0]] - x[pairs[1]])
                valid = criterion != 0
                accuracy = (
                    (criterion == predicted)[valid].mean() if valid.any() else np.nan
                )
                progress.append(
                    [
                        seed,
                        stage,
                        h,
                        scorer,
                        int(valid.sum()),
                        accuracy,
                        float(g.density.iloc[0]),
                    ]
                )
        save_csv(
            folder / "progress_ranking.csv",
            pd.DataFrame(
                progress,
                columns=[
                    "seed",
                    "stage",
                    "horizon",
                    "scorer",
                    "pairs",
                    "concordance",
                    "density",
                ],
            ),
        )
        print(z.groupby(["horizon", "search"])[["model_regret", "cost_regret"]].mean())
    save_csv(
        OUT / "stage3" / "switch_oracles.csv",
        pd.DataFrame(
            graphs,
            columns=[
                "environment",
                "oracle",
                "reference",
                "successes",
                "reference_successes",
                "delta",
                "lo",
                "hi",
            ],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("experiment", choices=["tune", "diagnose", "analyze"])
    cli.add_argument("name", choices=ENVIRONMENTS, nargs="?")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--start", type=int)
    cli.add_argument("--stop", type=int)
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.experiment == "analyze":
        analyze()
    elif args.experiment == "diagnose":
        diagnose(args.name, args.limit, args.start, args.stop)
    else:
        tune(args.name, args.limit)
