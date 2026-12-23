"""Learn a censored hitting-time distribution from offline trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from icml27.decision_calibration import save_csv
from icml27.hard import distance
from icml27.hard import task as push_task
from icml27.hard_room import layout
from icml27.path_b import FIXED, Search, archive, heads, make_domain
from icml27.path_b import OUT as PATH_B

OUT = Path("reports/icml27/path_c")
SPLITS = {
    "room": (range(114000, 114128), range(115000, 115096)),
    "push": (range(116000, 116128), range(117000, 117096)),
}
BUDGET = {"room": 14, "push": 8}
HEADS = ("reachability", "temporal")
ARMS = (*FIXED, "absolute", *HEADS)


def split(name, pilot):
    training, test = SPLITS[name]
    if pilot:
        return range(training.start - 2, training.start), range(
            test.start - 2, test.start
        )
    return training, test


def encode_observations(domain, images):
    return torch.cat(
        [domain.embed(images[i : i + 8]) for i in range(0, len(images), 8)]
    )


def witness_and_target(probe, name, seed):
    if name == "room":
        start, target, moves = layout(seed, True)
        idx = {tuple(a.tolist()): i for i, a in enumerate(probe.trial.commands)}
        return np.array(start), np.array(target), [idx[a] for a in moves]
    _, _, _, meta = push_task(probe.domain.env, seed, require_visible_pusher=False)
    return meta["start"], meta["target"], meta["witness"].tolist()


def hide_agent(env):
    shapes = list(env.agent.shapes)
    env.space.remove(*shapes)
    assert all(s not in env.space.shapes for s in shapes)
    return env._render_frame("rgb_array")


def episodes(probe, name, seed, absolute, offset):
    start, target, witness = witness_and_target(probe, name, seed)
    trajectory = [witness]
    for arm in ["model", "retrieval", "absolute"]:
        trajectory.append([r[1] for r in probe.rollout(arm, absolute, offset)])
    rng = np.random.default_rng(seed + 259107)
    for t in rng.choice(len(witness), 4, replace=False):
        other = [a for a in range(len(probe.trial.commands)) if a != witness[t]]
        edit = list(witness)
        edit[t] = int(rng.choice(other))
        trajectory.append(edit)

    obs = probe.trial.restart()
    tree = {(): (obs, start)}
    goals = []
    for path in trajectory:
        obs = probe.trial.restart()
        prefix = ()
        for a in path:
            obs, state = probe.execute(a)
            prefix = (*prefix, a)
            if prefix in tree:
                np.testing.assert_array_equal(tree[prefix][1], state)
            else:
                tree[prefix] = (obs, state)
        if not any(np.array_equal(state, y) for _, y in goals):
            g = hide_agent(probe.domain.env) if name == "push" else obs
            goals.append((g, state))
    originals = probe.trial.goal[None]
    extra = encode_observations(probe.domain, [g for g, _ in goals])
    return tree, torch.cat([originals, extra]), [target, *[y for _, y in goals]]


def observed_times(tree, targets, name, threshold):
    keys = list(tree)
    index = {p: i for i, p in enumerate(keys)}
    horizon = BUDGET[name]
    never = horizon + 1
    hits = np.full((len(keys), len(targets)), never, dtype=np.int64)
    observed = np.zeros(len(keys), dtype=np.int64)
    for path in sorted(keys, key=len, reverse=True):
        i = index[path]
        y = tree[path][1]
        errors = [
            np.linalg.norm(y - g) if name == "room" else distance(y, g) for g in targets
        ]
        hits[i, np.asarray(errors) < threshold] = 0
        if path:
            j = index[path[:-1]]
            np.minimum(hits[j], hits[i] + 1, out=hits[j])
            observed[j] = max(observed[j], observed[i] + 1)
    # Sources and suffixes share actual action history. Unobserved continuations remain censored.
    valid = hits != never
    assert (hits[valid] <= np.broadcast_to(observed[:, None], hits.shape)[valid]).all()
    return keys, hits, observed


def forecasts(step, z, prefix, actions, horizon):
    predictions = z.clone()
    for h in range(1, horizon + 1):
        indices = [i for i, path in enumerate(prefix) if min(len(path), horizon) == h]
        if not indices:
            continue
        idx = {path: i for i, path in enumerate(prefix)}
        ancestor = [idx[prefix[i][:-h]] for i in indices]
        controls = actions[torch.tensor([prefix[i][-h:] for i in indices])]
        for group in range(0, len(indices), 24):
            batch = indices[group : group + 24]
            initial = z[ancestor[group : group + 24]]
            action = controls[group : group + 24]
            hist = initial[:, None, None]
            zeros = torch.zeros_like(action[:, :1])
            for t in range(h):
                if t == 0:
                    x = hist.expand(-1, 2, -1, -1)
                    a = torch.cat([zeros, action[:, :1]], 1)
                else:
                    x = hist[:, -3:]
                    a = action[:, max(0, t - 2) : t + 1]
                hist = torch.cat([hist, step(x, a)[:, None]], 1)
            predictions[batch] = hist[:, -1, 0]
    return predictions


def parameters(name):
    old = heads(PATH_B / name)
    elapsed = json.loads(
        Path(f"reports/icml27/single_switch/{name}/fit.json").read_text()
    )["thresholds"]["elapsed"]
    return old, float(elapsed) if elapsed is not None else np.inf


def bank_hashes(files):
    return [
        {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in files
    ]


@torch.inference_mode()
def collect(name, folder, pilot, start, stop):
    domain = make_domain(name)
    torch.set_num_threads(2)
    teacher, elapsed = parameters(name)
    train, _ = split(name, pilot)
    for seed in train:
        if start is not None and seed < start or stop is not None and seed >= stop:
            continue
        save = folder / f"{seed}_tree.npz"
        if save.exists():
            continue
        probe = Search(domain, seed)
        tree, goals, targets = episodes(probe, name, seed, teacher, elapsed)
        keys, hits, length = observed_times(tree, targets, name, probe.trial.threshold)
        z = encode_observations(domain, [tree[p][0] for p in keys])
        predict = forecasts(
            domain.step, z, keys, probe.trial.commands, probe.horizons["model"]
        )
        assert np.isfinite(z.numpy()).all() and np.isfinite(predict.numpy()).all()
        archive(
            save,
            obs=z.numpy(),
            imagined=predict.numpy(),
            goal=goals.numpy(),
            hit=hits,
            observed=length,
            commands=probe.commands,
            depth=np.array([len(p) for p in keys]),
        )
        print(
            name,
            seed,
            len(z),
            len(goals),
            int((hits <= BUDGET[name]).sum()),
            flush=True,
        )


def feature(z, g):
    change = g - z
    return torch.cat([z, change, change.abs()], dim=-1)


def net(size, outputs):
    return nn.Sequential(
        nn.Linear(size, 96),
        nn.LayerNorm(96),
        nn.SiLU(),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Linear(48, outputs),
    )


def loss_for(name, output, hit, window, budget):
    happens = hit <= budget
    if name == "temporal":
        h = torch.log1p(hit.float())
        minimum = torch.log1p(window.float() + 1)
        estimate = output.squeeze(-1)
        return torch.where(
            happens, (estimate - h).square(), (minimum - estimate).relu().square()
        ).mean()
    logits = output.log_softmax(1)
    times = torch.arange(budget + 2)
    survived = logits.masked_fill(
        times[None, :] <= window[:, None], -torch.inf
    ).logsumexp(1)
    likelihood = torch.where(
        happens, logits.gather(1, hit[:, None]).squeeze(1), survived
    )
    return -likelihood.mean()


def train_data(folder, seeds):
    features, labels, windows, ledger = [], [], [], []
    for seed in seeds:
        path = folder / f"{seed}_tree.npz"
        with np.load(path) as f:
            count, k = f["hit"].shape
            visible = torch.as_tensor(np.r_[f["obs"], f["imagined"]])
            goals = torch.as_tensor(f["goal"])
            z = visible.repeat_interleave(k, 0)
            g = goals.repeat(2 * count, 1)
            features.append(feature(z, g))
            labels.append(torch.as_tensor(f["hit"].ravel()).repeat(2))
            windows.append(
                torch.as_tensor(f["observed"]).repeat_interleave(k).repeat(2)
            )
            observed = (f["hit"] <= f["observed"][:, None]).sum()
            ledger.append(
                [
                    seed,
                    count,
                    k,
                    int(observed),
                    count * k - int(observed),
                    int(f["commands"]),
                ]
            )
    rows = pd.DataFrame(
        ledger, columns=["seed", "states", "goals", "hits", "censored", "commands"]
    )
    return torch.cat(features), torch.cat(labels), torch.cat(windows), rows


def fit(name, folder, pilot):
    if (folder / "fit.json").exists():
        raise FileExistsError(f"Already fitted {folder}")
    training, _ = split(name, pilot)
    x, y, window, ledger = train_data(folder, training)
    max_time = BUDGET[name]
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-5)
    z = ((x - mean) / scale).clamp(-5, 5)
    training_log = []
    weight_files = []
    for mode in HEADS:
        torch.manual_seed(20271203)
        model = net(z.shape[1], max_time + 2 if mode == "reachability" else 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        rng = np.random.default_rng(20271203)
        for epoch in range(40):
            values = []
            for _ in range(64):
                idx = rng.integers(len(z), size=256)
                loss = loss_for(mode, model(z[idx]), y[idx], window[idx], max_time)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 5.0, error_if_nonfinite=True
                )
                optimizer.step()
                values.append(loss.item())
            training_log.append([mode, epoch + 1, 64, float(np.mean(values))])
        path = folder / f"{mode}.pt"
        torch.save(model.state_dict(), path)
        weight_files.append(path)
    archive(
        folder / "normalize.npz",
        mean=mean.numpy(),
        scale=scale.numpy(),
        seeds=list(training),
    )
    save_csv(
        folder / "training.csv",
        pd.DataFrame(training_log, columns=["head", "epoch", "updates", "loss"]),
    )
    save_csv(folder / "train_goals.csv", ledger)
    info = {
        "training_seeds": list(training),
        "time_limit": max_time,
        "training_rows": len(z),
        "checksums": bank_hashes([*weight_files, folder / "normalize.npz"]),
    }
    tmp = folder / "fit.partial"
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(folder / "fit.json")
    print(
        name,
        len(z),
        "training rows",
        ledger[["states", "goals", "hits", "censored", "commands"]].sum().to_dict(),
    )


class Cost:
    def __init__(self, folder, max_time, training):
        info = json.loads((folder / "fit.json").read_text())
        assert (
            info["training_seeds"] == list(training) and info["time_limit"] == max_time
        )
        paths = [
            folder / "reachability.pt",
            folder / "temporal.pt",
            folder / "normalize.npz",
        ]
        assert info["checksums"] == bank_hashes(paths)
        with np.load(paths[-1]) as f:
            self.mean, self.scale = torch.tensor(f["mean"]), torch.tensor(f["scale"])
        self.nets = {}
        for mode in HEADS:
            member = net(len(self.mean), max_time + 2 if mode == "reachability" else 1)
            member.load_state_dict(
                torch.load(folder / f"{mode}.pt", map_location="cpu", weights_only=True)
            )
            self.nets[mode] = member.eval()

    def score(self, name, state, goal, remaining):
        x = feature(state, goal.expand_as(state))
        y = self.nets[name](((x - self.mean) / self.scale).clamp(-5, 5))
        if name == "temporal":
            return torch.expm1(y[:, 0].clamp(0, 6))
        survival = (1 - y.softmax(1).cumsum(1)).clamp_min(0)
        return survival[:, : remaining + 1].sum(1)


class ReachSearch(Search):
    def rollout_cost(self, arm, cost):
        obs = self.trial.restart()
        trajectory = []
        for stage in range(self.trial.budget):
            ids, features, _ = self.plan(obs, stage, self.horizons["model"])
            width = self.trial.goal.numel()
            # Path B candidate features contain z and the world-model displacement from z.
            endpoint = features[:, :width] + features[:, 3 * width : 4 * width]
            remaining = self.trial.budget - stage - ids.shape[1]
            score = cost.score(arm, endpoint, self.trial.goal, remaining)
            assert torch.isfinite(score).all()
            action = int(ids[int(score.argmin()), 0])
            obs, pos = self.execute(action)
            error = self.trial.loss(pos)
            trajectory.append([stage, action, error, len(ids), arm, *pos])
            if error < self.trial.threshold:
                break
        return trajectory


@torch.inference_mode()
def assess(name, folder, pilot, start, stop):
    training, seeds = split(name, pilot)
    cost = Cost(folder, BUDGET[name], training)
    absolute, elapsed = parameters(name)
    domain = make_domain(name)
    torch.set_num_threads(2)
    for seed in seeds:
        if start is not None and seed < start or stop is not None and seed >= stop:
            continue
        output = folder / f"{seed}.csv"
        if output.exists():
            continue
        experiment = ReachSearch(domain, seed)
        results = []
        for arm in ARMS:
            begin = perf_counter()
            trace = (
                experiment.rollout_cost(arm, cost)
                if arm in HEADS
                else experiment.rollout(arm, absolute, elapsed)
            )
            results.append(
                pd.DataFrame(
                    trace,
                    columns=[
                        "stage",
                        "action",
                        "error",
                        "candidates",
                        "active",
                        *[f"state{i}" for i in range(len(trace[0]) - 5)],
                    ],
                ).assign(seed=seed, arm=arm, seconds=perf_counter() - begin)
            )
        save_csv(output, pd.concat(results, ignore_index=True))
        print(name, seed, *[round(d.error.iloc[-1], 2) for d in results], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["collect", "fit", "assess"])
    parser.add_argument("name", choices=SPLITS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    folder = OUT / args.name / "pilot" if args.pilot else OUT / args.name
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    if args.phase == "fit":
        fit(args.name, folder, args.pilot)
    else:
        {"collect": collect, "assess": assess}[args.phase](
            args.name, folder, args.pilot, args.start, args.stop
        )
