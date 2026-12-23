"""Train matched visual cost heads with absolute and within-state difference objectives."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from icml27.decision_calibration import save_csv
from icml27.hard import task as push_task
from icml27.hard_room import layout
from icml27.planning_diagnosis import MatchedSearch, make_domain, mean_square, sequences

OUT = Path("reports/icml27/path_b")
SPLITS = {
    "room": (range(110000, 110128), range(111000, 111096)),
    "push": (range(112000, 112128), range(113000, 113096)),
}
HORIZONS = {"room": {"model": 2, "empirical": 3}, "push": {"model": 3, "empirical": 2}}
HEADS = ("absolute", "difference")
FIXED = ("model", "empirical", "retrieval", "elapsed")
ARMS = (*FIXED, *HEADS)
THRESHOLD = {"room": 16, "push": 10}
MAX = 24


def pair_center(x, mask):
    return x - (x * mask).sum(-1, keepdims=True) / mask.sum(-1, keepdims=True)


def cost_head(n):
    return nn.Sequential(
        nn.Linear(n, 96),
        nn.LayerNorm(96),
        nn.SiLU(),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Linear(48, 1),
    )


def offline_label(env, goal, pos):
    direct = np.linalg.norm(pos - goal)
    left, right = (
        env.wall_pos - env.wall_thickness // 2,
        env.wall_pos + env.wall_thickness // 2,
    )
    if (pos[0] - env.wall_pos) * (goal[0] - env.wall_pos) >= 0:
        return direct
    low = np.clip(pos[0], left, right)
    high = np.clip(goal[0], left, right)
    ys = float(env.door_positions[0]) + np.linspace(
        -float(env.door_sizes[0]), float(env.door_sizes[0]), 17
    )
    return float(
        np.min(
            np.hypot(pos[0] - low, pos[1] - ys)
            + abs(low - high)
            + np.hypot(goal[0] - high, goal[1] - ys)
        )
    )


class Search(MatchedSearch):
    def __init__(self, domain, seed):
        super().__init__(domain, seed)
        self.seed = seed
        self.horizons = HORIZONS[domain.name]
        self.plans = {}
        self.commands = 0

    def execute(self, i):
        self.commands += 1
        return self.trial.step(i)

    def restore(self, path):
        obs = self.trial.restart()
        pos = None
        for i in path:
            obs, pos = self.execute(i)
        return obs, pos

    def plan(self, obs, stage, horizon):
        key, z = self.state(obs)
        h = min(horizon, self.trial.budget - stage)
        addr = (key, stage, h)
        if addr not in self.plans:
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, stage, h, 2027])
            )
            ids = sequences(len(self.trial.commands), h, rng)
            actions = self.trial.commands[ids]
            p = self.imagined(z, actions)[:, -1]
            e = self.measured_memory(z, ids)[:, -1]
            g = self.trial.goal
            anchor = self.goal(z, "local") if self.domain.name == "room" else g
            coords = z.expand(len(ids), -1)
            rel = (g - z).expand_as(coords)
            local = (anchor - z).expand_as(coords)
            acts = torch.zeros(len(ids), 3, 2)
            acts[:, :h] = actions
            commands = torch.zeros(len(ids), 3, len(self.trial.commands))
            commands[:, :h] = torch.nn.functional.one_hot(
                torch.as_tensor(ids), num_classes=len(self.trial.commands)
            )
            cost = torch.stack(
                [
                    mean_square(p, g),
                    mean_square(e, g),
                    mean_square(p, anchor),
                    mean_square(e, anchor),
                    mean_square(p, z),
                    mean_square(e, z),
                ],
                dim=1,
            )
            stats = torch.tensor([h / 3, stage / (self.trial.budget - 1)]).expand(
                len(ids), -1
            )
            features = torch.cat(
                [
                    coords,
                    rel,
                    local,
                    p - z,
                    e - z,
                    acts.flatten(1),
                    commands.flatten(1),
                    cost,
                    stats,
                ],
                1,
            )
            self.plans[addr] = (ids, features, cost[:, :2])
        return self.plans[addr]

    def rollout(self, arm, fitted=None, elapsed=np.inf):
        obs = self.trial.restart()
        trajectory = []
        active = arm
        for stage in range(self.trial.budget):
            horizon = self.horizons["empirical" if arm == "empirical" else "model"]
            if arm == "retrieval" or arm == "elapsed" and active != "model":
                _, retrieved, _ = self.trial.choices(obs)
            else:
                retrieved = -1
            if arm == "retrieval":
                a = retrieved
                measured = 0
            else:
                ids, feats, costs = self.plan(obs, stage, horizon)
                measured = len(ids)
                if arm in HEADS:
                    values = fitted(arm, feats)
                else:
                    values = costs[:, int(arm == "empirical")]
                proposal = int(ids[int(values.argmin()), 0])
                if arm == "elapsed" and active != "model":
                    if (
                        stage / (self.trial.budget - 1) >= elapsed
                        and proposal != retrieved
                    ):
                        active = "model"
                    else:
                        proposal = retrieved
                a = proposal
            obs, pos = self.execute(a)
            error = self.trial.loss(pos)
            trajectory.append(
                [
                    stage,
                    a,
                    error,
                    measured,
                    "retrieval" if active == "elapsed" else active,
                    *pos,
                ]
            )
            if error < self.trial.threshold:
                break
        return trajectory

    def labels(self, prefix, ids):
        if self.domain.name == "room":
            goal = np.array(layout(self.seed, True)[1])
            label = lambda y: offline_label(self.domain.env, goal, y)
        else:
            label = self.trial.loss
        costs = []
        for seq in ids:
            self.restore(prefix)
            for a in seq:
                _, state = self.execute(int(a))
                if self.trial.loss(state) < self.trial.threshold:
                    break
            costs.append(label(state) / self.trial.threshold)
        return torch.as_tensor(costs, dtype=torch.float32)

    def training_groups(self):
        trial = self.trial
        rollin = self.rollout("retrieval" if self.seed % 2 else "model")
        if self.domain.name == "room":
            lookup = {tuple(u.tolist()): i for i, u in enumerate(trial.commands)}
            witness = [lookup[a] for a in layout(self.seed, True)[2]]
        else:
            witness = push_task(
                self.domain.env, self.seed, require_visible_pusher=False
            )[3]["witness"].tolist()
        early = [row[1] for row in rollin[: min(2, len(rollin) - 1)]]
        prefixes = [[], early, witness[: max(1, len(witness) - 3)], witness[:-1]]
        for indices in dict.fromkeys(tuple(p) for p in prefixes):
            obs, state = self.restore(indices)
            if state is not None and trial.loss(state) < trial.threshold:
                continue
            ids, x, _ = self.plan(obs, len(indices), self.horizons["model"])
            yield x, self.labels(indices, ids), len(indices)


def split(name, pilot):
    training, test = SPLITS[name]
    if pilot:
        return range(training.start - 2, training.start), range(
            test.start - 2, test.start
        )
    return training, test


def archive(path, **tensors):
    temporary = path.with_suffix(f".{os.getpid()}.partial.npz")
    np.savez_compressed(temporary, **tensors)
    temporary.replace(path)


@torch.no_grad()
def collect(name, folder, pilot, start, stop):
    domain = make_domain(name)
    torch.set_num_threads(2)
    seeds, _ = split(name, pilot)
    for seed in seeds:
        if start is not None and seed < start or stop is not None and seed >= stop:
            continue
        path = folder / f"{seed}_train.npz"
        if path.exists():
            continue
        probe = Search(domain, seed)
        rows = list(probe.training_groups())
        count = len(rows)
        x = np.zeros((count, MAX, rows[0][0].shape[1]), dtype=np.float32)
        y = np.zeros((count, MAX), dtype=np.float32)
        mask = np.zeros_like(y, dtype=bool)
        for i, (feats, truth, _) in enumerate(rows):
            n = len(feats)
            x[i, :n], y[i, :n], mask[i, :n] = feats.numpy(), truth.numpy(), True
        assert np.isfinite(x).all() and np.isfinite(y).all()
        archive(
            path,
            x=x,
            y=y,
            mask=mask,
            stage=[r[2] for r in rows],
            commands=probe.commands,
        )
        print(name, "collected", seed, count, int(mask.sum()), flush=True)


def fit(name, folder, pilot):
    if (folder / "normalize.npz").exists():
        raise FileExistsError(f"Already fitted: {folder}")
    training, _ = split(name, pilot)
    x, y, mask = [], [], []
    ledger = []
    for seed in training:
        path = folder / f"{seed}_train.npz"
        with np.load(path) as f:
            ledger.append(
                [
                    seed,
                    len(f["x"]),
                    int(f["mask"].sum()),
                    int(f["commands"]),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                ]
            )
            x.append(f["x"])
            y.append(f["y"])
            mask.append(f["mask"])
    x, y, mask = [torch.as_tensor(np.concatenate(a)) for a in (x, y, mask)]
    assert (
        torch.isfinite(x).all() and torch.isfinite(y).all() and mask.sum(1).ge(2).all()
    )
    mean = x[mask].mean(0)
    scale = x[mask].std(0, unbiased=False).clamp_min(1e-5)
    z = ((x - mean) / scale).clamp(-5, 5)
    y = (y - y[mask].mean()) / y[mask].std(unbiased=False).clamp_min(1e-5)
    stats = []
    for arm in HEADS:
        torch.manual_seed(20271201)
        net = cost_head(x.shape[-1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
        rng = np.random.default_rng(20271201)
        for epoch in range(48):
            for ids in np.array_split(rng.permutation(len(z)), max(1, len(z) // 16)):
                m = mask[ids]
                errors = net(z[ids]).squeeze(-1) - y[ids]
                if arm == "difference":
                    errors = pair_center(errors, m)
                loss = ((errors.square() * m).sum(1) / m.sum(1)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 5.0, error_if_nonfinite=True
                )
                optimizer.step()
            with torch.no_grad():
                residual = net(z).squeeze(-1) - y
                for objective, r in [
                    ("absolute", residual),
                    ("difference", pair_center(residual, mask)),
                ]:
                    stats.append(
                        [
                            arm,
                            epoch + 1,
                            objective,
                            ((r.square() * mask).sum(1) / mask.sum(1)).mean().item(),
                        ]
                    )
        torch.save(net.state_dict(), folder / f"{arm}.pt")
    archive(
        folder / "normalize.npz",
        mean=mean.numpy(),
        scale=scale.numpy(),
        seeds=list(training),
    )
    save_csv(
        folder / "training.csv",
        pd.DataFrame(stats, columns=["arm", "epoch", "objective", "loss"]),
    )
    save_csv(
        folder / "train_goals.csv",
        pd.DataFrame(
            ledger, columns=["seed", "groups", "labels", "commands", "sha256"]
        ),
    )
    print(
        name,
        len(training),
        "training goals",
        len(z),
        "state groups",
        int(mask.sum()),
        "cost labels",
    )


def heads(folder):
    with np.load(folder / "normalize.npz") as f:
        mean, scale = torch.tensor(f["mean"]), torch.tensor(f["scale"])
    nets = {}
    for name in HEADS:
        net = cost_head(len(mean))
        net.load_state_dict(
            torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True),
            strict=True,
        )
        nets[name] = net.eval()

    def score(name, x):
        return nets[name](((x - mean) / scale).clamp(-5, 5))[:, 0]

    return score


@torch.no_grad()
def assess(name, folder, pilot, start, stop):
    training, seeds = split(name, pilot)
    with np.load(folder / "normalize.npz") as f:
        np.testing.assert_array_equal(f["seeds"], list(training))
    domain = make_domain(name)
    torch.set_num_threads(2)
    trained = heads(folder)
    cutoff = json.loads(
        Path(f"reports/icml27/single_switch/{name}/fit.json").read_text()
    )["thresholds"]["elapsed"]
    elapsed = float(cutoff) if cutoff is not None else np.inf
    for seed in seeds:
        if start is not None and seed < start or stop is not None and seed >= stop:
            continue
        result = folder / f"{seed}.csv"
        ranking = folder / f"{seed}_rank.csv"
        if result.exists() and ranking.exists():
            continue
        probe = Search(domain, seed)
        frames = []
        for arm in ARMS:
            since = perf_counter()
            trace = probe.rollout(arm, trained, elapsed)
            frames.append(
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
                ).assign(seed=seed, arm=arm, seconds=perf_counter() - since)
            )
        save_csv(result, pd.concat(frames, ignore_index=True))
        # Read out privileged candidate costs only after all closed-loop episodes have finished.
        obs = probe.trial.restart()
        ids, x, c = probe.plan(obs, 0, probe.horizons["model"])
        truth = probe.labels((), ids)
        frame = pd.DataFrame(
            {
                "seed": seed,
                "index": np.arange(len(ids)),
                "sequence": [" ".join(map(str, a)) for a in ids],
                "oracle": truth.numpy(),
                "model": c[:, 0].numpy(),
                "empirical": c[:, 1].numpy(),
                **{n: trained(n, x).numpy() for n in HEADS},
            }
        )
        save_csv(ranking, frame)
        print(
            name,
            "assessment",
            seed,
            *[round(float(f.error.iloc[-1]), 2) for f in frames],
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=["collect", "fit", "assess"])
    cli.add_argument("name", choices=SPLITS)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--start", type=int)
    cli.add_argument("--stop", type=int)
    args = cli.parse_args()
    folder = OUT / args.name / "pilot" if args.pilot else OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.phase == "fit":
        fit(args.name, folder, args.pilot)
    else:
        {"collect": collect, "assess": assess}[args.phase](
            args.name, folder, args.pilot, args.start, args.stop
        )
