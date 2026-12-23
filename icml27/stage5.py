"""Frozen-data collection, matched planner fitting, and paired Stage 5 assessment."""

import argparse
import hashlib
import json
import os
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from icml27.path_c import feature, loss_for, net
from icml27.planning_diagnosis import sequences
from icml27.stage5_domains import BUDGET, HORIZON, THRESHOLD, Benchmark

PANELS = ("room", "push", "wall", "reacher")
ARMS = (
    "reach",
    "temporal",
    "trm",
    "graph",
    "raw",
    "bc",
    "retrieval",
    "observed",
    "uncensored",
)
PRIMARY = ("temporal", "trm", "graph")
GRAPH_SOURCE = Path(
    "/private/tmp/icml27ref/graph-anchors-main/graph_anchors/paa_cost.py"
)
GRAPH_SHA = "17e90d6a76ce624c9c449b32542af6687c66d933449dec2fb0bd2aa6c961af83"
SEED = 27122027


def split(name, pilot=False):
    offset = 1000 * PANELS.index(name)
    train, test = 120000 + offset, 124000 + offset
    if pilot:
        return range(train - 2, train), range(test - 2, test)
    return range(train, train + 128), range(test, test + 320)


def write_json(path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def budget(name, seed):
    return 7 if name == "wall" and seed % 4 < 2 else BUDGET[name]


def proposal(name, seed, moves, stage):
    h = min(budget(name, seed) - stage, HORIZON[name])
    rng = np.random.default_rng(np.random.SeedSequence([SEED, seed, stage]))
    return torch.from_numpy(sequences(moves, h, rng))


class Planner:
    def __init__(self, benchmark, task, seed):
        self.bench, self.task, self.seed = benchmark, task, seed
        self.encode = cache(self._encode)
        self.predict = cache(self._predict)
        self.goal = self.get_latent(task.goal)
        self.g = benchmark.project(self.goal)

    def close(self):
        self.encode.cache_clear()
        self.predict.cache_clear()

    def _encode(self, image, shape, dtype, prop):
        x = np.frombuffer(image, dtype=dtype).reshape(shape)
        y = np.frombuffer(prop, dtype=np.float32)
        return self.bench.latent((x, y))[0]

    def key(self, obs):
        x, y = obs
        return x.tobytes(), x.shape, x.dtype.str, np.asarray(y, np.float32).tobytes()

    def get_latent(self, obs):
        return self.encode(*self.key(obs))

    def _predict(self, key, stage):
        z = self.encode(*key)
        ids = proposal(self.bench.name, self.seed, len(self.task.commands), stage)
        native = self.bench.predict(z, self.task.commands[ids], native=True)
        raw = (native[:, -1] - self.goal).square().mean((-2, -1))
        return ids, self.bench.project(z), self.bench.project(native), raw

    def rollout(self, arm, fit=None):
        obs = self.task.restart()
        count = budget(self.bench.name, self.seed)
        traces = []
        for stage in range(count):
            start = perf_counter()
            if arm in ("bc", "retrieval"):
                z = self.bench.project(self.get_latent(obs))
                a = fit.action(arm, z[None], self.g)
                candidates = 0
            else:
                ids, z, pred, raw = self.predict(self.key(obs), stage)
                remaining = count - stage - ids.shape[1]
                cost = (
                    raw
                    if arm == "raw"
                    else fit.score(arm, z, pred, self.g, raw, remaining)
                )
                if not torch.isfinite(cost).all():
                    raise FloatingPointError((self.bench.name, self.seed, stage, arm))
                a = int(ids[int(cost.argmin()), 0])
                candidates = len(ids)
            planning = perf_counter() - start
            obs, state = self.task.move(self.task.commands[a])
            error = self.task.error(state, self.task.target)
            traces.append([a, error, candidates, planning, np.asarray(state).tolist()])
            if error < THRESHOLD[self.bench.name]:
                break
        return traces


def labels(prefix, states, targets, task, name):
    index = {path: i for i, path in enumerate(prefix)}
    never = BUDGET[name] + 1
    hits = np.full((len(prefix), len(targets)), never)
    window = np.zeros(len(prefix), dtype=np.int64)
    good_action = np.full(hits.shape, -1)
    for path in sorted(prefix, key=len, reverse=True):
        i = index[path]
        at_goal = [task.error(states[i], g) < THRESHOLD[name] for g in targets]
        hits[i, at_goal] = 0
        if path:
            parent = index[path[:-1]]
            better = hits[i] + 1 < hits[parent]
            hits[parent, better] = hits[i, better] + 1
            good_action[parent, better] = path[-1]
            window[parent] = max(window[parent], window[i] + 1)
    good_action[hits == 0] = -1
    known = hits != never
    assert (hits[known] <= np.broadcast_to(window[:, None], hits.shape)[known]).all()
    return hits, window, good_action


@torch.inference_mode()
def record(bench, seed, target_file):
    task = bench.task(seed)
    planner = Planner(bench, task, seed)
    raw = [line[0] for line in planner.rollout("raw")]
    planner.close()
    rng = np.random.default_rng(seed + 259107)
    paths = [task.witness, raw]
    for t in rng.choice(len(task.witness), 4, replace=False):
        edit = list(task.witness)
        others = [a for a in range(len(task.commands)) if a != edit[t]]
        edit[t] = int(rng.choice(others))
        paths.append(edit)
    paths.extend(rng.integers(len(task.commands), size=(2, len(task.witness))).tolist())

    tree = {(): (task.restart(), task.start)}
    goals, targets = [task.goal], [task.target]
    for path in paths:
        task.restart()
        prefix = ()
        for a in path:
            obs, state = task.move(task.commands[a])
            prefix += (a,)
            if prefix in tree:
                np.testing.assert_allclose(state, tree[prefix][1], atol=1e-6, rtol=0)
            else:
                tree[prefix] = (obs, state)
        if not any(np.array_equal(state, g) for g in targets):
            goals.append(bench.hindsight(obs))
            targets.append(state)

    prefix = list(tree)
    index = {p: i for i, p in enumerate(prefix)}
    obs, state = zip(*tree.values())
    hits, window, acts = labels(prefix, state, targets, task, bench.name)
    if hits[0, 0] > BUDGET[bench.name]:
        raise ValueError(f"Witness failed for {bench.name}/{seed}")
    data = torch.cat([bench.latent(*obs[s : s + 8]) for s in range(0, len(obs), 8)])
    projected = bench.project(data)
    imagined = projected.clone()
    horizon = HORIZON[bench.name]
    for h in range(1, horizon + 1):
        ids = [i for i, p in enumerate(prefix) if min(len(p), horizon) == h]
        if not ids:
            continue
        anc = [index[prefix[i][:-h]] for i in ids]
        actions = torch.tensor([prefix[i][-h:] for i in ids])
        imagined[ids] = bench.predict(data[anc], task.commands[actions])[:, -1]

    traces = np.full((len(paths), BUDGET[bench.name] + 1), -1, dtype=np.int64)
    for i, path in enumerate(paths):
        traces[i, : len(path) + 1] = [
            index[tuple(path[:t])] for t in range(len(path) + 1)
        ]
    tmp = target_file.with_name(target_file.stem + f".{os.getpid()}.partial.npz")
    np.savez_compressed(
        tmp,
        obs=projected.numpy(),
        imagined=imagined.numpy(),
        goals=bench.project(bench.latent(*goals)).numpy(),
        hit=hits,
        window=window,
        actions=acts,
        paths=traces,
        states=np.asarray(state),
        moves=len(task.commands),
    )
    tmp.replace(target_file)


def train_tree(folder, name, seeds):
    x, hit, window, real, bc_x, bc_y = [], [], [], [], [], []
    z, states, trajectories, moves = [], [], [], set()
    goals_count = 0
    for seed in seeds:
        with np.load(folder / f"{seed}_data.npz") as data:
            obs, imaginary, goals = (
                torch.from_numpy(data[key]) for key in ("obs", "imagined", "goals")
            )
            t, w, a = (
                torch.from_numpy(data[key]) for key in ("hit", "window", "actions")
            )
            # Uninformative zero-length censoring contributes no likelihood or regression signal.
            valid = (t <= BUDGET[name]) | (w[:, None] > 0)
            g = goals.expand(len(obs), -1, -1)
            for values, is_real in ((obs, True), (imaginary, False)):
                use = valid.clone()
                if not is_real:
                    use[0] = False
                x.append(feature(values[:, None].expand_as(g)[use], g[use]))
                hit.append(t[use])
                window.append(w[:, None].expand_as(t)[use])
                real.append(torch.full((int(use.sum()),), is_real))
            good = a >= 0
            bc_x.append(feature(obs[:, None].expand_as(g)[good], g[good]))
            bc_y.append(a[good])
            offset = sum(len(value) for value in z)
            trajectories.extend(path[path >= 0] + offset for path in data["paths"])
            z.append(obs)
            states.append(data["states"])
            moves.add(int(data["moves"]))
            goals_count += len(goals)
    assert len(moves) == 1
    return (
        tuple(map(torch.cat, (x, hit, window, real, bc_x, bc_y, z))),
        np.concatenate(states),
        trajectories,
        moves.pop(),
        goals_count,
    )


def trm_features(z, g):
    d = z - g
    return torch.cat((z, g, d, d.abs()), dim=-1)


def trm_network(width):
    return nn.Sequential(
        nn.Linear(4 * width, 256),
        nn.SiLU(),
        nn.Linear(256, 256),
        nn.SiLU(),
        nn.Linear(256, 1),
        nn.Softplus(),
    )


def sample_trm(states, paths, name, size):
    rng = np.random.default_rng(SEED)
    lengths = np.asarray([len(x) for x in paths])
    chosen = rng.integers(len(paths), size=size)
    lag = rng.integers(1, lengths[chosen])
    start = rng.integers(0, lengths[chosen] - lag)
    i = np.array([paths[p][s] for p, s in zip(chosen, start)])
    j = np.array([paths[p][s + l] for p, s, l in zip(chosen, start, lag)])
    reverse = rng.random(size) < 0.5
    u, v = np.where(reverse, j, i), np.where(reverse, i, j)
    distance = lag * 5
    if name == "push":
        delta = states[u, :5] - states[v, :5]
        delta[:, 4] = (np.rad2deg(delta[:, 4]) + 180) % 360 - 180
        distance = np.linalg.norm(delta, axis=1)
    return u, v, torch.tensor(distance / 224, dtype=torch.float32)


def optimize(model, source_count, objective, steps, decay):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=decay)
    rng = np.random.default_rng(SEED)
    losses, log = [], []
    for i in range(steps):
        idx = rng.integers(source_count, size=256)
        loss = objective(model, idx)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach().item())
        if (i + 1) % 64 == 0 or i + 1 == steps:
            log.append([i + 1, float(np.mean(losses))])
            losses.clear()
    return log


def fit(name, folder, pilot):
    training, _ = split(name, pilot)
    (x, hit, window, real, bc_x, bc_y, z), states, paths, moves, goals = train_tree(
        folder, name, training
    )
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = ((x - mean) / scale).clamp(-5, 5)
    bc_x = ((bc_x - mean) / scale).clamp(-5, 5)
    outputs = BUDGET[name] + 2
    logs, paths_out = {}, []
    steps = 16 if pilot else 2560
    for arm in ("reach", "temporal", "observed", "uncensored", "bc", "trm"):
        torch.manual_seed(SEED)
        start = perf_counter()
        if arm == "trm":
            model = trm_network(z.shape[1])
            a, b, cost = sample_trm(states, paths, name, 1024 if pilot else 100_000)

            def objective(m, ix, a=a, b=b, cost=cost):
                return F.smooth_l1_loss(
                    m(trm_features(z[a[ix]], z[b[ix]]))[:, 0], cost[ix]
                )

            n = len(cost)
        elif arm == "bc":
            model = net(x.shape[1], moves)

            def objective(m, ix):
                return F.cross_entropy(m(bc_x[ix]), bc_y[ix])

            n = len(bc_y)
        else:
            model = net(x.shape[1], 1 if arm == "temporal" else outputs)
            if arm == "observed":
                rows = torch.where(real)[0]
            elif arm == "uncensored":
                rows = torch.where(hit <= BUDGET[name])[0]
            else:
                rows = torch.arange(len(hit))

            def objective(m, ix, rows=rows, arm=arm):
                ids = rows[ix]
                return loss_for(arm, m(x[ids]), hit[ids], window[ids], BUDGET[name])

            n = len(rows)
        log = optimize(model, n, objective, steps, 0.0001 if arm == "trm" else 0.01)
        file = folder / f"{arm}.pt"
        torch.save(model.state_dict(), file)
        paths_out.append(file)
        logs[arm] = {
            "examples": n,
            "training_seconds": perf_counter() - start,
            "loss": log,
        }
        print(name, arm, n, round(log[-1][1], 5), flush=True)
    norm = folder / "normalize.npz"
    np.savez(norm, mean=mean.numpy(), scale=scale.numpy(), moves=moves)
    retrieval = folder / "retrieval.npz"
    np.savez_compressed(retrieval, features=bc_x.numpy(), action=bc_y.numpy())
    bank = folder / "graph_bank.npz"
    np.savez_compressed(
        bank,
        emb=z[np.concatenate(paths)].numpy(),
        ep=np.repeat(np.arange(len(paths)), [len(x) for x in paths]),
        step=np.concatenate([np.arange(len(x)) * 5 for x in paths]),
    )
    write_json(
        folder / "fit.json",
        {
            "training_seeds": list(training),
            "source_states": len(z),
            "goals": goals,
            "source_trajectories": len(paths),
            "training": logs,
            "source_checksums": {
                str(s): digest(folder / f"{s}_data.npz") for s in training
            },
            "checksums": {
                p.name: digest(p) for p in [*paths_out, norm, bank, retrieval]
            },
        },
    )


def graph_model(folder, name):
    if digest(GRAPH_SOURCE) != GRAPH_SHA:
        raise ValueError("Graph Anchors source does not match the protocol")
    code = GRAPH_SOURCE.read_text().replace(".cuda()", ".cpu()")
    namespace = {"__name__": "stage5_graph_anchors"}
    # The bytes are digest-checked above, and the only source edit is device placement.
    exec(compile(code, str(GRAPH_SOURCE), "exec"), namespace)  # noqa: S102
    span, switch = (2, 3) if name == "push" else (6, 1)
    return namespace["PAAGoalCost"](
        folder / "graph_bank.npz",
        mode="fixed",
        span=span,
        switch=switch,
        agg="min",
    )


class Fitted:
    def __init__(self, folder, name, pilot):
        self.name = name
        spec = json.loads((folder / "fit.json").read_text())
        if list(split(name, pilot)[0]) != spec["training_seeds"]:
            raise ValueError("Training split differs from frozen protocol")
        for file, checksum in spec["checksums"].items():
            if digest(folder / file) != checksum:
                raise ValueError(f"Frozen fit mismatch for {name}/{file}")
        with np.load(folder / "normalize.npz") as data:
            self.mean = torch.from_numpy(data["mean"])
            self.scale = torch.from_numpy(data["scale"])
            moves = int(data["moves"])
        width = self.mean.numel()
        self.models = {}
        for arm in ("reach", "temporal", "observed", "uncensored", "bc", "trm"):
            outputs = {"temporal": 1, "bc": moves}.get(arm, BUDGET[name] + 2)
            model = trm_network(width // 3) if arm == "trm" else net(width, outputs)
            model.load_state_dict(torch.load(folder / f"{arm}.pt", weights_only=True))
            self.models[arm] = model.eval()
        with np.load(folder / "retrieval.npz") as data:
            self.memory = torch.from_numpy(data["features"])
            self.actions = torch.from_numpy(data["action"])
        self.moves = moves
        self.graph = graph_model(folder, name)

    def normalized(self, value, goal):
        x = feature(value, goal.expand_as(value))
        return ((x - self.mean) / self.scale).clamp(-5, 5)

    def learned(self, arm, value, goal):
        return self.models[arm](self.normalized(value, goal))

    def action(self, arm, value, goal):
        if arm == "bc":
            return int(self.learned(arm, value, goal).argmax())
        distance = (self.memory - self.normalized(value, goal)).square().mean(1)
        nearest, neighbors = distance.topk(min(5, len(distance)), largest=False)
        votes = torch.bincount(
            self.actions[neighbors],
            weights=(nearest + 0.01).reciprocal(),
            minlength=self.moves,
        )
        return int(votes.argmax())

    def score(self, arm, start, future, goal, raw, remaining):
        terminal = future[:, -1]
        if arm == "graph":
            history = torch.cat((start.expand(len(future), 1, -1), future), 1)
            return self.graph(
                {
                    "predicted_emb": history[None],
                    "goal_emb": goal[None, None],
                    "pixels": torch.empty((1, len(future), 1)),
                }
            )[0]
        if arm == "trm":
            values = self.models[arm](trm_features(terminal, goal.expand_as(terminal)))[
                :, 0
            ]
            if self.name == "push":
                raw = (raw - raw.mean()) / raw.std(unbiased=False).clamp_min(1e-8)
                values = (values - values.mean()) / values.std(
                    unbiased=False
                ).clamp_min(1e-8)
                return raw + values
            return values
        logits = self.learned(arm, terminal, goal)
        if arm == "temporal":
            return torch.expm1(logits[:, 0].clamp(0, 6))
        survival = (1 - logits.softmax(1).cumsum(1)).clamp_min(0)
        return survival[:, : remaining + 1].sum(1)


@torch.inference_mode()
def assess(bench, folder, seeds, pilot):
    if not pilot:
        lock = json.loads((folder.parent / "freeze.json").read_text())
        if lock["fits"][bench.name] != digest(folder / "fit.json"):
            raise ValueError("Confirmation requires the pretest locked fit")
        if lock["protocol"] != digest(Path("docs/ICML_STAGE5_PROTOCOL.md")):
            raise ValueError("Protocol changed after pretest freeze")
    scorers = Fitted(folder, bench.name, pilot)
    for seed in seeds:
        target = folder / f"{seed}_eval.json"
        if target.exists():
            continue
        start = perf_counter()
        task = bench.task(seed)
        planner = Planner(bench, task, seed)
        # Balance the cost of filling the shared forecast cache across methods.
        order = np.roll(ARMS, seed % len(ARMS)).tolist()
        runs = {arm: planner.rollout(arm, scorers) for arm in order}
        planner.close()
        write_json(
            target,
            {
                "seed": seed,
                "panel": bench.name,
                "target": task.target.tolist(),
                "start": task.start.tolist(),
                "budget": budget(bench.name, seed),
                "threshold": THRESHOLD[bench.name],
                "witness": task.witness,
                "runs": runs,
                "seconds": perf_counter() - start,
            },
        )
        print(bench.name, seed, round(perf_counter() - start, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("collect", "fit", "test"))
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.out / args.panel
    out.mkdir(parents=True, exist_ok=True)
    training, testing = split(args.panel, args.pilot)
    if args.operation == "fit":
        fit(args.panel, out, args.pilot)
    else:
        bench = Benchmark(args.panel)
        if args.operation == "test":
            assess(bench, out, testing[args.offset :: args.stride], args.pilot)
        else:
            for seed in training[args.offset :: args.stride]:
                file = out / f"{seed}_data.npz"
                if not file.exists():
                    start = perf_counter()
                    record(bench, seed, file)
                    print(
                        args.panel, seed, round(perf_counter() - start, 2), flush=True
                    )


if __name__ == "__main__":
    main()
