"""Choose between local model prediction and retrieval using calibrated return differences."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from icml27.contrast import bank as room_bank
from icml27.contrast import cost
from icml27.hard import distance, start_and_commands, task
from icml27.hard_lewm import setup
from icml27.hard_room import MOVES, TwoRoomEnv, layout, move, reset
from icml27.live_feedback import step_block
from icml27.released import CACHE

OUT = Path("reports/icml27/decision_calibration")
ARMS = ("model", "retrieval", "calibrated")
FEATURES = (
    "gap",
    "pair_margin",
    "empirical_advantage",
    "empirical_sd",
    "neighbor_distance",
    "neighbor_disagreement",
    "goal_distance",
)
SPLITS = {
    "room": (range(97400, 97464), range(97500, 97596)),
    "push": (range(98600, 98664), range(98700, 98796)),
}


def forecast(step, state, commands):
    n = len(commands)
    history = state[None, None, None].expand(n, 2, 1, -1)
    actions = torch.stack([torch.zeros_like(commands), commands], 1)
    return step(history, actions)[:, 0]


class Domain:
    def __init__(self, name, folder):
        self.name = name
        self.env, self.encode, self.step = setup("room" if name == "room" else "lewm")
        weight = "room" if name == "room" else "lewm"
        self.step.predictor.load_state_dict(
            torch.load(CACHE / f"tuned_{weight}_mse.pt", weights_only=True)
        )
        if name == "room":
            self.env = TwoRoomEnv()
            self.keys, self.outcomes, _, self.edges, self.routes = room_bank(
                self.env, self.encode, self.step
            )
        else:
            path = folder / "bank.npz"
            if not path.exists():
                self.collect(path)
            with np.load(path) as f:
                self.keys = torch.tensor(f["keys"])
                self.outcomes = torch.tensor(f["outcomes"])
                self.bank_commands = torch.tensor(f["commands"])
        self.scale = float(self.keys.var(0).mean().clamp_min(1e-8))

    def embed(self, observations):
        return self.encode(np.asarray(observations))[:, 0]

    def collect(self, path):
        keys, outcomes, commands = [], [], []
        for seed in range(98100, 98260):
            restart, cmd, _, _ = start_and_commands(self.env, seed)
            rng = np.random.default_rng(seed + 1000000)
            rollin = rng.integers(3, size=int(rng.integers(4)))

            def advance_to_start(restart=restart, cmd=cmd, rollin=rollin):
                _, obs, _ = restart()
                for idx in rollin:
                    obs, _ = step_block(self.env, cmd[idx])
                return obs["visual"]

            images = [advance_to_start()]
            for action in cmd:
                advance_to_start()
                images.append(step_block(self.env, action)[0]["visual"])
            z = self.embed(images)
            keys.append(z[0].numpy())
            outcomes.append(z[1:].numpy())
            commands.append(cmd)
        np.savez_compressed(
            path,
            keys=keys,
            outcomes=outcomes,
            commands=np.asarray(commands, dtype=np.float32),
        )

    def episode(self, seed):
        if self.name == "room":
            start, goal, witness = layout(seed, 1)

            def restart():
                return reset(self.env, seed, start, goal)

            def execute(command):
                state = move(self.env, command)
                return self.env.render(), state

            restart()
            for action in witness:
                execute(action)
            np.testing.assert_allclose(
                self.env.agent_position.numpy(), goal, atol=0.001
            )
            goal_image = self.env.render()

            def loss(state):
                return float(np.linalg.norm(state - goal))

            return restart, execute, MOVES, goal_image, loss, 14, 16
        reset_push, cmd, goal_image, meta = task(
            self.env, seed, require_visible_pusher=False
        )

        def restart():
            return reset_push()[1]["visual"]

        def execute(command):
            o, state = step_block(self.env, command)
            return o["visual"], state

        def loss(state):
            return float(distance(state, meta["target"]))

        return (
            restart,
            execute,
            torch.tensor(cmd, dtype=torch.float32),
            goal_image,
            loss,
            8,
            10,
        )

    def candidates(self, state, goal, destination, commands):
        key_distance = cost(self.keys, state) / self.scale
        if self.name == "push":
            orientation = (self.bank_commands - commands).square().mean((1, 2))
            key_distance = key_distance + orientation / commands.square().mean()
        d, ids = key_distance.topk(4, largest=False)
        w = (d + 1e-6).reciprocal()
        w /= w.sum()
        local = goal
        if self.name == "room":
            node = int(ids[0])
            successor = self.routes[destination, node]
            retrieval_action = (
                int(self.edges[node, successor]) if successor >= 0 else -1
            )
            if retrieval_action >= 0:
                local = self.outcomes[node, retrieval_action]
            else:
                retrieval_action = int(cost(self.outcomes[node], local).argmin())
        measured = cost(self.outcomes[ids], local)
        empirical = w @ measured
        if self.name == "push":
            retrieval_action = int(empirical.argmin())
        predicted = cost(forecast(self.step, state, commands), local)
        model_action = int(predicted.argmin())
        lo = predicted.topk(2, largest=False).values
        span = (predicted.max() - predicted.min()).clamp_min(1e-8)
        gaps = measured[:, retrieval_action] - measured[:, model_action]
        features = np.array(
            [
                float((lo[1] - lo[0]) / span),
                float((predicted[retrieval_action] - predicted[model_action]) / span),
                float((w @ gaps) / self.scale),
                float((w @ (gaps - (w @ gaps)).square()).sqrt() / self.scale),
                float(d[0]),
                float(w @ (measured.argmin(1) != model_action).float()),
                float(cost(state, local) / self.scale),
            ]
        )
        assert np.isfinite(features).all()
        return model_action, retrieval_action, features


def fit(data, features=FEATURES):
    x = data.loc[:, list(features)].to_numpy()
    y = data.advantage.to_numpy()
    if not len(x):
        return None
    # Each calibration goal contributes equal weight.
    weight = 1 / data.groupby("seed").seed.transform("size").to_numpy()
    weight /= weight.sum()
    mean = weight @ x
    scale = np.sqrt(weight @ (x - mean) ** 2).clip(1e-8)
    z = ((x - mean) / scale).clip(-5, 5)
    z_mean = weight @ z
    z -= z_mean
    bias = weight @ y
    coef = np.linalg.solve(
        z.T @ (z * weight[:, None]) + 0.10 * np.eye(z.shape[1]),
        z.T @ (weight * (y - bias)),
    )
    return mean, scale, z_mean, coef, bias


def advantage(features, reg):
    if reg is None:
        return 0.0
    mean, scale, standardized_mean, coef, bias = reg
    return float(
        (((features - mean) / scale).clip(-5, 5) - standardized_mean) @ coef + bias
    )


def terminal_return(error, threshold):
    return float(error < threshold) + 1 / (1 + error / threshold)


class Trial:
    def __init__(self, domain, seed):
        (
            self.restart,
            self.execute,
            self.commands,
            goal_image,
            self.loss,
            self.budget,
            self.threshold,
        ) = domain.episode(seed)
        self.domain = domain
        self.goal = domain.embed([goal_image])[0]
        self.destination = int(cost(domain.keys, self.goal).argmin())
        self.cache = {}
        self.predictions = 0
        self.physical_commands = 0

    def choices(self, image):
        key = image.tobytes()
        if key not in self.cache:
            state = self.domain.embed([image])[0]
            self.cache[key] = self.domain.candidates(
                state, self.goal, self.destination, self.commands
            )
            self.predictions += 1
        return self.cache[key]

    def step(self, idx):
        self.physical_commands += 1
        obs, state = self.execute(self.commands[idx].numpy())
        return obs, state

    def rollout(self, arm, reg=None, prefix=()):
        obs = self.restart()
        for action in prefix:
            obs, state = self.step(action)
        trace = []
        for _ in range(len(prefix), self.budget):
            model, retrieval, feat = self.choices(obs)
            pred = advantage(feat, reg) if arm == "calibrated" else 0.0
            action = model if arm == "model" or pred > 0 else retrieval
            obs, state = self.step(action)
            err = self.loss(state)
            trace.append((action, model, retrieval, pred, err, *feat))
            if err < self.threshold:
                break
        if not trace:
            err = self.loss(state)
        return err, trace

    def calibration(self, seed):
        base, trace = self.rollout("retrieval")
        baseline = terminal_return(base, self.threshold)
        result = []
        for t in range(0, min(len(trace), 8), 2):
            _, model, retrieval, _, _, *feat = trace[t]
            if model == retrieval:
                continue
            prefix = [item[0] for item in trace[:t]] + [model]
            # If the counterfactual action itself solved the task, stop there.
            self.restart()
            for a in prefix:
                _, state = self.step(a)
            err = self.loss(state)
            if err >= self.threshold and len(prefix) < self.budget:
                err, _ = self.rollout("retrieval", prefix=prefix)
            result.append(
                [
                    seed,
                    t,
                    base,
                    err,
                    terminal_return(err, self.threshold) - baseline,
                    *feat,
                ]
            )
        return result


def save_csv(path, frame):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


@torch.no_grad()
def run(name, pilot=False):
    folder = OUT / name / "pilot" if pilot else OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    domain = Domain(name, OUT / name)
    torch.set_num_threads(2)
    cal, test = SPLITS[name]
    if pilot:
        cal, test = [cal.start - 2, cal.start - 1], [test.start - 2, test.start - 1]
    train_rows, budgets = [], []
    for seed in cal:
        begin = perf_counter()
        trial = Trial(domain, seed)
        train_rows.extend(trial.calibration(seed))
        budgets.append(
            [seed, trial.physical_commands, trial.predictions, perf_counter() - begin]
        )
    data = pd.DataFrame(
        train_rows,
        columns=[
            "seed",
            "stage",
            "retrieval_error",
            "model_then_retrieval_error",
            "advantage",
            *FEATURES,
        ],
    )
    save_csv(folder / "calibration.csv", data)
    save_csv(
        folder / "calibration_budget.csv",
        pd.DataFrame(
            budgets, columns=["seed", "commands", "forecast_batches", "seconds"]
        ),
    )
    reg = fit(data)
    if reg is not None:
        mean, scale, standard_mean, coef, bias = reg
        np.savez(
            folder / "regression.npz",
            mean=mean,
            scale=scale,
            standard_mean=standard_mean,
            coefficient=coef,
            bias=bias,
            features=FEATURES,
        )
    print(name, "frozen", len(data), "comparisons")
    for seed in test:
        path = folder / f"{seed}.csv"
        if path.exists():
            continue
        trial = Trial(domain, seed)
        rows = []
        for arm in ARMS:
            _, trace = trial.rollout(arm, reg)
            rows.extend([[seed, arm, t, *row] for t, row in enumerate(trace)])
        save_csv(
            path,
            pd.DataFrame(
                rows,
                columns=[
                    "seed",
                    "arm",
                    "stage",
                    "action",
                    "model",
                    "retrieval",
                    "advantage",
                    "error",
                    *FEATURES,
                ],
            ),
        )
        print(
            name,
            seed,
            *[round(max(r for r in rows if r[1] == arm)[7], 2) for arm in ARMS],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name", choices=SPLITS)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    run(args.name, args.pilot)
