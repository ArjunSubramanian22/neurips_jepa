"""Predict fixed-policy outcome differences from the first observed state and goal."""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from icml27.decision_calibration import save_csv, terminal_return
from icml27.dino import module, ref
from icml27.hard import distance, task
from icml27.hard_lewm import setup as load_lewm
from icml27.hard_room import MOVES, TwoRoomEnv, layout, move, reset
from icml27.live_feedback import step_block
from icml27.released import load as load_dino

OUT = Path("reports/icml27/path_e")
SPLITS = {
    "room_lewm": range(100000, 100128),
    "push_lewm": range(101000, 101128),
    "push_dino": range(102000, 102096),
    "wall_dino": range(103000, 103096),
}
BANK_SEEDS = {
    "room": range(104000, 104128),
    "push": range(105000, 105128),
    "wall": range(106000, 106128),
}
TRAIN = ("room_lewm", "push_lewm")
TEST = ("push_dino", "wall_dino")
FEATURES = (
    "retrieval_support",
    "model_support",
    "model_margin",
    "retrieval_margin",
    "state_novelty",
    "goal_novelty",
    "goal_distance",
    "rank_agreement",
)


def visual(observation, proprio=None):
    return observation, np.zeros(4, dtype=np.float32) if proprio is None else proprio


@dataclass
class Episode:
    restart: Callable
    execute: Callable
    commands: torch.Tensor
    goal: tuple
    error: Callable
    budget: int
    threshold: float
    condition: str


def room_episode(env, seed, far):
    start, goal, witness = layout(seed, far)
    reset(env, seed, start, goal)
    if not far:
        witness = witness[:2]
    for u in witness:
        end = move(env, u)
    if far:
        np.testing.assert_allclose(end, goal, atol=0.001)
    target = end.copy()
    goal_frame = visual(env.render())

    def restart():
        return visual(reset(env, seed, start, target))

    def execute(u):
        state = move(env, u)
        return visual(env.render()), state

    return Episode(
        restart,
        execute,
        MOVES,
        goal_frame,
        lambda y: float(np.linalg.norm(y - target)),
        14 if far else 6,
        16,
        "far" if far else "near",
    )


def push_episode(env, seed, far):
    start, cmd, goal, meta = task(env, seed, require_visible_pusher=False, hidden=far)

    def restart():
        obs = start()[1]
        return visual(obs["visual"], obs["proprio"])

    def execute(u):
        obs, state = step_block(env, u)
        return visual(obs["visual"], obs["proprio"]), state

    return Episode(
        restart,
        execute,
        torch.as_tensor(cmd, dtype=torch.float32),
        visual(goal),
        lambda y: float(distance(y, meta["target"])),
        len(meta["witness"]),
        10,
        "hidden" if far else "visible",
    )


def wall_environment():
    import torchvision.transforms.functional as transforms

    sys.path.insert(0, str(ref))
    from evals.simu_env_planning.envs.wall_gym_wrap import DEFAULT_CFG, DotWall

    env = DotWall(rng=np.random.default_rng(7), wall_config=DEFAULT_CFG, device="cpu")
    assert (int(env.wall_x), int(env.hole_y)) == (32, 30)

    def observe(o):
        rgb = (
            transforms.resize(o["visual"], [224, 224])
            .permute(1, 2, 0)
            .contiguous()
            .numpy()
        )
        return rgb, o["proprio"].numpy()

    return env, observe


def wall_setup(device="cpu"):
    from dinov2.hub.backbones import dinov2_vits14

    env, observe = wall_environment()
    weights = torch.load(
        "/private/tmp/icml-wall.pth.tar", map_location="cpu", weights_only=True
    )
    encoder = dinov2_vits14(pretrained=False)
    encoder.load_state_dict(
        torch.load("/private/tmp/icml27-enc.pt", weights_only=True), strict=True
    )
    encoder.to(device).eval()
    predictor = module("app/plan_common/models/vit.py").ViTPredictor(
        num_patches=256,
        num_frames=4,
        dim=404,
        depth=6,
        heads=16,
        mlp_dim=2048,
        dropout=0.1,
    )
    predictor.load_state_dict(
        {k.removeprefix("module."): v for k, v in weights["predictor"].items()},
        strict=True,
    )
    predictor.to(device).eval()
    linear_weights = {
        key: (
            weights[key + "_encoder"]["module.patch_embed.weight"][:, :, 0].to(device),
            weights[key + "_encoder"]["module.patch_embed.bias"].to(device),
        )
        for key in ("action", "proprio")
    }

    def linear(x, key):
        return torch.nn.functional.linear(x.to(device), *linear_weights[key])

    def encode(images, states):
        pixels = torch.tensor(images).permute(0, 3, 1, 2).float() / 127.5 - 1
        z = torch.cat(
            [
                encoder.forward_features(x.to(device))["x_norm_patchtokens"]
                for x in pixels.split(8)
            ]
        )
        p = linear(
            (torch.tensor(states).float() - torch.tensor([31.894510, 31.814020]))
            / torch.tensor([17.663523, 17.275167]),
            "proprio",
        )
        return torch.cat([z, p[:, None].expand(-1, 256, -1)], -1).cpu()

    def step(x, a):
        a = (a - torch.tensor([-0.005564616, 0.013197819])) / torch.tensor(
            [0.7523329, 0.7466898]
        )
        a = linear(a.repeat(1, 1, 5), "action")
        h = torch.cat([x.to(device), a[:, :, None].expand(-1, -1, 256, -1)], -1)
        return predictor(h.flatten(1, 2))[:, -256:, :394].cpu()

    return env, encode, step, observe


def wall_episode(env, observe, seed, far):
    rng = np.random.default_rng(seed)
    direction = 1 if seed % 2 else -1
    y = 30 + rng.uniform(-1, 1) + (rng.choice([-1, 1]) * 12 if far else 0)
    start = torch.tensor([32 - direction * rng.uniform(10, 14), y], dtype=torch.float32)
    commands = torch.tensor(
        [[-0.6, 0], [0, -0.6], [0, 0.6], [0.6, 0]], dtype=torch.float32
    )

    def restart():
        return observe(env.reset(location=start.clone())[0])

    def execute(u):
        command = torch.as_tensor(u, dtype=torch.float32)
        for _ in range(5):
            o, _, _, info = env.step(command)
        return observe(o), info["state"].numpy().copy()

    side = 3 if direction == 1 else 0
    if far:
        v = 1 if y > 30 else 2
        witness = [v] * 2 + [side] * 5 + [3 - v] * 2
    else:
        witness = [side] * 4
    restart()
    for i in witness:
        goal, target = execute(commands[i])
    assert (target[0] - 32) * direction > 0 and np.isfinite(target).all()
    return Episode(
        restart,
        execute,
        commands,
        goal,
        lambda y: float(np.linalg.norm(y - target)),
        13 if far else 7,
        4.5,
        "far" if far else "near",
    )


def cost(x, y):
    return (x - y).square().mean((-1, -2))


def is_far_goal(seed):
    return seed % 4 >= 2


class Evaluator:
    def __init__(self, name, folder):
        domain, model = name.split("_")
        self.domain = domain
        self.dim = 384 if model == "dino" else 192
        if domain == "wall":
            self.env, self.encode, self.step, self.observe = wall_setup()
        elif model == "dino":
            self.env, self.encode, self.step = load_dino("dino")
        else:
            self.env, self.encode, self.step = load_lewm(
                "lewm" if domain == "push" else "room"
            )
            if domain == "room":
                self.env = TwoRoomEnv()
        torch.set_num_threads(3 if model == "dino" else 2)
        path = folder / "bank.npz"
        if not path.exists():
            self.collect(path)
        with np.load(path) as f:
            self.keys = torch.tensor(f["keys"])
            self.outcomes = torch.tensor(f["outcomes"])
            self.commands = torch.tensor(f["commands"])
        self.scale = self.keys.var(0).mean().clamp_min(1e-8)
        pair = torch.cdist(self.keys, self.keys).square() / self.keys.shape[1]
        pair.fill_diagonal_(np.inf)
        self.local_scale = pair.min(1).values.median().clamp_min(1e-8)

    def episode(self, seed):
        far = is_far_goal(seed)
        if self.domain == "room":
            return room_episode(self.env, seed, far)
        if self.domain == "push":
            return push_episode(self.env, seed, far)
        return wall_episode(self.env, self.observe, seed, far)

    def embed(self, *obs):
        images, prop = zip(*obs)
        return self.encode(np.stack(images), np.stack(prop))

    def collect(self, path):
        keys, outcomes, commands = [], [], []
        for seed in BANK_SEEDS[self.domain]:
            episode = self.episode(seed)
            rng = np.random.default_rng(seed + 54000)
            rollin = rng.integers(len(episode.commands), size=int(rng.integers(4)))

            def at_start(episode=episode, rollin=rollin):
                o = episode.restart()
                for i in rollin:
                    o, _ = episode.execute(episode.commands[i])
                return o

            candidates = [at_start()]
            for u in episode.commands:
                at_start()
                o, _ = episode.execute(u)
                candidates.append(o)
            z = self.embed(*candidates)[..., : self.dim]
            keys.append(z[0].mean(0).numpy())
            outcomes.append(z[1:].numpy().astype(np.float16))
            commands.append(episode.commands.numpy())
            if (seed - BANK_SEEDS[self.domain].start + 1) % 32 == 0:
                print(self.domain, "bank", seed, flush=True)
        temp = path.with_suffix(".partial.npz")
        np.savez_compressed(temp, keys=keys, outcomes=outcomes, commands=commands)
        temp.replace(path)

    def scores(self, z, goal, commands):
        state = z[..., : self.dim].mean(0)
        dot = (self.keys - state).square().mean(1)
        distance = dot / self.scale
        if self.domain == "push":
            distance = (
                distance
                + (self.commands - commands).square().mean((1, 2))
                / commands.square().mean()
            )
        d, idx = distance.topk(4, largest=False)
        weight = (d + 1e-6).reciprocal()
        weight = weight / weight.sum()
        observed = cost(self.outcomes[idx].float(), goal)
        memory = weight @ observed
        n = len(commands)
        x = z[None, None].expand(n, 2, -1, -1)
        a = torch.stack([torch.zeros_like(commands), commands], 1)
        predicted = cost(self.step(x, a)[..., : self.dim], goal)
        return (
            predicted.numpy().astype(float),
            memory.numpy().astype(float),
            float(dot.min()),
        )

    def features(self, z, goal, p, m, near):
        pi, mi = p.argmin(), m.argmin()
        pscale, mscale = max(np.ptp(p), 1e-8), max(np.ptp(m), 1e-8)
        a, b = np.triu_indices(len(p), k=1)
        concordance = np.mean(np.sign(p[a] - p[b]) * np.sign(m[a] - m[b]))
        zx = z[..., : self.dim]
        goal_novelty = (self.keys - goal.mean(0)).square().mean(1).min()
        return np.array(
            [
                float((m[pi] - m[mi]) / mscale),
                float((p[mi] - p[pi]) / pscale),
                np.diff(np.sort(p)[:2]).item() / pscale,
                np.diff(np.sort(m)[:2]).item() / mscale,
                np.log1p(near / float(self.local_scale)),
                np.log1p(float(goal_novelty / self.local_scale)),
                np.log1p(float(cost(zx, goal) / self.scale)),
                concordance,
            ]
        )

    def trial(self, name, seed):
        episode = self.episode(seed)
        goal = self.embed(episode.goal)[0, :, : self.dim]
        cache = {}

        def query(o):
            key = (o[0].tobytes(), o[1].tobytes())
            if key not in cache:
                z = self.embed(o)[0]
                cache[key] = (z, *self.scores(z, goal, episode.commands))
            return cache[key]

        initial = episode.restart()
        state, predicted, memory, nearest = query(initial)
        feat = self.features(state, goal, predicted, memory, nearest)
        before = perf_counter()
        paths = []
        for arm in ("model", "retrieval"):
            o = episode.restart()
            for t in range(episode.budget):
                _, p, m, _ = query(o)
                i = int((p if arm == "model" else m).argmin())
                o, state = episode.execute(episode.commands[i])
                err = episode.error(state)
                assert np.isfinite(err)
                paths.append([name, seed, arm, t, i, err, *state.tolist()])
                if err < episode.threshold:
                    break
        model_end = [x for x in paths if x[2] == "model"][-1][5]
        retrieval_end = paths[-1][5]
        advantage = terminal_return(retrieval_end, episode.threshold) - terminal_return(
            model_end, episode.threshold
        )
        summary = [
            name,
            seed,
            episode.condition,
            episode.threshold,
            model_end,
            retrieval_end,
            advantage,
            perf_counter() - before,
            *feat,
        ]
        return summary, paths


@torch.inference_mode()
def run(name, pilot, start, stop):
    if name in TEST and not pilot and not (OUT / "fit.json").is_file():
        raise FileNotFoundError(
            "Freeze the source-only diagnostic before holdout rollouts"
        )
    folder = OUT / name / "pilot" if pilot else OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator(name, OUT / name)
    seeds = SPLITS[name]
    if pilot:
        seeds = range(seeds.start - 2, seeds.start)
    for seed in seeds:
        if start is not None and seed < start or stop is not None and seed >= stop:
            continue
        if (folder / f"{seed}.csv").exists() and (
            folder / f"{seed}_trace.csv"
        ).exists():
            continue
        row, paths = evaluator.trial(name, seed)
        save_csv(
            folder / f"{seed}_trace.csv",
            pd.DataFrame(
                paths,
                columns=[
                    "panel",
                    "seed",
                    "arm",
                    "stage",
                    "action",
                    "error",
                    *[f"state{i}" for i in range(len(paths[0]) - 6)],
                ],
            ),
        )
        save_csv(
            folder / f"{seed}.csv",
            pd.DataFrame(
                [row],
                columns=[
                    "panel",
                    "seed",
                    "condition",
                    "threshold",
                    "model_error",
                    "retrieval_error",
                    "advantage",
                    "seconds",
                    *FEATURES,
                ],
            ),
        )
        print(name, seed, *[round(v, 4) for v in row[4:7]], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", choices=SPLITS)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--start", type=int)
    cli.add_argument("--stop", type=int)
    args = cli.parse_args()
    run(args.panel, args.pilot, args.start, args.stop)
