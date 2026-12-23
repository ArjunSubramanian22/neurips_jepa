"""Live receding-horizon control. Goal-generating actions are withheld from the policy."""

import sys
from pathlib import Path

import numpy as np
import torch

from icml27.live_feedback import step_block
from icml27.released import CACHE, load

OUT = Path("reports/icml27/hard")
SEEDS = [*range(96400, 96432), *range(96500, 96532)]


def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def marks(s):
    return np.array([[-55, 15], [55, 15], [0, 115]]) @ rotation(float(s[4])).T + s[2:4]


def distance(s, t):
    return np.linalg.norm(marks(s) - marks(t), axis=-1).mean()


def start_and_commands(env, seed, *, hidden=None):
    if hidden is None:
        hidden = seed >= 96500 or seed == 96301
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    rot = rotation(angle)
    pos = rng.uniform(213, 299, 2)
    start = np.r_[pos + rot @ [rng.uniform(-40, 40), -31], pos, angle, 0, 0]
    commands = (
        np.array(
            [[-0.22, 0.03], [0, 0.22], [0.22, 0.03]]
            if hidden
            else [[-0.19, 0.13], [0, 0.21], [0.19, 0.13]]
        )
        @ rot.T
    )

    def reset():
        env.reset_to_state = start.copy()
        env.seed(seed)
        o, _ = env.reset()
        cur, y = step_block(env, np.zeros(2))
        return o, cur, y

    return reset, commands, rng, hidden


def task(env, seed, *, require_visible_pusher=True, hidden=None):
    reset, commands, rng, hidden = start_and_commands(env, seed, hidden=hidden)
    n = 8 if hidden else 6

    def follow(ids):
        _, _, s = reset()
        for i in ids:
            o, y = step_block(env, commands[i])
        return s, o, y

    for attempt in range(1000):
        ids = rng.integers(3, size=n)
        if np.count_nonzero(np.diff(ids)) < 2:
            continue
        s, o, y = follow(ids)
        if distance(s, y) >= 40:
            break
    else:
        raise ValueError(seed)
    goal = o["visual"]
    if hidden:
        shapes = list(env.agent.shapes)
        env.space.remove(*shapes)
        assert all(shape not in env.space.shapes for shape in shapes)
        goal = env._render_frame("rgb_array")
        if require_visible_pusher:
            assert not np.array_equal(goal, o["visual"])
    random = np.random.default_rng(seed + 100000).integers(3, size=n)
    return (
        reset,
        commands,
        goal,
        {
            "start": s,
            "target": y,
            "witness": ids,
            "attempt": attempt,
            "random_actions": random,
            "random_state": follow(random)[2],
        },
    )


def plan(advance, z, u, goal, commands, last, dim):
    a = torch.stack([u.expand_as(commands), commands], 1)
    first = advance(z[None].expand(3, -1, -1, -1), a)
    if last:
        y = first
    else:
        h = torch.stack([z[-1].expand_as(first), first], 1).repeat_interleave(3, 0)
        a = torch.stack([commands.repeat_interleave(3, 0), commands.repeat(3, 1)], 1)
        y = torch.cat([advance(t, v) for t, v in zip(h.split(5), a.split(5))])
    cost = (y[..., :dim] - goal[..., :dim]).square().mean((1, 2))
    assert torch.isfinite(cost).all()
    idx = int(cost.argmin())
    return idx // (1 if last else 3), cost.numpy(), first


@torch.no_grad()
def run(name, pilot=False, released=False):
    if name == "lewm":
        from icml27.hard_lewm import setup

        env, encode, advance = setup()
        dim = 192
    else:
        env, encode, advance = load(name)
        dim = 384
    torch.set_num_threads(3)
    folder = OUT / (name + "_released" if released else name)
    folder.mkdir(exist_ok=True)
    weights = (
        {"released": advance.predictor.state_dict()}
        if released
        else {
            arm: torch.load(
                CACHE / f"tuned_{name}_{arm}.pt", map_location="cpu", weights_only=True
            )
            for arm in ["mse", "unit"]
        }
    )
    for seed in [96300, 96301] if pilot else SEEDS:
        path = folder / f"{seed}.npz"
        if path.exists():
            continue
        reset, commands, goal, data = task(env, seed)
        cmds = torch.tensor(commands, dtype=torch.float)
        data["commands"] = commands
        goal_z = encode(goal[None], np.zeros((1, 4), dtype=np.float32))[0]
        seen = {}

        def feature(key, o, seen=seen):
            if key not in seen:
                seen[key] = encode(o["visual"][None], o["proprio"][None])[0]
            return seen[key]

        for arm, w in weights.items():
            advance.predictor.load_state_dict(w, strict=True)
            o, cur, s = reset()
            np.testing.assert_array_equal(s, data["start"])
            history = torch.stack([feature((-1,), o), feature((), cur)])
            previous = torch.zeros(2)
            ids, states, scores, errors = [], [], [], []
            for stage in range(len(data["witness"])):
                last = stage == len(data["witness"]) - 1
                i, cost, first = plan(
                    advance, history, previous, goal_z, cmds, last, dim
                )
                ids.append(i)
                scores.append(np.pad(cost, (0, 9 - len(cost)), constant_values=np.nan))
                cur, s = step_block(env, commands[i])
                states.append(s)
                z = feature(tuple(ids), cur)
                if stage == 0:
                    # Post-decision measurement on the same baseline transition for both.
                    j = i if arm != "unit" else data["mse_actions"][0]
                    data[arm + "_paired_mse"] = float(
                        (first[j, :, :dim] - seen[(j,)][:, :dim]).square().mean()
                    )
                errors.append(float((first[i, :, :dim] - z[:, :dim]).square().mean()))
                previous = cmds[i]
                history = torch.stack([history[-1], z])
            for key, x in zip(
                ["actions", "states", "costs", "errors"], [ids, states, scores, errors]
            ):
                data[arm + "_" + key] = x
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
        print(
            name,
            seed,
            *[
                round(distance(data[k + "_states"][-1], data["target"]), 3)
                for k in weights
            ],
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1], "pilot" in sys.argv, "released" in sys.argv)
