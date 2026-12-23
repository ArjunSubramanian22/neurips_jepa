"""Simulation and frozen visual dynamics for the four Stage 5 benchmark panels."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from icml27.decision_calibration import Domain
from icml27.hard import distance
from icml27.hard import task as push_task
from icml27.hard_lewm import setup as lewm
from icml27.hard_room import MOVES, TwoRoomEnv, layout
from icml27.path_e import wall_episode, wall_setup
from icml27.released import CACHE


@dataclass
class Task:
    restart: Callable
    move: Callable
    commands: torch.Tensor
    goal: tuple
    target: np.ndarray
    start: np.ndarray
    witness: list
    error: Callable


def pix(v):
    return (v, np.zeros(4, dtype=np.float32))


def reacher():
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    return ReacherDMControlWrapper(task="qpos_match", seed=42)


def repair_wall_boundary(env):
    """Resolve the native collision formula's undefined vertical border hit."""
    native = env._calculate_next_position

    def next_position(action):
        position = native(action)
        if torch.isfinite(position).all():
            return position
        x, y = env.dot_position
        border = env.wall_config.border_wall_loc
        edge = border - 1 if action[1] < 0 else env.img_size - border
        next_y = y + 2 * action[1]
        crosses = min(y, next_y) <= edge <= max(y, next_y)
        if not (
            action[0] == 0
            and crosses
            and torch.isnan(position[0])
            and torch.isfinite(position[1])
        ):
            raise FloatingPointError(
                f"Unexpected Wall transition: {env.dot_position}, {action}"
            )
        # A vertical segment has constant x. Keep the native tangential
        # collision offset, clamp, and inward boundary margin.
        lower = border - 1 if x < env.wall_x else env.right_wall_x
        upper = env.left_wall_x if x < env.wall_x else env.img_size - border
        contact_x = x + 0.5
        if contact_x <= lower:
            contact_x = torch.as_tensor(lower, dtype=x.dtype) + 0.3
        elif contact_x >= upper:
            contact_x = torch.as_tensor(upper, dtype=x.dtype) - 0.3
        return torch.stack((contact_x, position[1]))

    env._calculate_next_position = next_position


class Benchmark:
    def __init__(self, name, load_model=True, device="cpu"):
        self.name = name
        if name == "wall":
            if load_model:
                self.env, self.encode, self.advance, self.observe = wall_setup(
                    device=device
                )
            else:
                from icml27.path_e import wall_environment

                self.env, self.observe = wall_environment()
            repair_wall_boundary(self.env)
            generator = torch.Generator().manual_seed(390120)
            self.projection = torch.randn(1536, 192, generator=generator) / 192**0.5
        elif name == "reacher":
            self.env = reacher()
            if load_model:
                _, self.encode, base = lewm("reacher")
                model = base.world_model

                def advance(z, a):
                    # Release uses random actions in [-1,1], with a StandardScaler.
                    action = model.action_encoder((a * 3**0.5).repeat(1, 1, 5))
                    return model.predict(z[:, :, 0], action)[:, -1:]

                self.advance = advance
        else:
            if load_model:
                self.env, self.encode, self.advance = lewm(
                    "room" if name == "room" else "lewm"
                )
                weight = f"tuned_{'room' if name == 'room' else 'lewm'}_mse.pt"
                self.advance.predictor.load_state_dict(
                    torch.load(CACHE / weight, weights_only=True)
                )
            if name == "room":
                self.env = TwoRoomEnv()
            elif not load_model:
                from icml27.dino import module

                self.env = module(
                    "evals/simu_env_planning/envs/pusht_env/pusht_env.py"
                ).PushTEnv(with_velocity=True, with_target=True)

    def latent(self, *obs):
        images, props = zip(*obs)
        return self.encode(np.stack(images), np.stack(props))

    def project(self, z):
        if self.name != "wall":
            return z[..., 0, :]
        # Common fixed projection preserves coarse position in the original DINOv2 patch grid.
        prefix = z.shape[:-2]
        x = z[..., :384].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
        v = (
            torch.nn.functional.adaptive_avg_pool2d(x, (2, 2)).flatten(1)
            @ self.projection
        )
        return v.reshape(*prefix, 192)

    def predict(self, z, commands, native=False):
        if z.ndim == 2:
            z = z.expand(len(commands), -1, -1)
        assert len(z) == len(commands)
        hist = z[:, None]
        zero = torch.zeros_like(commands[:, :1])
        result = []
        chunk = 8 if self.name == "wall" else 32
        for t in range(commands.shape[1]):
            if not t:
                x = hist.expand(-1, 2, -1, -1)
                a = torch.cat((zero, commands[:, :1]), 1)
            else:
                x = hist[:, -3:]
                a = commands[:, max(0, t - 2) : t + 1]
            nxt = torch.cat(
                [self.advance(v, u) for v, u in zip(x.split(chunk), a.split(chunk))]
            )
            result.append(nxt)
            hist = torch.cat((hist, nxt[:, None]), 1)
        value = torch.stack(result, 1)
        return value if native else self.project(value)

    def task(self, seed):
        env = self.env
        if self.name in ("room", "push"):
            domain = Domain.__new__(Domain)
            domain.name = self.name
            domain.env = env
            restart, execute, cmd, goal, _, _, _ = domain.episode(seed)
            if self.name == "room":
                start, target, path = layout(seed, True)
                lookup = {tuple(x.tolist()): i for i, x in enumerate(MOVES)}
                witness = [lookup[a] for a in path]
                start = np.asarray(start)
                target = np.asarray(target)
                error = lambda y, g: float(np.linalg.norm(y - g))
            else:
                _, _, _, metadata = push_task(env, seed, require_visible_pusher=False)
                start = metadata["start"]
                target = metadata["target"]
                witness = metadata["witness"].tolist()
                error = distance

            def replay():
                return pix(restart())

            def step(u):
                o, y = execute(u)
                return pix(o), y

            return Task(replay, step, cmd, pix(goal), target, start, witness, error)
        if self.name == "wall":
            far = seed % 4 >= 2
            ep = wall_episode(env, self.observe, seed, far)
            rng = np.random.default_rng(seed)
            direction = 1 if seed % 2 else -1
            y = 30 + rng.uniform(-1, 1) + (rng.choice([-1, 1]) * 12 if far else 0)
            start = np.array(
                [32 - direction * rng.uniform(10, 14), y], dtype=np.float32
            )
            side = 3 if direction == 1 else 0
            v = 1 if y > 30 else 2
            witness = [v] * 2 + [side] * 5 + [3 - v] * 2 if far else [side] * 4
            ep.restart()
            for i in witness:
                _, target = ep.execute(ep.commands[i])
            return Task(
                ep.restart,
                ep.execute,
                ep.commands,
                ep.goal,
                target,
                start,
                witness,
                lambda y, g: float(np.linalg.norm(y - g)),
            )
        return self.reacher_task(seed)

    def reacher_task(self, seed):
        env = self.env
        rng = np.random.default_rng(seed + 722)
        commands = torch.tensor(
            [[0.0, 0.0], [-0.65, 0.0], [0.65, 0.0], [0.0, -0.65], [0.0, 0.65]]
        )
        env.reset(seed=seed, options={"variation": []})
        start = env.info["qpos"].copy()
        env.env.task.target_qpos = None

        def reset_physics():
            env.env.task._random = np.random.RandomState(seed)
            env.env.reset()

        def restart():
            reset_physics()
            return pix(env.render())

        def primitive(u):
            control = np.asarray(u, dtype=env.action_spec_dtype)
            for _ in range(5):
                env.step(control)
            return env.info["qpos"].copy()

        def execute(u):
            q = primitive(u)
            return pix(env.render()), q

        def error(y, g):
            return float(np.max(np.abs(y - g)))

        for _ in range(256):
            witness = rng.integers(len(commands), size=8).tolist()
            reset_physics()
            for i in witness:
                target = primitive(commands[i].numpy())
            if 0.50 <= error(target, start) <= 4.0:
                break
        else:
            raise ValueError(f"Reacher goal sampling exhausted for {seed}")
        goal = pix(env.render())
        return Task(restart, execute, commands, goal, target, start, witness, error)

    def hindsight(self, obs):
        if self.name != "push":
            return obs
        shapes = list(self.env.agent.shapes)
        self.env.space.remove(*shapes)
        assert all(a not in self.env.space.shapes for a in shapes)
        return pix(self.env._render_frame("rgb_array"))
