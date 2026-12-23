"""Push-T under held-out block geometry and contact dynamics.

The released DINO-WM / JEPA-WMs Push-T simulator exposes the block shape, its
center of gravity and the space damping as constructor options. This runner
replicates the layout-transfer diagnosis on that benchmark and compares frozen
learned scorers with an image-derived geometric forecaster that receives the
same observations, action history, command menu and candidate sequences.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pymunk
import pymunk.autogeometry
import torch
from scipy.optimize import minimize
from shapely.geometry import Polygon

from icml27.hard import distance, marks, rotation
from icml27.live_feedback import step_block
from icml27.path_c import net
from icml27.precision_control import OUT as POSE_ROOT
from icml27.precision_control import Pose, context
from icml27.precision_control import rollout as pose_rollout
from icml27.stage5 import Fitted, budget, proposal
from icml27.stage5_domains import Benchmark, Task, pix
from icml27.stage5_followup import OUT as PRECISION_ROOT
from icml27.stage5_followup import ROOT, Comparison, check_original, normalize
from icml27.stage5_protocol import HORIZON, THRESHOLD, digest, split, write_json

OUT = Path("/private/tmp/icml-contact-shift")
REPORT = Path("reports/icml27/contact_shift")
DOC = Path("docs/ICML_CONTACT_SHIFT_PROTOCOL.md")
FIRST = 176000
CONDITIONS = ("nominal", "shape_L", "shape_wide", "cog", "damping")
PER_CONDITION = 128
SEEDS = range(FIRST, FIRST + len(CONDITIONS) * PER_CONDITION)
SMOKE = range(FIRST - 10, FIRST)
LEARNED = ("reach", "anytime", "precision_reach", "pose", "pose_anytime")
GEOMETRIC = ("geometry", "geometry_anytime", "oracle")
ARMS = (*LEARNED, *GEOMETRIC)
COG_SHIFT = 30.0
DAMPING = 0.1
SIZE, WORLD = 224, 512
PUSHER = 15.0
SIM_HZ, CONTROL_HZ, KP, KV, ACTION_SCALE, REPEAT = 100, 10, 100.0, 20.0, 100.0, 5
WALLS = (((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506)))
PREFIX_COST = 0.06


def condition(seed):
    if seed not in SEEDS and seed not in SMOKE:
        return "nominal"
    return CONDITIONS[(seed - FIRST) % len(CONDITIONS)]


def cog_sign(seed):
    if condition(seed) != "cog":
        return 0
    # Lateral shifts alternate in sign across this condition's seeds.
    return 1 if ((seed - FIRST) // len(CONDITIONS)) % 2 else -1


def environment(name, sign=0):
    """Released simulator options for each condition. Nothing else changes."""
    from icml27.dino import module

    shape = {"shape_L": "L", "shape_wide": "small_tee"}.get(name, "T")
    env = module("evals/simu_env_planning/envs/pusht_env/pusht_env.py").PushTEnv(
        with_velocity=True,
        with_target=True,
        shape=shape,
        damping=DAMPING if name == "damping" else None,
    )
    if name == "cog":
        # Lateral shift of the T's default (0, 45) center of gravity.
        env.block_cog = (sign * COG_SHIFT, 45.0)
    return env


def block_extent(env):
    env.reset_to_state = np.array([256, 400, 256, 300, 0, 0, 0.0])
    env.reset()
    v = np.array([p for s in env.block.shapes for p in s.get_vertices()])
    return v.min(0), v.max(0)


class ShiftBenchmark(Benchmark):
    """Push-T panel whose task generator follows the hard Stage 5 recipe.

    For the T block the random draws, start offset, goal-generating commands,
    hidden-pusher goal image and success metric equal icml27.hard.task. For a
    different block the pusher starts 31 pixels outside the lowest edge of the
    block frame, the T's own offset, with lateral range scaled to the width.
    """

    def __init__(self, load_model=True):
        super().__init__("push", load_model=load_model)
        self.envs = {}

    def env_for(self, seed):
        key = (condition(seed), cog_sign(seed))
        if key not in self.envs:
            self.envs[key] = environment(*key)
        return self.envs[key]

    def task(self, seed):
        env = self.env_for(seed)
        lo, hi = block_extent(env)
        center, half = (lo[0] + hi[0]) / 2, (hi[0] - lo[0]) / 2
        rng = np.random.default_rng(seed)
        angle = rng.uniform(-np.pi, np.pi)
        rot = rotation(angle)
        pos = rng.uniform(213, 299, 2)
        offset = np.array([center + rng.uniform(-40, 40) * (half - 20) / 40, lo[1] - 31])
        start = np.r_[pos + rot @ offset, pos, angle, 0, 0]
        commands = np.array([[-0.22, 0.03], [0, 0.22], [0.22, 0.03]]) @ rot.T

        def reset():
            env.reset_to_state = start.copy()
            env.seed(seed)
            o, _ = env.reset()
            return step_block(env, np.zeros(2))

        for attempt in range(1000):
            ids = rng.integers(3, size=8)
            if np.count_nonzero(np.diff(ids)) < 2:
                continue
            _, s = reset()
            for i in ids:
                o, y = step_block(env, commands[i])
            if distance(s, y) >= 40:
                break
        else:
            raise ValueError(seed)
        shapes = list(env.agent.shapes)
        env.space.remove(*shapes)
        goal = env._render_frame("rgb_array")
        cmd = torch.tensor(commands, dtype=torch.float32)

        def restart():
            return pix(reset()[0]["visual"])

        def move(u):
            o, state = step_block(env, np.asarray(u, dtype=np.float64))
            return pix(o["visual"]), state

        task = Task(restart, move, cmd, pix(goal), y, s, ids.tolist(), distance)
        task.env = env
        task.attempt = attempt
        return task


# ---------------------------------------------------------------- perception


def block_alpha(rgb):
    """Soft block coverage from the slate fill and outline colors."""
    x = rgb.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    alpha = np.clip((b - r) / 38.0, 0, 1)
    alpha[(r < 100) | (g - r > 40)] = 0  # pusher blue, goal-zone green
    return alpha


def pusher_center(rgb):
    x = rgb.astype(np.float32)
    w = np.clip((x[..., 2] - x[..., 0] - 60) / 80.0, 0, 1)
    if w.sum() < 5:
        return None
    rows, cols = np.indices(w.shape)
    scale = WORLD / SIZE
    return np.array(
        [((cols + 0.5) * w).sum() / w.sum() * scale, ((rows + 0.5) * w).sum() / w.sum() * scale]
    )


def centroid(alpha):
    rows, cols = np.indices(alpha.shape)
    m = alpha.sum()
    return np.array([(cols * alpha).sum() / m, (rows * alpha).sum() / m])


def warp(alpha, angle, shift, about):
    c, s = np.cos(angle), np.sin(angle)
    # Pixel (x, y) of the source maps to R (p - about) + about + shift.
    mat = np.array([[c, -s, 0.0], [s, c, 0.0]])
    mat[:, 2] = about + shift - mat[:, :2] @ about
    return cv2.warpAffine(alpha, mat, alpha.shape[::-1], flags=cv2.INTER_LINEAR)


def register(goal_alpha, alpha):
    """Rigid transform (angle, shift in 224 px) carrying goal coverage onto alpha."""
    gc, cc = centroid(goal_alpha), centroid(alpha)
    small_g = cv2.resize(goal_alpha, (112, 112), interpolation=cv2.INTER_AREA)
    small_c = cv2.resize(alpha, (112, 112), interpolation=cv2.INTER_AREA)
    best = None
    for angle in np.deg2rad(np.arange(0, 360, 3)):
        w = warp(small_g, angle, (cc - gc) / 2, gc / 2)
        loss = float(np.square(w - small_c).sum())
        if best is None or loss < best[0]:
            best = (loss, angle)

    def objective(v):
        return float(np.square(warp(goal_alpha, v[0], v[1:], gc) - alpha).sum())

    x0 = np.r_[best[1], cc - gc]
    result = minimize(
        objective,
        x0,
        method="Powell",
        options={"xtol": 1e-4, "ftol": 1e-6, "maxfev": 600},
    )
    angle, shift = result.x[0], result.x[1:]
    return float(angle), shift, gc


# ------------------------------------------------------- geometric forecasts


def outline(goal_alpha):
    """Block polygon in world pixels from the goal image, plus convex parts."""
    mask = (goal_alpha > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0].astype(np.float64)
    approx = cv2.approxPolyDP(contour.astype(np.float32), 1.0, True)[:, 0]
    scale = WORLD / SIZE
    points = (approx.astype(np.float64) + 0.5) * scale
    poly = Polygon(points).buffer(0)
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda p: p.area)
    return poly


def convex_parts(poly):
    ring = [pymunk.Vec2d(*p) for p in list(poly.exterior.coords)]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    if pymunk.autogeometry.area_for_poly(ring) < 0:
        ring = ring[::-1]
    parts = pymunk.autogeometry.convex_decomposition(ring, 0.5)
    return [[(float(p.x), float(p.y)) for p in part] for part in parts if len(part) >= 3]


class Geometry:
    """Nominal contact rule on a block reconstructed from the goal image.

    The block is a uniform-density rigid body of unit mass, damping is zero
    and pusher-block friction is zero, as in the released nominal simulator.
    The pusher is the public 15-pixel kinematic disk driven by the released PD
    controller. Its velocity follows from the executed command history.
    """

    def __init__(self, goal_rgb, inertia_scale=1.0):
        self.goal_alpha = block_alpha(goal_rgb)
        poly = outline(self.goal_alpha)
        c = np.array(poly.centroid.coords[0])
        self.center = c
        self.parts = [[(x - c[0], y - c[1]) for x, y in part] for part in convex_parts(poly)]
        area = sum(Polygon(p).area for p in self.parts)
        moment = sum(
            pymunk.moment_for_poly(Polygon(p).area / area, p) for p in self.parts
        )
        self.moment = moment * inertia_scale
        # Pose error is the mean displacement of points covering the block.
        xs, ys = np.meshgrid(np.arange(-200, 201, 8.0), np.arange(-200, 201, 8.0))
        grid = np.c_[xs.ravel(), ys.ravel()]
        local = Polygon(np.array(poly.exterior.coords) - c)
        from shapely import contains_xy

        self.points = grid[contains_xy(local, grid[:, 0], grid[:, 1])]

    def pose(self, rgb):
        """Block pose (angle, position of the goal centroid) in world pixels."""
        angle, shift, gc = register(self.goal_alpha, block_alpha(rgb))
        scale = WORLD / SIZE
        return angle, self.center + shift * scale

    def error(self, angle, position):
        pts = self.points @ rotation(angle).T + position
        return np.linalg.norm(pts - (self.points + self.center), axis=1).mean()

    def space(self, angle, position, pusher, velocity):
        space = pymunk.Space()
        space.gravity = 0, 0
        space.damping = 0
        for a, b in WALLS:
            space.add(pymunk.Segment(space.static_body, a, b, 2))
        agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        agent.position = tuple(pusher)
        agent.velocity = tuple(velocity)
        space.add(agent, pymunk.Circle(agent, PUSHER))
        block = pymunk.Body(1.0, self.moment)
        space.add(block, *[pymunk.Poly(block, p) for p in self.parts])
        block.angle = angle
        block.position = tuple(position)
        return space, agent, block

    def forecast(self, angle, position, pusher, velocity, commands, ids):
        """Predicted pose error after each prefix of every candidate."""
        out = np.zeros(ids.shape)
        for k, seq in enumerate(ids.tolist()):
            space, agent, block = self.space(angle, position, pusher, velocity)
            for t, a in enumerate(seq):
                drive(space, agent, commands[a])
                out[k, t] = self.error(block.angle, np.array(block.position))
        return out

    def poses(self, angle, position, pusher, velocity, commands, actions):
        space, agent, block = self.space(angle, position, pusher, velocity)
        result = []
        for a in actions:
            drive(space, agent, commands[a])
            result.append((block.angle, np.array(block.position)))
        return result


def drive(space, agent, command):
    """One command: five released env steps of the PD controller."""
    dt = 1.0 / SIM_HZ
    for _ in range(REPEAT):
        target = pymunk.Vec2d(*agent.position) + pymunk.Vec2d(*command) * ACTION_SCALE
        for _ in range(SIM_HZ // CONTROL_HZ):
            acc = KP * (target - agent.position) + KV * (pymunk.Vec2d(0, 0) - agent.velocity)
            agent.velocity += acc * dt
            space.step(dt)


def pusher_track(commands, origin, history):
    """Pusher position and velocity from its first image and the command history.

    The pusher is a kinematic body, so contacts cannot change its motion. It
    can leave the camera frame, which makes later image estimates unreliable.
    """
    space = pymunk.Space()
    agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    agent.position = tuple(origin)
    space.add(agent)
    for a in history:
        drive(space, agent, commands[a])
    return np.array(agent.position), np.array(agent.velocity)


def score(costs):
    steps = PREFIX_COST * np.arange(1, costs.shape[1] + 1)
    return torch.from_numpy((costs / THRESHOLD["push"] + steps).min(1))


# ---------------------------------------------------------------- oracle


def oracle_costs(env, task, ids):
    """Privileged positive control: true state and parameters, same support."""
    live = task.env
    commands = task.commands.numpy().astype(np.float64)
    out = np.zeros(ids.shape)
    agent = (tuple(live.agent.position), tuple(live.agent.velocity))
    block = (
        tuple(live.block.position),
        live.block.angle,
        tuple(live.block.velocity),
        live.block.angular_velocity,
    )
    for k, seq in enumerate(ids.tolist()):
        env._setup()
        if env.block_cog is not None:
            env.block.center_of_gravity = env.block_cog
        if env.damping is not None:
            env.space.damping = env.damping
        env.agent.position, env.agent.velocity = agent
        env.block.angle = block[1]
        env.block.position = block[0]
        env.block.velocity, env.block.angular_velocity = block[2], block[3]
        for t, a in enumerate(seq):
            drive(env.space, env.agent, commands[a])
            state = np.r_[0, 0, env.block.position, env.block.angle % (2 * np.pi)]
            out[k, t] = distance(state, task.target)
    return out


def geometric_rollout(planner, arm, geo, oracle_env):
    task, seed = planner.task, planner.seed
    commands = task.commands.numpy().astype(np.float64)
    obs = task.restart()
    origin = pusher_center(obs[0])
    history, traces = [], []
    for stage in range(budget("push", seed)):
        tick = perf_counter()
        ids = proposal("push", seed, len(commands), stage)
        if arm == "oracle":
            costs = oracle_costs(oracle_env, task, ids)
        else:
            angle, position = geo.pose(obs[0])
            pusher, velocity = pusher_track(commands, origin, history)
            costs = geo.forecast(angle, position, pusher, velocity, commands, ids)
        cost = score(costs).float()
        if arm == "geometry_anytime":
            model_ids, scores = planner.from_model(planner.key(obs), stage)
            assert torch.equal(model_ids, ids)
            # The pose-plus-anytime recipe with geometric pose forecasts.
            cost = 0.72 * normalize(cost) + 0.28 * normalize(scores["anytime"])
        if not torch.isfinite(cost).all():
            raise FloatingPointError((seed, arm, stage))
        action = int(ids[cost.argmin(), 0])
        seconds = perf_counter() - tick
        obs, state = task.move(task.commands[action])
        history.append(action)
        error = task.error(state, task.target)
        traces.append([action, error, len(ids), seconds, state.tolist()])
        if error < THRESHOLD["push"]:
            break
    return traces


@torch.inference_mode()
def diagnose(planner, pose, geo):
    """One-step forecast and perception errors along the generator witness."""
    task = planner.task
    commands = task.commands.numpy().astype(np.float64)
    m, h = len(commands), HORIZON["push"]
    d = pose.weights
    goal = (pose.target(planner.g) * d["y_scale"] + d["y_mean"]).reshape(3, 2).numpy()
    rows = []
    obs, state = task.restart(), task.start
    origin = pusher_center(obs[0])
    prev, last = None, m
    for i, a in enumerate(task.witness):
        z, _ = planner.decide(planner.key(obs))
        x = context(z, z if prev is None else prev, last, torch.tensor([[a]]), m, h)
        y = pose.dynamics(((x - d["x_mean"]) / d["x_scale"]).clamp(-6, 6))
        learned = (y * d["y_scale"] + d["y_mean"]).reshape(3, 2).numpy()
        angle, position = geo.pose(obs[0])
        seen = geometric_marks(geo, task.target, angle, position)
        pusher, velocity = pusher_track(commands, origin, task.witness[:i])
        nxt = geo.poses(angle, position, pusher, velocity, commands, [a])[0]
        geometric = geometric_marks(geo, task.target, *nxt)
        now = marks(state)
        obs, state = task.move(task.commands[a])
        truth = marks(state)
        rows.append(
            {
                "step": i,
                "action": a,
                "true_motion": float(np.linalg.norm(truth - now, axis=1).mean()),
                "learned_forecast": float(np.linalg.norm(learned - truth, axis=1).mean()),
                "geometric_forecast": float(np.linalg.norm(geometric - truth, axis=1).mean()),
                "geometric_pose": float(np.linalg.norm(seen - now, axis=1).mean()),
            }
        )
        prev, last = z, a
    return {
        "learned_goal": float(np.linalg.norm(goal - marks(task.target), axis=1).mean()),
        "steps": rows,
    }


def load_scorers(bench):
    check_original("push", ROOT / "push")
    fit = Fitted(ROOT / "push", "push", False)
    precision = net(fit.mean.numel(), 1).eval()
    precision.load_state_dict(
        torch.load(PRECISION_ROOT / "fit" / "push.pt", weights_only=True)
    )
    return fit, precision, Pose("push")


def frozen_inputs():
    return {
        "stage5_fit": digest(ROOT / "push" / "fit.json"),
        "precision_fit": digest(PRECISION_ROOT / "fit" / "push.pt"),
        "pose_fit": digest(POSE_ROOT / "fits" / "push.pt"),
    }


@torch.inference_mode()
def run(smoke, offset, stride):
    out = OUT / ("smoke" if smoke else "test")
    out.mkdir(parents=True, exist_ok=True)
    lock = json.loads((OUT / "freeze.json").read_text()) if not smoke else None
    if lock:
        assert lock["runner"] == digest(Path(__file__))
        assert lock["protocol"] == digest(DOC)
        assert lock["seeds"] == list(SEEDS)
        assert lock["inputs"] == frozen_inputs()
        scale = lock["inertia_scale"]
    else:
        scale = calibrated_scale()[0]
    bench = ShiftBenchmark()
    fit, precision, pose = load_scorers(bench)
    oracle_envs = {}
    for seed in (SMOKE if smoke else SEEDS)[offset::stride]:
        file = out / f"{seed}.json"
        if file.exists():
            continue
        begin = perf_counter()
        task = bench.task(seed)
        key = (condition(seed), cog_sign(seed))
        if key not in oracle_envs:
            oracle_envs[key] = environment(*key)
        planner = Comparison(bench, task, seed, fit, precision)
        geo = Geometry(task.goal[0], scale)
        runs = {}
        for arm in np.roll(ARMS, seed % len(ARMS)).tolist():
            if arm in ("pose", "pose_anytime"):
                runs[arm] = pose_rollout(planner, pose, arm)
            elif arm in GEOMETRIC:
                runs[arm] = geometric_rollout(planner, arm, geo, oracle_envs[key])
            else:
                runs[arm] = planner.rollout_arm(arm)
        diagnostic = diagnose(planner, pose, geo)
        planner.close()
        write_json(
            file,
            {
                "panel": "push",
                "seed": seed,
                "condition": condition(seed),
                "cog_sign": cog_sign(seed),
                "start": task.start.tolist(),
                "target": task.target.tolist(),
                "witness": task.witness,
                "attempt": task.attempt,
                "budget": budget("push", seed),
                "threshold": THRESHOLD["push"],
                "inertia_scale": scale,
                "runs": runs,
                "diagnostic": diagnostic,
                "seconds": perf_counter() - begin,
            },
        )
        print(seed, condition(seed), round(perf_counter() - begin, 1), flush=True)


def verify(smoke, offset, stride):
    from icml27.stage5_report import validate_trace

    folder = OUT / ("smoke" if smoke else "test")
    bench = ShiftBenchmark(load_model=False)
    selected = list((SMOKE if smoke else SEEDS)[offset::stride])
    errors = []
    for seed in selected:
        case = json.loads((folder / f"{seed}.json").read_text())
        assert case["seed"] == seed and case["condition"] == condition(seed)
        errors.append(validate_trace(bench, case, seed, expected_arms=ARMS, direct_arms=()))
    write_json(
        folder / f"replay-{offset}-of-{stride}.json",
        {"seeds": selected, "episodes": len(selected) * len(ARMS), "max_abs_error": max(errors)},
    )


def freeze():
    assert not (OUT / "freeze.json").exists()
    assert not list((OUT / "test").glob("[0-9]*.json"))
    bench = ShiftBenchmark(load_model=False)
    tasks = {seed: bench.task(seed) for seed in SEEDS}
    scale, curve = calibrated_scale()
    lock = {
        "runner": digest(Path(__file__)),
        "protocol": digest(DOC),
        "seeds": list(SEEDS),
        "conditions": {str(s): condition(s) for s in SEEDS},
        "cog_signs": {str(s): cog_sign(s) for s in SEEDS if cog_sign(s)},
        "arms": ARMS,
        "inputs": frozen_inputs(),
        "inertia_grid": INERTIA_GRID,
        "calibration_error": curve,
        "inertia_scale": scale,
        "witness": {str(s): t.witness for s, t in tasks.items()},
        "initial_error": {str(s): float(distance(t.start, t.target)) for s, t in tasks.items()},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "freeze.json", lock)
    write_json(OUT / "freeze.json", lock)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("calibrate", "freeze", "run", "verify"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.operation == "calibrate":
        calibrate(a.offset, a.stride)
    elif a.operation == "freeze":
        freeze()
    else:
        {"run": run, "verify": verify}[a.operation](a.smoke, a.offset, a.stride)



# ------------------------------------------------------------- calibration

INERTIA_GRID = (0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def geometric_marks(geo, target, angle, position):
    """Evaluator-only map from a geometric pose to the T-landmark metric."""
    return (marks(target) - geo.center) @ rotation(angle).T + position


def calibration_errors(bench, seed, scales):
    """One-step forecast landmark errors along the witness of a nominal task."""
    task = bench.task(seed)
    cmd = task.commands.numpy().astype(np.float64)
    geos = [Geometry(task.goal[0], s) for s in scales]
    obs, state = task.restart(), task.start
    origin = pusher_center(obs[0])
    errors, history = [], []
    for a in task.witness:
        angle, position = geos[0].pose(obs[0])
        pusher, velocity = pusher_track(cmd, origin, history)
        forecasts = [g.poses(angle, position, pusher, velocity, cmd, [a])[0] for g in geos]
        obs, state = task.move(task.commands[a])
        truth = marks(state)
        errors.append(
            [
                np.linalg.norm(geometric_marks(geos[0], task.target, *f) - truth, axis=1).mean()
                for f in forecasts
            ]
        )
        history.append(a)
    return errors


def calibrate(offset, stride):
    """Choose the inertia scale on the Stage 5 nominal training seeds."""
    bench = ShiftBenchmark(load_model=False)
    folder = OUT / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in split("push")[0][offset::stride]:
        file = folder / f"{seed}.json"
        if not file.exists():
            write_json(file, {"seed": seed, "scales": INERTIA_GRID,
                              "errors": calibration_errors(bench, seed, INERTIA_GRID)})


def calibrated_scale():
    rows = [json.loads((OUT / "calibration" / f"{s}.json").read_text()) for s in split("push")[0]]
    mean = np.mean([e for r in rows for e in r["errors"]], axis=0)
    return float(INERTIA_GRID[int(np.argmin(mean))]), mean.tolist()


if __name__ == "__main__":
    main()
