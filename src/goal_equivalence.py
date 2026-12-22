"""Task-equivalent goal images and physical action regret.

The question is fixed before any model score is computed. Under one declared
task, do goal images that match on the task-relevant state and differ on the
irrelevant state change the physical regret of a visual goal cost? The same
candidate library is ranked three ways: by the task distance of the real
endpoint, by a visual cost on that real rendered endpoint, and by a visual
cost on an open-loop prediction. On this arm a settled visible object move
does not fit inside the one-step JEPA objective or the RSSM window of three
transitions, so prediction scores are recorded and are not part of the
decision.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from src.envs.mujoco_arm import XML, MujocoArm
from src.planning import select_lowest_cost
from src.stats import episode_bootstrap_mean

PROTOCOL: dict[str, Any] = {
    "name": "goal_equivalence_v1",
    "development_seeds": list(range(10_000, 10_032)),
    "replication_seeds": list(range(20_000, 20_032)),
    "campaign_seed_span": [0, 719],
    "task_horizons": [8, 15],
    "support_check_horizon": 3,
    "n_goals": 4,
    "grid_size": 4,
    "settle_steps": 20,
    "object_place_steps": 30,
    "equiv_xy_floor_m": 0.005,
    "equiv_z_floor_m": 0.005,
    "equiv_angle_floor_rad": float(np.deg2rad(5.0)),
    "equiv_arm_floor_rad": 0.01,
    "speed_floor_m_s": 0.02,
    "drift_multiplier": 2.0,
    "drift_cap_m": 0.02,
    "drift_cap_speed_m_s": 0.05,
    "drift_cap_arm_rad": 0.05,
    "drift_cap_angle_rad": float(np.deg2rad(15.0)),
    "min_object_displacement_m": 0.02,
    "min_visibility": 0.015,
    "min_visibility_abs": 0.01,
    "visibility_ratio": 0.5,
    "min_robot_visibility": 0.01,
    "min_pixel_delta": 32,
    "min_changed_fraction": 0.01,
    "arm_diversity_rad": 0.3,
    "object_diversity_m": 0.03,
    "arm_reference_min_joint_move_rad": 0.4,
    "arm_reference_max_object_displacement_m": 0.015,
    "penetration_dist_m": -1e-3,
    "placement_hold_m": 0.02,
    "object_success_m": 0.02,
    "arm_success_rad": 0.15,
    "object_material_m": 0.01,
    "arm_material_rad": 0.05,
    "object_margin_edges_m": [0.01, 0.03],
    "arm_margin_edges_rad": [0.05, 0.15],
    "changed_target_min_object_m": 0.01,
    "changed_target_min_arm_rad": 0.05,
    "distinct_object_m": 0.02,
    "distinct_arm_rad": 0.2,
    "sensitivity_fraction": 0.8,
    "min_feasible_states": 16,
    "bootstrap_resamples": 10_000,
    "bootstrap_seed": 17,
    "color_max_distance": 90.0,
    "crop_pad_px": 4,
    "min_mask_pixels": 16,
    "table_xy_min": [0.05, -0.12],
    "table_xy_max": [0.42, 0.12],
    "jepa_trained_transitions": 1,
    "rssm_trained_transitions": 3,
    "primary_level": "visual_endpoints",
    "max_projected_seconds": 3600,
    "attempt_resnet18": True,
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],
    "resnet_resize": 224,
    "arm_goal_targets": [
        [0.8, -1.6],
        [-1.2, -1.0],
        [0.0, 0.0],
        [1.2, -0.4],
        [-0.2, 1.0],
        [1.4, 0.6],
        [0.3, -2.0],
        [-1.5, 0.4],
        [0.6, 0.6],
        [1.5, -1.8],
        [1.6, -2.4],
        [-1.6, -2.4],
        [0.2, -1.5],
        [1.0, -2.2],
    ],
    "object_offsets": [
        [0.08, 0.0],
        [-0.07, 0.04],
        [0.05, -0.05],
        [0.0, 0.07],
        [-0.09, -0.02],
        [0.06, 0.05],
    ],
    "checkpoints": [
        ["mse_s42", "outputs/mujoco_arm_campaign_runs/mse_s42/best.pt", "jepa"],
        ["mse_s43", "outputs/mujoco_arm_campaign_runs/mse_s43/best.pt", "jepa"],
        ["rssm_s42", "outputs/mujoco_arm_campaign_runs/rssm_s42/best.pt", "rssm"],
        ["rssm_s43", "outputs/mujoco_arm_campaign_runs/rssm_s43/best.pt", "rssm"],
        ["vicreg_s42", "outputs/mujoco_arm_campaign_runs/vicreg_s42/best.pt", "jepa"],
        ["vicreg_s43", "outputs/mujoco_arm_campaign_runs/vicreg_s43/best.pt", "jepa"],
    ],
    "gated_families": ["pixel_full", "mse", "rssm", "resnet18"],
    "contrast_family": "vicreg",
}

TASKS = ("object_xy", "arm_joints")
VISUAL_METHODS = (
    "physical_oracle",
    "pixel_full",
    "crop_object",
    "crop_robot",
    "task_crop",
    "color_mask_object",
    "color_mask_robot",
    "task_color_mask",
    "swapped_crop",
    "privileged_task_mask",
)


def protocol_hash() -> str:
    """Hash the decision rules and the arm XML. Measured tolerances are not included."""
    body = {
        "protocol": PROTOCOL,
        "arm_xml_sha256": hashlib.sha256(XML.encode("utf-8")).hexdigest(),
    }
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assert_seed_ranges() -> None:
    """Development, replication, and the arm campaign do not share seeds."""
    development = set(PROTOCOL["development_seeds"])
    replication = set(PROTOCOL["replication_seeds"])
    low, high = PROTOCOL["campaign_seed_span"]
    campaign = set(range(int(low), int(high) + 1))
    if development & replication or development & campaign or replication & campaign:
        raise ValueError("goal-equivalence seeds overlap a reserved range.")
    if len(development) != 32 or len(replication) != 32:
        raise ValueError("each phase reserves 32 seeds.")
    if int(PROTOCOL["support_check_horizon"]) in set(PROTOCOL["task_horizons"]):
        raise ValueError("the support check is not a task horizon.")


def timing_seeds() -> list[int]:
    return list(PROTOCOL["development_seeds"][:4])


def xml_palette() -> dict[str, np.ndarray]:
    """Material colors from the arm XML, scaled to 8-bit RGB. Not fit to outcomes."""
    raw = {
        "object": (0.02, 0.72, 0.12),
        "orange": (0.95, 0.2, 0.05),
        "blue": (0.08, 0.2, 0.92),
        "finger": (0.98, 0.75, 0.05),
        "post": (0.1, 0.85, 0.95),
        "floor": (0.86, 0.84, 0.78),
    }
    return {name: np.asarray(color, dtype=np.float64) * 255.0 for name, color in raw.items()}


def quat_angle(left: np.ndarray, right: np.ndarray) -> float:
    """Rotation angle between two wxyz quaternions. The sign of the quat is ignored."""
    first = np.asarray(left, dtype=np.float64).reshape(4)
    second = np.asarray(right, dtype=np.float64).reshape(4)
    dot = float(np.clip(abs(np.dot(first, second)), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def physical_regret(distances: Any, chosen: int, tolerance: float) -> float:
    """Task distance of the chosen candidate above the best, in the distance's own units.

    A choice within ``tolerance`` of the best has regret zero. A different
    action with an equivalent outcome is not a failure.
    """
    values = np.asarray(distances, dtype=np.float64).reshape(-1)
    if values.size < 1 or not np.all(np.isfinite(values)):
        raise ValueError("distances must be non-empty and finite.")
    index = int(chosen)
    if not 0 <= index < values.size:
        raise ValueError("chosen index is outside the candidate library.")
    extra = float(values[index] - np.min(values))
    if extra <= float(tolerance):
        return 0.0
    return extra


def paired_effect(regrets: Any) -> float:
    """Mean regret of the alternate goals minus regret of the reference goal."""
    values = np.asarray(regrets, dtype=np.float64).reshape(-1)
    if values.size != int(PROTOCOL["n_goals"]) or not np.all(np.isfinite(values)):
        raise ValueError("paired effect expects one finite regret per equivalent goal.")
    return float(np.mean(values[1:] - values[0]))


def oracle_margin(distances: Any, tolerance: float) -> float:
    """Gap from the best candidate to the next candidate outside the tie tolerance."""
    values = np.asarray(distances, dtype=np.float64).reshape(-1)
    best = float(np.min(values))
    rest = values[values > best + float(tolerance)]
    if rest.size == 0:
        return 0.0
    return float(np.min(rest) - best)


def margin_bin(margin: float, tolerance: float, edges: list[float]) -> str:
    if float(margin) <= float(tolerance):
        return "tie"
    if float(margin) < float(edges[0]):
        return "hard"
    if float(margin) < float(edges[1]):
        return "medium"
    return "easy"


def nearest_color_masks(image: np.ndarray, palette: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Assign pixels to the nearest XML material. Pixels farther than the cap are unlabeled."""
    frame = np.asarray(image)
    if frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError("color masks expect an RGB image.")
    names = ("object", "orange", "blue", "finger", "post", "floor")
    columns = np.stack([np.asarray(palette[name], dtype=np.float64) for name in names], axis=0)
    flat = frame.reshape(-1, 3).astype(np.float64)
    distance = np.linalg.norm(flat[:, None, :] - columns[None, :, :], axis=2)
    nearest = np.argmin(distance, axis=1)
    near = distance.min(axis=1) < float(PROTOCOL["color_max_distance"])
    object_mask = ((nearest == 0) & near).reshape(frame.shape[:2])
    robot_mask = (np.isin(nearest, (1, 2, 3)) & near).reshape(frame.shape[:2])
    return {"object": object_mask, "robot": robot_mask}


def _window_mse(candidate: np.ndarray, goal: np.ndarray, mask: np.ndarray, *, masked: bool) -> float | None:
    region = np.asarray(mask, dtype=bool)
    if int(region.sum()) < int(PROTOCOL["min_mask_pixels"]):
        return None
    if masked:
        left = candidate[region].astype(np.float64) / 255.0
        right = goal[region].astype(np.float64) / 255.0
        return float(np.mean((left - right) ** 2))
    ys, xs = np.where(region)
    pad = int(PROTOCOL["crop_pad_px"])
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(region.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(region.shape[1], int(xs.max()) + pad + 1)
    left = candidate[y0:y1, x0:x1].astype(np.float64) / 255.0
    right = goal[y0:y1, x0:x1].astype(np.float64) / 255.0
    return float(np.mean((left - right) ** 2))


def visual_cost_matrix(
    goal_images: np.ndarray,
    candidate_images: np.ndarray,
    goal_masks: np.ndarray | None,
    kind: str,
) -> np.ndarray | None:
    """Costs with shape ``(n_goals, n_candidates)``. ``None`` means the mask was empty."""
    goals = np.asarray(goal_images)
    candidates = np.asarray(candidate_images)
    costs = np.empty((goals.shape[0], candidates.shape[0]), dtype=np.float64)
    for goal_index in range(goals.shape[0]):
        for candidate_index in range(candidates.shape[0]):
            goal = goals[goal_index]
            candidate = candidates[candidate_index]
            if kind == "pixel":
                difference = goal.astype(np.float64) - candidate.astype(np.float64)
                costs[goal_index, candidate_index] = float(np.mean((difference / 255.0) ** 2))
                continue
            if goal_masks is None:
                raise ValueError("crop and mask costs require a goal mask.")
            value = _window_mse(
                candidate,
                goal,
                goal_masks[goal_index],
                masked=(kind == "mask"),
            )
            if value is None:
                return None
            costs[goal_index, candidate_index] = value
    return costs


def score_costs(costs: Any, distances: Any, tolerance: float, success_limit: float) -> dict[str, Any]:
    """Regret of the lowest-cost candidate under each equivalent goal."""
    matrix = np.asarray(costs, dtype=np.float64)
    distance = np.asarray(distances, dtype=np.float64).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[0] != int(PROTOCOL["n_goals"]) or matrix.shape[1] != distance.size:
        raise ValueError("costs must have one row per goal and one column per candidate.")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(distance)):
        raise ValueError("costs and distances must be finite.")
    chosen = [select_lowest_cost(matrix[goal]) for goal in range(matrix.shape[0])]
    regrets = [physical_regret(distance, index, tolerance) for index in chosen]
    successes = [float(distance[index] <= float(success_limit)) for index in chosen]
    return {
        "chosen": chosen,
        "regrets": regrets,
        "paired_effect": paired_effect(regrets),
        "worst_regret": float(np.max(regrets)),
        "disagreement": bool(len(set(chosen)) > 1),
        "success_rate": float(np.mean(successes)),
    }


def embedding_cost(candidate_embeddings: Any, goal_embeddings: Any) -> np.ndarray:
    """Mean squared error between candidate rows and goal rows. Shape ``(n_goals, n_candidates)``."""
    candidates = np.asarray(candidate_embeddings, dtype=np.float64)
    goals = np.asarray(goal_embeddings, dtype=np.float64)
    if candidates.ndim != 2 or goals.ndim != 2 or candidates.shape[1] != goals.shape[1]:
        raise ValueError("embeddings must be (n, dim) arrays with a shared dimension.")
    if not np.all(np.isfinite(candidates)) or not np.all(np.isfinite(goals)):
        raise ValueError("embeddings must be finite.")
    difference = candidates[None, :, :] - goals[:, None, :]
    return np.mean(difference ** 2, axis=-1)


def _method_rng(name: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{int(PROTOCOL['bootstrap_seed'])}:{name}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _bootstrap(values: list[float], name: str) -> dict[str, Any]:
    return episode_bootstrap_mean(
        np.asarray(values, dtype=np.float64),
        n_resamples=int(PROTOCOL["bootstrap_resamples"]),
        rng=_method_rng(name),
    )


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """State-cluster means. Seeds and alternate goals are not extra episodes."""
    summary: dict[str, Any] = {"n_rows": len(rows), "tasks": {}}
    for task in TASKS:
        feasible = []
        for row in rows:
            block = row.get("tasks", {}).get(task)
            if block is not None and block.get("status") == "ok":
                feasible.append(block)
        methods: dict[str, Any] = {}
        names: set[str] = set()
        for block in feasible:
            names.update(block.get("methods", {}))
        for name in sorted(names):
            paired, worst, disagree, success = [], [], [], []
            for block in feasible:
                record = block.get("methods", {}).get(name)
                if record is None:
                    continue
                paired.append(float(record["paired_effect"]))
                worst.append(float(record["worst_regret"]))
                disagree.append(float(bool(record["disagreement"])))
                success.append(float(record["success_rate"]))
            if len(paired) < 1:
                continue
            methods[name] = {
                "n_states": len(paired),
                "paired_effect": _bootstrap(paired, f"{task}:{name}:paired"),
                "worst_regret": _bootstrap(worst, f"{task}:{name}:worst"),
                "disagreement_rate": _bootstrap(disagree, f"{task}:{name}:disagree"),
                "success_rate": _bootstrap(success, f"{task}:{name}:success"),
            }
        sensitive = [
            float(float(block["changed_target_regret"]) >= _changed_minimum(task))
            for block in feasible
            if block.get("changed_target_available")
        ]
        bins: dict[str, int] = {}
        for block in feasible:
            label = str(block.get("margin_bin", "missing"))
            bins[label] = bins.get(label, 0) + 1
        summary["tasks"][task] = {
            "n_feasible": len(feasible),
            "oracle_sensitivity": None if not sensitive else float(np.mean(sensitive)),
            "n_sensitivity_checks": len(sensitive),
            "margin_bins": bins,
            "methods": methods,
        }
    summary["gate"] = decide(summary)
    return summary


def _changed_minimum(task: str) -> float:
    if task == "object_xy":
        return float(PROTOCOL["changed_target_min_object_m"])
    if task == "arm_joints":
        return float(PROTOCOL["changed_target_min_arm_rad"])
    raise ValueError(f"unknown task {task!r}.")


def qualifies(summary: dict[str, Any] | None, material: float) -> bool:
    """A regret increase is large enough and its state-cluster interval lies above zero."""
    if summary is None or int(summary["n_states"]) < int(PROTOCOL["min_feasible_states"]):
        return False
    paired = summary["paired_effect"]
    return float(paired["mean"]) >= float(material) and float(paired["ci_low"]) > 0.0


def _family_members(methods: dict[str, Any], family: str) -> list[dict[str, Any] | None]:
    if family == "pixel_full":
        return [methods.get("pixel_full")]
    if family == "resnet18":
        return [methods.get("resnet18_visual")] if "resnet18_visual" in methods else []
    if family in ("mse", "rssm", "vicreg"):
        return [methods.get(f"{family}_s42_visual"), methods.get(f"{family}_s43_visual")]
    raise ValueError(f"unknown family {family!r}.")


def family_qualifies(methods: dict[str, Any], family: str, material: float) -> bool:
    members = _family_members(methods, family)
    if not members:
        return False
    return all(qualifies(member, material) for member in members)


def decide(summary: dict[str, Any]) -> dict[str, Any]:
    """Apply the predeclared gate. Prediction scores are ignored here."""
    object_task = summary["tasks"]["object_xy"]
    arm_task = summary["tasks"]["arm_joints"]
    object_methods = object_task["methods"]
    arm_methods = arm_task["methods"]
    object_material = float(PROTOCOL["object_material_m"])
    arm_material = float(PROTOCOL["arm_material_rad"])
    families = [
        family
        for family in PROTOCOL["gated_families"]
        if family_qualifies(object_methods, family, object_material)
    ]
    object_effect = len(families) >= 2
    crop_summary = object_methods.get("task_crop")
    mask_summary = object_methods.get("task_color_mask")
    crop_scored = crop_summary is not None and int(crop_summary["n_states"]) >= int(PROTOCOL["min_feasible_states"])
    mask_scored = mask_summary is not None and int(mask_summary["n_states"]) >= int(PROTOCOL["min_feasible_states"])
    task_crop = qualifies(crop_summary, object_material)
    task_mask = qualifies(mask_summary, object_material)
    masks_remove = bool(object_effect and crop_scored and mask_scored and not task_crop and not task_mask)
    masks_fail = bool(object_effect and crop_scored and mask_scored and task_crop and task_mask)
    distractor = qualifies(arm_methods.get("crop_object"), arm_material)
    relevant_stable = not qualifies(arm_methods.get("crop_robot"), arm_material)
    sensitivity_cut = float(PROTOCOL["sensitivity_fraction"])
    object_sensitive = (
        object_task["oracle_sensitivity"] is not None
        and float(object_task["oracle_sensitivity"]) >= sensitivity_cut
    )
    arm_sensitive = (
        arm_task["oracle_sensitivity"] is not None and float(arm_task["oracle_sensitivity"]) >= sensitivity_cut
    )
    enough = (
        int(object_task["n_feasible"]) >= int(PROTOCOL["min_feasible_states"])
        and int(arm_task["n_feasible"]) >= int(PROTOCOL["min_feasible_states"])
    )
    positive = bool(object_effect and distractor and enough and object_sensitive and arm_sensitive)
    if not enough:
        status = "underpowered_or_infeasible"
    elif not object_sensitive or not arm_sensitive:
        status = "oracle_insensitive"
    elif not object_effect:
        status = "no_equivalent_goal_effect"
    elif not distractor:
        status = "object_effect_without_dual_control"
    elif masks_remove:
        status = "positive_masks_remove_effect"
    elif masks_fail:
        status = "positive_masks_do_not_remove_effect"
    else:
        status = "positive_masks_partial"
    return {
        "status": status,
        "families": families,
        "object_effect": object_effect,
        "masks_remove": masks_remove,
        "masks_fail": masks_fail,
        "distractor_control": bool(distractor),
        "relevant_arm_crop_stable": bool(relevant_stable),
        "oracle_sensitive": bool(object_sensitive and arm_sensitive),
        "enough_states": bool(enough),
        "positive_pilot": positive,
        "run_replication": bool(object_effect),
        "prediction_scores_used": False,
        "material_object_m": object_material,
        "material_arm_rad": arm_material,
    }


def confirm(development: dict[str, Any], replication: dict[str, Any]) -> dict[str, Any]:
    """A family counts only when the same predeclared rule passes on both phases."""
    shared = sorted(set(development["families"]) & set(replication["families"]))
    dual = bool(development["distractor_control"] and replication["distractor_control"])
    return {
        "families": shared,
        "object_effect_confirmed": len(shared) >= 2,
        "dual_confirmed": dual,
        "masks_remove_confirmed": bool(development["masks_remove"] and replication["masks_remove"]),
        "masks_fail_confirmed": bool(development["masks_fail"] and replication["masks_fail"]),
        "positive_pilot_confirmed": bool(len(shared) >= 2 and dual),
    }


def tolerances_from_measurement(drift: dict[str, float]) -> dict[str, float]:
    """Raise a floor when the arm does not sit still. Drift past the cap aborts the study."""

    def _raise(measured: float, floor: float, cap: float) -> float:
        value = max(float(floor), float(PROTOCOL["drift_multiplier"]) * float(measured))
        if value > float(cap):
            raise ValueError(f"rest drift {measured} implies tolerance {value}, above the cap {cap}.")
        return float(value)

    return {
        "xy": _raise(drift["xy"], PROTOCOL["equiv_xy_floor_m"], PROTOCOL["drift_cap_m"]),
        "z": _raise(drift["z"], PROTOCOL["equiv_z_floor_m"], PROTOCOL["drift_cap_m"]),
        "angle": _raise(drift["angle"], PROTOCOL["equiv_angle_floor_rad"], PROTOCOL["drift_cap_angle_rad"]),
        "arm": _raise(drift["arm"], PROTOCOL["equiv_arm_floor_rad"], PROTOCOL["drift_cap_arm_rad"]),
        "speed": _raise(drift["speed"], PROTOCOL["speed_floor_m_s"], PROTOCOL["drift_cap_speed_m_s"]),
    }


class ArmScene:
    """One arm, one RGB renderer, and one segmentation renderer."""

    def __init__(self) -> None:
        self.env = MujocoArm("push_object")
        self.mujoco = self.env._mujoco
        self.seg = self.mujoco.Renderer(self.env.model, 64, 64)
        self.seg.enable_segmentation_rendering()
        self.object_geom = int(
            self.mujoco.mj_name2id(self.env.model, self.mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
        )
        geoms: list[int] = []
        for body_name in ("base", "forearm"):
            body = int(self.mujoco.mj_name2id(self.env.model, self.mujoco.mjtObj.mjOBJ_BODY, body_name))
            start = int(self.env.model.body_geomadr[body])
            count = int(self.env.model.body_geomnum[body])
            geoms.extend(range(start, start + count))
        self.arm_geoms = np.asarray(geoms, dtype=np.int32)
        shoulder = int(self.mujoco.mj_name2id(self.env.model, self.mujoco.mjtObj.mjOBJ_JOINT, "shoulder"))
        elbow = int(self.mujoco.mj_name2id(self.env.model, self.mujoco.mjtObj.mjOBJ_JOINT, "elbow"))
        self.sh_dof = int(self.env.model.jnt_dofadr[shoulder])
        self.el_dof = int(self.env.model.jnt_dofadr[elbow])
        self.low = self.env.model.actuator_ctrlrange[:, 0].astype(np.float64)
        self.high = self.env.model.actuator_ctrlrange[:, 1].astype(np.float64)
        # The first offscreen frame is not stable. Later frames of a restored state match exactly.
        self.env.reset(0)
        self.env.render()
        self.seg.update_scene(self.env.data, camera="side")
        self.seg.render()

    def close(self) -> None:
        self.seg.close()
        self.env.close()

    def settle(self, steps: int) -> None:
        for _ in range(int(steps)):
            self.mujoco.mj_step(self.env.model, self.env.data)

    def capture(self) -> dict[str, Any]:
        image = self.env.render()
        self.seg.update_scene(self.env.data, camera="side")
        segmentation = np.array(self.seg.render(), copy=True)
        identifiers = segmentation[..., 0]
        address = self.env._object
        position = self.env.data.qpos
        velocity = self.env.data.qvel
        return {
            "image": image,
            "object_mask": identifiers == self.object_geom,
            "robot_mask": np.isin(identifiers, self.arm_geoms),
            "phys": {
                "xy": np.array(position[address : address + 2], dtype=np.float64, copy=True),
                "z": float(position[address + 2]),
                "quat": np.array(position[address + 3 : address + 7], dtype=np.float64, copy=True),
                "speed": float(np.linalg.norm(velocity[self.env._object_dof : self.env._object_dof + 3])),
            },
            "joints": self.env.control_state().copy(),
            "state": self.env.get_state(),
        }

    def arm_penetration(self) -> bool:
        """Object intersection with the arm. Floor contact is the resting condition, not penetration."""
        limit = float(PROTOCOL["penetration_dist_m"])
        for index in range(int(self.env.data.ncon)):
            contact = self.env.data.contact[index]
            geoms = {int(contact.geom1), int(contact.geom2)}
            arm = {int(geom) for geom in self.arm_geoms}
            if self.object_geom in geoms and geoms & arm and float(contact.dist) < limit:
                return True
        return False

    def set_arm(self, joints: np.ndarray) -> None:
        command = np.clip(np.asarray(joints, dtype=np.float64), self.low, self.high)
        self.env.data.qpos[self.env._shoulder] = command[0]
        self.env.data.qpos[self.env._elbow] = command[1]
        self.env.data.qvel[self.sh_dof] = 0.0
        self.env.data.qvel[self.el_dof] = 0.0
        self.env.data.ctrl[:] = command
        self.mujoco.mj_forward(self.env.model, self.env.data)

    def place_object(self, xy: np.ndarray) -> None:
        address = self.env._object
        self.env.data.qpos[address] = float(xy[0])
        self.env.data.qpos[address + 1] = float(xy[1])
        self.env.data.qpos[address + 2] = 0.045
        self.env.data.qpos[address + 3 : address + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.env.data.qvel[self.env._object_dof : self.env._object_dof + 6] = 0.0
        self.mujoco.mj_forward(self.env.model, self.env.data)


def hold_library(low: np.ndarray, high: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """A fixed lattice over the position-controller range. Every candidate is a constant hold."""
    size = int(PROTOCOL["grid_size"])
    library = []
    for row, shoulder in enumerate(np.linspace(float(low[0]), float(high[0]), size)):
        for column, elbow in enumerate(np.linspace(float(low[1]), float(high[1]), size)):
            library.append((f"hold_s{row}_e{column}", np.array([shoulder, elbow], dtype=np.float64)))
    if len(library) != size * size:
        raise ValueError("the hold lattice did not produce the declared candidate count.")
    return library


def changed_pixel_fraction(left: np.ndarray, right: np.ndarray) -> float:
    """Fraction of pixels whose largest channel change is at least the declared delta.

    Full-frame mean absolute error treats a moved object as a small number because
    the background does not change. A visible relocation is a region that changes,
    not a large average over the whole frame.
    """
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16))
    changed = np.max(difference, axis=-1) >= int(PROTOCOL["min_pixel_delta"])
    return float(np.mean(changed))


def object_equivalent(left: dict[str, Any], right: dict[str, Any], tolerances: dict[str, float]) -> bool:
    if float(np.linalg.norm(left["xy"] - right["xy"])) > tolerances["xy"]:
        return False
    if abs(float(left["z"]) - float(right["z"])) > tolerances["z"]:
        return False
    if quat_angle(left["quat"], right["quat"]) > tolerances["angle"]:
        return False
    if float(left["speed"]) > tolerances["speed"] or float(right["speed"]) > tolerances["speed"]:
        return False
    return True


def _task_failure(reason: str) -> dict[str, Any]:
    return {"status": "infeasible", "reason": reason}


def _changed_target_regret(distance_of_choice: np.ndarray, reference_choice: int, tolerance: float) -> float:
    return physical_regret(distance_of_choice, reference_choice, tolerance)


def build_state(
    scene: ArmScene,
    seed: int,
    horizon: int,
    tolerances: dict[str, float],
    palette: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Construct one initial state, sixteen holds, and up to two equivalence classes."""
    colors = xml_palette() if palette is None else palette
    env = scene.env
    env.reset_campaign(int(seed))
    start_state = env.get_state()
    start = scene.capture()
    env.set_state(start_state)
    identity = bool(np.array_equal(start["image"], env.render()))
    if not identity:
        raise RuntimeError(f"seed {seed} did not re-render the same initial image.")
    library = hold_library(scene.low, scene.high)
    names: list[str] = []
    actions = np.zeros((len(library), int(horizon), 2), dtype=np.float64)
    candidates: list[dict[str, Any]] = []
    for index, (name, target) in enumerate(library):
        env.set_state(start_state)
        command = np.clip(target, scene.low, scene.high)
        sequence = np.repeat(command.reshape(1, 2), int(horizon), axis=0)
        for step in sequence:
            env.step(step)
        captured = scene.capture()
        names.append(name)
        actions[index] = sequence
        candidates.append(captured)
    problem: dict[str, Any] = {
        "seed": int(seed),
        "horizon": int(horizon),
        "identity_exact": identity,
        "initial": start["image"],
        "start_xy": start["phys"]["xy"],
        "start_joints": start["joints"],
        "candidate_names": names,
        "candidate_actions": actions,
        "candidate_images": np.stack([item["image"] for item in candidates]),
        "candidate_object_xy": np.stack([item["phys"]["xy"] for item in candidates]),
        "candidate_joints": np.stack([item["joints"] for item in candidates]),
        "tasks": {
            "object_xy": _build_object_task(scene, candidates, start, tolerances, colors),
            "arm_joints": _build_arm_task(scene, candidates, start, tolerances, colors),
        },
    }
    return problem


def _build_object_task(
    scene: ArmScene,
    candidates: list[dict[str, Any]],
    start: dict[str, Any],
    tolerances: dict[str, float],
    palette: dict[str, np.ndarray],
) -> dict[str, Any]:
    qualified: list[tuple[float, int]] = []
    for index, candidate in enumerate(candidates):
        displacement = float(np.linalg.norm(candidate["phys"]["xy"] - start["phys"]["xy"]))
        visible = float(np.mean(candidate["object_mask"]))
        if (
            candidate["phys"]["speed"] <= tolerances["speed"]
            and visible >= float(PROTOCOL["min_visibility"])
            and displacement >= float(PROTOCOL["min_object_displacement_m"])
        ):
            qualified.append((displacement, index))
    if not qualified:
        return _task_failure("no_settled_visible_object_move")
    _displacement, reference_index = max(qualified, key=lambda item: (item[0], -item[1]))
    reference = candidates[reference_index]
    accepted = [reference]
    names = ["reference"]
    for target in PROTOCOL["arm_goal_targets"]:
        command = np.asarray(target, dtype=np.float64)
        if float(np.linalg.norm(command - reference["joints"])) < float(PROTOCOL["arm_diversity_rad"]):
            continue
        scene.env.set_state(reference["state"])
        scene.set_arm(command)
        if scene.arm_penetration():
            continue
        scene.settle(int(PROTOCOL["settle_steps"]))
        captured = scene.capture()
        if not object_equivalent(captured["phys"], reference["phys"], tolerances):
            continue
        visible = float(np.mean(captured["object_mask"]))
        required = max(float(PROTOCOL["min_visibility_abs"]), float(PROTOCOL["visibility_ratio"]) * float(np.mean(reference["object_mask"])))
        if visible < required or float(np.mean(captured["robot_mask"])) < float(PROTOCOL["min_robot_visibility"]):
            continue
        if changed_pixel_fraction(captured["image"], reference["image"]) < float(PROTOCOL["min_changed_fraction"]):
            continue
        if float(np.linalg.norm(captured["joints"] - reference["joints"])) < float(PROTOCOL["arm_diversity_rad"]):
            continue
        if any(
            float(np.linalg.norm(captured["joints"] - other["joints"])) < float(PROTOCOL["arm_diversity_rad"])
            for other in accepted
        ):
            continue
        accepted.append(captured)
        names.append(f"arm_{len(names) - 1}")
        if len(accepted) == int(PROTOCOL["n_goals"]):
            break
    if len(accepted) < int(PROTOCOL["n_goals"]):
        return _task_failure("fewer_than_4_object_equivalent_goals")
    return _finish_task(
        "object_xy",
        accepted,
        names,
        candidates,
        reference["phys"]["xy"],
        np.stack([item["phys"]["xy"] for item in candidates]),
        tolerances["xy"],
        float(PROTOCOL["object_success_m"]),
        float(PROTOCOL["distinct_object_m"]),
        float(PROTOCOL["object_margin_edges_m"][0]),
        palette,
        match_error=max(float(np.linalg.norm(item["phys"]["xy"] - reference["phys"]["xy"])) for item in accepted),
        irrelevant=max(
            float(np.linalg.norm(left["joints"] - right["joints"]))
            for left_index, left in enumerate(accepted)
            for right in accepted[left_index + 1 :]
        ),
    )


def _build_arm_task(
    scene: ArmScene,
    candidates: list[dict[str, Any]],
    start: dict[str, Any],
    tolerances: dict[str, float],
    palette: dict[str, np.ndarray],
) -> dict[str, Any]:
    reference_index, pool = _arm_reference_index(candidates, start, tolerances)
    if reference_index is None:
        return _task_failure("no_settled_arm_pose")
    scene.env.set_state(candidates[reference_index]["state"])
    held = scene.env.control_state().copy()
    scene.env.data.ctrl[:] = held
    scene.env.data.qvel[scene.sh_dof] = 0.0
    scene.env.data.qvel[scene.el_dof] = 0.0
    scene.mujoco.mj_forward(scene.env.model, scene.env.data)
    scene.settle(int(PROTOCOL["settle_steps"]))
    reference = scene.capture()
    if (
        reference["phys"]["speed"] > tolerances["speed"]
        or float(np.linalg.norm(reference["joints"] - held)) > tolerances["arm"]
        or float(np.mean(reference["robot_mask"])) < float(PROTOCOL["min_robot_visibility"])
        or float(np.mean(reference["object_mask"])) < float(PROTOCOL["min_visibility_abs"])
    ):
        return _task_failure("arm_freeze_failed")
    accepted = [reference]
    names = ["reference"]
    low = np.asarray(PROTOCOL["table_xy_min"], dtype=np.float64)
    high = np.asarray(PROTOCOL["table_xy_max"], dtype=np.float64)
    for offset in PROTOCOL["object_offsets"]:
        placed = reference["phys"]["xy"] + np.asarray(offset, dtype=np.float64)
        if float(np.linalg.norm(placed - reference["phys"]["xy"])) < float(PROTOCOL["object_diversity_m"]):
            continue
        if np.any(placed < low) or np.any(placed > high):
            continue
        scene.env.set_state(reference["state"])
        scene.place_object(placed)
        if scene.arm_penetration():
            continue
        scene.settle(int(PROTOCOL["object_place_steps"]))
        captured = scene.capture()
        joint_error = float(np.linalg.norm(captured["joints"] - reference["joints"]))
        moved = float(np.linalg.norm(captured["phys"]["xy"] - reference["phys"]["xy"]))
        held_placement = float(np.linalg.norm(captured["phys"]["xy"] - placed))
        if joint_error > tolerances["arm"] or captured["phys"]["speed"] > tolerances["speed"]:
            continue
        if moved < float(PROTOCOL["object_diversity_m"]) or held_placement > float(PROTOCOL["placement_hold_m"]):
            continue
        if float(np.mean(captured["object_mask"])) < float(PROTOCOL["min_visibility_abs"]):
            continue
        if changed_pixel_fraction(captured["image"], reference["image"]) < float(PROTOCOL["min_changed_fraction"]):
            continue
        if any(
            float(np.linalg.norm(captured["phys"]["xy"] - other["phys"]["xy"])) < float(PROTOCOL["object_diversity_m"])
            for other in accepted
        ):
            continue
        accepted.append(captured)
        names.append(f"object_{len(names) - 1}")
        if len(accepted) == int(PROTOCOL["n_goals"]):
            break
    if len(accepted) < int(PROTOCOL["n_goals"]):
        return _task_failure("fewer_than_4_arm_equivalent_goals")
    finished = _finish_task(
        "arm_joints",
        accepted,
        names,
        candidates,
        reference["joints"],
        np.stack([item["joints"] for item in candidates]),
        tolerances["arm"],
        float(PROTOCOL["arm_success_rad"]),
        float(PROTOCOL["distinct_arm_rad"]),
        float(PROTOCOL["arm_margin_edges_rad"][0]),
        palette,
        match_error=max(float(np.linalg.norm(item["joints"] - reference["joints"])) for item in accepted),
        irrelevant=max(
            float(np.linalg.norm(left["phys"]["xy"] - right["phys"]["xy"]))
            for left_index, left in enumerate(accepted)
            for right in accepted[left_index + 1 :]
        ),
    )
    if finished["status"] == "ok":
        finished["arm_reference_pool"] = pool
    return finished


def _arm_reference_index(
    candidates: list[dict[str, Any]],
    start: dict[str, Any],
    tolerances: dict[str, float],
) -> tuple[int | None, str | None]:
    def _pool(require_still: bool) -> list[tuple[float, int]]:
        found = []
        for index, candidate in enumerate(candidates):
            displacement = float(np.linalg.norm(candidate["phys"]["xy"] - start["phys"]["xy"]))
            joint_move = float(np.linalg.norm(candidate["joints"] - start["joints"]))
            if candidate["phys"]["speed"] > tolerances["speed"]:
                continue
            if joint_move < float(PROTOCOL["arm_reference_min_joint_move_rad"]):
                continue
            if require_still and displacement >= float(PROTOCOL["arm_reference_max_object_displacement_m"]):
                continue
            found.append((joint_move, index))
        return found

    still = _pool(True)
    if still:
        _move, index = max(still, key=lambda item: (item[0], -item[1]))
        return index, "object_still"
    moved = _pool(False)
    if moved:
        _move, index = max(moved, key=lambda item: (item[0], -item[1]))
        return index, "any_settled"
    return None, None


def _finish_task(
    task: str,
    accepted: list[dict[str, Any]],
    names: list[str],
    candidates: list[dict[str, Any]],
    target: np.ndarray,
    candidate_features: np.ndarray,
    tolerance: float,
    success_limit: float,
    distinct_limit: float,
    _edge: float,
    palette: dict[str, np.ndarray],
    *,
    match_error: float,
    irrelevant: float,
) -> dict[str, Any]:
    distances = np.linalg.norm(candidate_features - np.asarray(target, dtype=np.float64).reshape(1, -1), axis=1)
    if float(np.max(distances) - np.min(distances)) < float(distinct_limit):
        return _task_failure("outcomes_not_distinct")
    far = int(np.argmax(distances))
    choice = select_lowest_cost(distances)
    new_distances = np.linalg.norm(candidate_features - candidate_features[far].reshape(1, -1), axis=1)
    changed = _changed_target_regret(new_distances, choice, tolerance)
    goal_images = np.stack([item["image"] for item in accepted])
    color_object, color_robot, priv_object, priv_robot = [], [], [], []
    for item in accepted:
        masks = nearest_color_masks(item["image"], palette)
        color_object.append(masks["object"])
        color_robot.append(masks["robot"])
        priv_object.append(item["object_mask"])
        priv_robot.append(item["robot_mask"])
    candidate_images = np.stack([item["image"] for item in candidates])
    edges = PROTOCOL["object_margin_edges_m"] if task == "object_xy" else PROTOCOL["arm_margin_edges_rad"]
    margin = oracle_margin(distances, tolerance)
    methods = _visual_methods(
        task,
        goal_images,
        candidate_images,
        np.stack(color_object),
        np.stack(color_robot),
        np.stack(priv_object),
        np.stack(priv_robot),
        distances,
        tolerance,
        success_limit,
    )
    return {
        "status": "ok",
        "reason": None,
        "goal_names": names,
        "distances": distances,
        "goal_images": goal_images,
        "oracle_margin": margin,
        "margin_bin": margin_bin(margin, tolerance, list(edges)),
        "goal_match_error_max": float(match_error),
        "irrelevant_span": float(irrelevant),
        "changed_target_available": True,
        "changed_target_regret": changed,
        "score_tolerance": float(tolerance),
        "reference_seg_object_fraction": float(np.mean(priv_object[0])),
        "reference_color_object_fraction": float(np.mean(color_object[0])),
        "reference_seg_robot_fraction": float(np.mean(priv_robot[0])),
        "reference_color_robot_fraction": float(np.mean(color_robot[0])),
        "methods": methods,
    }


def _visual_methods(
    task: str,
    goal_images: np.ndarray,
    candidate_images: np.ndarray,
    color_object: np.ndarray,
    color_robot: np.ndarray,
    priv_object: np.ndarray,
    priv_robot: np.ndarray,
    distances: np.ndarray,
    tolerance: float,
    success_limit: float,
) -> dict[str, Any]:
    object_masks = color_object if task == "object_xy" else color_robot
    robot_masks = color_robot if task == "object_xy" else color_object
    privileged = priv_object if task == "object_xy" else priv_robot
    specs: list[tuple[str, str, np.ndarray | None]] = [
        ("pixel_full", "pixel", None),
        ("crop_object", "crop", color_object),
        ("crop_robot", "crop", color_robot),
        ("task_crop", "crop", object_masks),
        ("color_mask_object", "mask", color_object),
        ("color_mask_robot", "mask", color_robot),
        ("task_color_mask", "mask", object_masks),
        ("swapped_crop", "crop", robot_masks),
        ("privileged_task_mask", "mask", privileged),
    ]
    methods: dict[str, Any] = {
        "physical_oracle": score_costs(
            np.repeat(distances.reshape(1, -1), int(PROTOCOL["n_goals"]), axis=0),
            distances,
            tolerance,
            success_limit,
        )
    }
    for name, kind, masks in specs:
        matrix = visual_cost_matrix(goal_images, candidate_images, masks, kind)
        if matrix is None:
            continue
        methods[name] = score_costs(matrix, distances, tolerance, success_limit)
    if abs(float(methods["physical_oracle"]["paired_effect"])) > 0.0:
        raise RuntimeError("the physical oracle changed regret across equivalent goals.")
    return methods


def replay_exact(scene: ArmScene, seed: int) -> dict[str, bool]:
    """One restored step and one restored render. Both are required to be exact."""
    scene.env.reset_campaign(int(seed))
    first = scene.env.render()
    state = scene.env.get_state()
    scene.env.step(np.zeros(2, dtype=np.float64))
    mid = scene.env.get_state()
    scene.env.set_state(state)
    second = scene.env.render()
    scene.env.step(np.zeros(2, dtype=np.float64))
    again = scene.env.get_state()
    return {
        "image_exact": bool(np.array_equal(first, second)),
        "qpos_exact": bool(np.array_equal(mid["qpos"], again["qpos"])),
        "qvel_exact": bool(np.array_equal(mid["qvel"], again["qvel"])),
    }


def measure_rest_drift(scene: ArmScene, seeds: list[int]) -> dict[str, float]:
    """Largest rest drift on the timing seeds while the controller holds the current joints."""
    records = []
    for seed in seeds:
        scene.env.reset_campaign(int(seed))
        before = scene.capture()
        scene.env.data.ctrl[:] = before["joints"]
        scene.env.data.qvel[scene.sh_dof] = 0.0
        scene.env.data.qvel[scene.el_dof] = 0.0
        scene.mujoco.mj_forward(scene.env.model, scene.env.data)
        scene.settle(int(PROTOCOL["settle_steps"]))
        after = scene.capture()
        records.append(
            {
                "xy": float(np.linalg.norm(after["phys"]["xy"] - before["phys"]["xy"])),
                "z": abs(float(after["phys"]["z"]) - float(before["phys"]["z"])),
                "angle": quat_angle(after["phys"]["quat"], before["phys"]["quat"]),
                "arm": float(np.linalg.norm(after["joints"] - before["joints"])),
                "speed": float(after["phys"]["speed"]),
            }
        )
    return {key: float(max(item[key] for item in records)) for key in records[0]}


def count_qualified_object_moves(scene: ArmScene, seed: int, horizon: int, tolerances: dict[str, float]) -> int:
    """How many lattice holds settle a visible object move. Used only for the support check."""
    scene.env.reset_campaign(int(seed))
    start_xy = scene.env.tracked_positions()[0, :2].copy()
    start_state = scene.env.get_state()
    count = 0
    for _name, target in hold_library(scene.low, scene.high):
        scene.env.set_state(start_state)
        command = np.clip(target, scene.low, scene.high)
        for _ in range(int(horizon)):
            scene.env.step(command)
        captured = scene.capture()
        displacement = float(np.linalg.norm(captured["phys"]["xy"] - start_xy))
        if (
            captured["phys"]["speed"] <= tolerances["speed"]
            and float(np.mean(captured["object_mask"])) >= float(PROTOCOL["min_visibility"])
            and displacement >= float(PROTOCOL["min_object_displacement_m"])
        ):
            count += 1
    return count


def prediction_supported(family: str, horizon: int) -> bool:
    """JEPA-style losses are one-step. The RSSM loss window contains three transitions."""
    if family == "rssm":
        return int(horizon) <= int(PROTOCOL["rssm_trained_transitions"])
    if family == "jepa":
        return int(horizon) <= int(PROTOCOL["jepa_trained_transitions"])
    raise ValueError(f"unknown model family {family!r}.")


def public_row(problem: dict[str, Any]) -> dict[str, Any]:
    """Drop images and masks. The row keeps the decisions and the task distances."""
    tasks = {}
    for task, block in problem["tasks"].items():
        if block.get("status") != "ok":
            tasks[task] = {"status": block.get("status"), "reason": block.get("reason")}
            continue
        tasks[task] = {
            "status": "ok",
            "goal_names": list(block["goal_names"]),
            "distances": [float(value) for value in block["distances"]],
            "oracle_margin": float(block["oracle_margin"]),
            "margin_bin": block["margin_bin"],
            "goal_match_error_max": float(block["goal_match_error_max"]),
            "irrelevant_span": float(block["irrelevant_span"]),
            "changed_target_available": bool(block["changed_target_available"]),
            "changed_target_regret": float(block["changed_target_regret"]),
            "score_tolerance": float(block["score_tolerance"]),
            "reference_color_object_fraction": float(block["reference_color_object_fraction"]),
            "reference_seg_object_fraction": float(block["reference_seg_object_fraction"]),
            "arm_reference_pool": block.get("arm_reference_pool"),
            "methods": block["methods"],
        }
    return {
        "state_seed": int(problem["seed"]),
        "horizon": int(problem["horizon"]),
        "identity_exact": bool(problem["identity_exact"]),
        "candidate_names": list(problem["candidate_names"]),
        "tasks": tasks,
    }


def attach_embedding_method(
    problem: dict[str, Any],
    method: str,
    candidate_embeddings: np.ndarray,
    goal_embeddings_by_task: dict[str, np.ndarray],
) -> None:
    """Score one embedding cost on the real or predicted candidate endpoints."""
    for task, goals in goal_embeddings_by_task.items():
        block = problem["tasks"][task]
        if block.get("status") != "ok":
            continue
        if "score_tolerance" not in block:
            raise ValueError("equivalent-goal scores require the frozen tolerance.")
        tolerance = float(block["score_tolerance"])
        success = float(PROTOCOL["object_success_m"] if task == "object_xy" else PROTOCOL["arm_success_rad"])
        costs = embedding_cost(candidate_embeddings, goals)
        block["methods"][method] = score_costs(costs, block["distances"], tolerance, success)
