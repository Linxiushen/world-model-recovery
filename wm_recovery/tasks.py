"""Image-goal tasks with an explicit policy/evaluator information boundary.

The saved reset seed and full action prefix restore solver/contact history.
Object state and reference actions are evaluator data, never planner inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from wm_recovery.environment import Disturbance, PushTEnvironment


TASK_SCHEMA = "pusht_image_goal_task_v1"
POLICY_KEYS = (
    "history_rgb", "history_proprio", "history_actions", "goal_rgb", "goal_proprio",
)


def pose_goal_success(state, goal) -> bool:
    """DINO-WM's pusher+block position tolerance and wrapped angle tolerance."""
    state, goal = np.asarray(state), np.asarray(goal)
    angle = abs((state[4] - goal[4] + np.pi) % (2 * np.pi) - np.pi)
    return bool(np.linalg.norm(state[:4] - goal[:4]) < 20.0 and angle < np.pi / 9)


@dataclass(frozen=True)
class ImageGoalTask:
    """Evaluator-owned task. Pass only ``policy_inputs()`` to the policy."""

    arrays: dict[str, np.ndarray]
    path: Path | None = None

    def __post_init__(self):
        data = self.arrays
        if str(data["schema"].item()) != TASK_SCHEMA:
            raise ValueError("unsupported task schema")
        if str(data["success_metric"].item()) != "dino_pose_goal":
            raise ValueError("task must use the explicit dino_pose_goal metric")
        size, skip, history = (int(data[key]) for key in ("size", "frameskip", "history_length"))
        prefix_len, horizon = (len(data[key]) for key in ("prefix_actions", "reference_actions"))
        if skip != 5 or history != 3 or prefix_len < (history - 1) * skip:
            raise ValueError("DINO-WM tasks require frameskip=5 and three history observations")
        if prefix_len % skip or horizon < 1 or horizon % skip:
            raise ValueError("task prefix and reference must align with model action chunks")
        shapes = {
            "history_rgb": (history, size, size, 3), "history_proprio": (history, 4),
            "history_actions": (history - 1, skip, 2), "goal_rgb": (size, size, 3),
            "goal_proprio": (4,), "initial_rgb": (size, size, 3), "initial_proprio": (4,),
            "initial_state": (7,), "reset_state": (7,), "goal_reset_state": (7,),
            "goal_state": (7,), "reference_endpoint_state": (7,),
            "reference_endpoint_rgb": (size, size, 3), "prefix_actions": (prefix_len, 2),
            "reference_actions": (horizon, 2), "reference_applied_actions": (horizon, 2),
        }
        for key, shape in shapes.items():
            if data[key].shape != shape:
                raise ValueError(f"{key}: expected {shape}, received {data[key].shape}")
            if not np.isfinite(data[key]).all():
                raise ValueError(f"{key}: nonfinite values")
        if data["reset_initial_state"].shape not in {(0,), (7,)}:
            raise ValueError("reset_initial_state must be empty or a seven-element override")
        for key in ("initial_rgb", "history_rgb", "goal_rgb", "reference_endpoint_rgb"):
            if data[key].dtype != np.uint8:
                raise ValueError(f"{key} must be uint8")
        if not np.array_equal(data["initial_rgb"], data["history_rgb"][-1]):
            raise ValueError("history must end at the task's initial observation")
        if not np.array_equal(data["initial_proprio"], data["history_proprio"][-1]):
            raise ValueError("history must end at the task's initial proprioception")
        expected_actions = np.clip(data["prefix_actions"][-2 * skip:], -1.0, 1.0).reshape(2, skip, 2).astype(np.float32)
        if not np.array_equal(data["history_actions"], expected_actions):
            raise ValueError("history_actions must be the preceding applied action chunks")
        if pose_goal_success(data["initial_state"], data["goal_state"]):
            raise ValueError("initial state already satisfies the sampled goal")
        displacement = np.linalg.norm(data["goal_state"][2:4] - data["initial_state"][2:4])
        rotation = abs((data["goal_state"][4] - data["initial_state"][4] + np.pi) % (2 * np.pi) - np.pi)
        if displacement < 25.0 and rotation < 0.25:
            raise ValueError("sampled goal must require object motion")

    @property
    def seed(self) -> int:
        return int(self.arrays["reset_seed"])

    @property
    def split(self) -> str:
        return str(self.arrays["split"].item())

    @property
    def prefix_len(self) -> int:
        return len(self.arrays["prefix_actions"])

    @property
    def reference_horizon(self) -> int:
        return len(self.arrays["reference_actions"])

    def policy_inputs(self) -> dict[str, np.ndarray]:
        """Copy only pixels, measured proprioception and previously applied actions."""
        return {key: self.arrays[key].copy() for key in POLICY_KEYS}

    def restore(
        self, *, episode_horizon: int = 100, disturbance: Disturbance | None = None,
    ) -> PushTEnvironment:
        """Return evaluator-owned env at online step zero, with exact prefix replay.

        ``disturbance.step`` is relative to the online task, never to reset/prefix.
        ``env.steps`` remains absolute; subtract ``task.prefix_len`` in reports.
        """
        if episode_horizon < 1:
            raise ValueError("episode_horizon must be positive")
        event = disturbance or Disturbance()
        event = replace(event, step=event.step + self.prefix_len)
        data = self.arrays
        env = PushTEnvironment(
            size=int(data["size"]), horizon=self.prefix_len + episode_horizon,
            goal_kind="state", disturbance=event, terminate_on_success=False,
        )
        try:
            override = data["reset_initial_state"]
            env.reset(self.seed, goal=data["goal_reset_state"],
                      initial_state=None if override.size == 0 else override)
            np.testing.assert_array_equal(env.telemetry()["state"], data["reset_state"])
            history_rgb, history_proprio = [], []
            history_steps = {self.prefix_len - 10, self.prefix_len - 5, self.prefix_len}
            if 0 in history_steps:
                obs = env.observe()
                history_rgb.append(obs["rgb"])
                history_proprio.append(obs["proprio"])
            for index, action in enumerate(data["prefix_actions"], start=1):
                obs, _, _, _, _ = env.step(action)
                if index in history_steps:
                    history_rgb.append(obs["rgb"])
                    history_proprio.append(obs["proprio"])
            np.testing.assert_array_equal(env.telemetry()["state"], data["initial_state"])
            np.testing.assert_array_equal(np.asarray(history_rgb), data["history_rgb"])
            np.testing.assert_array_equal(np.asarray(history_proprio), data["history_proprio"])
            np.testing.assert_array_equal(env.goal_observation["rgb"], data["goal_rgb"])
            np.testing.assert_array_equal(env.goal_observation["proprio"], data["goal_proprio"])
            np.testing.assert_array_equal(env.telemetry()["goal_state"], data["goal_state"])
            return env
        except BaseException:
            env.close()
            raise

    def verify_reference(self) -> dict[str, Any]:
        """Evaluator-only proof that a saved action sequence reaches the sampled goal."""
        with self.restore(episode_horizon=self.reference_horizon) as env:
            initially_successful = env.telemetry()["state_goal_success"]
            for action in self.arrays["reference_actions"]:
                obs, _, _, _, _ = env.step(action)
            facts = env.telemetry()
            np.testing.assert_array_equal(facts["state"], self.arrays["reference_endpoint_state"])
            np.testing.assert_array_equal(obs["rgb"], self.arrays["reference_endpoint_rgb"])
            if initially_successful or not facts["state_goal_success"]:
                raise AssertionError("reference must transition from unsuccessful to successful")
            return {
                "exact_prefix_replay": True, "exact_reference_replay": True,
                "reference_goal_success": True, "initial_goal_success": False,
                "reference_position_error": facts["position_error"],
                "reference_angle_error": facts["angle_error"],
            }


def load_task(path: str | Path) -> ImageGoalTask:
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        return ImageGoalTask({key: source[key] for key in source.files}, path=path)
