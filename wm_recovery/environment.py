"""Reproducible adapter around DINO-WM's upstream Pymunk PushT environment.

The learned-policy observation is RGB plus pusher XY/velocity. Object poses,
coverage and snapshots are deliberately separate evaluator/collector APIs.
Actions are relative pusher targets in upstream units: delta pixels / 100.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


UPSTREAM_REVISION = "0a9492fa12044b852ae9e001cc74604b79c8bb0c"
UPSTREAM_URL = "https://github.com/gaoyuezhou/dino_wm"


def default_source_dir() -> Path:
    return Path(os.environ.get("DINO_WM_SOURCE", Path(__file__).resolve().parents[1] / ".cache/dino_wm"))


@lru_cache(maxsize=4)
def _upstream_module(source_dir: str):
    source = Path(source_dir) / "env/pusht/pusht_env.py"
    if not source.is_file():
        raise FileNotFoundError(
            f"DINO-WM source missing at {source}. Clone {UPSTREAM_URL} at "
            f"revision {UPSTREAM_REVISION}, or set DINO_WM_SOURCE."
        )
    spec = importlib.util.spec_from_file_location("_wm_recovery_upstream_pusht", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import upstream environment from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream_provenance(source_dir: Path | None = None) -> dict[str, str]:
    root = (source_dir or default_source_dir()).resolve()
    source = root / "env/pusht/pusht_env.py"
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "repository": UPSTREAM_URL,
        "revision": revision,
        "environment_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


@dataclass(frozen=True)
class Disturbance:
    """A fixed-time external event, before the indexed zero-based micro action."""

    kind: str = "none"
    step: int = 30
    offset: tuple[float, float] = (45.0, 0.0)
    angle: float = 0.0

    def __post_init__(self):
        if self.kind not in {"none", "block_shift", "camera_shift"}:
            raise ValueError(f"Unknown disturbance {self.kind!r}")
        if self.step < 0:
            raise ValueError("disturbance step must be nonnegative")
        if len(self.offset) != 2 or not np.isfinite(self.offset).all() or not np.isfinite(self.angle):
            raise ValueError("disturbance offset and angle must be finite")


@dataclass(frozen=True)
class ReplaySnapshot:
    """Evaluator-only snapshot; replay restores the collision/contact history too."""

    config: tuple
    seed: int
    initial_state: tuple[float, ...] | None
    goal_state: tuple[float, ...]
    actions: tuple[tuple[float, float], ...]


class PushTEnvironment:
    """Standalone micro-step API preserving upstream DINO-WM dynamics/rendering.

    The default ``goal_kind='state'`` uses DINO-WM's pusher+block pose criterion.
    The optional ``coverage`` task uses the original fixed goal and 95% overlap criterion.
    Changing a goal is only supported explicitly in state-goal mode.
    """

    action_scale = 100.0
    control_hz = 10

    def __init__(
        self,
        *,
        size: int = 224,
        horizon: int = 300,
        goal_kind: str = "state",
        disturbance: Disturbance | None = None,
        action_limit: float = 1.0,
        terminate_on_success: bool = True,
        source_dir: Path | None = None,
    ):
        if size < 16 or horizon < 1 or not np.isfinite(action_limit) or action_limit <= 0:
            raise ValueError("size >= 16, horizon >= 1 and a positive finite action_limit are required")
        if goal_kind not in {"coverage", "state"}:
            raise ValueError("goal_kind must be coverage or state")
        self.size = int(size)
        self.horizon = int(horizon)
        self.goal_kind = goal_kind
        self.disturbance = disturbance or Disturbance()
        self.action_limit = float(action_limit)
        self.terminate_on_success = bool(terminate_on_success)
        self.source_dir = (source_dir or default_source_dir()).resolve()
        self._module = _upstream_module(str(self.source_dir))
        self._env = self._make_upstream()
        self._goal_env = self._make_upstream()
        self._seed: int | None = None
        self._initial_state: tuple[float, ...] | None = None
        self._history: list[tuple[float, float]] = []
        self._steps = 0
        self._event_applied = False
        self._finished = False
        self._goal_state: np.ndarray | None = None
        self._requested_goal: np.ndarray | None = None
        self._goal_observation: dict[str, np.ndarray] | None = None

    def _make_upstream(self):
        return self._module.PushTEnv(
            with_velocity=True, render_size=self.size, relative=True,
            action_scale=self.action_scale, legacy=False, with_target=True,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def goal_observation(self) -> dict[str, np.ndarray]:
        if self._goal_observation is None:
            raise RuntimeError("call reset first")
        return {key: value.copy() for key, value in self._goal_observation.items()}

    @staticmethod
    def _checked_state(state) -> np.ndarray:
        values = np.asarray(state, dtype=np.float64)
        if values.shape == (5,):
            values = np.r_[values, 0.0, 0.0]
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("state must be finite [agent_x,y, block_x,y,angle, agent_vx,vy]")
        return values

    def reset(self, seed: int, goal=None, *, initial_state=None) -> dict[str, np.ndarray]:
        self._seed = int(seed)
        self._initial_state = None if initial_state is None else tuple(self._checked_state(initial_state))
        self._history = []
        self._steps = 0
        self._event_applied = False
        self._finished = False
        self._env.seed(self._seed)
        self._env.reset_to_state = None if self._initial_state is None else np.array(self._initial_state)
        self._env.reset()
        canonical_goal = np.array([256.0, 400.0, 256.0, 256.0, np.pi / 4, 0.0, 0.0])
        if goal is not None and self.goal_kind != "state":
            raise ValueError("nondefault goals require explicit goal_kind='state'")
        requested_goal = canonical_goal if goal is None else self._checked_state(goal)
        self._requested_goal = requested_goal.copy()
        self._goal_env.seed(self._seed)
        self._goal_env.reset_to_state = requested_goal
        raw_goal, actual_goal = self._goal_env.reset()
        self._goal_state = actual_goal.copy()
        self._goal_observation = {
            "rgb": raw_goal["visual"].copy(),
            "proprio": raw_goal["proprio"].astype(np.float32),
        }
        return self.observe()

    def observe(self) -> dict[str, np.ndarray]:
        if self._seed is None:
            raise RuntimeError("call reset first")
        state = self._env._get_obs()
        rgb = self._env.render("rgb_array")
        if self._event_applied and self.disturbance.kind == "camera_shift":
            dx, dy = self.disturbance.offset
            matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
            rgb = cv2.warpAffine(rgb, matrix, (self.size, self.size), borderMode=cv2.BORDER_CONSTANT)
        return {"rgb": rgb.copy(), "proprio": np.r_[state[:2], state[5:]].astype(np.float32)}

    def telemetry(self) -> dict[str, Any]:
        """Privileged collector/evaluator data; never merge this into model input."""
        if self._seed is None or self._goal_state is None:
            raise RuntimeError("call reset first")
        state = self._env._get_obs()
        goal_body = self._env._get_goal_pose_body(self._env.goal_pose)
        goal_geom = self._module.pymunk_to_shapely(goal_body, self._env.block.shapes)
        block_geom = self._module.pymunk_to_shapely(self._env.block, self._env.block.shapes)
        coverage = float(goal_geom.intersection(block_geom).area / goal_geom.area)
        position_error = float(np.linalg.norm(self._goal_state[:4] - state[:4]))
        # Modulo handles differences > 2 pi and avoids negative angle errors.
        angle_error = float(abs((state[4] - self._goal_state[4] + np.pi) % (2 * np.pi) - np.pi))
        state_success = position_error < 20.0 and angle_error < np.pi / 9
        coverage_success = coverage > 0.95
        return {
            "state": state.copy(), "goal_state": self._goal_state.copy(),
            "coverage": coverage, "coverage_success": bool(coverage_success),
            "state_goal_success": bool(state_success),
            "goal_success": bool(coverage_success if self.goal_kind == "coverage" else state_success),
            "position_error": position_error, "angle_error": angle_error,
            "contact_count": int(self._env.n_contact_points), "steps": self._steps,
        }

    def _apply_disturbance(self) -> dict[str, Any] | None:
        event = self.disturbance
        if event.kind == "none" or self._event_applied or self._steps != event.step:
            return None
        self._event_applied = True
        facts: dict[str, Any] = {"kind": event.kind, "step": self._steps, "offset": list(event.offset)}
        if event.kind == "block_shift":
            block = self._env.block
            facts["before_pose"] = [*block.position, block.angle]
            block.angle += event.angle
            block.position += event.offset
            block.velocity = (0.0, 0.0)
            block.angular_velocity = 0.0
            block.force = (0.0, 0.0)
            block.torque = 0.0
            self._env.space.reindex_shapes_for_body(block)
            bounds = [shape.bb for shape in block.shapes]
            x_adjust = max(0.0, 10.0 - min(bb.left for bb in bounds)) - max(0.0, max(bb.right for bb in bounds) - 502.0)
            y_adjust = max(0.0, 10.0 - min(bb.bottom for bb in bounds)) - max(0.0, max(bb.top for bb in bounds) - 502.0)
            block.position += (x_adjust, y_adjust)
            self._env.space.reindex_shapes_for_body(block)
            facts["after_pose"] = [*block.position, block.angle]
            facts["applied_offset"] = (np.array(facts["after_pose"][:2]) - facts["before_pose"][:2]).tolist()
        return facts

    def step(self, action):
        if self._seed is None:
            raise RuntimeError("call reset first")
        if self._finished:
            raise RuntimeError("episode finished; call reset before step")
        requested = np.asarray(action, dtype=np.float64)
        if requested.shape != (2,) or not np.isfinite(requested).all():
            raise ValueError("action must be a finite relative [dx,dy] / 100")
        applied = np.clip(requested, -self.action_limit, self.action_limit)
        event = self._apply_disturbance()
        target = np.asarray(self._env.agent.position) + applied * self.action_scale
        self._env.step(applied)
        self._history.append(tuple(requested))
        self._steps += 1
        truth = self.telemetry()
        terminated = bool(self.terminate_on_success and truth["goal_success"])
        truncated = bool(self._steps >= self.horizon and not terminated)
        self._finished = terminated or truncated
        info = {
            "requested_action": requested.astype(np.float32),
            "applied_action": applied.astype(np.float32),
            "target_position": target.astype(np.float32),
            "action_clipped": bool(np.any(requested != applied)),
            "exogenous_transition": event is not None,
            "sensor_shift_active": bool(self._event_applied and self.disturbance.kind == "camera_shift"),
            "disturbance": event,
            "goal_success": truth["goal_success"],
            "coverage": truth["coverage"],
            "state_goal_success": truth["state_goal_success"],
            "contact_count": truth["contact_count"],
            "steps": self._steps,
        }
        return self.observe(), min(truth["coverage"] / 0.95, 1.0), terminated, truncated, info

    def _config_key(self) -> tuple:
        return (self.size, self.horizon, self.goal_kind, self.disturbance,
                self.action_limit, self.terminate_on_success, str(self.source_dir))

    def snapshot(self) -> ReplaySnapshot:
        if self._seed is None or self._requested_goal is None:
            raise RuntimeError("call reset first")
        return ReplaySnapshot(self._config_key(), self._seed, self._initial_state,
                              tuple(self._requested_goal), tuple(self._history))

    def restore(self, snapshot: ReplaySnapshot) -> dict[str, np.ndarray]:
        if snapshot.config != self._config_key():
            raise ValueError("snapshot belongs to a differently configured environment")
        goal = snapshot.goal_state if self.goal_kind == "state" else None
        self.reset(snapshot.seed, goal, initial_state=snapshot.initial_state)
        for action in snapshot.actions:
            self.step(action)
        return self.observe()

    def render(self, size: int | None = None) -> np.ndarray:
        """Diagnostic rendering before synthetic camera shifts; observations use observe()."""
        if self._seed is None:
            raise RuntimeError("call reset first")
        original_size = self._env.render_size
        try:
            if size is not None:
                self._env.render_size = int(size)
            return self._env.render("rgb_array").copy()
        finally:
            self._env.render_size = original_size

    def close(self):
        self._env.close()
        self._goal_env.close()

    def metadata(self) -> dict[str, Any]:
        return {
            "environment": "DINO-WM PushT (Pymunk)",
            "source": upstream_provenance(self.source_dir),
            "observation": ["rgb", "agent_xy_velocity"],
            "action": "relative pusher target delta_pixels / 100; clipped before upstream PD control",
            "size": self.size, "horizon": self.horizon, "control_hz": self.control_hz,
            "goal_kind": self.goal_kind, "action_limit": self.action_limit,
            "terminate_on_success": self.terminate_on_success,
            "disturbance": asdict(self.disturbance),
            "snapshot_method": "deterministic initial-state and action-prefix replay",
        }
