"""Collect upstream PushT transitions with an explicitly privileged exploration actor.

The actor uses object pose only to acquire varied contact trajectories. Its
privileged state is never saved as an input to the learned world model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from wm_recovery.environment import Disturbance, PushTEnvironment


SPLIT_SEEDS = {
    "train": range(0, 80),
    "validation": range(100, 116),
    "calibration": range(200, 220),
    "development": range(300, 310),
}


def parse_seeds(value: str) -> list[int]:
    result = []
    for part in value.split(","):
        if ":" in part:
            start, end = map(int, part.split(":"))
            result.extend(range(start, end))
        else:
            result.append(int(part))
    if not result or len(set(result)) != len(result):
        raise ValueError("seeds must be nonempty and unique")
    return result


class ContactExplorer:
    """Privileged data actor using bounded orbit/push segments with inward bias."""

    version = "privileged_contact_explorer_v4"

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed + 73191)
        self.waypoint = None
        self.direction = None
        self.phase = "orbit"
        self.phase_steps = 0

    def act(self, state: np.ndarray) -> np.ndarray:
        pusher = state[:2]
        block = state[2:4] + 45 * np.array([-np.sin(state[4]), np.cos(state[4])])
        if self.direction is None or (self.phase == "push" and (
            self.phase_steps >= 35 or np.linalg.norm(pusher - self.waypoint) < 15
        )):
            self.phase = "orbit"
            self.phase_steps = 0
            if np.any(block < 150) or np.any(block > 362):
                destination = self.rng.uniform(205, 307, 2)
                outward = block - destination
            else:
                theta = np.arctan2(pusher[1] - block[1], pusher[0] - block[0])
                theta += self.rng.uniform(-1.0, 1.0)
                outward = np.array([np.cos(theta), np.sin(theta)])
            self.direction = outward / max(np.linalg.norm(outward), 1e-8)
        if self.phase == "orbit":
            relative = pusher - block
            radius = np.linalg.norm(relative)
            current_angle = np.arctan2(relative[1], relative[0])
            desired_angle = np.arctan2(self.direction[1], self.direction[0])
            angle_error = (desired_angle - current_angle + np.pi) % (2 * np.pi) - np.pi
            if abs(angle_error) < 0.20 or self.phase_steps >= 60:
                self.phase = "push"
                self.phase_steps = 0
                self.waypoint = block - self.direction * self.rng.uniform(25, 55)
            elif radius < 105:
                self.waypoint = block + relative / max(radius, 1e-8) * 125
            else:
                next_angle = current_angle + np.clip(angle_error, -0.4, 0.4)
                self.waypoint = block + 125 * np.array([np.cos(next_angle), np.sin(next_angle)])
            self.waypoint = np.clip(self.waypoint, 22, 490)
        self.phase_steps += 1
        delta = self.waypoint - pusher
        norm = max(float(np.linalg.norm(delta)), 1e-8)
        speed = self.rng.uniform(25, 40)
        delta = delta * min(1.0, speed / norm)
        return np.clip(delta / 100.0 + self.rng.normal(0, 0.012, 2), -0.5, 0.5)


def collect_episode(env: PushTEnvironment, seed: int, frames: int, frameskip: int, split: str):
    obs = env.reset(seed)
    goal = env.goal_observation
    actor = ContactExplorer(seed)
    values = {key: [] for key in (
        "rgb", "next_rgb", "proprio", "next_proprio", "requested_action", "applied_action",
        "terminated", "truncated", "exogenous_transition", "sensor_shift_active",
        "goal_success", "coverage", "contact_count",
        "privileged_state", "next_privileged_state",
    )}
    for _ in range(frames):
        before = obs
        state_before = env.telemetry()["state"]
        requested, applied = [], []
        external = False
        contacts = 0
        terminated = truncated = False
        for _ in range(frameskip):
            action = actor.act(env.telemetry()["state"])
            obs, _, terminated, truncated, info = env.step(action)
            requested.append(info["requested_action"])
            applied.append(info["applied_action"])
            external |= info["exogenous_transition"]
            contacts += info["contact_count"]
        values["rgb"].append(before["rgb"])
        values["next_rgb"].append(obs["rgb"])
        values["proprio"].append(before["proprio"])
        values["next_proprio"].append(obs["proprio"])
        values["privileged_state"].append(state_before)
        values["next_privileged_state"].append(env.telemetry()["state"])
        values["requested_action"].append(requested)
        values["applied_action"].append(applied)
        for key, value in {
            "terminated": terminated, "truncated": truncated,
            "exogenous_transition": external, "sensor_shift_active": info["sensor_shift_active"],
            "goal_success": info["goal_success"], "coverage": info["coverage"], "contact_count": contacts,
        }.items():
            values[key].append(value)
        if terminated or truncated:
            break
    arrays = {key: np.asarray(value) for key, value in values.items()}
    start_steps = np.arange(len(arrays["rgb"]), dtype=np.int64) * frameskip
    arrays.update(seed=np.array(seed), split=np.array(split), frameskip=np.array(frameskip),
                  goal_rgb=goal["rgb"], goal_proprio=goal["proprio"],
                  actor=np.array(ContactExplorer.version),
                  start_micro_step=start_steps, end_micro_step=start_steps + frameskip,
                  time_seconds=start_steps / env.control_hz,
                  next_time_seconds=(start_steps + frameskip) / env.control_hz)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", choices=["train", "validation", "calibration", "development"], required=True)
    parser.add_argument("--frames", type=int, default=60, help="macro transitions per episode")
    parser.add_argument("--frameskip", type=int, default=5, help="micro actions per transition")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--max-bytes", type=int, default=2_000_000_000)
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if any(seed not in SPLIT_SEEDS[args.split] for seed in seeds):
        parser.error(f"seed outside frozen {args.split} partition {SPLIT_SEEDS[args.split]}")
    if args.frames < 1 or args.frameskip < 1 or args.max_bytes < 1:
        parser.error("frames, frameskip and max-bytes must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    manifest = {"schema": "pusht_macro_transitions_v1", "complete": False, "split": args.split,
                "seeds": seeds, "frameskip": args.frameskip, "frames": args.frames,
                "actor": ContactExplorer.version,
                "actor_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "actor_uses_object_state": True,
                "model_inputs": ["rgb", "proprio", "applied_action"],
                "evaluation_only": ["privileged_state", "next_privileged_state", "coverage", "contact_count"],
                "episodes": []}
    total_bytes = 0
    with PushTEnvironment(size=args.size, horizon=args.frames * args.frameskip,
                          terminate_on_success=False, disturbance=Disturbance()) as env:
        manifest["environment"] = env.metadata()
        for seed in seeds:
            arrays = collect_episode(env, seed, args.frames, args.frameskip, args.split)
            target = args.out / f"episode_{seed:06d}.npz"
            np.savez_compressed(target, **arrays)
            size = target.stat().st_size
            total_bytes += size
            if total_bytes > args.max_bytes:
                raise RuntimeError(f"dataset exceeds requested {args.max_bytes} byte cap")
            entry = {"seed": seed, "file": target.name, "transitions": len(arrays["rgb"]),
                     "bytes": size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                     "contact_transitions": int(np.count_nonzero(arrays["contact_count"])),
                     "block_path_pixels": float(np.linalg.norm(
                         arrays["next_privileged_state"][:, 2:4] - arrays["privileged_state"][:, 2:4], axis=1).sum()),
                     "block_max_displacement_pixels": float(np.linalg.norm(
                         arrays["next_privileged_state"][:, 2:4] - arrays["privileged_state"][0, 2:4], axis=1).max())}
            manifest["episodes"].append(entry)
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(json.dumps(entry), flush=True)
    manifest["elapsed_seconds"] = perf_counter() - started
    manifest["total_bytes"] = total_bytes
    manifest["complete"] = True
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"elapsed_seconds": manifest["elapsed_seconds"], "total_bytes": total_bytes}))


if __name__ == "__main__":
    main()
