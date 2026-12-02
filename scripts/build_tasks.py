"""Build deterministic reachable DINO-WM image goals before model evaluation.

A privileged explorer is used only offline. Search selects the earliest eligible
contact-rich 25-microstep window, never a window preferred by a tested model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.collect_data import ContactExplorer, parse_seeds
from wm_recovery.environment import PushTEnvironment
from wm_recovery.tasks import ImageGoalTask, POLICY_KEYS, TASK_SCHEMA, pose_goal_success


TASK_SPLITS = {"development": range(300, 310), "final_test": range(10000, 10030),
               "final_v2": range(20000, 20030)}
SEARCH = {
    "maximum_microsteps": 600, "reference_microsteps": 25, "first_start_microstep": 10,
    "candidate_stride": 5, "frameskip": 5, "history_length": 3,
    "contact_in_first_microsteps": 5, "minimum_translation_pixels": 25.0,
    "minimum_rotation_radians": 0.25, "selection": "earliest_eligible_window",
}


class TaskSearchFailure(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__(f"No eligible goal within the fixed search bound for seed {report['seed']}")


def build_task(seed: int, split: str, *, size: int = 224) -> tuple[ImageGoalTask, dict]:
    """Search one fixed, bounded trajectory. Failure retains a full filtering log."""
    if split not in TASK_SPLITS or seed not in TASK_SPLITS[split]:
        raise ValueError("seed outside declared task partition")
    horizon, skip = SEARCH["reference_microsteps"], SEARCH["frameskip"]
    report = {"seed": seed, "status": "searching", "candidates": [], "rejected": {}}
    actor = ContactExplorer(seed)
    with PushTEnvironment(size=size, horizon=SEARCH["maximum_microsteps"],
                          terminate_on_success=False) as env:
        obs = env.reset(seed)
        observations, states = [obs], [env.telemetry()["state"]]
        requested, applied, contacts = [], [], []
        for end in range(1, SEARCH["maximum_microsteps"] + 1):
            # Preserve float64 commands, not the float32 logging view, for exact replay.
            action = np.asarray(actor.act(states[-1]), dtype=np.float64)
            obs, _, _, _, info = env.step(action)
            observations.append(obs)
            states.append(env.telemetry()["state"])
            requested.append(action.copy())
            applied.append(np.clip(action, -env.action_limit, env.action_limit))
            contacts.append(info["contact_count"])
            start = end - horizon
            if start < SEARCH["first_start_microstep"] or start % SEARCH["candidate_stride"]:
                continue
            translation = float(np.linalg.norm(states[end][2:4] - states[start][2:4]))
            rotation = float(abs((states[end][4] - states[start][4] + np.pi) % (2 * np.pi) - np.pi))
            candidate = {"start": start, "end": end, "translation_pixels": translation,
                         "rotation_radians": rotation,
                         "initial_contact_count": int(sum(contacts[start:start + SEARCH["contact_in_first_microsteps"]]))}
            reason = None
            if candidate["initial_contact_count"] == 0:
                reason = "no_early_contact"
            elif translation < SEARCH["minimum_translation_pixels"] and rotation < SEARCH["minimum_rotation_radians"]:
                reason = "insufficient_object_motion"
            elif pose_goal_success(states[start], states[end]):
                reason = "initial_state_already_satisfies_endpoint_goal"
            if reason is None:
                # Upstream reset settles the rendered goal by one physics substep.
                # Store both the requested and actual states; verify the reference
                # reaches the actual rendered goal before accepting this window.
                with PushTEnvironment(size=size, terminate_on_success=False) as goal_env:
                    goal_env.reset(seed, goal=states[end])
                    goal = goal_env.goal_observation
                    goal_state = goal_env.telemetry()["goal_state"]
                settled_translation = float(np.linalg.norm(goal_state[2:4] - states[start][2:4]))
                settled_rotation = float(abs((goal_state[4] - states[start][4] + np.pi) % (2 * np.pi) - np.pi))
                if settled_translation < SEARCH["minimum_translation_pixels"] and settled_rotation < SEARCH["minimum_rotation_radians"]:
                    reason = "settled_goal_insufficient_object_motion"
                elif pose_goal_success(states[start], goal_state):
                    reason = "initial_state_already_satisfies_rendered_goal"
                elif not pose_goal_success(states[end], goal_state):
                    reason = "reference_does_not_reach_rendered_goal"
            candidate["rejection"] = reason
            report["candidates"].append(candidate)
            if reason:
                report["rejected"][reason] = report["rejected"].get(reason, 0) + 1
                continue
            history_indices = list(range(start - 2 * skip, start + 1, skip))
            arrays = {
                "schema": np.array(TASK_SCHEMA), "success_metric": np.array("dino_pose_goal"),
                "split": np.array(split), "reset_seed": np.array(seed), "size": np.array(size),
                "frameskip": np.array(skip), "history_length": np.array(3),
                "reset_initial_state": np.array([], dtype=np.float64), "reset_state": states[0],
                "prefix_actions": np.asarray(requested[:start]),
                "initial_state": states[start], "initial_rgb": observations[start]["rgb"],
                "initial_proprio": observations[start]["proprio"],
                "history_rgb": np.stack([observations[t]["rgb"] for t in history_indices]),
                "history_proprio": np.stack([observations[t]["proprio"] for t in history_indices]),
                "history_actions": np.asarray(applied[start - 2 * skip:start]).reshape(2, skip, 2).astype(np.float32),
                "goal_reset_state": states[end], "goal_state": goal_state,
                "goal_rgb": goal["rgb"], "goal_proprio": goal["proprio"],
                "reference_actions": np.asarray(requested[start:end]),
                "reference_applied_actions": np.asarray(applied[start:end]),
                "reference_endpoint_state": states[end], "reference_endpoint_rgb": observations[end]["rgb"],
                "reference_contacts": np.asarray(contacts[start:end]),
                "search_config_json": np.array(json.dumps(SEARCH, sort_keys=True)),
            }
            task = ImageGoalTask(arrays)
            report.update(task.verify_reference())
            report.update(status="verified", prefix_microsteps=start,
                          reference_microsteps=horizon, candidates_examined=len(report["candidates"]),
                          rejected_candidates=sum(report["rejected"].values()),
                          goal_translation_pixels=settled_translation,
                          goal_rotation_radians=settled_rotation,
                          goal_render_settling_position_pixels=float(np.linalg.norm(goal_state[:4] - states[end][:4])))
            return task, report
    report.update(status="failed", candidates_examined=len(report["candidates"]),
                  rejected_candidates=sum(report["rejected"].values()))
    raise TaskSearchFailure(report)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", choices=TASK_SPLITS, required=True)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--freeze-manifest", type=Path,
                        help="required before final_test; declares frozen model/policy/budgets/conditions")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if any(seed not in TASK_SPLITS[args.split] for seed in seeds):
        parser.error(f"seed outside declared {args.split} partition")
    if args.split in {"final_test", "final_v2"} and (args.freeze_manifest is None or not args.freeze_manifest.is_file()):
        parser.error("final task generation requires a saved freeze manifest")
    if args.split == "final_test":
        from wm_recovery.provenance import verify_frozen_generation
        verify_frozen_generation(args.freeze_manifest, seeds, Path(__file__).resolve().parents[1], size=args.size)
    if args.split == "final_v2":
        from wm_recovery.provenance_v2 import verify_frozen_generation_v2
        verify_frozen_generation_v2(args.freeze_manifest, seeds, Path(__file__).resolve().parents[1], size=args.size)
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    manifest = {
        "schema": TASK_SCHEMA, "complete": False, "split": args.split, "seeds": seeds,
        "search": SEARCH, "size": args.size, "success_metric": "dino_pose_goal",
        "policy_input_keys": list(POLICY_KEYS), "actor_uses_privileged_state_offline_only": True,
        "selection_uses_model_predictions": False, "tasks": [], "failed_seeds": [],
        "source_hashes": {str(path.relative_to(root)): _sha256(path) for path in (
            root / "scripts/build_tasks.py", root / "scripts/collect_data.py",
            root / "wm_recovery/tasks.py", root / "wm_recovery/environment.py",
        )},
        "goal_rendering": "upstream reset settles one physics substep; requested and rendered poses saved; reference verified",
    }
    if args.freeze_manifest:
        from wm_recovery.provenance import freeze_binding
        manifest["freeze_manifest"] = freeze_binding(args.freeze_manifest, root)
    with PushTEnvironment(size=args.size) as env:
        manifest["environment"] = env.metadata()
    destination = args.out / "manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    started = perf_counter()
    for seed in seeds:
        try:
            task, report = build_task(seed, args.split, size=args.size)
            target = args.out / f"task_{seed:06d}.npz"
            np.savez_compressed(target, **task.arrays)
            report.update(file=target.name, sha256=_sha256(target), bytes=target.stat().st_size)
        except TaskSearchFailure as error:
            report = error.report
            manifest["failed_seeds"].append(seed)
        manifest["tasks"].append(report)
        destination.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items() if key != "candidates"}), flush=True)
    manifest["elapsed_seconds"] = perf_counter() - started
    manifest["complete"] = not manifest["failed_seeds"] and len(manifest["tasks"]) == len(seeds)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    if not manifest["complete"]:
        raise SystemExit(f"Task generation failed explicitly for seeds {manifest['failed_seeds']}; see {destination}")


if __name__ == "__main__":
    main()
