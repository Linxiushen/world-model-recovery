"""Post-freeze CPU replay and 20-step zero-relative-action stability diagnostic.

This supplementary analysis never invokes a model or modifies primary results.
Unknown/mismatched episodes remain in the assigned inventory, without holding.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from wm_recovery.environment import Disturbance, default_source_dir
from wm_recovery.tasks import load_task

HOLD_STEPS = 20
LEARNED_POLICIES = {"frozen_mpc", "adapted_mpc", "residual_mpc"}
VALID_CONDITIONS = {"clean", "block_shift", "camera_shift"}
LIMITATIONS = [
    "Post-hoc descriptive diagnostic; primary first-hit labels and rates are unchanged.",
    "Ground truth verifies first hit and defines hold start; visual recognition or oracle-free stopping is not tested.",
    "Zero relative action retargets the current pusher position each microstep through PD control; it is not zero force or a fixed absolute hold.",
    "Conditional retention uses policy-specific successful subsets and is not a causal policy comparison.",
    "No original full simulator snapshots were stored; exact saved telemetry and available RGB checks are not full-state checksums.",
    "The unexecuted CEM chunk and original policy continuation are not evaluated.",
    "pusher_servo is excluded from recorded-action replay because it did not save action traces.",
    "Unknown/mismatched cases remain explicit; an observed retained-hit count over assigned cases is not a complete stability rate when unknowns exist.",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reject_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def read_json_bytes(data):
    return json.loads(data, parse_constant=reject_constant)


def display_path(path, root=ROOT):
    path = Path(path).resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def rooted_path(value, root=ROOT):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


class Inputs:
    """Snapshot content hashes and detect changes before committing a report."""

    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.receipts = {}
        self.paths = {}

    def read(self, path, *, optional=False):
        path = Path(path).resolve()
        key = display_path(path, self.root)
        data = path.read_bytes() if path.is_file() else None
        receipt = {"exists": data is not None, "sha256": digest(data) if data is not None else None,
                   "bytes": len(data) if data is not None else None}
        if key in self.receipts and self.receipts[key] != receipt:
            raise ValueError(f"input changed during analysis: {key}")
        self.receipts[key] = receipt
        self.paths[key] = path
        if data is None and not optional:
            raise FileNotFoundError(key)
        return data

    def json(self, path):
        return read_json_bytes(self.read(path))

    def changed(self):
        changes = []
        for key, before in self.receipts.items():
            path = self.paths[key]
            data = path.read_bytes() if path.is_file() else None
            after = {"exists": data is not None, "sha256": digest(data) if data is not None else None,
                     "bytes": len(data) if data is not None else None}
            if before != after:
                changes.append({"path": key, "before": before, "after": after})
        return changes


class Audit:
    def __init__(self):
        self.errors = []
        self.checks = 0
        self.rgb_frames_checked = 0

    def same(self, name, expected, actual):
        self.checks += 1
        if type(expected) is bool:
            equal = type(actual) in (bool, np.bool_) and bool(actual) == expected
        else:
            equal = expected == actual
        if not equal:
            self.errors.append({"field": name, "expected": expected, "actual": actual})

    def array(self, name, expected, actual, *, rgb=False):
        self.checks += 1
        if rgb:
            self.rgb_frames_checked += 1
        expected, actual = np.asarray(expected), np.asarray(actual)
        if expected.dtype != actual.dtype or not np.array_equal(expected, actual):
            item = {"field": name, "expected_shape": list(expected.shape),
                    "actual_shape": list(actual.shape), "expected_dtype": str(expected.dtype),
                    "actual_dtype": str(actual.dtype),
                    "expected_sha256": digest(expected.tobytes()), "actual_sha256": digest(actual.tobytes())}
            if expected.shape == actual.shape:
                item["unequal_elements"] = int(np.count_nonzero(expected != actual))
            self.errors.append(item)


def validate_trace(rows, episode, horizon):
    if not isinstance(rows, list) or not rows:
        raise ValueError("trace must be a nonempty list")
    step = 0
    for index, row in enumerate(rows):
        actions = np.asarray(row["applied_actions"], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 2 or not 1 <= len(actions) <= 5:
            raise ValueError(f"trace row {index}: expected 1..5 two-dimensional actions")
        if not np.isfinite(actions).all() or np.max(np.abs(actions)) > 0.45000001:
            raise ValueError(f"trace row {index}: invalid frozen CEM action range")
        if not np.array_equal(actions, actions.astype(np.float32).astype(np.float64)):
            raise ValueError(f"trace row {index}: saved actions are not exact float32 values")
        if len(actions) != 5 and index != len(rows) - 1:
            raise ValueError("only the terminal chunk may be partial")
        expected_prediction_step = step + 5
        step += len(actions)
        if row["step"] != step or row["prediction_step"] != expected_prediction_step:
            raise ValueError(f"trace row {index}: inconsistent action/step boundaries")
        if type(row["success"]) is not bool:
            raise ValueError("trace success must be Boolean")
        if any(not np.isfinite(row[key]) for key in ("position_error", "angle_error", "coverage")):
            raise ValueError("nonfinite trace telemetry")
        if row["success"] and index != len(rows) - 1:
            raise ValueError("saved execution continued after a successful row")
    if type(episode["success"]) is not bool or type(episode["steps"]) is not int:
        raise ValueError("episode success/steps have invalid types")
    if step != episode["steps"] or not 1 <= step <= horizon:
        raise ValueError("trace length does not match recorded episode/horizon")
    if rows[-1]["success"] != episode["success"]:
        raise ValueError("terminal trace and episode success disagree")
    if not episode["success"] and step != horizon:
        raise ValueError("unsuccessful episode ended before the assigned horizon")
    if episode["planning_calls"] != len(rows):
        raise ValueError("saved planning_calls differs from trace length")


def make_event(condition, args):
    if condition == "clean":
        return Disturbance(kind="none")
    amount = args["shift_pixels"] if condition == "block_shift" else args["camera_pixels"]
    return Disturbance(kind=condition, step=args["disturbance_step"], offset=(amount, 0.))


def replay_episode(task, episode, rows, args, capture=None):
    """Replay every original action, verify before holding, never infer new actions."""
    validate_trace(rows, episode, args["horizon"])
    audit = Audit()
    condition = episode["condition"]
    event = make_event(condition, args)
    first_hit = None
    disturbance_event = None
    event_step = None
    actual_shift = None
    observed_disturbance = False
    max_coverage = 0.
    result = {"status": "replay_mismatch", "replay_verified": False,
              "first_hit_step": None, "hold": None, "capture_available": capture is not None,
              "original_full_state_checksum_available": False}
    if capture is not None:
        expected_steps = np.array([0] + [row["step"] for row in rows])
        audit.array("capture.steps", expected_steps, capture["steps"])
        audit.array("capture.predicted_steps", np.array([0] + [row["prediction_step"] for row in rows]),
                    capture["predicted_steps"])
        audit.same("capture.policy", episode["policy"], str(capture["policy"].item()))
        audit.same("capture.seed", episode["seed"], int(capture["seed"].item()))
        audit.array("capture.goal", task.arrays["goal_rgb"], capture["goal"], rgb=True)
        if len(capture["actual"]) != len(expected_steps):
            raise ValueError("capture frame count differs from trace boundaries")
    with task.restore(episode_horizon=args["horizon"] + HOLD_STEPS, disturbance=event) as env:
        audit.same("initial.goal_success", False, env.telemetry()["goal_success"])
        if capture is not None:
            audit.array("capture.actual[0]", capture["actual"][0], env.observe()["rgb"], rgb=True)
        for index, row in enumerate(rows):
            chunk_event = None
            for action in row["applied_actions"]:
                obs, _, terminated, truncated, info = env.step(np.asarray(action, dtype=np.float64))
                online_step = env.steps - task.prefix_len
                audit.same(f"step[{online_step}].terminated", False, terminated)
                audit.same(f"step[{online_step}].truncated", False, truncated)
                audit.array(f"step[{online_step}].applied_action", np.asarray(action, dtype=np.float32),
                            info["applied_action"])
                max_coverage = max(max_coverage, info["coverage"])
                if info["goal_success"] and first_hit is None:
                    first_hit = online_step
                if info["disturbance"] is not None:
                    chunk_event = disturbance_event = info["disturbance"]
                    event_step = int(disturbance_event["step"] - task.prefix_len)
                    if disturbance_event["kind"] == "block_shift":
                        actual_shift = float(np.linalg.norm(disturbance_event["applied_offset"]))
                    observed_disturbance = bool(disturbance_event["kind"] == "camera_shift" or
                        np.linalg.norm(np.asarray(disturbance_event["after_pose"][:2]) -
                                       disturbance_event["before_pose"][:2]) > .01)
            truth = env.telemetry()
            prefix = f"row[{index}]"
            audit.same(f"{prefix}.step", row["step"], env.steps - task.prefix_len)
            audit.same(f"{prefix}.success", row["success"], truth["goal_success"])
            for key in ("position_error", "angle_error", "coverage"):
                audit.same(f"{prefix}.{key}", row[key], truth[key])
            audit.same(f"{prefix}.disturbance_event", row["disturbance_event"], chunk_event)
            if capture is not None:
                audit.array(f"capture.actual[{index + 1}]", capture["actual"][index + 1], obs["rgb"], rgb=True)
        audit.same("episode.first_hit_step", episode["steps"] if episode["success"] else None, first_hit)
        audit.same("episode.success", episode["success"], truth["goal_success"])
        for saved, actual in (("final_position_error", "position_error"),
                              ("final_angle_error", "angle_error"), ("final_coverage", "coverage")):
            audit.same(f"episode.{saved}", episode[saved], truth[actual])
        for key, actual in (("max_coverage", max_coverage), ("intervention_step", event_step),
                            ("observed_disturbance", observed_disturbance),
                            ("disturbance_event", disturbance_event), ("actual_shift_pixels", actual_shift)):
            audit.same(f"episode.{key}", episode[key], actual)
        result.update(first_hit_step=first_hit, checks=audit.checks,
                      rgb_frames_checked=audit.rgb_frames_checked, mismatches=audit.errors)
        if audit.errors:
            return result
        result["replay_verified"] = True
        if not episode["success"]:
            result["status"] = "not_primary_success"
            return result
        # Continue this exact environment instance, preserving velocity/contact history.
        hit_state = truth["state"].copy()
        hold_rows = []
        for offset in range(1, HOLD_STEPS + 1):
            _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float64))
            if terminated or (truncated and offset != HOLD_STEPS) or info["disturbance"] is not None:
                raise ValueError("unexpected termination or new disturbance during hold")
            facts = env.telemetry()
            hold_rows.append({"after_hit_microstep": offset, "success": facts["goal_success"],
                              "position_error": facts["position_error"], "angle_error": facts["angle_error"],
                              "coverage": facts["coverage"],
                              "pusher_displacement_pixels": float(np.linalg.norm(facts["state"][:2] - hit_state[:2])),
                              "block_displacement_pixels": float(np.linalg.norm(facts["state"][2:4] - hit_state[2:4]))})
        result["status"] = "hold_measured"
        result["hold"] = {
            "microsteps": HOLD_STEPS, "simulated_seconds": HOLD_STEPS / env.control_hz,
            "command": [0.0, 0.0], "command_semantics": "zero_relative_pusher_target_per_microstep",
            "hold_all20_success": all(row["success"] for row in hold_rows),
            "hold_final20_success": hold_rows[-1]["success"],
            "first_exit_microstep": next((r["after_hit_microstep"] for r in hold_rows if not r["success"]), None),
            "hold_success_steps": sum(r["success"] for r in hold_rows),
            "maximum_position_error": max(r["position_error"] for r in hold_rows),
            "maximum_angle_error": max(r["angle_error"] for r in hold_rows),
            "samples": hold_rows,
        }
    return result


def selected_seeds(args, manifest):
    value = args.get("seeds", "")
    seeds = [int(item) for item in value.split(",")] if value else list(manifest["seeds"])
    if len(set(seeds)) != len(seeds) or not seeds or not set(seeds) <= set(manifest["seeds"]):
        raise ValueError("invalid assigned seed list")
    return seeds


def validate_final_identity(config, freeze):
    """Validate labels against the freeze, not just the replayable action record."""
    args = config["args"]
    policy = args.get("policy", config.get("policy"))
    applicable = set(freeze["evaluation"]) - ({"gain"} if policy in LEARNED_POLICIES else
        {"planning_horizon", "candidates", "iterations", "batch_size", "proprio_weight",
         "goal_patch_weight", "goal_patch_count", "predictor_precision"})
    for name in applicable:
        if name not in args or args[name] != freeze["evaluation"][name]:
            raise ValueError(f"missing/different frozen evaluation setting: {name}")
    expected_sources = {key: value for key, value in freeze["source_hashes"].items()
                        if key.endswith(".py") and key.split("/")[0] in {"scripts", "wm_recovery", "integrations"}}
    if config.get("source_hashes") != expected_sources:
        raise ValueError("run source inventory differs from freeze")
    if policy == "pusher_servo":
        if config.get("adaptation") is not None:
            raise ValueError("servo must not have an adaptation")
        return
    base = config.get("base", {})
    for name, expected in freeze["base_identity"].items():
        if name not in base or base[name] != expected:
            raise ValueError(f"run base identity differs from freeze: {name}")
    for name in ("attention_backend", "attention_implementation_sha256"):
        if base.get(name) != freeze[name]:
            raise ValueError(f"run attention identity differs from freeze: {name}")
    if base.get("source_files_sha256") != freeze["upstream_source_hashes"]:
        raise ValueError("run upstream source inventory differs from freeze")
    seed = args.get("model_seed")
    if policy == "frozen_mpc":
        if seed is not None or args.get("adapter") or args.get("calibration"):
            raise ValueError("frozen baseline has unexpected adapter/seed/calibration")
        if any(config.get(key) is not None for key in ("adaptation", "adapter_sha256", "calibration_sha256", "threshold")):
            raise ValueError("frozen baseline has unexpected adaptation identity")
        if config.get("adapter_merged_for_inference") is not False:
            raise ValueError("frozen baseline must not merge adapters")
        return
    if type(seed) is not int or str(seed) not in freeze["adapters"]:
        raise ValueError("run model seed is not a frozen adapter seed")
    adapter = freeze["adapters"][str(seed)]
    if not args.get("adapter") or config.get("adapter_sha256") != adapter["adapter_sha256"]:
        raise ValueError("run adapter hash differs from frozen model seed")
    if config.get("adaptation") != adapter["metadata"]:
        raise ValueError("run adaptation metadata differs from freeze")
    if config.get("adapter_merged_for_inference") is not True:
        raise ValueError("frozen adapted run requires a merged adapter")
    if config.get("merged_lora_layers") != adapter["metadata"]["adapted_layers"]:
        raise ValueError("merged adapter layer inventory differs from freeze")
    if policy == "residual_mpc":
        if not args.get("calibration") or config.get("calibration_sha256") != adapter["calibration_sha256"]:
            raise ValueError("run calibration hash differs from frozen model seed")
        if config.get("threshold") != adapter["calibration_identity"]["visual_residual_threshold"]:
            raise ValueError("run alarm threshold differs from frozen calibration")
    elif args.get("calibration") or config.get("calibration_sha256") is not None or config.get("threshold") is not None:
        raise ValueError("adapted_mpc must not use residual calibration")


def index_episodes(data, assigned, policy, model_seed, split):
    """Keep damaged JSONL in an audit while retaining the complete assigned grid."""
    index = defaultdict(list)
    errors, invalid_keys = [], set()
    for number, line in enumerate(data.splitlines(), start=1):
        if not line.strip():
            continue
        key = None
        try:
            episode = read_json_bytes(line)
            if not isinstance(episode, dict):
                raise ValueError("episode must be an object")
            if type(episode.get("seed")) is int and isinstance(episode.get("condition"), str):
                key = (episode["seed"], episode["condition"])
            if key not in assigned:
                raise ValueError("unassigned or missing episode seed/condition")
            if episode["policy"] != policy or episode["model_seed"] != model_seed:
                raise ValueError("inconsistent policy/model identity")
            if episode["split"] != split or episode["success_metric"] != "dino_pose_goal":
                raise ValueError("episode split/success metric differs from manifest")
            if type(episode["success"]) is not bool or type(episode["steps"]) is not int:
                raise ValueError("invalid episode success/steps")
            index[key].append(episode)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append({"line": number, "line_sha256": digest(line),
                           "assigned_key": list(key) if key in assigned else None,
                           "error": f"{type(exc).__name__}: {exc}"})
            if key in assigned:
                invalid_keys.add(key)
    return index, errors, invalid_keys


def load_run(path, inputs, freeze, freeze_sha, label, root=ROOT):
    path = Path(path).resolve()
    config = inputs.json(path / "config.json")
    if config.get("complete") is not True:
        raise ValueError(f"run is not complete; refusing active files: {path}")
    args = config["args"]
    policy = args.get("policy", config.get("policy"))
    if policy not in LEARNED_POLICIES | {"pusher_servo"}:
        raise ValueError(f"unsupported policy: {policy}")
    task_dir = rooted_path(args["tasks"], root)
    manifest_bytes = inputs.read(task_dir / "manifest.json")
    manifest = read_json_bytes(manifest_bytes)
    if manifest.get("complete") is not True or digest(manifest_bytes) != config["task_manifest_sha256"]:
        raise ValueError("task manifest incomplete or differs from recorded run")
    seeds = selected_seeds(args, manifest)
    conditions = args["conditions"]
    if not conditions or len(set(conditions)) != len(conditions) or not set(conditions) <= VALID_CONDITIONS:
        raise ValueError("invalid assigned condition list")
    if config["episodes_expected"] != len(seeds) * len(conditions):
        raise ValueError("assigned grid differs from recorded expected count")
    if label == "development":
        if manifest["split"] != "development":
            raise ValueError("development diagnostic requires development tasks")
    else:
        if manifest["split"] != "final_test" or seeds != freeze["final_seeds"]:
            raise ValueError("final diagnostic requires the full frozen final seed panel")
        if conditions != freeze["evaluation"]["conditions"] or config["freeze_sha256"] != freeze_sha:
            raise ValueError("final run identity differs from freeze")
        if manifest.get("freeze_manifest", {}).get("sha256") != freeze_sha:
            raise ValueError("final task manifest differs from freeze")
        validate_final_identity(config, freeze)
    # These are the sources actually reused in replay, including for development.
    for name in ("wm_recovery/environment.py", "wm_recovery/tasks.py"):
        if config["source_hashes"].get(name) != digest(inputs.read(root / name)):
            raise ValueError(f"replay source differs from original run: {name}")
    task_entries = {entry["seed"]: entry for entry in manifest["tasks"]}
    if len(task_entries) != len(manifest["tasks"]) or set(task_entries) != set(manifest["seeds"]):
        raise ValueError("task manifest entries do not match the declared partition")
    tasks = {}
    for seed in seeds:
        entry = task_entries[seed]
        target = (task_dir / entry["file"]).resolve()
        if not target.is_relative_to(task_dir) or entry.get("status") != "verified":
            raise ValueError("invalid task path/status")
        if digest(inputs.read(target)) != entry["sha256"]:
            raise ValueError(f"task hash mismatch: {seed}")
        tasks[seed] = target
    episodes_bytes = inputs.read(path / "episodes.jsonl")
    assigned = {(seed, condition) for seed in seeds for condition in conditions}
    index, errors, invalid_keys = index_episodes(episodes_bytes, assigned, policy, args.get("model_seed"), manifest["split"])
    return {"path": path, "config": config, "args": args, "policy": policy, "seeds": seeds,
            "conditions": conditions, "task_paths": tasks, "task_dir": task_dir,
            "split": manifest["split"], "episode_index": index, "run_errors": errors, "invalid_keys": invalid_keys}


def analyze_run(run, inputs):
    records = []
    args, path = run["args"], run["path"]
    capture_seeds = set(int(x) for x in args.get("capture_seeds", "").split(",") if x)
    for seed in run["seeds"]:
        for condition in run["conditions"]:
            record = {"run": display_path(path), "policy": run["policy"], "model_seed": args.get("model_seed"),
                      "seed": seed, "condition": condition, "split": run["split"],
                      "assigned": True, "recorded_primary_success": None, "recorded_primary_steps": None,
                      "replay_verified": False, "hold": None, "mismatches": []}
            episodes = run["episode_index"].get((seed, condition), [])
            if (seed, condition) in run.get("invalid_keys", set()):
                record.update(status="invalid_episode", error="an invalid JSONL record identifies this assigned case")
            elif len(episodes) != 1:
                record.update(status="missing_episode" if not episodes else "duplicate_episode",
                              error=f"expected one episode record; found {len(episodes)}")
            else:
                episode = episodes[0]
                record.update(recorded_primary_success=episode["success"], recorded_primary_steps=episode["steps"])
                if run["policy"] == "pusher_servo":
                    record.update(status="excluded_no_action_trace", reason=LIMITATIONS[6])
                else:
                    trace_path = path / f"{condition}_{seed}.json"
                    capture_path = path / f"{condition}_{seed}.npz"
                    trace_bytes = inputs.read(trace_path, optional=True)
                    capture_bytes = inputs.read(capture_path, optional=True)
                    if trace_bytes is None:
                        record.update(status="missing_trace", error=display_path(trace_path))
                    elif capture_bytes is None and seed in capture_seeds:
                        record.update(status="missing_expected_capture", error=display_path(capture_path))
                    else:
                        try:
                            rows = read_json_bytes(trace_bytes)
                            capture = None
                            if capture_bytes is not None:
                                with np.load(io.BytesIO(capture_bytes), allow_pickle=False) as archive:
                                    capture = {key: archive[key] for key in ("steps", "predicted_steps", "policy", "seed", "goal", "actual")}
                            task = load_task(run["task_paths"][seed])
                            if task.seed != seed or task.split != run["split"]:
                                raise ValueError("task internal seed/split differs from assigned identity")
                            record.update(replay_episode(task, episode, rows, args, capture))
                        except Exception as exc:
                            record.update(status="diagnostic_error", error=f"{type(exc).__name__}: {exc}")
            records.append(record)
            print(json.dumps({key: record.get(key) for key in ("policy", "model_seed", "seed", "condition", "status")}), flush=True)
    return records


def summarize(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["run"], record["policy"], record["model_seed"], record["condition"])].append(record)
    groups = []
    for (run, policy, model_seed, condition), rows in sorted(grouped.items(), key=lambda pair: str(pair[0])):
        measured = [r for r in rows if r["status"] == "hold_measured"]
        n = len(rows)
        good = len(measured)
        excluded = sum(r["status"] == "excluded_no_action_trace" for r in rows)
        unknown = sum(r["status"] not in {"hold_measured", "not_primary_success", "excluded_no_action_trace"} for r in rows)
        all20 = sum(r["hold"]["hold_all20_success"] for r in measured)
        final20 = sum(r["hold"]["hold_final20_success"] for r in measured)
        groups.append({
            "run": run, "policy": policy, "model_seed": model_seed, "condition": condition,
            "assigned": n, "recorded_primary_successes": sum(r["recorded_primary_success"] is True for r in rows),
            "recorded_primary_unknown": sum(r["recorded_primary_success"] is None for r in rows),
            "replay_verified_episodes": sum(r["replay_verified"] for r in rows),
            "replay_verified_successes": good, "excluded_no_action_trace": excluded,
            "diagnostic_unknown_or_mismatch": unknown,
            "hold_all20_count": all20 if not excluded else None,
            "hold_final20_count": final20 if not excluded else None,
            "conditional_all20_retention": all20 / good if good else None,
            "conditional_final20_retention": final20 / good if good else None,
            "observed_retained_first_hits_over_assigned": {"all20": all20, "final20": final20, "assigned": n} if not excluded else None,
            "status_counts": dict(sorted(Counter(r["status"] for r in rows).items())),
        })
    return groups


def markdown_report(summary):
    lines = ["# Supplementary first-hit stability diagnostic", "",
             f"Analysis label: **{summary['label']}**. CPU-only, post-freeze analysis; no primary result was changed.", "",
             "| Policy / adaptation seed | Condition | Assigned | Primary hits (recorded) | Replay-verified hits | All 20 retained | Final step retained | Unknown | Excluded |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in summary["groups"]:
        label = group["policy"] + (f" / {group['model_seed']}" if group["model_seed"] is not None else "")
        def count_text(field):
            count = group[field]
            return "not assessed" if count is None else f"{count}/{group['replay_verified_successes']}"
        lines.append(f"| {label} | {group['condition']} | {group['assigned']} | {group['recorded_primary_successes']} | {group['replay_verified_successes']} | {count_text('hold_all20_count')} | {count_text('hold_final20_count')} | {group['diagnostic_unknown_or_mismatch']} | {group['excluded_no_action_trace']} |")
    lines += ["", "Both retention columns use replay-verified primary successes as their denominators. Different policies have different successful subsets; these conditional comparisons are descriptive, not causal.", ""]
    lines += ["- " + text for text in LIMITATIONS]
    lines += ["", f"Diagnostic processing complete: `{summary['complete']}`. Inputs unchanged: `{summary['inputs_unchanged']}`. JSONL input errors: `{len(summary.get('run_errors', []))}`.",
              "Per-episode checks, hold samples and failures are in `episodes.jsonl` and `failures.json`; input/source hashes and software versions are in `receipt.json`.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", choices=("development", "final"), required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    inputs = Inputs()
    freeze_bytes = inputs.read(args.freeze)
    freeze = read_json_bytes(freeze_bytes)
    freeze_sha = digest(freeze_bytes)
    if freeze.get("complete") is not True:
        raise ValueError("freeze is incomplete")
    for name, expected in freeze["source_hashes"].items():
        if digest(inputs.read(ROOT / name)) != expected:
            raise ValueError(f"frozen source changed: {name}")
    upstream_path = default_source_dir() / "env/pusht/pusht_env.py"
    if digest(inputs.read(upstream_path)) != freeze["upstream_source_hashes"]["env/pusht/pusht_env.py"]:
        raise ValueError("active simulator differs from frozen upstream source")
    source_paths = sorted(Path(__file__).resolve().parent.glob("*.py"))
    source_hashes = {display_path(p): digest(inputs.read(p)) for p in source_paths}
    run_paths = [p.resolve() for p in args.runs]
    if len(set(run_paths)) != len(run_paths):
        raise ValueError("duplicate run directories")
    runs = [load_run(path, inputs, freeze, freeze_sha, args.label) for path in run_paths]
    out = args.out.resolve()
    if any(out.is_relative_to(run["path"]) or out.is_relative_to(run["task_dir"]) for run in runs):
        raise ValueError("diagnostic output must be outside original runs and task directories")
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "posthoc_first_hit_stability_v1", "complete": False,
               "label": args.label, "created_utc": datetime.now(timezone.utc).isoformat(),
               "freeze_sha256": freeze_sha, "analysis_written_after_freeze": True,
               "diagnostic_source_sha256": digest(Path(__file__).read_bytes()),
               "diagnostic_source_hashes": source_hashes, "device": "cpu", "models_loaded": False,
               "hold_steps": HOLD_STEPS, "equality": "exact_saved_scalar_and_available_rgb",
               "runs": [{"path": display_path(run["path"]), "config_freeze_sha256": run["config"].get("freeze_sha256"),
                         "assigned": len(run["seeds"]) * len(run["conditions"])} for run in runs],
               "runtime": {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
                           "packages": {name: importlib.metadata.version(name) for name in
                               ("numpy", "pymunk", "pygame", "shapely", "opencv-python-headless", "gym", "torch", "scikit-image")}},
               "limitations": LIMITATIONS, "input_hashes": inputs.receipts}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    # Keep the exact executable used by each diagnostic, including across later hardening.
    (out / "diagnostic-source.py").write_bytes(Path(__file__).read_bytes())
    # Upstream imports torch; bound its CPU threads without constructing a model or GPU tensor.
    import torch
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    records = []
    for run in runs:
        records.extend(analyze_run(run, inputs))
    changes = inputs.changed()
    run_errors = [{"run": display_path(run["path"]), **error} for run in runs for error in run["run_errors"]]
    unknown = [r for r in records if r["status"] not in {"hold_measured", "not_primary_success", "excluded_no_action_trace"}]
    failures = {"diagnostic_failures": unknown,
                "recorded_primary_failures": [{key: r[key] for key in ("run", "policy", "model_seed", "seed", "condition", "status")}
                    for r in records if r["recorded_primary_success"] is False],
                "input_mutations": changes, "run_errors": run_errors}
    summary = {"schema": receipt["schema"], "complete": not changes, "label": args.label,
               "inputs_unchanged": not changes, "diagnostic_unknown_or_mismatch": len(unknown), "run_errors": run_errors,
               "freeze_sha256": freeze_sha, "diagnostic_source_sha256": receipt["diagnostic_source_sha256"],
               "groups": summarize(records), "limitations": LIMITATIONS}
    (out / "episodes.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
    (out / "failures.json").write_text(json.dumps(failures, indent=2, allow_nan=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "REPORT.md").write_text(markdown_report(summary))
    receipt.update(complete=not changes, inputs_unchanged=not changes, input_mutations=changes,
                   input_hashes=inputs.receipts, elapsed_seconds=time.perf_counter() - started,
                   output_hashes={name: digest((out / name).read_bytes()) for name in
                                  ("episodes.jsonl", "failures.json", "summary.json", "REPORT.md", "diagnostic-source.py")})
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"out": display_path(out), "complete": summary["complete"],
                      "assigned": len(records), "unknown": len(unknown), "input_mutations": len(changes),
                      "run_errors": len(run_errors)}), flush=True)
    return 2 if unknown or changes or run_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
