"""Run an image-goal policy in real PushT physics; record forecasts and actual outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from integrations.dino_wm import DinoWM
from wm_recovery.adaptation import load_adapter, merge_lora_for_inference
from wm_recovery.environment import Disturbance
from wm_recovery.planning import LatentCEM, prediction_residual
from wm_recovery.tasks import load_task
try:
    from scripts.cache_latents import require_same_model
except ModuleNotFoundError:
    from cache_latents import require_same_model
from wm_recovery.provenance import sha256, verify_frozen_run, verify_frozen_runtime, validate_adapter_inference


def parse_seeds(value):
    return [int(s) for s in value.split(",")] if value else None


def run_episode(task, wm, args, condition, threshold=None):
    event = Disturbance(kind="none") if condition == "clean" else Disturbance(
        kind=condition, step=args.disturbance_step,
        offset=(args.shift_pixels if condition == "block_shift" else args.camera_pixels, 0.))
    planner = LatentCEM(wm, horizon=args.planning_horizon, candidates=args.candidates,
                        iterations=args.iterations, elites=min(5, args.candidates),
                        batch_size=args.batch_size, proprio_weight=args.proprio_weight, seed=task.seed+937,
                        proprio_objective=args.proprio_objective,
                        goal_patch_weight=args.goal_patch_weight, goal_patch_count=args.goal_patch_count,
                        predictor_precision=args.predictor_precision)
    # Only this policy dictionary, never the task's hidden state, enters planning.
    inputs = task.policy_inputs()
    latent = wm.encode_obs(inputs["history_rgb"][None], inputs["history_proprio"][None])
    goal = wm.encode_obs(inputs["goal_rgb"], inputs["goal_proprio"])
    past = inputs["history_actions"].copy()
    proprio = inputs["history_proprio"][-1].copy()
    capture = task.seed in (parse_seeds(args.capture_seeds) or [])
    rows, actual_frames, predicted_frames = [], [], []
    planning_calls = model_calls = model_rollouts = rejections = 0
    planning_time = 0.
    max_coverage = 0.
    event_step = None
    disturbance_event = None
    actual_shift_pixels = None
    observed_disturbance = False
    started = perf_counter()
    with task.restore(episode_horizon=args.horizon, disturbance=event) as env:
        if capture:
            actual_frames.append(inputs["history_rgb"][-1].copy())
            predicted_frames.append(inputs["history_rgb"][-1])
        success = False
        while env.steps-task.prefix_len < args.horizon:
            history_length = latent["visual"].shape[1]
            plan = planner.plan(latent, past, goal, proprio, inputs["goal_proprio"])
            predicted_next = {k: v[:, history_length:history_length+1] for k, v in plan.predicted.items()}
            planning_calls += 1
            model_rollouts += plan.model_rollouts
            model_calls += plan.model_calls
            planning_time += plan.elapsed_s
            predicted_step = env.steps-task.prefix_len+wm.frameskip
            applied = []
            for action in plan.actions[0]:
                obs, _, _, truncated, info = env.step(action)
                applied.append(info["applied_action"])
                if info["disturbance"] is not None:
                    event_step = int(info["disturbance"]["step"]-task.prefix_len)
                    facts = info["disturbance"]
                    disturbance_event = dict(facts)
                    if facts["kind"] == "block_shift":
                        actual_shift_pixels = float(np.linalg.norm(facts["applied_offset"]))
                    observed_disturbance = bool(facts["kind"] == "camera_shift" or
                        np.linalg.norm(np.asarray(facts["after_pose"][:2])-facts["before_pose"][:2]) > .01)
                max_coverage = max(max_coverage, info["coverage"])
                success = bool(info["goal_success"])
                if success or truncated:
                    break
            measured = wm.encode_obs(obs)
            # Compare only complete temporal chunks to the one-step forecast.
            residual = prediction_residual(predicted_next, measured) if len(applied)==wm.frameskip else None
            alarm = bool(threshold is not None and residual is not None and
                         history_length == wm.num_hist and residual > threshold)
            row = {"step": env.steps-task.prefix_len, "prediction_step": predicted_step, "predicted_goal_cost": plan.predicted_cost,
                   "predicted_visual_cost": plan.predicted_visual_cost,
                   "predicted_proprio_cost": plan.predicted_proprio_cost,
                   "prediction_error": residual, "alarm": alarm,
                   "planning_s": plan.elapsed_s, "success": success,
                   "applied_actions": np.asarray(applied).tolist(),
                   "disturbance_event": disturbance_event if event_step is not None and event_step >= predicted_step-wm.frameskip else None}
            # Truth is logged by evaluator after action selection; not returned to planner.
            truth = env.telemetry()
            row.update(position_error=truth["position_error"], angle_error=truth["angle_error"],
                       coverage=truth["coverage"])
            rows.append(row)
            print(json.dumps({"progress_seed": task.seed, "condition": condition, "step": row["step"], "error": residual, "position_error": row["position_error"], "planning_s": plan.elapsed_s}), flush=True)
            if capture:
                actual_frames.append(obs["rgb"].copy())
                predicted_frames.append(wm.decode_latents(predicted_next)[0, 0])
            if success or truncated:
                break
            if alarm:
                latent, past = measured, np.empty((0, wm.frameskip, 2), dtype=np.float32)
                planner.forget()
                rejections += 1
            else:
                latent = {k: torch.cat([latent[k], measured[k]], dim=1)[:, -wm.num_hist:] for k in latent}
                past = np.concatenate([past, np.asarray(applied)[None]], axis=0)[-(wm.num_hist-1):]
            proprio = obs["proprio"]
        truth = env.telemetry()
    result = {"policy": args.policy, "model_seed": args.model_seed, "seed": task.seed,
              "condition": condition, "split": task.split, "success_metric": "dino_pose_goal",
              "success": success, "steps": rows[-1]["step"], "final_coverage": truth["coverage"],
              "max_coverage": max_coverage, "planning_calls": planning_calls,
              "model_rollouts": model_rollouts, "model_calls": model_calls,
              "planning_time_s": planning_time, "elapsed_s": perf_counter()-started,
              "intervention_step": event_step, "observed_disturbance": observed_disturbance,
              "disturbance_event": disturbance_event, "actual_shift_pixels": actual_shift_pixels,
              "rejections": rejections, "prediction_errors": [r["prediction_error"] for r in rows if r["prediction_error"] is not None],
              "final_position_error": truth["position_error"], "final_angle_error": truth["angle_error"]}
    return result, rows, actual_frames, predicted_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--seeds", default="")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--policy", default="frozen_mpc", choices=["frozen_mpc", "adapted_mpc", "residual_mpc"])
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--conditions", nargs="+", default=["clean"], choices=["clean", "block_shift", "camera_shift"])
    parser.add_argument("--horizon", type=int, default=75)
    parser.add_argument("--planning-horizon", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--proprio-weight", type=float, default=1.)
    parser.add_argument("--proprio-objective", choices=["embedding", "position"], default="embedding")
    parser.add_argument("--experiment-variant", help="required for a named frozen final_v2 run")
    parser.add_argument("--goal-patch-weight", type=float, default=0.)
    parser.add_argument("--goal-patch-count", type=int, default=32)
    parser.add_argument("--predictor-precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--disturbance-step", type=int, default=0)
    parser.add_argument("--shift-pixels", type=float, default=35.)
    parser.add_argument("--camera-pixels", type=float, default=4.)
    parser.add_argument("--capture-seeds", default="")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.horizon < 5 or args.horizon % 5:
        parser.error("horizon must be a multiple of the five-action model stride")
    manifest = json.loads((args.tasks / "manifest.json").read_text())
    if manifest.get("complete") is not True:
        raise ValueError("task manifest is incomplete")
    for entry in manifest["tasks"]:
        if entry.get("status") != "verified":
            raise ValueError("unverified task entry")
        task_file = args.tasks / entry["file"]
        if hashlib.sha256(task_file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("task hash mismatch")
    selected = parse_seeds(args.seeds)
    task_paths = sorted(args.tasks.glob("task_*.npz"))
    tasks = [load_task(path) for path in task_paths]
    if sorted(t.seed for t in tasks) != sorted(manifest["seeds"]) or len(set(manifest["seeds"])) != len(tasks):
        raise ValueError("task files differ from manifest seed partition")
    if selected is not None:
        tasks = [task for task in tasks if task.seed in selected]
        if set(task.seed for task in tasks) != set(selected):
            raise ValueError("requested task seed missing")
    if not tasks:
        raise ValueError("no tasks")
    if (args.policy != "frozen_mpc") != bool(args.adapter):
        raise ValueError("policy label must agree with adapter use")
    if (args.policy == "residual_mpc") != bool(args.calibration):
        raise ValueError("policy label must agree with alarm use")
    root = Path(__file__).resolve().parents[1]
    if manifest["split"] == "final_test" and args.proprio_objective != "embedding":
        raise ValueError("v1 final runs require the original embedding proprio objective")
    if manifest["split"] == "final_v2":
        from wm_recovery.provenance_v2 import verify_frozen_run_v2
        freeze_sha = verify_frozen_run_v2(manifest, args, root)
    else:
        freeze_sha = verify_frozen_run(manifest, args, root)
    args.out.mkdir(parents=True, exist_ok=False)
    wm = DinoWM(device=args.device)
    if manifest["split"] == "final_v2":
        from wm_recovery.provenance_v2 import verify_frozen_runtime_v2
        verify_frozen_runtime_v2(manifest, wm.metadata, root)
    else:
        verify_frozen_runtime(manifest, wm.metadata, root)
    adaptation = None
    merged_layers = []
    if args.adapter:
        adaptation = load_adapter(wm.model.predictor, args.adapter, wm.metadata["checkpoint_sha256"])
        require_same_model(adaptation.get("base_identity", {}), wm.metadata)
        used = set(adaptation["train_seeds"]) | set(adaptation["validation_seeds"])
        if used & {task.seed for task in tasks}:
            raise ValueError("evaluation tasks overlap adaptation data")
        if adaptation.get("base_encoder_sha256") != wm.metadata["encoder_sha256"]:
            raise ValueError("adapter encoder differs from runtime")
        if adaptation["model_seed"] != args.model_seed:
            raise ValueError("reported training seed differs from adapter")
        merged_layers = merge_lora_for_inference(wm.model.predictor)
        validate_adapter_inference(adaptation, bool(merged_layers), merged_layers)
    if not args.adapter and args.model_seed is not None:
        raise ValueError("pretrained checkpoint has no local training seed; omit --model-seed")
    wm.model.eval()
    threshold = None
    if args.calibration:
        calibration = json.loads(args.calibration.read_text())
        if calibration.get("complete") is not True or calibration.get("split") != "calibration":
            raise ValueError("calibration is incomplete")
        require_same_model(calibration.get("base_identity", {}), wm.metadata)
        if calibration.get("predictor_precision", "fp32") != args.predictor_precision:
            raise ValueError("calibration predictor precision differs from evaluation")
        if calibration.get("adapter_merged_for_inference") != bool(merged_layers):
            raise ValueError("calibration adapter merge differs from runtime")
        if calibration.get("attention_backend") != wm.metadata.get("attention_backend"):
            raise ValueError("calibration attention backend differs from runtime")
        if not 0 < calibration["quantile"] < 1 or not np.isfinite(calibration["visual_residual_threshold"]) or calibration["visual_residual_threshold"] < 0:
            raise ValueError("invalid calibration threshold")
        expected = hashlib.sha256(args.adapter.read_bytes()).hexdigest() if args.adapter else None
        if calibration.get("base_checkpoint_sha256") != wm.metadata["checkpoint_sha256"] or calibration.get("base_encoder_sha256") != wm.metadata["encoder_sha256"]:
            raise ValueError("calibration base/encoder differs from runtime")
        if calibration["adapter_sha256"] != expected:
            raise ValueError("calibration belongs to another predictor")
        if set(calibration["seeds"]) & {task.seed for task in tasks}:
            raise ValueError("evaluation/calibration seed overlap")
        if adaptation and set(calibration["seeds"]) & (set(adaptation["train_seeds"]) | set(adaptation["validation_seeds"])):
            raise ValueError("calibration overlaps adaptation data")
        threshold = calibration["visual_residual_threshold"]
    config = {"args": {k: (str(v.resolve().relative_to(root)) if v.resolve().is_relative_to(root) else str(v.resolve())) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "base": wm.metadata, "adaptation": adaptation, "threshold": threshold,
              "adapter_sha256": sha256(args.adapter) if args.adapter else None,
              "calibration_sha256": sha256(args.calibration) if args.calibration else None,
              "freeze_sha256": freeze_sha,
              "source_hashes": {str(p.relative_to(root)): sha256(p) for folder in ("scripts", "wm_recovery", "integrations") for p in (root/folder).rglob("*.py")},
              "task_manifest_sha256": hashlib.sha256((args.tasks / "manifest.json").read_bytes()).hexdigest(),
              "capture_view": "policy_rgb", "adapter_merged_for_inference": bool(merged_layers),
              "merged_lora_layers": merged_layers,
              "complete": False, "episodes_expected": len(tasks)*len(args.conditions)}
    (args.out / "config.json").write_text(json.dumps(config, indent=2)+"\n")
    with (args.out / "episodes.jsonl").open("w") as stream:
        for task in tasks:
            for condition in args.conditions:
                result, rows, actual, predictions = run_episode(task, wm, args, condition, threshold)
                stream.write(json.dumps(result)+"\n")
                stream.flush()
                stem = f"{condition}_{task.seed}"
                (args.out / (stem+".json")).write_text(json.dumps(rows, indent=2)+"\n")
                if actual:
                    np.savez_compressed(args.out / (stem+".npz"), actual=np.asarray(actual),
                                        predicted=np.asarray(predictions), goal=task.policy_inputs()["goal_rgb"],
                                        steps=np.array([0]+[r["step"] for r in rows]),
                                        predicted_steps=np.array([0]+[r["prediction_step"] for r in rows]),
                                        policy=np.array(args.policy), seed=np.array(task.seed))
                print(json.dumps({k:result[k] for k in ("seed","condition","policy","success","steps","final_position_error","final_angle_error","rejections","elapsed_s")}), flush=True)
    config["complete"] = True
    (args.out / "config.json").write_text(json.dumps(config, indent=2)+"\n")


if __name__ == "__main__":
    main()
