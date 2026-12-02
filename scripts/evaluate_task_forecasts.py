"""Compare frozen models on common clean reference trajectories of all final_v2 tasks.

This auxiliary held-out prediction evaluation is separate from closed-loop
control. Reference actions are evaluator-owned inputs for open-loop forecasting;
no planner is instantiated and no hidden simulator state is a model input.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from integrations.dino_wm import DinoWM
from scripts.freeze_v2 import AUXILIARY_PREDICTION_EVALUATION as PROTOCOL
from scripts.train_rollout_adapter import prediction_errors
from wm_recovery.adaptation import load_adapter, merge_lora_for_inference
from wm_recovery.environment import Disturbance
from wm_recovery.provenance import resolve_project_path, sha256, validate_adapter_inference
from wm_recovery.provenance_v2 import FINAL_SEEDS_V2, _bound_freeze, verify_frozen_runtime_v2
from wm_recovery.tasks import POLICY_KEYS, TASK_SCHEMA, load_task

GENERATION_SOURCES = ("scripts/build_tasks.py", "scripts/collect_data.py",
                      "wm_recovery/tasks.py", "wm_recovery/environment.py")
METRICS = tuple(f"step{step}_{metric}" for step in (1, 2)
                for metric in ("visual_mse", "moving_patch_mse", "proprio_mse")) + ("total_loss",)


def validate_protocol(frozen):
    if json.dumps(frozen.get("auxiliary_prediction_evaluation"), sort_keys=True) != json.dumps(PROTOCOL, sort_keys=True):
        raise ValueError("auxiliary prediction protocol was not frozen exactly")


def load_panel(directory, freeze_path, root):
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("schema") != TASK_SCHEMA or manifest.get("complete") is not True
            or manifest.get("split") != "final_v2" or manifest.get("seeds") != FINAL_SEEDS_V2
            or manifest.get("failed_seeds") != []):
        raise ValueError("requires the completed, full 30-task final_v2 manifest")
    frozen, digest = _bound_freeze(manifest, root)
    if sha256(freeze_path) != digest:
        raise ValueError("supplied freeze differs from the task-bound freeze")
    validate_protocol(frozen)
    expected_sources = {name: frozen["source_hashes"].get(name) for name in GENERATION_SOURCES}
    if None in expected_sources.values() or manifest.get("source_hashes") != expected_sources:
        raise ValueError("task generation source hashes differ from freeze")
    if (manifest.get("size") != frozen["base_identity"]["image_size"]
            or manifest.get("policy_input_keys") != list(POLICY_KEYS)
            or manifest.get("selection_uses_model_predictions") is not False):
        raise ValueError("task observation/selection contract differs from frozen protocol")
    entries = manifest.get("tasks")
    if not isinstance(entries, list) or len(entries) != 30 or sorted(e.get("seed", -1) for e in entries) != FINAL_SEEDS_V2:
        raise ValueError("task entries must cover every final_v2 seed exactly once")
    tasks = []
    for entry in sorted(entries, key=lambda item: item["seed"]):
        filename = entry.get("file")
        if entry.get("status") != "verified" or filename != f"task_{entry['seed']:06d}.npz":
            raise ValueError("unverified or noncanonical task entry")
        path = directory / filename
        if path.resolve().parent != directory or sha256(path) != entry.get("sha256"):
            raise ValueError("task file escaped directory or its hash changed")
        task = load_task(path)
        if (task.seed != entry["seed"] or task.split != "final_v2"
                or int(task.arrays["size"]) != manifest["size"] or task.reference_horizon < 10):
            raise ValueError("task payload differs from its manifest/protocol")
        tasks.append(task)
    if {path.name for path in directory.glob("task_*.npz")} != {entry["file"] for entry in entries}:
        raise ValueError("task directory differs from complete manifest inventory")
    return manifest, frozen, digest, tasks, sha256(manifest_path)


def collect_reference(task):
    """Restore once, then measure the first ten requested reference microactions."""
    inputs = task.policy_inputs()
    requested = np.asarray(task.arrays["reference_actions"][:10]).copy()
    if requested.shape != (10, 2) or not np.isfinite(requested).all():
        raise ValueError("reference must provide ten finite two-dimensional actions")
    applied, rgbs, proprios = [], [], []
    with task.restore(episode_horizon=75, disturbance=Disturbance(kind="none")) as env:
        for step, action in enumerate(requested, start=1):
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated or info.get("exogenous_transition") or info.get("sensor_shift_active"):
                raise ValueError("clean reference forecast was interrupted or disturbed")
            applied.append(np.asarray(info["applied_action"], dtype=np.float32).copy())
            if step in (5, 10):
                rgbs.append(np.asarray(obs["rgb"]).copy())
                proprios.append(np.asarray(obs["proprio"], dtype=np.float32).copy())
    applied = np.asarray(applied)
    if applied.shape != (10, 2) or not np.isfinite(applied).all():
        raise ValueError("invalid replayed applied actions")
    target_rgb, target_proprio = np.stack(rgbs), np.stack(proprios)
    if (target_rgb.dtype != np.uint8 or target_proprio.shape != (2, 4)
            or not np.isfinite(target_proprio).all()):
        raise ValueError("invalid clean reference target observations")
    return {"history_rgb": inputs["history_rgb"], "history_proprio": inputs["history_proprio"],
            "history_actions": inputs["history_actions"], "requested_actions": requested,
            "applied_actions": applied, "target_rgb": target_rgb, "target_proprio": target_proprio}


def encode_reference(wm, raw):
    """Encode the three history and two target images once; split before prediction."""
    rgb = np.concatenate([raw["history_rgb"], raw["target_rgb"]])
    proprio = np.concatenate([raw["history_proprio"], raw["target_proprio"]])
    with torch.no_grad():
        encoded = wm.encode_obs(rgb[None], proprio[None])
    if any(value.dtype != torch.float32 or value.shape[1] != 5 or not torch.isfinite(value).all()
           for value in encoded.values()):
        raise ValueError("reference encoding must contain five finite FP32 observations")
    observed = {key: value[:, :3].detach().cpu() for key, value in encoded.items()}
    target = {key: value[:, 3:].detach().cpu() for key, value in encoded.items()}
    actions = np.concatenate([raw["history_actions"], raw["applied_actions"].reshape(2, 5, 2)])
    if actions.shape != (4, 5, 2):
        raise ValueError("reference/history action alignment differs from protocol")
    return observed, target, torch.as_tensor(actions[None], dtype=torch.float32)


def summarize_forecasts(rows, variant_names):
    if [row["seed"] for row in rows] != FINAL_SEEDS_V2:
        raise ValueError("prediction summary requires the full ordered 30-task panel")
    if any(set(row["metrics"]) != set(variant_names) for row in rows):
        raise ValueError("all frozen variants must predict every common task")
    arrays = {}
    for name in variant_names:
        if any(set(row["metrics"][name]) != set(METRICS) for row in rows):
            raise ValueError("prediction metric inventory differs between tasks")
        arrays[name] = np.asarray([[row["metrics"][name][key] for key in METRICS] for row in rows], dtype=float)
        if not np.isfinite(arrays[name]).all() or (arrays[name] < 0).any():
            raise ValueError("prediction metrics must be finite nonnegative errors")
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    draws = rng.integers(len(rows), size=(PROTOCOL["bootstrap_draws"], len(rows)))
    def stats(values):
        estimates = values[draws].mean(axis=1)
        return {metric: {"mean": float(values[:, index].mean()),
                         "nominal_95ci": np.quantile(estimates[:, index], [.025, .975]).tolist()}
                for index, metric in enumerate(METRICS)}
    pairs = []
    for left, right in itertools.combinations(variant_names, 2):
        pairs.append({"left": left, "right": right, "difference_definition": "left minus right; negative favors left",
                      "metrics": stats(arrays[left] - arrays[right])})
    return {"n_tasks": len(rows), "means": {name: stats(values) for name, values in arrays.items()},
            "paired_differences": pairs, "bootstrap_unit": "task", "bootstrap_draws": PROTOCOL["bootstrap_draws"],
            "bootstrap_seed": PROTOCOL["bootstrap_seed"],
            "uncertainty": "Paired task percentile bootstrap; steps and patches are not independent samples. Nominal intervals have no multiplicity correction and may under-cover with 30 tasks."}


def _unchanged_inputs(manifest, digest, directory, root, manifest_hash):
    if sha256(Path(directory) / "manifest.json") != manifest_hash:
        raise ValueError("task manifest changed during auxiliary evaluation")
    _, current = _bound_freeze(manifest, root)
    if current != digest:
        raise ValueError("freeze changed during auxiliary evaluation")
    for entry in manifest["tasks"]:
        if sha256(Path(directory) / entry["file"]) != entry["sha256"]:
            raise ValueError("task changed during auxiliary evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new JSON; observations are saved in a sibling NPZ")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sidecar = args.out.with_suffix(".observations.npz")
    if args.out.suffix.lower() != ".json" or args.out.exists() or sidecar.exists():
        parser.error("out must be a new .json path with no existing observations sidecar")
    manifest, frozen, digest, tasks, manifest_hash = load_panel(args.tasks, args.freeze, root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": "heldout_task_forecasts_v1", "complete": False, "protocol": PROTOCOL,
              "split": "final_v2", "seeds": FINAL_SEEDS_V2, "freeze_sha256": digest,
              "task_manifest_sha256": manifest_hash, "source_hashes": frozen["source_hashes"],
              "device": args.device, "variants": {}, "tasks": [],
              "scope": "Auxiliary held-out model prediction on clean reference-policy trajectories. Checkpoints were selected before this panel; this is not an official benchmark or a closed-loop control result."}
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    started = perf_counter()
    wm = DinoWM(device=args.device, attention_backend=frozen["attention_backend"])
    verify_frozen_runtime_v2(manifest, wm.metadata, root)
    wm.model.float().eval().requires_grad_(False)
    raw, encoded = [], []
    for task in tasks:
        values = collect_reference(task)
        raw.append(values)
        encoded.append(encode_reference(wm, values))
        report["tasks"].append({"seed": task.seed, "metrics": {}})
    with sidecar.open("xb") as stream:
        np.savez_compressed(stream, seeds=np.asarray(FINAL_SEEDS_V2), target_microsteps=np.asarray([5, 10]),
                            **{key: np.stack([item[key] for item in raw]) for key in raw[0]})
    report["observations"] = {"file": sidecar.name, "sha256": sha256(sidecar),
                              "arrays": {key: list(np.stack([item[key] for item in raw]).shape) for key in raw[0]}}
    del raw
    for index, (name, variant) in enumerate(frozen["variants"].items()):
        if index:
            wm = DinoWM(device=args.device, attention_backend=frozen["attention_backend"])
        verify_frozen_runtime_v2(manifest, wm.metadata, root)
        metadata = None
        if variant["adapter"]:
            path = resolve_project_path(variant["adapter"], root)
            metadata = load_adapter(wm.model.predictor, path, wm.metadata["checkpoint_sha256"])
            if sha256(path) != variant["adapter_sha256"] or metadata != variant["adaptation"]:
                raise ValueError("loaded adapter differs from frozen variant")
        layers = merge_lora_for_inference(wm.model.predictor)
        if metadata is not None:
            validate_adapter_inference(metadata, bool(layers), layers)
        elif layers:
            raise ValueError("frozen baseline unexpectedly contained adapters")
        wm.model.float().eval().requires_grad_(False)
        if any(p.is_floating_point() and p.dtype != torch.float32 for p in wm.model.parameters()):
            raise ValueError("auxiliary evaluation requires FP32 model parameters")
        report["variants"][name] = {"base": wm.metadata, "adapter_sha256": variant["adapter_sha256"],
                                    "adaptation": metadata, "adapter_merged_for_inference": bool(layers),
                                    "merged_lora_layers": layers, "predictor_precision": "fp32"}
        with torch.no_grad():
            for row, (observed, target, actions) in zip(report["tasks"], encoded):
                obs = {key: value.to(wm.device) for key, value in observed.items()}
                truth = {key: value.to(wm.device) for key, value in target.items()}
                errors = prediction_errors(wm, obs, truth, actions.to(wm.device))
                if set(errors) != set(METRICS) or any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in errors.values()):
                    raise ValueError("nonfinite, non-FP32 or incomplete forecast metrics")
                row["metrics"][name] = {key: float(value.item()) for key, value in errors.items()}
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"variant": name, "tasks": len(encoded), "elapsed_s": perf_counter() - started}), flush=True)
        del wm
    report["summary"] = summarize_forecasts(report["tasks"], list(frozen["variants"]))
    _unchanged_inputs(manifest, digest, args.tasks, root, manifest_hash)
    if sha256(sidecar) != report["observations"]["sha256"]:
        raise ValueError("reference observations changed during evaluation")
    report["complete"] = True
    report["elapsed_s"] = perf_counter() - started
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
