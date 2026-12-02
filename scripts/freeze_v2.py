"""Freeze named v2 variants from completed development runs before opening test tasks."""
from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from wm_recovery.provenance import (UPSTREAM_SOURCE_FILES, checked_model_identity,
    project_path, resolve_project_path, sha256, source_paths, validate_adapter_inference)
from wm_recovery.provenance_v2 import (EVALUATION_KEYS, FINAL_SEEDS_V2,
    validate_adapter_metadata, validate_freeze_v2)

AUXILIARY_PREDICTION_EVALUATION = {
    "schema": "clean_reference_two_step_forecast_v1", "split": "final_v2", "task_count": 30,
    "history_observations": 3, "past_action_chunks": 2, "forecast_macrosteps": 2,
    "microsteps_per_macrostep": 5, "condition": "clean", "episode_horizon": 75,
    "future_action_source": "first_10_reference_actions_replayed_in_environment",
    "prediction_action_source": "past_two_chunks_and_actual_applied_future_chunks",
    "target_observation_microsteps": [5, 10], "all_final_seeds_required": True,
    "predictor_precision": "fp32", "encoder_precision": "fp32", "adapter_execution": "merged_in_memory",
    "step_weights": [.5, .5], "proprio_weight": 10 / 384, "moving_patch_count": 32,
    "bootstrap_unit": "task", "bootstrap_draws": 20000, "bootstrap_seed": 20261202,
}


def create_freeze_v2(variant_configs, root, *, conditions=None, horizon=75, metadata_loader=None):
    root = Path(root).resolve()
    if not variant_configs:
        raise ValueError("at least one development variant is required")
    for folder in ("artifacts", "results"):
        for path in (root / folder).rglob("manifest.json"):
            if json.loads(path.read_text()).get("split") == "final_v2":
                raise ValueError("v2 final partition already accessed; reuse its original freeze")
    if metadata_loader is None:
        import torch
        def metadata_loader(path):
            return torch.load(path, map_location="cpu", weights_only=True)["metadata"]
    variants, identity, backend, implementation = {}, None, None, None
    upstream = {name: sha256(root / ".cache/dino_wm" / name) for name in UPSTREAM_SOURCE_FILES}
    for name, config_path in variant_configs.items():
        config_path = Path(config_path).resolve()
        config_hash = sha256(config_path)
        config = json.loads(config_path.read_text())
        if config.get("complete") is not True:
            raise ValueError("development run is incomplete: " + name)
        args = config["args"]
        task_path = resolve_project_path(args["tasks"], root) / "manifest.json"
        task_manifest = json.loads(task_path.read_text())
        if (task_manifest.get("split") != "development" or task_manifest.get("complete") is not True
                or sha256(task_path) != config.get("task_manifest_sha256")):
            raise ValueError("variant must refer to unchanged, completed development tasks: " + name)
        task_seeds = task_manifest["seeds"]
        selection = args.get("seeds", "")
        if selection:
            task_seeds = [int(seed) for seed in selection.split(",")]
        if not set(task_seeds) <= set(task_manifest["seeds"]) or len(set(task_seeds)) != len(task_seeds):
            raise ValueError("development selection differs from its task manifest")
        expected = {(seed, condition) for seed in task_seeds for condition in args["conditions"]}
        rows = [json.loads(line) for line in (config_path.parent / "episodes.jsonl").read_text().splitlines() if line]
        observed = [(row["seed"], row["condition"]) for row in rows]
        if (len(observed) != len(expected) or set(observed) != expected
                or config.get("episodes_expected") != len(expected)
                or any(row.get("split") != "development" or row.get("policy") != args["policy"]
                       or row.get("model_seed") != args.get("model_seed") for row in rows)):
            raise ValueError("development episode records are incomplete or inconsistent")
        base = config["base"]
        current = checked_model_identity(base)
        if identity is None:
            identity, backend = current, base["attention_backend"]
            implementation = base["attention_implementation_sha256"]
        if (current != identity or base["attention_backend"] != backend
                or base["attention_implementation_sha256"] != implementation
                or base.get("source_files_sha256") != upstream):
            raise ValueError("development variants must share current base/runtime identity")
        attention_path = root / ("integrations/dino_wm/attention.py" if backend == "sdpa" else ".cache/dino_wm/models/vit.py")
        if sha256(attention_path) != implementation:
            raise ValueError("attention implementation changed since development")
        if args.get("calibration") or config.get("threshold") is not None:
            raise ValueError("v2 variants do not accept residual-alarm policies")
        adapter, adapter_digest, metadata = None, None, None
        if args.get("adapter"):
            adapter = resolve_project_path(args["adapter"], root)
            adapter_digest = sha256(adapter)
            if adapter_digest != config.get("adapter_sha256"):
                raise ValueError("development adapter changed before freezing")
            metadata = metadata_loader(adapter)
            validate_adapter_metadata(metadata, identity)
            if metadata != config.get("adaptation"):
                raise ValueError("development adapter metadata differs from loaded artifact")
            validate_adapter_inference(metadata, config.get("adapter_merged_for_inference"), config.get("merged_lora_layers"))
            adapter = project_path(adapter, root)
        evaluation = {key: args.get(key, "embedding" if key == "proprio_objective" else None) for key in EVALUATION_KEYS}
        evaluation["conditions"] = list(conditions or ["clean", "block_shift", "camera_shift"])
        evaluation["horizon"] = horizon
        if sha256(config_path) != config_hash:
            raise ValueError("development config changed while freezing")
        variants[name] = {
            "policy": args["policy"], "model_seed": args.get("model_seed"),
            "adapter": adapter, "adapter_sha256": adapter_digest, "adaptation": metadata,
            "evaluation": evaluation, "development_seeds": task_seeds,
            "development_config": project_path(config_path, root), "development_config_sha256": config_hash,
            "development_task_manifest_sha256": sha256(task_path),
            "development_episodes_sha256": sha256(config_path.parent / "episodes.jsonl"),
            "development_source_hashes": config.get("source_hashes", {}),
        }
    frozen = {
        "schema": "world_model_recovery_freeze_v2", "complete": True,
        "created_utc": datetime.now(timezone.utc).isoformat(), "final_seeds": FINAL_SEEDS_V2,
        "base_identity": identity, "attention_backend": backend,
        "attention_implementation_sha256": implementation, "upstream_source_hashes": upstream,
        "source_hashes": {str(path.relative_to(root)): sha256(path) for path in source_paths(root)},
        "variants": variants, "relative_artifact_path_base": "project_root",
        "auxiliary_prediction_evaluation": copy.deepcopy(AUXILIARY_PREDICTION_EVALUATION),
        "training_seed_interpretation": "Each variant explicitly records its local training RNG seed; a single seed is a pilot, not a replicated training result.",
        "test_use": "One frozen pass over the complete untouched panel; subsequent tuning requires another declared untouched partition.",
    }
    return validate_freeze_v2(frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", action="append", required=True, metavar="NAME=DEV_CONFIG_JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=75)
    parser.add_argument("--conditions", nargs="+", default=["clean", "block_shift", "camera_shift"])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("freeze destination already exists")
    variants = {}
    for item in args.variant:
        name, sep, path = item.partition("=")
        if not sep or not path or name in variants:
            parser.error("each --variant requires a unique NAME=DEV_CONFIG_JSON")
        variants[name] = Path(path)
    root = Path(__file__).resolve().parents[1]
    frozen = create_freeze_v2(variants, root, conditions=args.conditions, horizon=args.horizon)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(frozen, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"freeze": str(args.out), "sha256": sha256(args.out), "variants": list(frozen["variants"])}))


if __name__ == "__main__":
    main()
