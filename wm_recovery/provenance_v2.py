"""Independent, CPU-only contracts for the untouched v2 control panel.

The v1 contract remains unchanged. A named v2 variant binds one completed
exploratory development run to its model, planner options and final conditions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .provenance import (
    UPSTREAM_SOURCE_FILES, checked_model_identity, resolve_freeze_path, resolve_project_path,
    sha256, source_paths, validate_adapter_inference, validate_evaluation,
)

FINAL_SEEDS_V2 = list(range(20000, 20030))
EVALUATION_KEYS = (
    "horizon", "planning_horizon", "candidates", "iterations", "batch_size",
    "proprio_weight", "proprio_objective", "goal_patch_weight", "goal_patch_count", "predictor_precision",
    "conditions", "disturbance_step", "shift_pixels", "camera_pixels",
)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _seeds(value, name):
    if (not isinstance(value, list) or not value or len(set(value)) != len(value)
            or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in value)):
        raise ValueError(f"invalid {name} seeds")
    return set(value)


def validate_adapter_metadata(metadata, identity):
    if checked_model_identity(metadata.get("base_identity")) != identity:
        raise ValueError("adapter model/encoder differs from freeze")
    if (metadata.get("base_checkpoint_sha256") != identity["checkpoint_sha256"]
            or metadata.get("base_encoder_sha256") != identity["encoder_sha256"]):
        raise ValueError("adapter identity is internally inconsistent")
    train = _seeds(metadata.get("train_seeds"), "train")
    val = _seeds(metadata.get("validation_seeds"), "validation")
    if train & val or (train | val) & set(FINAL_SEEDS_V2):
        raise ValueError("adapter partitions overlap or final seed leakage")
    if not train <= set(range(80)) or not val <= set(range(100, 116)):
        raise ValueError("adapter data outside declared training/validation partitions")
    for key in ("model_seed", "selected_epoch"):
        if not isinstance(metadata.get(key), int) or isinstance(metadata[key], bool) or metadata[key] < 0:
            raise ValueError("invalid adapter " + key)
    for key in ("train_cache_manifest_sha256", "validation_cache_manifest_sha256"):
        if not _digest(metadata.get(key)):
            raise ValueError("adapter lacks data provenance: " + key)


def validate_freeze_v2(frozen):
    if frozen.get("schema") != "world_model_recovery_freeze_v2" or frozen.get("complete") is not True:
        raise ValueError("unrecognized or incomplete v2 freeze")
    if frozen.get("final_seeds") != FINAL_SEEDS_V2:
        raise ValueError("v2 freeze must retain the complete predeclared final seed panel")
    identity = checked_model_identity(frozen.get("base_identity"))
    if frozen.get("attention_backend") not in {"sdpa", "upstream"} or not _digest(frozen.get("attention_implementation_sha256")):
        raise ValueError("v2 freeze lacks attention execution identity")
    hashes = frozen.get("source_hashes")
    if not isinstance(hashes, dict) or not hashes or not all(
        isinstance(k, str) and not Path(k).is_absolute() and ".." not in Path(k).parts and _digest(v)
        for k, v in hashes.items()
    ):
        raise ValueError("v2 source inventory is invalid")
    upstream = frozen.get("upstream_source_hashes", {})
    if set(upstream) != set(UPSTREAM_SOURCE_FILES) or any(
        not _digest(v) or hashes.get(".cache/dino_wm/" + k) != v for k, v in upstream.items()
    ):
        raise ValueError("v2 freeze lacks consistent upstream implementation hashes")
    variants = frozen.get("variants")
    if not isinstance(variants, dict) or not variants:
        raise ValueError("v2 freeze requires named experiment variants")
    for name, variant in variants.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
            raise ValueError("invalid experiment variant name")
        evaluation = variant.get("evaluation", {})
        if set(evaluation) != set(EVALUATION_KEYS):
            raise ValueError("variant evaluation options are incomplete or unknown")
        validate_evaluation({**evaluation, "gain": .25})
        if evaluation["proprio_objective"] not in {"embedding", "position"}:
            raise ValueError("invalid proprio objective")
        if not _digest(variant.get("development_config_sha256")) or not _digest(variant.get("development_task_manifest_sha256")):
            raise ValueError("variant lacks development provenance")
        dev = _seeds(variant.get("development_seeds"), "development")
        if not dev <= set(range(300, 320)):
            raise ValueError("variant development seeds outside declared partition")
        if variant.get("policy") == "frozen_mpc":
            if any(variant.get(k) is not None for k in ("adapter", "adapter_sha256", "model_seed", "adaptation")):
                raise ValueError("baseline cannot receive adapter or training seed")
        elif variant.get("policy") == "adapted_mpc":
            if not _digest(variant.get("adapter_sha256")) or not variant.get("adapter"):
                raise ValueError("adapted variant requires a hashed adapter")
            metadata = variant.get("adaptation", {})
            validate_adapter_metadata(metadata, identity)
            if metadata["model_seed"] != variant.get("model_seed") or metadata.get("attention_backend") != frozen["attention_backend"]:
                raise ValueError("variant training seed/attention differs from adapter")
            validate_adapter_inference(metadata, True, metadata.get("adapted_layers"))
        else:
            raise ValueError("v2 only permits frozen_mpc and adapted_mpc variants")
    return frozen


def _check_sources(frozen, root):
    root = Path(root).resolve()
    actual = {str(p.relative_to(root)): sha256(p) for p in source_paths(root)}
    if set(actual) != set(frozen["source_hashes"]):
        raise ValueError("source inventory changed after v2 freeze")
    for name, digest in actual.items():
        if digest != frozen["source_hashes"][name]:
            raise ValueError("source changed after v2 freeze: " + name)


def _check_adapters(frozen, root):
    for variant in frozen["variants"].values():
        if variant["adapter"] and sha256(resolve_project_path(variant["adapter"], root)) != variant["adapter_sha256"]:
            raise ValueError("v2 adapter artifact changed after freeze")


def _bound_freeze(manifest, root):
    if manifest.get("split") != "final_v2":
        raise ValueError("v2 verification requires final_v2 tasks")
    binding = manifest.get("freeze_manifest")
    if not isinstance(binding, dict) or not _digest(binding.get("sha256")):
        raise ValueError("v2 freeze manifest missing or changed")
    path = resolve_freeze_path(binding, root)
    if sha256(path) != binding["sha256"]:
        raise ValueError("v2 freeze manifest missing or changed")
    frozen = validate_freeze_v2(json.loads(path.read_text()))
    if manifest.get("seeds") != FINAL_SEEDS_V2:
        raise ValueError("v2 tasks must retain the complete final panel")
    _check_sources(frozen, root)
    _check_adapters(frozen, root)
    return frozen, binding["sha256"]


def verify_frozen_generation_v2(path, seeds, root, *, size):
    frozen = validate_freeze_v2(json.loads(Path(path).read_text()))
    if list(seeds) != FINAL_SEEDS_V2 or size != frozen["base_identity"]["image_size"]:
        raise ValueError("v2 generation seeds/size differ from freeze")
    _check_sources(frozen, root)
    _check_adapters(frozen, root)
    return sha256(path)


def verify_frozen_run_v2(manifest, args, root):
    frozen, digest = _bound_freeze(manifest, root)
    name = getattr(args, "experiment_variant", None)
    if name not in frozen["variants"]:
        raise ValueError("experiment variant was not declared before final evaluation")
    variant = frozen["variants"][name]
    for key in EVALUATION_KEYS:
        if getattr(args, key, None) != variant["evaluation"][key]:
            raise ValueError("v2 evaluation option differs from freeze: " + key)
    selected = getattr(args, "seeds", "")
    if selected and [int(s) for s in selected.split(",")] != FINAL_SEEDS_V2:
        raise ValueError("v2 execution requires the complete final seed panel")
    if args.policy != variant["policy"] or args.model_seed != variant["model_seed"]:
        raise ValueError("v2 policy or training seed differs from variant")
    if getattr(args, "calibration", None):
        raise ValueError("v2 variants cannot receive an undeclared alarm calibration")
    if variant["adapter_sha256"] is None:
        if args.adapter:
            raise ValueError("v2 baseline cannot receive an adapter")
    elif not args.adapter or sha256(args.adapter) != variant["adapter_sha256"]:
        raise ValueError("v2 adapter differs from freeze")
    return digest


def verify_frozen_runtime_v2(manifest, metadata, root):
    frozen, digest = _bound_freeze(manifest, root)
    if checked_model_identity(metadata) != frozen["base_identity"]:
        raise ValueError("v2 runtime model/encoder differs from freeze")
    if metadata.get("source_files_sha256") != frozen["upstream_source_hashes"]:
        raise ValueError("v2 runtime upstream implementation differs from freeze")
    for key in ("attention_backend", "attention_implementation_sha256"):
        if metadata.get(key) != frozen[key]:
            raise ValueError("v2 runtime attention execution differs from freeze")
    return digest
