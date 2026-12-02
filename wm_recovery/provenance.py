"""CPU-only freeze contracts checked before final generation and execution."""

import hashlib
import json
import math
import re
from pathlib import Path


FINAL_SEEDS = list(range(10000, 10030))
TRAINING_SEEDS = {"0", "1", "2"}
POLICIES = {"frozen_mpc", "adapted_mpc", "residual_mpc", "pusher_servo"}
IDENTITY_FIELDS = ("checkpoint_sha256", "encoder_sha256", "source_revision", "dino_revision",
                   "frameskip", "num_hist", "image_size")
CALIBRATION_FIELDS = ("schema", "complete", "split", "seeds", "base_checkpoint_sha256",
                      "base_encoder_sha256", "base_identity", "attention_backend", "adapter_sha256",
                      "cache_manifest_sha256", "quantile", "n_windows", "visual_residual_threshold",
                      "adapter_merged_for_inference", "merged_lora_layers", "predictor_precision")
UPSTREAM_SOURCE_FILES = (
    "models/visual_world_model.py", "models/vit.py", "models/proprio.py", "models/vqvae.py",
    "models/dino.py", "datasets/img_transforms.py", "datasets/pusht_dset.py", "env/pusht/pusht_env.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_path(path, root):
    """Prefer a portable project-relative artifact path; preserve external paths."""
    path, root = Path(path).resolve(), Path(root).resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def resolve_project_path(path, root):
    path = Path(path)
    return path if path.is_absolute() else Path(root).resolve() / path


def freeze_binding(path, root):
    """A relocated project keeps the same freeze bytes and task-manifest hash."""
    return {"path": project_path(path, root), "sha256": sha256(path), "relative_path_base": "project_root"}


def resolve_freeze_path(binding, root):
    if binding.get("relative_path_base", "project_root") != "project_root":
        raise ValueError("unknown freeze path base")
    return resolve_project_path(binding["path"], root)


def _digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def _integer(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _seeds(values, name):
    if (not isinstance(values, list) or not values or not all(_integer(seed) for seed in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{name} must declare unique nonnegative seeds")
    return set(values)


def checked_model_identity(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("model identity must be a mapping")
    for key in IDENTITY_FIELDS:
        value = metadata.get(key)
        valid = (_digest(value) if key.endswith("sha256") else _digest(value, 40)
                 if key.endswith("revision") else _integer(value, 1))
        if not valid:
            raise ValueError("invalid model identity: " + key)
    return {key: metadata[key] for key in IDENTITY_FIELDS}


def source_paths(root):
    root = Path(root)
    paths = {path for folder in ("wm_recovery", "scripts", "integrations")
             for path in (root / folder).rglob("*.py")}
    paths.update((root / "pyproject.toml", root / "uv.lock"))
    paths.update(root / ".cache/dino_wm" / name for name in UPSTREAM_SOURCE_FILES)
    return sorted(paths)


def validate_adapter_calibration(metadata, calibration, adapter_digest):
    """Validate saved artifacts without loading any world model or using a GPU."""
    identity = checked_model_identity(metadata.get("base_identity"))
    if (metadata.get("base_checkpoint_sha256") != identity["checkpoint_sha256"]
            or metadata.get("base_encoder_sha256") != identity["encoder_sha256"]):
        raise ValueError("adapter base identity is internally inconsistent")
    if not _integer(metadata.get("model_seed")) or str(metadata["model_seed"]) not in TRAINING_SEEDS:
        raise ValueError("final adaptations require model seeds 0, 1 and 2")
    if not _integer(metadata.get("selected_epoch")):
        raise ValueError("adapter must record its selected epoch")
    train = _seeds(metadata.get("train_seeds"), "train")
    validation = _seeds(metadata.get("validation_seeds"), "validation")
    heldout = _seeds(calibration.get("seeds"), "calibration")
    if train & validation or heldout & (train | validation):
        raise ValueError("train, validation and calibration partitions overlap")
    if (train | validation | heldout) & set(FINAL_SEEDS):
        raise ValueError("final seed leakage")
    if not train <= set(range(80)) or not validation <= set(range(100, 116)) or not heldout <= set(range(200, 220)):
        raise ValueError("artifact seeds differ from the predeclared adaptation/calibration partitions")
    for key in ("train_cache_manifest_sha256", "validation_cache_manifest_sha256"):
        if not _digest(metadata.get(key)):
            raise ValueError("adapter lacks cache provenance: " + key)
    if calibration.get("schema") != "observed_forecast_residual_alarm_v1" or calibration.get("complete") is not True:
        raise ValueError("calibration is incomplete or has an unknown schema")
    if calibration.get("split") != "calibration" or not _digest(calibration.get("cache_manifest_sha256")):
        raise ValueError("calibration lacks held-out cache provenance")
    if not _digest(adapter_digest) or calibration.get("adapter_sha256") != adapter_digest:
        raise ValueError("calibration belongs to a different adapter")
    if checked_model_identity(calibration.get("base_identity")) != identity:
        raise ValueError("calibration and adaptation model identities differ")
    if (calibration.get("base_checkpoint_sha256") != identity["checkpoint_sha256"]
            or calibration.get("base_encoder_sha256") != identity["encoder_sha256"]):
        raise ValueError("calibration base identity is internally inconsistent")
    backend = metadata.get("attention_backend")
    if backend not in {"upstream", "sdpa"} or calibration.get("attention_backend") != backend:
        raise ValueError("calibration and adaptation attention backends differ")
    if calibration.get("predictor_precision", "fp32") not in {"fp32", "fp16"}:
        raise ValueError("unsupported calibration predictor precision")
    validate_adapter_inference(metadata, calibration.get("adapter_merged_for_inference"),
                               calibration.get("merged_lora_layers"))
    quantile, threshold = calibration.get("quantile"), calibration.get("visual_residual_threshold")
    if (not _number(quantile) or not 0 < quantile < 1 or not _number(threshold) or threshold < 0
            or not _integer(calibration.get("n_windows"), 1)):
        raise ValueError("invalid calibration quantile, threshold or sample count")
    return identity


def validate_adapter_inference(metadata, merged, layers):
    """Check the adapter execution record separately from base-model metadata."""
    expected = metadata.get("adapted_layers")
    if (not isinstance(expected, list) or not expected or not all(isinstance(name, str) and name for name in expected)
            or len(set(expected)) != len(expected)):
        raise ValueError("adapter must identify its unique adapted layers")
    if (merged is not True or not isinstance(layers, list) or len(layers) != len(set(layers))
            or set(layers) != set(expected)):
        raise ValueError("inference merge must cover exactly the adapted layers")


def validate_evaluation(evaluation):
    if evaluation.get("predictor_precision", "fp32") not in {"fp32", "fp16"}:
        raise ValueError("unsupported frozen predictor precision")
    for key in ("horizon", "planning_horizon", "candidates", "iterations", "batch_size", "goal_patch_count"):
        if not _integer(evaluation.get(key), 1):
            raise ValueError("invalid frozen evaluation option: " + key)
    if evaluation["horizon"] % 5:
        raise ValueError("frozen horizon must align with five-action chunks")
    conditions = evaluation.get("conditions")
    if (not isinstance(conditions, list) or not conditions or len(conditions) != len(set(conditions))
            or not set(conditions) <= {"clean", "block_shift", "camera_shift"}):
        raise ValueError("invalid or duplicated frozen conditions")
    if not _integer(evaluation.get("disturbance_step")) or evaluation["disturbance_step"] >= evaluation["horizon"]:
        raise ValueError("disturbance must be assigned before the episode horizon")
    for key in ("proprio_weight", "gain", "shift_pixels", "camera_pixels"):
        if not _number(evaluation.get(key)):
            raise ValueError("nonfinite frozen evaluation option: " + key)
    if evaluation["proprio_weight"] < 0 or evaluation["gain"] <= 0:
        raise ValueError("goal cost weight must be nonnegative and servo gain positive")
    if not _number(evaluation.get("goal_patch_weight")) or not 0 <= evaluation["goal_patch_weight"] <= 1:
        raise ValueError("goal patch weight must be finite and in [0,1]")
    if (("block_shift" in conditions and evaluation["shift_pixels"] == 0)
            or ("camera_shift" in conditions and evaluation["camera_pixels"] == 0)):
        raise ValueError("assigned perturbation must have a nonzero offset")


def validate_freeze(frozen):
    if frozen.get("schema") != "world_model_recovery_freeze_v1" or frozen.get("complete") is not True:
        raise ValueError("unrecognized or incomplete experiment freeze")
    if frozen.get("final_seeds") != FINAL_SEEDS:
        raise ValueError("freeze must retain the complete predeclared final seed panel")
    policies = frozen.get("policies", [])
    if len(policies) != len(set(policies)) or set(policies) != POLICIES:
        raise ValueError("freeze must declare the primary, adapted, alarm and reference policies")
    adapters = frozen.get("adapters", {})
    if set(adapters) != TRAINING_SEEDS or frozen.get("primary_adapter_seed") != 0:
        raise ValueError("freeze must include model seeds 0, 1 and 2 with primary seed 0")
    identity = checked_model_identity(frozen.get("base_identity"))
    backend = frozen.get("attention_backend")
    if backend not in {"upstream", "sdpa"} or not _digest(frozen.get("attention_implementation_sha256")):
        raise ValueError("freeze lacks attention execution identity")
    common_data = None
    for seed, item in adapters.items():
        if not _digest(item.get("adapter_sha256")) or not _digest(item.get("calibration_sha256")):
            raise ValueError("freeze lacks adapter/calibration artifact hashes")
        metadata, calibration = item["metadata"], item["calibration_identity"]
        current = validate_adapter_calibration(metadata, calibration, item["adapter_sha256"])
        if calibration.get("predictor_precision", "fp32") != frozen["evaluation"].get("predictor_precision", "fp32"):
            raise ValueError("calibration predictor precision differs from frozen evaluation")
        if str(metadata["model_seed"]) != seed or current != identity or metadata["attention_backend"] != backend:
            raise ValueError("frozen adaptations do not share the declared base identity")
        data_identity = (metadata["train_seeds"], metadata["validation_seeds"], calibration["seeds"],
                         metadata["train_cache_manifest_sha256"], metadata["validation_cache_manifest_sha256"],
                         calibration["cache_manifest_sha256"])
        if common_data is not None and data_identity != common_data:
            raise ValueError("training replicates must use the same train/validation/calibration data")
        common_data = data_identity
    hashes = frozen.get("source_hashes")
    if not isinstance(hashes, dict) or not hashes or not all(
        isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts and _digest(digest)
        for name, digest in hashes.items()
    ):
        raise ValueError("freeze source inventory is invalid")
    upstream = frozen.get("upstream_source_hashes", {})
    if set(upstream) != set(UPSTREAM_SOURCE_FILES) or any(
        not _digest(digest) or hashes.get(".cache/dino_wm/" + name) != digest
        for name, digest in upstream.items()
    ):
        raise ValueError("freeze lacks consistent upstream implementation hashes")
    validate_evaluation(frozen.get("evaluation", {}))
    return frozen


def _check_sources(frozen, root):
    root = Path(root).resolve()
    observed = {str(path.relative_to(root)): sha256(path) for path in source_paths(root)}
    if set(observed) != set(frozen["source_hashes"]):
        raise ValueError("source inventory changed after freeze")
    for relative, digest in observed.items():
        if digest != frozen["source_hashes"][relative]:
            raise ValueError("source changed after freeze: " + relative)


def _bound_freeze(task_manifest, root):
    binding = task_manifest.get("freeze_manifest")
    if not isinstance(binding, dict) or not _digest(binding.get("sha256")):
        raise ValueError("final-test freeze manifest missing or changed")
    payload = resolve_freeze_path(binding, root).read_bytes()
    if hashlib.sha256(payload).hexdigest() != binding["sha256"]:
        raise ValueError("final-test freeze manifest missing or changed")
    frozen = validate_freeze(json.loads(payload))
    if task_manifest["seeds"] != frozen["final_seeds"]:
        raise ValueError("final task seeds differ from freeze")
    _check_sources(frozen, root)
    return frozen, binding["sha256"]


def verify_frozen_generation(freeze_path, seeds, root, *, size):
    """Call before generating or viewing any final task, not only before control."""
    payload = Path(freeze_path).read_bytes()
    frozen = validate_freeze(json.loads(payload))
    if list(seeds) != frozen["final_seeds"] or size != frozen["base_identity"]["image_size"]:
        raise ValueError("final task generation seeds/size differ from freeze")
    _check_sources(frozen, root)
    return hashlib.sha256(payload).hexdigest()


def verify_frozen_run(task_manifest, args, root):
    if task_manifest["split"] != "final_test":
        return None
    frozen, digest = _bound_freeze(task_manifest, root)
    policy = getattr(args, "policy", "pusher_servo")
    if policy not in frozen["policies"]:
        raise ValueError("policy not declared before final evaluation")
    keys = ["horizon", "conditions", "disturbance_step", "shift_pixels", "camera_pixels"]
    keys += ["gain"] if policy == "pusher_servo" else ["planning_horizon", "candidates", "iterations", "batch_size", "proprio_weight", "goal_patch_weight", "goal_patch_count", "predictor_precision"]
    for key in keys:
        if getattr(args, key) != frozen["evaluation"][key]:
            raise ValueError("evaluation option differs from freeze: " + key)
    if policy not in {"frozen_mpc", "pusher_servo"}:
        seed = getattr(args, "model_seed", None)
        if not _integer(seed) or str(seed) not in frozen["adapters"]:
            raise ValueError("adaptation training seed differs from freeze")
        item = frozen["adapters"][str(seed)]
        if not args.adapter or sha256(args.adapter) != item["adapter_sha256"]:
            raise ValueError("adapter differs from freeze")
        if policy == "residual_mpc":
            if not args.calibration or sha256(args.calibration) != item["calibration_sha256"]:
                raise ValueError("alarm calibration differs from freeze")
        elif args.calibration:
            raise ValueError("non-alarm policy cannot receive alarm calibration")
    elif (getattr(args, "adapter", None) or getattr(args, "calibration", None)
          or getattr(args, "model_seed", None) is not None):
        raise ValueError("baseline cannot receive adapter/calibration/training seed")
    return digest


def verify_frozen_runtime(task_manifest, metadata, root):
    """Call after model loading to bind frozen and adapted runs to actual weights."""
    if task_manifest["split"] != "final_test":
        return None
    frozen, digest = _bound_freeze(task_manifest, root)
    if checked_model_identity(metadata) != frozen["base_identity"]:
        raise ValueError("runtime model/encoder differs from freeze")
    if metadata.get("source_files_sha256") != frozen["upstream_source_hashes"]:
        raise ValueError("runtime upstream implementation differs from freeze")
    for key in ("attention_backend", "attention_implementation_sha256"):
        if metadata.get(key) != frozen[key]:
            raise ValueError("runtime attention execution differs from freeze")
    return digest
