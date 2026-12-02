"""Record models, source and budgets before generating final task seeds."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from wm_recovery.provenance import (
    CALIBRATION_FIELDS, FINAL_SEEDS, UPSTREAM_SOURCE_FILES, project_path, sha256, source_paths, validate_adapter_calibration,
    validate_evaluation, validate_freeze,
)


def create_freeze(adapter_paths, calibration_paths, evaluation, root, *, metadata_loader=None):
    """Construct and validate a freeze; artifact loading is CPU-only."""
    if len(adapter_paths) != len(calibration_paths):
        raise ValueError("adapter/calibration count differs")
    evaluation = {"predictor_precision": "fp32", **evaluation}
    validate_evaluation(evaluation)
    root = Path(root).resolve()
    # An existing final task manifest is evidence that this panel was already
    # opened, even if generation was interrupted. Reuse its original freeze;
    # changed methods require a newly declared untouched partition.
    for folder in ("artifacts", "results"):
        for path in (root / folder).rglob("manifest.json"):
            recorded = json.loads(path.read_text())
            if recorded.get("split") == "final_test":
                raise ValueError(f"final partition already accessed; cannot create a new freeze: {path}")
    if metadata_loader is None:
        import torch

        def metadata_loader(path):
            return torch.load(path, map_location="cpu", weights_only=True)["metadata"]

    adapters = {}
    identity = backend = None
    for path, calpath in zip(adapter_paths, calibration_paths):
        path, calpath = Path(path).resolve(), Path(calpath).resolve()
        adapter_hash, calibration_hash = sha256(path), sha256(calpath)
        metadata = metadata_loader(path)
        calibration = json.loads(calpath.read_text())
        precision_defaulted = "predictor_precision" not in calibration
        calibration.setdefault("predictor_precision", "fp32")
        current_identity = validate_adapter_calibration(metadata, calibration, adapter_hash)
        if sha256(path) != adapter_hash or sha256(calpath) != calibration_hash:
            raise ValueError("adapter/calibration changed while freezing")
        seed = str(metadata["model_seed"])
        if seed in adapters:
            raise ValueError("duplicate training seed")
        if identity is None:
            identity, backend = current_identity, metadata["attention_backend"]
        elif current_identity != identity or metadata["attention_backend"] != backend:
            raise ValueError("adaptation model identities differ across training seeds")
        adapters[seed] = {
            "adapter": project_path(path, root), "adapter_sha256": adapter_hash,
            "calibration": project_path(calpath, root), "calibration_sha256": calibration_hash,
            "metadata": metadata, "calibration_identity": {key: calibration[key] for key in CALIBRATION_FIELDS},
            "calibration_precision_defaulted_from_legacy_fp32": precision_defaulted,
        }
    implementation = (root / "integrations/dino_wm/attention.py" if backend == "sdpa"
                      else root / ".cache/dino_wm/models/vit.py")
    frozen = {
        "schema": "world_model_recovery_freeze_v1", "complete": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policies": ["frozen_mpc", "adapted_mpc", "residual_mpc", "pusher_servo"],
        "final_seeds": FINAL_SEEDS, "primary_adapter_seed": 0,
        "base_identity": identity, "attention_backend": backend,
        "attention_implementation_sha256": sha256(implementation),
        "training_seed_interpretation": "LoRA adaptation RNG seeds sharing one pretrained checkpoint",
        "relative_artifact_path_base": "project_root",
        "evaluation": dict(evaluation), "adapters": adapters,
        "source_hashes": {str(path.relative_to(root)): sha256(path) for path in source_paths(root)},
        "upstream_source_hashes": {name: sha256(root / ".cache/dino_wm" / name) for name in UPSTREAM_SOURCE_FILES},
        "test_use": "One frozen final pass. Subsequent changes require a new untouched test partition.",
    }
    validate_freeze(frozen)
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, nargs="+", required=True)
    parser.add_argument("--calibrations", type=Path, nargs="+", required=True)
    parser.add_argument("--horizon", type=int, default=75)
    parser.add_argument("--planning-horizon", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--proprio-weight", type=float, default=.2)
    parser.add_argument("--goal-patch-weight", type=float, default=0.)
    parser.add_argument("--goal-patch-count", type=int, default=32)
    parser.add_argument("--predictor-precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--gain", type=float, default=.25)
    parser.add_argument("--conditions", nargs="+", default=["clean", "block_shift", "camera_shift"])
    parser.add_argument("--disturbance-step", type=int, default=0)
    parser.add_argument("--shift-pixels", type=float, default=35.)
    parser.add_argument("--camera-pixels", type=float, default=4.)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("freeze destination already exists")
    root = Path(__file__).resolve().parents[1]
    evaluation = {key: value for key, value in vars(args).items() if key not in {"out", "adapters", "calibrations"}}
    frozen = create_freeze(args.adapters, args.calibrations, evaluation, root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(frozen, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"freeze": str(args.out), "sha256": sha256(args.out), "model_seeds": list(frozen["adapters"])}))


if __name__ == "__main__":
    main()
