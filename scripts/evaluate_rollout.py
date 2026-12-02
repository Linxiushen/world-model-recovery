"""Compare frozen and adapted models on every eligible two-step validation window.

Example: python -m scripts.evaluate_rollout --validation artifacts/cache/validation
  --adapter v1=models/seed0/adapter.pt --adapter v2=artifacts/rollout-adapter-seed0/adapter.pt
  --out artifacts/rollout-comparison.json --controls true shuffled no_action --device mps
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from integrations.dino_wm import DinoWM
from scripts.cache_latents import model_identity, require_same_model, sha256_file
from scripts.train_rollout_adapter import CONTROL_DEFINITIONS, PROPRIO_WEIGHT, evaluate, load_cache
from wm_recovery.adaptation import load_adapter


def validate_adapter(metadata, base, validation_seeds):
    require_same_model(base, metadata.get("base_identity", {}))
    if metadata.get("base_encoder_sha256") != base["encoder_sha256"]:
        raise ValueError("adapter encoder identity mismatch")
    for name in ("train_seeds", "validation_seeds"):
        seeds = metadata.get(name)
        if not isinstance(seeds, list) or not seeds or any(
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds
        ) or len(set(seeds)) != len(seeds):
            raise ValueError(f"adapter lacks valid {name}")
    if set(metadata["train_seeds"]) & set(validation_seeds):
        raise ValueError("adapter training overlaps evaluation validation seeds")
    if not set(metadata["validation_seeds"]).issubset(validation_seeds):
        raise ValueError("adapter was selected on a different validation partition")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--adapter", action="append", default=[], metavar="LABEL=PATH",
                        help="repeat for v1/v2 checkpoints; frozen is always included")
    parser.add_argument("--controls", nargs="+", choices=("true", "shuffled", "no_action"), default=["true"])
    parser.add_argument("--out", type=Path, required=True, help="new JSON file, never overwrite an existing result")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--attention-backend", choices=("upstream", "sdpa"), default="sdpa")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    variants = [("frozen", None)]
    for spec in args.adapter:
        label, separator, filename = spec.partition("=")
        if not separator or not label.strip() or not filename or label in {name for name, _ in variants}:
            parser.error("adapters require unique nonempty LABEL=PATH (frozen is reserved)")
        variants.append((label, Path(filename)))
    controls = list(dict.fromkeys(args.controls))
    manifest, episodes, indices = load_cache(args.validation, "validation")
    # Inspect checkpoint identities before beginning the comparison or writing a result.
    for _, path in variants:
        if path is not None:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            validate_adapter(payload.get("metadata", {}), manifest["base"], manifest["seeds"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "two_step_validation_comparison_v1", "complete": False,
        "scope": "all eligible non-exogenous validation windows; no test or development selection",
        "validation_seeds": manifest["seeds"], "validation_windows": len(indices),
        "validation_cache_manifest_sha256": sha256_file(args.validation / "manifest.json"),
        "base_identity": model_identity(manifest["base"]),
        "history": 3, "rollout_horizon": 2, "step_weights": [.5, .5], "proprio_weight": PROPRIO_WEIGHT,
        "second_step_teacher_forcing": False, "predictor_precision": "fp32",
        "controls": controls, "action_control_definitions": CONTROL_DEFINITIONS,
        "device": args.device, "batch_size": args.batch_size, "attention_backend": args.attention_backend,
        "source_sha256": sha256_file(__file__),
        "training_objective_source_sha256": sha256_file(Path(__file__).with_name("train_rollout_adapter.py")),
        "results": [],
    }
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    for label, path in variants:
        started = perf_counter()
        wm = DinoWM(device=args.device, attention_backend=args.attention_backend)
        require_same_model(wm.metadata, manifest["base"])
        metadata = None
        if path is not None:
            metadata = load_adapter(wm.model.predictor, path, wm.metadata["checkpoint_sha256"])
            validate_adapter(metadata, wm.metadata, manifest["seeds"])
        wm.model.requires_grad_(False)
        metrics = {control: evaluate(wm, episodes, indices, args.batch_size, control) for control in controls}
        result = {"label": label, "adapter_sha256": None if path is None else sha256_file(path),
                  "adapter_metadata": metadata, "metrics": metrics, "elapsed_s": perf_counter() - started}
        report["results"].append(result)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"label": label, "metrics": metrics, "elapsed_s": result["elapsed_s"]}), flush=True)
        del wm
    report["complete"] = True
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
