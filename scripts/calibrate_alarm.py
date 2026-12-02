"""Calibrate an observed forecast-error alarm on a separate held-out partition."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from integrations.dino_wm import DinoWM
from wm_recovery.adaptation import load_adapter, merge_lora_for_inference
from wm_recovery.precision import predictor_autocast, validate_predictor_precision
if __package__:
    from .train_adapter import load_cache, batch_tensors, prediction_errors
    from .cache_latents import model_identity, require_same_model, sha256_file
else:
    from train_adapter import load_cache, batch_tensors, prediction_errors
    from cache_latents import model_identity, require_same_model, sha256_file


def validate_quantile(quantile):
    if not isinstance(quantile, (int, float)) or isinstance(quantile, bool) or not np.isfinite(quantile) or not 0 < quantile < 1:
        raise ValueError("quantile must be finite and strictly between zero and one")


def validate_adapter_identity(metadata, runtime, calibration_seeds):
    require_same_model(metadata.get("base_identity", {}), runtime)
    if metadata.get("base_encoder_sha256") != runtime["encoder_sha256"]:
        raise ValueError("adapter encoder identity mismatch or absent")
    if metadata.get("base_checkpoint_sha256") != runtime["checkpoint_sha256"]:
        raise ValueError("adapter checkpoint identity mismatch")
    partitions = []
    for key in ("train_seeds", "validation_seeds"):
        seeds = metadata.get(key)
        if not isinstance(seeds, list) or not seeds or any(
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds
        ) or len(set(seeds)) != len(seeds):
            raise ValueError(f"adapter must declare unique {key}")
        partitions.append(set(seeds))
    if partitions[0] & partitions[1]:
        raise ValueError("adapter train/validation partitions overlap")
    if set(calibration_seeds) & (partitions[0] | partitions[1]):
        raise ValueError("calibration partition overlaps adaptation")


def residual_statistics(errors, quantile, expected_windows):
    validate_quantile(quantile)
    values = np.asarray(errors, dtype=np.float64)
    if values.ndim != 1 or not len(values) or len(values) != expected_windows:
        raise ValueError("calibration residual count differs from eligible windows")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("calibration residuals must be finite and nonnegative")
    return {"quantile": float(quantile), "quantile_method": "higher", "n_windows": len(values),
            "visual_residual_threshold": float(np.quantile(values, quantile, method="higher")),
            "residual_mean": float(np.mean(values)), "residuals": values.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--quantile", type=float, default=.95)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--attention-backend", choices=("upstream", "sdpa"), default="sdpa")
    parser.add_argument("--predictor-precision", choices=("fp32", "fp16"), default="fp32")
    args = parser.parse_args()
    validate_quantile(args.quantile)
    validate_predictor_precision(args.device, args.predictor_precision)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.out.exists():
        raise FileExistsError(f"calibration output already exists: {args.out}")
    manifest, episodes, indices = load_cache(args.data, "calibration")
    cache_manifest_hash = sha256_file(args.data / "manifest.json")
    wm = DinoWM(device=args.device, attention_backend=args.attention_backend)
    require_same_model(manifest["base"], wm.metadata)
    metadata = None
    merged_layers = []
    adapter_hash = sha256_file(args.adapter) if args.adapter else None
    if args.adapter:
        metadata = load_adapter(wm.model.predictor, args.adapter, wm.metadata["checkpoint_sha256"])
        validate_adapter_identity(metadata, wm.metadata, manifest["seeds"])
        if sha256_file(args.adapter) != adapter_hash:
            raise ValueError("adapter changed while calibration was loading it")
        merged_layers = merge_lora_for_inference(wm.model.predictor)
    wm.model.eval()
    errors = []
    with torch.no_grad():
        for begin in range(0, len(indices), args.batch_size):
            obs, target, actions = batch_tensors(episodes, indices, range(begin,min(begin+args.batch_size,len(indices))),wm.device)
            with predictor_autocast(wm.device, args.predictor_precision):
                batch_errors = prediction_errors(wm,obs,target,actions)["visual_mse"]
            errors.extend(batch_errors.cpu().tolist())
    statistics = residual_statistics(errors, args.quantile, len(indices))
    if sha256_file(args.data / "manifest.json") != cache_manifest_hash:
        raise ValueError("cache manifest changed during calibration")
    output = {"schema":"observed_forecast_residual_alarm_v1", "complete": True,
              "split": "calibration", "seeds":manifest["seeds"],
              "base_checkpoint_sha256":wm.metadata["checkpoint_sha256"],
              "base_encoder_sha256": wm.metadata["encoder_sha256"],
              "base_identity": model_identity(wm.metadata),
              "attention_backend": args.attention_backend,
              "predictor_precision": args.predictor_precision,
              "cache_manifest_sha256": cache_manifest_hash,
              "cache_source_manifest_sha256": manifest["source_manifest_sha256"],
              "adapter_sha256": adapter_hash,
              "adapter_merged_for_inference": bool(merged_layers),
              "merged_lora_layers": merged_layers,
              "adapter_training_identity": None if metadata is None else {
                  key: metadata.get(key) for key in ("model_seed", "selected_epoch", "train_seeds", "validation_seeds",
                                                     "train_cache_manifest_sha256", "validation_cache_manifest_sha256")},
              "window_protocol": {"observed_frames": 3, "prediction_steps": 1,
                                  "excluded_exogenous_transitions": True,
                                  "residual": "mean squared error over all DINO visual patches and channels",
                                  "alarm_comparison": "residual > threshold",
                                  "coverage_guarantee": "none; overlapping windows are not independent"},
              **statistics,
              "interpretation":"Observed one-step residual alarm, not a predicted probability of task success."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as output_file:
        output_file.write(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps({key:value for key,value in output.items() if key!="residuals"}))


if __name__ == "__main__":
    main()
