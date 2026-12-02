"""Prepare a motion-focused two-step LoRA candidate from an existing adapter.

Each step uses 0.5 full-image visual MSE + 0.5 moving-top32 visual MSE
+ (10/384) proprio MSE. The two autoregressive steps have equal weight.
Ground-truth motion selects supervised loss patches only, never model inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from integrations.dino_wm import DinoWM
from scripts.cache_latents import model_identity, require_same_model, sha256_file
from scripts import train_rollout_adapter as rollout
from wm_recovery.adaptation import save_adapter, trainable_parameters

MOTION_WEIGHT = .5
MOTION_PATCH_COUNT = 32


def motion_loss(errors):
    """Linear combination works for per-sample tensors and validation means."""
    return sum((1 - MOTION_WEIGHT) * errors[f"step{step}_visual_mse"]
               + MOTION_WEIGHT * errors[f"step{step}_moving_patch_mse"]
               + rollout.PROPRIO_WEIGHT * errors[f"step{step}_proprio_mse"]
               for step in (1, 2)) / 2


def prediction_errors(wm, observed, target, actions):
    errors = rollout.prediction_errors(wm, observed, target, actions)
    errors["uniform_total_loss"] = errors["total_loss"]
    errors["total_loss"] = motion_loss(errors)
    return errors


def evaluate(wm, episodes, indices, batch_size, control="true"):
    # Averaging commutes with these fixed linear weights. This reuses exactly
    # the full-window traversal, controls, finite checks and means of v2.
    errors = rollout.evaluate(wm, episodes, indices, batch_size, control)
    errors["uniform_total_loss"] = errors["total_loss"]
    errors["total_loss"] = motion_loss(errors)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5, help="validation rounds, not full dataset passes")
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--attention-backend", choices=("upstream", "sdpa"), default="sdpa")
    args = parser.parse_args()
    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.rank) < 1 or args.seed < 0:
        parser.error("epochs, steps-per-epoch, batch-size and rank must be positive; seed must be nonnegative")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    train_m, train_eps, train_idx = rollout.load_cache(args.train, "train")
    val_m, val_eps, val_idx = rollout.load_cache(args.validation, "validation")
    if set(train_m["seeds"]) & set(val_m["seeds"]):
        raise ValueError("train and validation seed overlap")
    require_same_model(train_m["base"], val_m["base"])
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    wm = DinoWM(device=args.device, attention_backend=args.attention_backend)
    require_same_model(wm.metadata, train_m["base"])
    require_same_model(wm.metadata, val_m["base"])
    layers, initialization = rollout.initialize_adapter(
        wm, args.rank, args.init_adapter, train_m["seeds"], val_m["seeds"])
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "objective": "motion_focused_two_step_autoregressive_v1",
        "history": rollout.HISTORY, "rollout_horizon": rollout.HORIZON, "step_weights": [.5, .5],
        "full_patch_visual_weight": 1 - MOTION_WEIGHT, "moving_patch_visual_weight": MOTION_WEIGHT,
        "moving_patch_count": MOTION_PATCH_COUNT, "proprio_weight": rollout.PROPRIO_WEIGHT,
        "motion_patch_selection": "per-step top32 true consecutive-observation latent squared changes; min(32, patch_count)",
        "target_motion_is_supervision_only": True, "second_step_teacher_forcing": False,
        "selection_metric": "validation.total_loss", "selection_objective": "motion_focused_two_step_autoregressive_v1",
        "base_checkpoint_sha256": wm.metadata["checkpoint_sha256"],
        "base_encoder_sha256": wm.metadata["encoder_sha256"], "base_identity": model_identity(wm.metadata),
        "attention_backend": args.attention_backend, "source_sha256": sha256_file(__file__),
        "rollout_source_sha256": sha256_file(rollout.__file__),
        "train_cache_manifest_sha256": sha256_file(args.train / "manifest.json"),
        "validation_cache_manifest_sha256": sha256_file(args.validation / "manifest.json"),
        "model_seed": args.seed, "train_seeds": train_m["seeds"], "validation_seeds": val_m["seeds"],
        "rank": args.rank, "trainable_parameters": sum(p.numel() for p in trainable_parameters(wm.model.predictor)),
        "adapted_layers": layers, "training_windows": len(train_idx), "validation_windows": len(val_idx),
        "excluded_exogenous_transitions": True, "initialization": initialization,
        "optimizer_updates": args.epochs * args.steps_per_epoch,
        "sampled_windows": args.epochs * args.steps_per_epoch * args.batch_size,
        "sampling": "uniform with replacement", "action_control_definitions": rollout.CONTROL_DEFINITIONS,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    optimizer = torch.optim.AdamW(trainable_parameters(wm.model.predictor), lr=args.lr, weight_decay=.01)
    started = perf_counter()
    initial = evaluate(wm, val_eps, val_idx, args.batch_size)
    best = initial["total_loss"]
    metadata["selected_epoch"] = 0
    save_adapter(wm.model.predictor, args.out / "adapter.pt", metadata)
    logs = [{"epoch": 0, "validation": initial, "elapsed_s": perf_counter() - started}]
    print(json.dumps(logs[-1]), flush=True)
    for epoch in range(1, args.epochs + 1):
        wm.model.predictor.train()
        train_metrics = {}
        for _ in range(args.steps_per_epoch):
            selection = rng.integers(0, len(train_idx), size=args.batch_size)
            observed, target, actions = rollout.batch_tensors(train_eps, train_idx, selection, wm.device)
            errors = prediction_errors(wm, observed, target, actions)
            loss = errors["total_loss"].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite adaptation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters(wm.model.predictor), 1., error_if_nonfinite=True)
            optimizer.step()
            for key, values in errors.items():
                train_metrics.setdefault(key, []).append(float(values.detach().mean().cpu()))
        val = evaluate(wm, val_eps, val_idx, args.batch_size)
        if val["total_loss"] < best:
            best = val["total_loss"]
            metadata["selected_epoch"] = epoch
            save_adapter(wm.model.predictor, args.out / "adapter.pt", metadata)
        logs.append({"epoch": epoch, "train": {key: float(np.mean(values)) for key, values in train_metrics.items()},
                     "validation": val, "selected_epoch": metadata["selected_epoch"], "elapsed_s": perf_counter() - started})
        (args.out / "training.json").write_text(json.dumps({"complete": False, "metadata": metadata, "epochs": logs}, indent=2) + "\n")
        print(json.dumps(logs[-1]), flush=True)
    payload = torch.load(args.out / "adapter.pt", map_location=wm.device, weights_only=True)
    with torch.no_grad():
        parameters = dict(wm.model.predictor.named_parameters())
        for name, value in payload["state"].items():
            parameters[name].copy_(value)
    controls = {mode: evaluate(wm, val_eps, val_idx, args.batch_size, mode) for mode in ("true", "shuffled", "no_action")}
    (args.out / "validation_controls.json").write_text(json.dumps(controls, indent=2) + "\n")
    (args.out / "validation_control_metadata.json").write_text(json.dumps(rollout.CONTROL_DEFINITIONS, indent=2) + "\n")
    (args.out / "training.json").write_text(json.dumps({"complete": True, "metadata": metadata, "epochs": logs}, indent=2) + "\n")
    print(json.dumps({"validation_controls": controls, "elapsed_s": perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
