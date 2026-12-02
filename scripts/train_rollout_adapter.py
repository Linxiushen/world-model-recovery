"""Train LoRA with equally weighted one- and two-step autoregressive losses.

The second prediction consumes the first prediction, never the first target.
This is a separate v2 experiment; the v1 training entry point is unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from integrations.dino_wm import DinoWM
from wm_recovery.adaptation import (LoRALinear, attach_lora, load_adapter,
                                    save_adapter, trainable_parameters)
from scripts.cache_latents import model_identity, require_same_model, sha256_file
from scripts.train_adapter import load_cache as load_one_step_cache

HISTORY = 3
HORIZON = 2
PROPRIO_WEIGHT = 10 / 384
CONTROL_DEFINITIONS = {
    "version": "two_future_chunks_raw_zero_v1",
    "true": "all four recorded applied action chunks",
    "shuffled": "replace both future chunks (indices 2 and 3) using a different validation window; preserve past chunks",
    "no_action": "set both future raw action chunks to physical zero before normalization; preserve past chunks",
}


def load_cache(directory, split):
    """Reuse the complete v1 provenance audit, then require a fourth transition."""
    manifest, episodes, old_indices = load_one_step_cache(directory, split)
    if manifest["base"]["num_hist"] != HISTORY:
        raise ValueError("two-step training requires three-frame model history")
    indices = [(episode, start) for episode, start in old_indices
               if start + HISTORY + HORIZON - 1 <= len(episodes[episode]["actions"])
               and not episodes[episode]["external"][start:start + HISTORY + HORIZON - 1].any()]
    if not indices:
        raise ValueError("no continuous, non-exogenous two-step windows")
    return manifest, episodes, indices


def batch_tensors(episodes, indices, selection, device):
    windows = [indices[int(index)] for index in selection]
    to_tensor = lambda values: torch.as_tensor(np.stack(values), dtype=torch.float32, device=device)
    observed = {key: to_tensor([episodes[ep][key][start:start + HISTORY] for ep, start in windows])
                for key in ("visual", "proprio")}
    target = {key: to_tensor([episodes[ep][key][start + HISTORY:start + HISTORY + HORIZON]
                             for ep, start in windows]) for key in ("visual", "proprio")}
    actions = to_tensor([episodes[ep]["actions"][start:start + HISTORY + HORIZON - 1]
                         for ep, start in windows])
    if any(value.shape[1] != HORIZON for value in target.values()) or actions.shape[1] != 4:
        raise ValueError("incomplete two-step window")
    return observed, target, actions


def prediction_errors(wm, observed, target, actions):
    if observed["visual"].shape[1] != HISTORY or actions.shape[1] != HISTORY + HORIZON - 1:
        raise ValueError("expected three observations and four aligned action chunks")
    if any(value.shape[1] != HORIZON for value in target.values()):
        raise ValueError("expected two target observations")
    predicted = wm.predict_from_latents(observed, actions)
    errors = {}
    for step in range(HORIZON):
        patch_error = (predicted["visual"][:, HISTORY + step] - target["visual"][:, step]).square().mean(-1)
        prefix = f"step{step + 1}_"
        errors[prefix + "visual_mse"] = patch_error.mean(-1)
        errors[prefix + "proprio_mse"] = (
            predicted["proprio"][:, HISTORY + step] - target["proprio"][:, step]
        ).square().mean(-1)
        # True consecutive-frame motion defines diagnostics only, never inputs.
        previous = observed["visual"][:, -1] if step == 0 else target["visual"][:, step - 1]
        motion = (target["visual"][:, step] - previous).square().mean(-1)
        moving = motion.topk(min(32, motion.shape[-1]), dim=-1).indices
        errors[prefix + "moving_patch_mse"] = patch_error.gather(1, moving).mean(-1)
    errors["total_loss"] = sum(
        errors[f"step{step}_visual_mse"] + PROPRIO_WEIGHT * errors[f"step{step}_proprio_mse"]
        for step in (1, 2)
    ) / 2
    return errors


def evaluate(wm, episodes, indices, batch_size, control="true"):
    if control not in CONTROL_DEFINITIONS or control == "version":
        raise ValueError(f"unknown action control {control}")
    if batch_size < 1 or not indices:
        raise ValueError("evaluation requires a positive batch size and nonempty windows")
    if control == "shuffled" and len(indices) < 2:
        raise ValueError("shuffled action control requires at least two windows")
    wm.model.eval()
    values = {}
    shuffled = np.roll(np.arange(len(indices)), max(1, len(indices) // 2))
    with torch.no_grad():
        for begin in range(0, len(indices), batch_size):
            selection = np.arange(begin, min(begin + batch_size, len(indices)))
            observed, target, actions = batch_tensors(episodes, indices, selection, wm.device)
            if control == "shuffled":
                _, _, wrong = batch_tensors(episodes, indices, shuffled[selection], wm.device)
                actions[:, HISTORY - 1:] = wrong[:, HISTORY - 1:]
            elif control == "no_action":
                actions[:, HISTORY - 1:] = 0
            for key, error in prediction_errors(wm, observed, target, actions).items():
                if not torch.isfinite(error).all():
                    raise FloatingPointError(f"nonfinite {key} during evaluation")
                values.setdefault(key, []).extend(error.cpu().tolist())
    return {key: float(np.mean(value)) for key, value in values.items()}


def initialize_adapter(wm, rank, path=None, train_seeds=None, validation_seeds=None):
    """Validate optional initialization identity before attaching any parameters."""
    wm.model.requires_grad_(False)
    if path is None:
        return attach_lora(wm.model.predictor, rank), None
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("rank") != rank:
        raise ValueError("initial adapter rank differs from requested rank")
    if not isinstance(payload.get("alpha"), (int, float)) or not np.isfinite(payload["alpha"]) or payload["alpha"] <= 0:
        raise ValueError("initial adapter alpha must be finite and positive")
    metadata = payload.get("metadata", {})
    require_same_model(wm.metadata, metadata.get("base_identity", {}))
    if metadata.get("base_encoder_sha256") != wm.metadata["encoder_sha256"]:
        raise ValueError("initial adapter encoder identity mismatch")
    source_seeds = metadata.get("train_seeds")
    if not isinstance(source_seeds, list) or not source_seeds or any(
        not isinstance(seed, int) or isinstance(seed, bool) for seed in source_seeds
    ) or train_seeds is None or not set(source_seeds).issubset(train_seeds):
        raise ValueError("initial adapter must identify only current training seeds")
    source_validation = metadata.get("validation_seeds")
    if not isinstance(source_validation, list) or not source_validation or any(
        not isinstance(seed, int) or isinstance(seed, bool) for seed in source_validation
    ) or validation_seeds is None or not set(source_validation).issubset(validation_seeds):
        raise ValueError("initial adapter must identify only current validation seeds")
    if set(source_seeds) & set(source_validation):
        raise ValueError("initial adapter training and validation seeds overlap")
    state = payload.get("state")
    if not isinstance(state, dict) or not state or any(
        not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in state.values()
    ):
        raise ValueError("initial adapter contains invalid or nonfinite parameters")
    load_adapter(wm.model.predictor, path, wm.metadata["checkpoint_sha256"])
    layers = [name for name, module in wm.model.predictor.named_modules() if isinstance(module, LoRALinear)]
    return layers, {"sha256": sha256_file(path), "metadata": metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10, help="validation rounds, not full dataset passes")
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--attention-backend", choices=("upstream", "sdpa"), default="sdpa")
    args = parser.parse_args()
    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.rank) < 1 or args.seed < 0:
        parser.error("epochs, steps-per-epoch, batch-size and rank must be positive; seed must be nonnegative")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    train_m, train_eps, train_idx = load_cache(args.train, "train")
    val_m, val_eps, val_idx = load_cache(args.validation, "validation")
    if set(train_m["seeds"]) & set(val_m["seeds"]):
        raise ValueError("train and validation seed overlap")
    require_same_model(train_m["base"], val_m["base"])
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    wm = DinoWM(device=args.device, attention_backend=args.attention_backend)
    require_same_model(wm.metadata, train_m["base"])
    require_same_model(wm.metadata, val_m["base"])
    layers, initialization = initialize_adapter(wm, args.rank, args.init_adapter, train_m["seeds"], val_m["seeds"])
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "objective": "equal_one_and_two_step_autoregressive_v1", "history": HISTORY, "rollout_horizon": HORIZON,
        "step_weights": [.5, .5], "proprio_weight": PROPRIO_WEIGHT,
        "selection_metric": "validation.total_loss", "second_step_teacher_forcing": False,
        "base_checkpoint_sha256": wm.metadata["checkpoint_sha256"],
        "base_encoder_sha256": wm.metadata["encoder_sha256"], "base_identity": model_identity(wm.metadata),
        "attention_backend": args.attention_backend, "source_sha256": sha256_file(__file__),
        "train_cache_manifest_sha256": sha256_file(args.train / "manifest.json"),
        "validation_cache_manifest_sha256": sha256_file(args.validation / "manifest.json"),
        "model_seed": args.seed, "train_seeds": train_m["seeds"], "validation_seeds": val_m["seeds"],
        "rank": args.rank, "trainable_parameters": sum(p.numel() for p in trainable_parameters(wm.model.predictor)),
        "adapted_layers": layers, "training_windows": len(train_idx), "validation_windows": len(val_idx),
        "excluded_exogenous_transitions": True, "initialization": initialization,
        "optimizer_updates": args.epochs * args.steps_per_epoch,
        "sampled_windows": args.epochs * args.steps_per_epoch * args.batch_size,
        "sampling": "uniform with replacement", "action_control_definitions": CONTROL_DEFINITIONS,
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
            observed, target, actions = batch_tensors(train_eps, train_idx, selection, wm.device)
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
    (args.out / "validation_control_metadata.json").write_text(json.dumps(CONTROL_DEFINITIONS, indent=2) + "\n")
    (args.out / "training.json").write_text(json.dumps({"complete": True, "metadata": metadata, "epochs": logs}, indent=2) + "\n")
    print(json.dumps({"validation_controls": controls, "elapsed_s": perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
