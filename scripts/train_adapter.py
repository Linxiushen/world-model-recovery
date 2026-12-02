"""Adapt the official action-conditioned predictor using train-only latent sequences."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from integrations.dino_wm import DinoWM
from wm_recovery.adaptation import attach_lora, save_adapter, trainable_parameters

if __package__:
    from .cache_latents import (checked_episode_path, model_identity, require_same_model,
                                sha256_file, validate_cached_episode, validate_manifest)
else:
    from cache_latents import (checked_episode_path, model_identity, require_same_model,
                              sha256_file, validate_cached_episode, validate_manifest)


ACTION_CONTROL_DEFINITIONS = {
    "version": "raw_zero_current_action_v2",
    "true": "recorded executed actions for all history frames",
    "shuffled": "replace only the current action chunk with a different validation window's chunk",
    "no_action": "replace only the current raw action chunk with physical zero before normalization",
    "legacy_pilot_note": "Pilot results produced before v2 labeled dataset-mean raw actions as no_action; those are mean-action controls, not physical zero-action controls.",
}


def load_cache(directory, split):
    directory = Path(directory)
    manifest = validate_manifest(json.loads((directory / "manifest.json").read_text()),
                                 schema="dino_observation_cache_v1", split=split)
    episodes, indices = [], []
    for item in manifest["episodes"]:
        path = checked_episode_path(directory, item)
        with np.load(path, allow_pickle=False) as data:
            validate_cached_episode(data, item, manifest)
            episode = {k: data[k].copy() for k in ("visual", "proprio", "actions", "external")}
        index = len(episodes)
        episodes.append(episode)
        for start in range(len(episode["actions"]) - 2):
            if not episode["external"][start:start+3].any():
                indices.append((index, start))
    if not indices:
        raise ValueError("no continuous, non-exogenous three-frame windows")
    return manifest, episodes, indices


def batch_tensors(episodes, indices, selection, device):
    windows = [indices[int(i)] for i in selection]
    to_tensor = lambda data: torch.as_tensor(np.stack(data), dtype=torch.float32, device=device)
    observed = {key: to_tensor([episodes[ep][key][start:start+3] for ep, start in windows])
                for key in ("visual", "proprio")}
    target = {key: to_tensor([episodes[ep][key][start+3] for ep, start in windows])
              for key in ("visual", "proprio")}
    actions = to_tensor([episodes[ep]["actions"][start:start+3] for ep, start in windows])
    return observed, target, actions


def prediction_errors(wm, observed, target, actions):
    packed = wm.pack_latents(observed, wm.action_chunks(actions))
    predicted = wm.model.separate_emb(wm.model.predict(packed)[:, -1:])[0]
    visual_patch_error = (predicted["visual"][:, 0] - target["visual"]).square().mean(-1)
    visual = visual_patch_error.mean(-1)
    proprio = (predicted["proprio"][:, 0] - target["proprio"]).square().mean(-1)
    # Diagnostic only: moving patches identified from target motion, not colors.
    motion = (target["visual"] - observed["visual"][:, -1]).square().mean(-1)
    indices = motion.topk(min(32, motion.shape[-1]), dim=-1).indices
    moving = visual_patch_error.gather(1, indices).mean(-1)
    return {"visual_mse": visual, "proprio_mse": proprio, "moving_patch_mse": moving}


def evaluate(wm, episodes, indices, batch_size, control="true"):
    if control not in {"true", "shuffled", "no_action"}:
        raise ValueError(f"unknown action control {control}")
    if batch_size < 1 or not indices:
        raise ValueError("evaluation requires a positive batch size and nonempty windows")
    if control == "shuffled" and len(indices) < 2:
        raise ValueError("shuffled action control requires at least two windows")
    values = {}
    wm.model.eval()
    shuffled = np.roll(np.arange(len(indices)), max(1, len(indices)//2))
    with torch.no_grad():
        for begin in range(0, len(indices), batch_size):
            selection = np.arange(begin, min(begin+batch_size, len(indices)))
            obs, target, actions = batch_tensors(episodes, indices, selection, wm.device)
            if control == "shuffled":
                _, _, wrong = batch_tensors(episodes, indices, shuffled[selection], wm.device)
                actions[:, -1] = wrong[:, -1]
            elif control == "no_action":
                actions[:, -1] = 0.0
            for key, errors in prediction_errors(wm, obs, target, actions).items():
                if not torch.isfinite(errors).all():
                    raise FloatingPointError(f"nonfinite {key} during evaluation")
                values.setdefault(key, []).extend(errors.cpu().tolist())
    return {key: float(np.mean(v)) for key, v in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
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
    args.out.mkdir(parents=True, exist_ok=False)
    wm.model.requires_grad_(False)
    layers = attach_lora(wm.model.predictor, args.rank)
    metadata = {"base_checkpoint_sha256": wm.metadata["checkpoint_sha256"],
                "base_encoder_sha256": wm.metadata["encoder_sha256"],
                "base_identity": model_identity(wm.metadata),
                "attention_backend": args.attention_backend,
                "train_cache_manifest_sha256": sha256_file(args.train / "manifest.json"),
                "validation_cache_manifest_sha256": sha256_file(args.validation / "manifest.json"),
                "model_seed": args.seed, "train_seeds": train_m["seeds"],
                "validation_seeds": val_m["seeds"], "rank": args.rank,
                "trainable_parameters": sum(p.numel() for p in trainable_parameters(wm.model.predictor)),
                "adapted_layers": layers, "training_windows": len(train_idx), "validation_windows": len(val_idx),
                "excluded_exogenous_transitions": True,
                "action_control_definitions": ACTION_CONTROL_DEFINITIONS,
                "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
    optimizer = torch.optim.AdamW(trainable_parameters(wm.model.predictor), lr=args.lr, weight_decay=.01)
    started = perf_counter()
    initial = evaluate(wm, val_eps, val_idx, args.batch_size)
    best = initial["visual_mse"] + initial["proprio_mse"] * (10/384)
    metadata["selected_epoch"] = 0
    save_adapter(wm.model.predictor, args.out / "adapter.pt", metadata)
    logs = [{"epoch": 0, "validation": initial, "elapsed_s": perf_counter()-started}]
    print(json.dumps(logs[-1]), flush=True)
    for epoch in range(1, args.epochs+1):
        wm.model.predictor.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            selection = rng.integers(0, len(train_idx), size=args.batch_size)
            obs, target, actions = batch_tensors(train_eps, train_idx, selection, wm.device)
            errors = prediction_errors(wm, obs, target, actions)
            loss = (errors["visual_mse"] + errors["proprio_mse"] * (10/384)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite adaptation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters(wm.model.predictor), 1.)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val = evaluate(wm, val_eps, val_idx, args.batch_size)
        score = val["visual_mse"] + val["proprio_mse"] * (10/384)
        if score < best:
            best = score
            metadata["selected_epoch"] = epoch
            save_adapter(wm.model.predictor, args.out / "adapter.pt", metadata)
        logs.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": val,
                     "selected_epoch": metadata["selected_epoch"], "elapsed_s": perf_counter()-started})
        (args.out / "training.json").write_text(json.dumps({"metadata": metadata, "epochs": logs}, indent=2)+"\n")
        print(json.dumps(logs[-1]), flush=True)
    payload = torch.load(args.out / "adapter.pt", map_location=wm.device, weights_only=True)
    with torch.no_grad():
        params = dict(wm.model.predictor.named_parameters())
        for name, value in payload["state"].items():
            params[name].copy_(value)
    controls = {mode: evaluate(wm, val_eps, val_idx, args.batch_size, mode)
                for mode in ("true", "shuffled", "no_action")}
    (args.out / "validation_controls.json").write_text(json.dumps(controls, indent=2)+"\n")
    (args.out / "validation_control_metadata.json").write_text(json.dumps(ACTION_CONTROL_DEFINITIONS, indent=2)+"\n")
    print(json.dumps({"validation_controls": controls, "elapsed_s": perf_counter()-started}), flush=True)


if __name__ == "__main__":
    main()
