"""Small trainable residuals for a frozen action-conditioned predictor.

Adapters alter learned transition predictions, never the visual encoder or
the simulator. The base checkpoint is identified in every saved adapter.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 4.0):
        super().__init__()
        if rank < 1 or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.a = nn.Parameter(base.weight.new_empty((rank, base.in_features)))
        self.b = nn.Parameter(base.weight.new_zeros((base.out_features, rank)))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + F.linear(F.linear(inputs, self.a), self.b) * (self.alpha / self.rank)


def attach_lora(predictor: nn.Module, rank: int = 4, alpha: float | None = None) -> list[str]:
    """Freeze base weights and add zero-initialized residuals to every linear map."""
    predictor.requires_grad_(False)
    if any(isinstance(module, LoRALinear) for module in predictor.modules()):
        raise ValueError("predictor already contains LoRA adapters")
    paths = []
    for path, module in list(predictor.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        parent_path, _, child = path.rpartition(".")
        parent = predictor.get_submodule(parent_path) if parent_path else predictor
        setattr(parent, child, LoRALinear(module, rank, float(rank) if alpha is None else alpha))
        paths.append(path)
    if not paths:
        raise ValueError("predictor has no linear layers")
    return paths


def trainable_parameters(predictor: nn.Module):
    return [parameter for parameter in predictor.parameters() if parameter.requires_grad]


def merge_lora_for_inference(predictor: nn.Module) -> list[str]:
    """Fold each learned residual into its in-memory Linear weight.

    The predictor is put in evaluation mode and frozen. Checkpoint files are
    never written; load a fresh base plus adapter to resume adaptation. A
    second call finds no wrappers and leaves the merged weights unchanged.
    """
    predictor.eval()
    merged = []
    with torch.no_grad():
        for path, module in list(predictor.named_modules()):
            if not isinstance(module, LoRALinear):
                continue
            if not path:
                raise ValueError("merge expects the predictor containing LoRA layers")
            base = module.base
            base.weight.add_(module.b @ module.a, alpha=module.alpha / module.rank)
            parent_path, _, child = path.rpartition(".")
            parent = predictor.get_submodule(parent_path) if parent_path else predictor
            setattr(parent, child, base)
            merged.append(path)
    predictor.requires_grad_(False)
    if merged:
        predictor._lora_inference_merged = True
    return merged


def adapter_state(predictor: nn.Module) -> dict[str, torch.Tensor]:
    state = {}
    for path, module in predictor.named_modules():
        if isinstance(module, LoRALinear):
            state[path + ".a"] = module.a.detach().cpu().clone()
            state[path + ".b"] = module.b.detach().cpu().clone()
    if not state:
        raise ValueError("no adapters attached")
    return state


def save_adapter(predictor: nn.Module, path: str | Path, metadata: dict) -> None:
    modules = [m for m in predictor.modules() if isinstance(m, LoRALinear)]
    if not modules or not metadata.get("base_checkpoint_sha256"):
        raise ValueError("adapters and base checkpoint identity required")
    payload = {"format_version": 1, "rank": modules[0].rank,
               "alpha": modules[0].alpha, "state": adapter_state(predictor),
               "metadata": metadata}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_adapter(predictor: nn.Module, path: str | Path, base_checkpoint_sha256: str) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported adapter format")
    if payload["metadata"].get("base_checkpoint_sha256") != base_checkpoint_sha256:
        raise ValueError("adapter belongs to a different base checkpoint")
    attach_lora(predictor, payload["rank"], payload["alpha"])
    expected = adapter_state(predictor)
    if set(expected) != set(payload["state"]):
        raise ValueError("adapter parameter names do not match predictor")
    with torch.no_grad():
        parameters = dict(predictor.named_parameters())
        for name, value in payload["state"].items():
            if value.shape != parameters[name].shape:
                raise ValueError(f"adapter shape mismatch for {name}")
            parameters[name].copy_(value)
    return payload["metadata"]
