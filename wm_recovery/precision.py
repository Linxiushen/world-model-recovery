"""Explicit predictor inference precision, independent of encoder/training dtype."""
from __future__ import annotations

import torch


def validate_predictor_precision(device, precision="fp32") -> str:
    """Return the torch device type, rejecting unsupported opt-in precision."""
    if precision not in ("fp32", "fp16"):
        raise ValueError("predictor precision must be fp32 or fp16")
    device_type = torch.device(device).type
    if precision == "fp16" and device_type not in ("mps", "cuda"):
        raise ValueError("fp16 predictor inference requires an MPS or CUDA device")
    return device_type


def predictor_autocast(device, precision="fp32"):
    """Scope predictor operations; FP32 explicitly disables enclosing autocast.

    Callers retain FP32 parameters and cached observation/goal features. This
    context changes eligible operation dtypes, never stored model parameters.
    """
    device_type = validate_predictor_precision(device, precision)
    if precision == "fp32":
        return torch.autocast(device_type=device_type, enabled=False)
    return torch.autocast(device_type=device_type, dtype=torch.float16, enabled=True)
