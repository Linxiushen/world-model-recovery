"""Check SDPA numerical/gradient compatibility and optionally benchmark a device."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from .adapter import DinoWM
from .attention import enable_sdpa
from wm_recovery.adaptation import attach_lora, trainable_parameters


def gradient_probe():
    torch.manual_seed(91)
    wm = DinoWM(device="cpu", attention_backend="upstream")
    wm.model.requires_grad_(False)
    attach_lora(wm.model.predictor, rank=2)
    wm.model.eval()
    x = torch.randn(1, 3, 196, 404, requires_grad=True)
    target = torch.randn_like(x)
    original = wm.model.predict(x)
    (original * target).mean().backward()
    original_gradient = x.grad.clone()
    parameter_gradients = [p.grad.clone() for p in trainable_parameters(wm.model.predictor)]
    wm.model.zero_grad(set_to_none=True)
    x.grad = None
    enable_sdpa(wm.model.predictor)
    optimized = wm.model.predict(x)
    (optimized * target).mean().backward()
    torch.testing.assert_close(original, optimized, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(x.grad, original_gradient, atol=1e-7, rtol=1e-3)
    gradient_difference = 0.0
    for parameter, expected in zip(trainable_parameters(wm.model.predictor), parameter_gradients):
        torch.testing.assert_close(parameter.grad, expected, atol=1e-7, rtol=1e-3)
        gradient_difference = max(gradient_difference, float((parameter.grad - expected).abs().max()))
    with torch.no_grad():
        changed = x.detach().clone()
        changed[:, 1:] += 100
        causal_difference = float((wm.model.predict(changed)[:, 0] - optimized[:, 0]).abs().max())
    if causal_difference != 0:
        raise AssertionError("future frames influence an earlier block-causal prediction")
    wm.model.zero_grad(set_to_none=True)
    wm.model.predictor.train()
    (wm.model.predict(x.detach()) * target).mean().backward()
    if not all(torch.isfinite(p.grad).all() for p in trainable_parameters(wm.model.predictor)):
        raise AssertionError("nonfinite gradient with training dropout")
    return {"lora_rank": 2, "lora_output_max_abs": float((original - optimized).abs().max().detach()),
            "input_gradient_max_abs": float((x.grad - original_gradient).abs().max()),
            "lora_gradient_max_abs": gradient_difference,
            "future_frame_influence_on_first_frame_max_abs": causal_difference,
            "training_with_nonzero_dropout_gradients_finite": True,
            "training_dropout_note": "same dropout probability and train/eval semantics; random masks need not match the unfused implementation"}


def throughput_probe(device):
    torch.manual_seed(19)
    wm = DinoWM(device=device, attention_backend="upstream")
    x = torch.randn(8, 3, 196, 404, device=device)

    def synchronize():
        if device == "mps":
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()

    def timed():
        times = []
        with torch.inference_mode():
            for index in range(7):
                synchronize()
                started = perf_counter()
                output = wm.model.predict(x)
                synchronize()
                if index >= 2:
                    times.append(perf_counter() - started)
        return output.clone(), times

    original, baseline = timed()
    layers = enable_sdpa(wm.model.predictor)
    optimized, accelerated = timed()
    torch.testing.assert_close(original, optimized, atol=3e-5, rtol=3e-4)
    return {"device": device, "batch": 8, "history": 3, "tokens_per_frame": 196,
            "changed_layers": layers, "max_abs": float((original - optimized).abs().max().cpu()),
            "baseline_seconds": baseline, "sdpa_seconds": accelerated,
            "baseline_median": median(baseline), "sdpa_median": median(accelerated),
            "speedup": median(baseline) / median(accelerated),
            "model": wm.metadata, "note": "single predictor-call microbenchmark, not end-to-end control speedup"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    gradients = gradient_probe()
    gc.collect()
    report = {"torch": str(torch.__version__), "gradient_probe": gradients,
              "throughput_probe": throughput_probe(args.device)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
