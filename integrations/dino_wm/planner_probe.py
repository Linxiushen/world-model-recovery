"""Compare CEM execution grouping on development seed 300, never final tasks.

This is a real planner benchmark, not a simulator episode. Each measured trial
uses the same cached observations, goal, fresh planner and RNG seed. Candidate
banks are audited so a numerical ranking change cannot be mistaken for a pure
batching speedup. No benchmark runs until main() is explicitly invoked.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import threading
from time import perf_counter

import numpy as np
import torch

from .adapter import DinoWM
from wm_recovery.adaptation import load_adapter, merge_lora_for_inference
from wm_recovery.planning import LatentCEM, synchronize
from wm_recovery.precision import validate_predictor_precision
from scripts.cache_latents import require_same_model


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape, value.dtype.str)).encode() + value.tobytes()).hexdigest()


def read_development_inputs(directory):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("split") != "development" or manifest.get("complete") is not True:
        raise ValueError("only a complete development task manifest is allowed")
    entries = [item for item in manifest["tasks"] if item.get("seed") == 300]
    if len(entries) != 1 or entries[0].get("status") != "verified":
        raise ValueError("exactly one verified development task 300 is required")
    entry = entries[0]
    path = directory / entry["file"]
    if path.resolve().parent != directory.resolve() or sha256(path) != entry["sha256"]:
        raise ValueError("task file path/hash mismatch")
    with np.load(path, allow_pickle=False) as data:
        if str(data["split"].item()) != "development" or int(data["reset_seed"]) != 300:
            raise ValueError("task payload must be development seed 300")
        # Do not load hidden state, reference actions or any final-test files.
        inputs = {key: data[key].copy() for key in (
            "history_rgb", "history_proprio", "history_actions", "goal_rgb", "goal_proprio",
        )}
    return inputs, {"split": "development", "seed": 300,
                    "task_sha256": entry["sha256"], "manifest_sha256": sha256(manifest_path)}


class AuditedCEM(LatentCEM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = []

    def score_candidates(self, observed_latents, past_actions, candidates, goal_latents):
        scores, forecasts, calls = super().score_candidates(
            observed_latents, past_actions, candidates, goal_latents)
        self.trace.append({"actions": candidates.copy(), "scores": scores.copy()})
        return scores, forecasts, calls


class MPSMemorySampler:
    """PyTorch exposes current MPS memory, not an exact peak/reset-peak API."""
    def __init__(self, device, interval_s=.005):
        self.enabled = str(device).startswith("mps")
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.thread = None
        self.samples = 0
        self.allocated_peak = self.driver_peak = 0
        self.allocated_start = self.driver_start = None
        self.error = None

    def sample(self):
        allocated = int(torch.mps.current_allocated_memory())
        driver = int(torch.mps.driver_allocated_memory())
        if self.samples == 0:
            self.allocated_start, self.driver_start = allocated, driver
        self.allocated_peak = max(self.allocated_peak, allocated)
        self.driver_peak = max(self.driver_peak, driver)
        self.samples += 1

    def loop(self):
        while not self.stop_event.wait(self.interval_s):
            try:
                self.sample()
            except Exception as error:
                self.error = str(error)
                return

    def start(self):
        if self.enabled:
            self.sample()
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def finish(self):
        if not self.enabled:
            return None
        self.stop_event.set()
        self.thread.join()
        self.sample()
        return {"sampled_peak_allocated_bytes": self.allocated_peak,
                "sampled_peak_driver_bytes": self.driver_peak,
                "allocated_at_start_bytes": self.allocated_start,
                "driver_at_start_bytes": self.driver_start,
                "sample_count": self.samples, "sampling_interval_s": self.interval_s,
                "sampler_error": self.error,
                "measurement": "sampled per-process maxima, a lower bound on instantaneous peak; driver includes allocator caches and MPSGraph memory"}


def compare_trial(current, reference, *, atol=5e-5, rtol=3e-4):
    if len(current["trace"]) != len(reference["trace"]):
        raise ValueError("CEM iteration count changed")
    bank_diff = score_diff = 0.
    banks_equal = scores_close = True
    for actual, expected in zip(current["trace"], reference["trace"]):
        banks_equal &= np.array_equal(actual["actions"], expected["actions"])
        bank_diff = max(bank_diff, float(np.max(np.abs(actual["actions"] - expected["actions"]))))
        score_diff = max(score_diff, float(np.max(np.abs(actual["scores"] - expected["scores"]))))
        scores_close &= np.allclose(actual["scores"], expected["scores"], atol=atol, rtol=rtol)
    forecast_diff = max(float(np.max(np.abs(current["predicted"][key] - reference["predicted"][key])))
                        for key in current["predicted"])
    forecasts_close = all(np.allclose(current["predicted"][key], reference["predicted"][key], atol=atol, rtol=rtol)
                          for key in current["predicted"])
    action_diff = float(np.max(np.abs(current["actions"] - reference["actions"])))
    actions_equal = np.array_equal(current["actions"], reference["actions"])
    return {"candidate_banks_exactly_equal": bool(banks_equal),
            "candidate_actions_max_abs_diff": bank_diff,
            "candidate_scores_max_abs_diff": score_diff,
            "selected_actions_exactly_equal": bool(actions_equal),
            "selected_actions_max_abs_diff": action_diff,
            "selected_forecast_max_abs_diff": forecast_diff,
            "selected_goal_cost_abs_diff": abs(current["goal_cost"] - reference["goal_cost"]),
            "atol": atol, "rtol": rtol,
            "grouping_only_confirmed": bool(banks_equal and actions_equal and scores_close and forecasts_close)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/tasks-development"))
    parser.add_argument("--adapter", type=Path, help="optional trained adapter; merged in memory before measurement")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--precisions", nargs="+", choices=("fp32", "fp16"), default=["fp32"],
                        help="optional fp16 autocast for planner prediction/cost; encoder and goal remain fp32")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=1, help="fresh warmup plans per measured trial")
    parser.add_argument("--horizon", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--elites", type=int, default=5)
    parser.add_argument("--rng-seed", type=int, default=1237)
    parser.add_argument("--proprio-weight", type=float, default=.2)
    parser.add_argument("--goal-patch-weight", type=float, default=0.)
    parser.add_argument("--goal-patch-count", type=int, default=32)
    parser.add_argument("--attention-backend", choices=("upstream", "sdpa"), default="sdpa")
    args = parser.parse_args()
    if (args.repeats < 1 or args.warmups < 0 or args.rng_seed < 0 or
            not args.batch_sizes or len(set(args.batch_sizes)) != len(args.batch_sizes) or
            any(batch not in (1, 2, 4, 8) for batch in args.batch_sizes)):
        parser.error("use unique batch sizes from 1,2,4,8, positive repeats and nonnegative warmups/RNG seed")
    if args.precisions[0] != "fp32" or len(set(args.precisions)) != len(args.precisions):
        parser.error("precision list must begin with fp32 and contain no duplicates")
    for precision in args.precisions:
        validate_predictor_precision(args.device, precision)
    if min(args.horizon, args.candidates, args.iterations, args.elites, args.goal_patch_count) < 1 or args.elites > args.candidates:
        parser.error("invalid CEM budget")
    if not np.isfinite(args.proprio_weight) or args.proprio_weight < 0 or not 0 <= args.goal_patch_weight <= 1:
        parser.error("invalid cost weights")
    if args.out.exists():
        raise FileExistsError(args.out)
    inputs, task_identity = read_development_inputs(args.tasks)
    args.out.mkdir(parents=True, exist_ok=False)
    wm = DinoWM(device=args.device, attention_backend=args.attention_backend)
    adapter_hash = None
    merged = []
    if args.adapter:
        adapter_hash = sha256(args.adapter)
        metadata = load_adapter(wm.model.predictor, args.adapter, wm.metadata["checkpoint_sha256"])
        require_same_model(metadata.get("base_identity", {}), wm.metadata)
        if 300 in set(metadata["train_seeds"]) | set(metadata["validation_seeds"]):
            raise ValueError("development observation overlaps adaptation data")
        merged = merge_lora_for_inference(wm.model.predictor)
    wm.model.eval()
    with torch.autocast(device_type=wm.device.type, enabled=False):
        latent = wm.encode_obs(inputs["history_rgb"][None], inputs["history_proprio"][None])
        goal = wm.encode_obs(inputs["goal_rgb"], inputs["goal_proprio"])
    if any(value.dtype != torch.float32 for group in (latent, goal) for value in group.values()):
        raise ValueError("observation and goal features must remain float32")
    synchronize(wm.device)
    config = {"horizon": args.horizon, "candidates": args.candidates,
              "iterations": args.iterations, "elites": args.elites, "seed": args.rng_seed,
              "action_limit": .45, "proprio_weight": args.proprio_weight,
              "goal_patch_weight": args.goal_patch_weight, "goal_patch_count": args.goal_patch_count}
    root = Path(__file__).resolve().parents[2]
    sources = ("wm_recovery/planning.py", "wm_recovery/adaptation.py", "wm_recovery/precision.py",
               "integrations/dino_wm/adapter.py", "integrations/dino_wm/attention.py",
               "integrations/dino_wm/planner_probe.py")
    report = {"schema": "development_planner_batch_probe_v1", "complete": False,
              "task": task_identity, "model": wm.metadata, "adapter_sha256": adapter_hash,
              "adapter_merged_for_inference": bool(merged), "merged_lora_layers": merged,
              "planner_config_except_batch_size": config,
              "input_array_sha256": {key: array_sha256(value) for key, value in inputs.items()},
              "source_files_sha256": {name: sha256(root / name) for name in sources},
              "batch_sizes": args.batch_sizes, "precisions": args.precisions, "repeats": args.repeats,
              "precision_scope": "explicit predictor_precision scopes autocast to planner prediction/cost; shared observation and goal features are cached once in fp32; training remains fp32",
              "warmup_plans_per_trial": args.warmups, "runs": [],
              "timing_scope": "full CEM plan on cached initial observation/goal latents; encoding, model loading, warmups and output serialization excluded",
              "ordering": "precision then batch in requested order in even repetitions, full reverse in odd repetitions",
              "limitation": "one fixed initial development state; repeatable candidate equality does not establish identical batching decisions across every closed-loop state"}
    reference = None
    precision_references = {}
    report["precision_reference_trials"] = {}
    banks_to_save = {}

    def write_report():
        (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def fresh_planner(batch, precision):
        return AuditedCEM(wm, batch_size=batch, predictor_precision=precision, **config)

    def run_plan(planner):
        return planner.plan(latent, inputs["history_actions"], goal,
                            inputs["history_proprio"][-1], inputs["goal_proprio"])

    write_report()
    cases = [(precision, batch) for precision in args.precisions for batch in args.batch_sizes]
    for repeat in range(args.repeats):
        order = cases if repeat % 2 == 0 else list(reversed(cases))
        for precision, batch in order:
            gc.collect()
            if wm.device.type == "mps":
                torch.mps.empty_cache()
            for _ in range(args.warmups):
                warm_planner = fresh_planner(batch, precision)
                warm_plan = run_plan(warm_planner)
                del warm_plan, warm_planner
            synchronize(wm.device)
            planner = fresh_planner(batch, precision)
            memory = MPSMemorySampler(wm.device)
            memory.start()
            try:
                started = perf_counter()
                plan = run_plan(planner)
                synchronize(wm.device)
                outer_seconds = perf_counter() - started
            finally:
                memory_report = memory.finish()
            evidence = {"trace": planner.trace, "actions": plan.actions.copy(),
                        "goal_cost": plan.predicted_cost,
                        "predicted": {key: value.detach().cpu().numpy() for key, value in plan.predicted.items()}}
            if not all(np.isfinite(value).all() for value in evidence["predicted"].values()):
                raise FloatingPointError("nonfinite forecast in batch probe")
            if reference is None:
                reference = evidence
                report["fp32_reference_trial"] = {"repeat": repeat, "batch_size": batch, "precision": precision}
            if precision not in precision_references:
                precision_references[precision] = evidence
                report["precision_reference_trials"][precision] = {"repeat": repeat, "batch_size": batch}
            comparison = compare_trial(evidence, precision_references[precision])
            comparison_fp32 = compare_trial(evidence, reference)
            row = {"repeat": repeat, "batch_size": batch, "precision": precision, "plan_seconds": plan.elapsed_s,
                   "outer_plan_seconds": outer_seconds, "selected_goal_cost": plan.predicted_cost,
                   "selected_actions": plan.actions.tolist(), "model_rollouts": plan.model_rollouts,
                   "model_calls": plan.model_calls, "mps_memory": memory_report,
                   "comparison_to_precision_reference": comparison,
                   "comparison_to_fp32_reference": comparison_fp32,
                   "iterations": [{"candidate_bank_sha256": array_sha256(trace["actions"]),
                                   "scores": trace["scores"].tolist(),
                                   "winner": int(trace["scores"].argmin()),
                                   "elites": np.argsort(trace["scores"])[:args.elites].tolist()}
                                  for trace in planner.trace]}
            for iteration, trace in enumerate(planner.trace):
                banks_to_save[f"{precision}_r{repeat}_b{batch}_i{iteration}_actions"] = trace["actions"]
                banks_to_save[f"{precision}_r{repeat}_b{batch}_i{iteration}_scores"] = trace["scores"]
            report["runs"].append(row)
            write_report()
            print(json.dumps({key: row[key] for key in ("repeat", "batch_size", "precision", "plan_seconds",
                              "selected_goal_cost", "comparison_to_precision_reference", "comparison_to_fp32_reference", "mps_memory")}), flush=True)
            del plan, planner, evidence
    summary = []
    for precision, batch in cases:
        rows = [row for row in report["runs"] if row["batch_size"] == batch and row["precision"] == precision]
        summary.append({"batch_size": batch, "precision": precision,
                        "median_plan_seconds": median(row["plan_seconds"] for row in rows),
                        "grouping_only_confirmed_all_repeats": all(row["comparison_to_precision_reference"]["grouping_only_confirmed"] for row in rows),
                        "fp32_reference_actions_unchanged_all_repeats": all(row["comparison_to_fp32_reference"]["selected_actions_exactly_equal"] for row in rows),
                        "fp32_reference_numerically_equivalent_all_repeats": all(row["comparison_to_fp32_reference"]["grouping_only_confirmed"] for row in rows),
                        "fp32_reference_forecast_max_abs_diff": max(row["comparison_to_fp32_reference"]["selected_forecast_max_abs_diff"] for row in rows),
                        "max_sampled_mps_driver_bytes": max((row["mps_memory"]["sampled_peak_driver_bytes"]
                                                            for row in rows if row["mps_memory"]), default=None)})
    eligible = [row for row in summary if row["grouping_only_confirmed_all_repeats"]]
    report["summary"] = summary
    report["source_files_unchanged_during_probe"] = all(
        sha256(root / name) == report["source_files_sha256"][name] for name in sources)
    report["fastest_grouping_equivalent_configuration_on_this_probe"] = min(eligible, key=lambda row: row["median_plan_seconds"]) if eligible else None
    strict = [row for row in eligible if row["fp32_reference_numerically_equivalent_all_repeats"]]
    report["fastest_fp32_equivalent_configuration_on_this_probe"] = min(strict, key=lambda row: row["median_plan_seconds"]) if strict else None
    report["precision_adoption"] = "not applied; fp16 requires separate quality assessment even if this single-state action is unchanged"
    report["complete"] = len(report["runs"]) == len(cases) * args.repeats
    np.savez_compressed(args.out / "candidate_banks.npz", **banks_to_save)
    report["candidate_banks_sha256"] = sha256(args.out / "candidate_banks.npz")
    write_report()
    print(json.dumps({"summary": summary,
                      "fastest_fp32_equivalent_configuration_on_this_probe": report["fastest_fp32_equivalent_configuration_on_this_probe"]}), flush=True)


if __name__ == "__main__":
    main()
