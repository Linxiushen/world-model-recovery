"""Audit evaluate_control runs and report paired outcomes without model execution.

Runs may be shards of one policy/seed grid. Compare the declared per-planning-call
budget and maximum episode horizon; successful early stopping need not consume
the same total inference as a failed episode. This script uses only the stdlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from math import ceil, isfinite, pi
from pathlib import Path
from statistics import mean, median

from wm_recovery.analysis import _episode_summary, _validate_episode, paired_bootstrap_success, summarize_episodes
from wm_recovery.provenance import checked_model_identity, resolve_freeze_path, validate_adapter_inference, validate_freeze


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLANNING_FIELDS = ("horizon", "planning_horizon", "candidates", "iterations", "batch_size", "proprio_weight",
                   "goal_patch_weight", "goal_patch_count", "predictor_precision")
EVENT_FIELDS = ("disturbance_step", "shift_pixels", "camera_pixels")
BASE_FIELDS = ("checkpoint_sha256", "encoder_sha256", "source_revision", "dino_revision", "source_files_sha256",
               "attention_backend", "attention_implementation_sha256")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_seeds(text: str) -> list[int]:
    result = []
    for part in text.split(","):
        if ":" in part:
            start, stop = map(int, part.split(":"))
            result.extend(range(start, stop))
        else:
            result.append(int(part))
    if not result or len(result) != len(set(result)) or min(result) < 0:
        raise ValueError("seeds must be unique nonnegative integers")
    return sorted(result)


def _resolve_tasks(value, run: Path) -> Path:
    path = Path(value)
    candidates = [path] if path.is_absolute() else [PROJECT_ROOT / path, Path.cwd() / path, run / path]
    for candidate in candidates:
        if (candidate / "manifest.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"task manifest not found for {value!r}")


def _failure_analysis(rows):
    failures = [row for row in rows if not row["success"]]
    criteria = Counter()
    for row in failures:
        position, angle = row.get("final_position_error"), row.get("final_angle_error")
        if position is None or angle is None:
            criteria["unrecorded_goal_errors"] += 1
        elif position >= 20 and angle >= pi / 9:
            criteria["position_and_rotation_tolerance_missed"] += 1
        elif position >= 20:
            criteria["position_tolerance_missed"] += 1
        elif angle >= pi / 9:
            criteria["rotation_tolerance_missed"] += 1
        else:
            criteria["failure_within_recorded_goal_tolerances"] += 1
    error_groups = {}
    for label, subset in (("success", [r for r in rows if r["success"]]), ("failure", failures)):
        # Each episode contributes one mean; unequal trajectory lengths are not
        # treated as independent observations or as implicit episode weighting.
        values = [mean(row["prediction_errors"]) for row in subset if row.get("prediction_errors")]
        error_groups[label] = {"episodes_with_residuals": len(values),
                               "episode_mean_residual_mean": mean(values) if values else None,
                               "episode_mean_residual_median": median(values) if values else None}
    return {
        "failed_seeds": sorted(row["seed"] for row in failures),
        "failure_criteria": dict(criteria),
        "failed_with_observed_disturbance": sum(row.get("observed_disturbance") is True for row in failures),
        "failed_without_observed_disturbance": sum(row.get("observed_disturbance") is False for row in failures),
        "prediction_residuals": error_groups,
        "scope": "descriptive evaluator diagnostics, not inferred causes; position includes pusher and block",
    }


def _disturbance_intensity(rows):
    """Report assigned physical shifts without silently dropping weak events."""
    assigned = [row for row in rows if row["condition"] == "block_shift"]
    values = [row["actual_shift_pixels"] for row in assigned
              if isinstance(row.get("actual_shift_pixels"), (int, float))
              and not isinstance(row["actual_shift_pixels"], bool)
              and isfinite(row["actual_shift_pixels"]) and row["actual_shift_pixels"] >= 0]
    effective = sum(value >= 30.0 for value in values)
    return {
        "condition": "block_shift", "assigned_episodes": len(assigned), "recorded_episodes": len(values),
        "actual_shift_unknown": len(assigned) - len(values),
        "actual_shift_pixels": {"min": min(values) if values else None,
                                 "median": median(values) if values else None,
                                 "max": max(values) if values else None},
        "effective_threshold_pixels": 30.0, "effective_count": effective,
        "weak_recorded_count": len(values) - effective,
        "effective_count_denominator": "all assigned block_shift episodes; unknown intensity remains unknown",
        "scope": "descriptive physical shift intensity; all assigned seeds remain in success statistics; camera pixels are excluded",
    }


def _verify_recorded_freeze(config, manifest, policy, root=PROJECT_ROOT):
    """Audit recorded execution identity; do not require today's source checkout."""
    binding = manifest.get("freeze_manifest", {})
    payload = resolve_freeze_path(binding, root).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != binding.get("sha256") or config.get("freeze_sha256") != digest:
        raise ValueError("run/task freeze binding differs from saved freeze")
    frozen = validate_freeze(json.loads(payload))
    if manifest["seeds"] != frozen["final_seeds"] or policy not in frozen["policies"]:
        raise ValueError("recorded panel/policy differs from freeze")
    source = {name: value for name, value in frozen["source_hashes"].items()
              if name.endswith(".py") and not name.startswith(".cache/")}
    if config.get("source_hashes") != source:
        raise ValueError("recorded evaluator source differs from freeze")
    args = config["args"]
    keys = ["horizon", "conditions", "disturbance_step", "shift_pixels", "camera_pixels"]
    keys += ["gain"] if policy == "pusher_servo" else ["planning_horizon", "candidates", "iterations", "batch_size",
                                                      "proprio_weight", "goal_patch_weight", "goal_patch_count", "predictor_precision"]
    if any(args.get(key) != frozen["evaluation"][key] for key in keys):
        raise ValueError("recorded evaluation options differ from freeze")
    if policy != "pusher_servo":
        base = config.get("base", {})
        if checked_model_identity(base) != frozen["base_identity"]:
            raise ValueError("recorded base model differs from freeze")
        if base.get("source_files_sha256") != frozen["upstream_source_hashes"] or any(
            base.get(key) != frozen[key] for key in ("attention_backend", "attention_implementation_sha256")
        ):
            raise ValueError("recorded model execution implementation differs from freeze")
    if policy in {"adapted_mpc", "residual_mpc"}:
        item = frozen["adapters"][str(args.get("model_seed"))]
        if config.get("adapter_sha256") != item["adapter_sha256"] or config.get("adaptation") != item["metadata"]:
            raise ValueError("recorded adapter differs from freeze")
        expected_calibration = item["calibration_sha256"] if policy == "residual_mpc" else None
        expected_threshold = item["calibration_identity"]["visual_residual_threshold"] if policy == "residual_mpc" else None
        if config.get("calibration_sha256") != expected_calibration or config.get("threshold") != expected_threshold:
            raise ValueError("recorded alarm calibration differs from freeze")
    elif config.get("adapter_sha256") or config.get("calibration_sha256") or config.get("threshold") is not None:
        raise ValueError("recorded baseline contains adaptation or alarm artifacts")


def audit_run(directory: str | Path, *, reference_baselines=(), task_directory=None) -> dict:
    """Read a complete recorded run and verify its declared seed/condition grid."""
    root = Path(directory).resolve()
    diagnostics = []

    def issue(message, **extra):
        diagnostics.append({"run": str(root), "issue": message, **extra})

    config = json.loads((root / "config.json").read_text())
    args, base = config.get("args", {}), config.get("base", {})
    policy = args.get("policy", config.get("policy"))
    reference_only = policy in reference_baselines
    if config.get("complete") is not True:
        issue("config is not marked complete")
    rows = []
    for number, line in enumerate((root / "episodes.jsonl").read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                issue("invalid JSON episode", line=number)
    tasks = Path(task_directory).resolve() if task_directory is not None else _resolve_tasks(args["tasks"], root)
    manifest_path = tasks / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = _hash(manifest_path)
    if manifest_hash != config.get("task_manifest_sha256"):
        issue("live task manifest hash differs from recorded run")
    if manifest.get("complete") is not True or manifest.get("failed_seeds"):
        issue("task manifest is incomplete or contains failed seeds")
    if manifest.get("split") == "final_test":
        try:
            _verify_recorded_freeze(config, manifest, policy)
        except (OSError, ValueError, KeyError, TypeError) as error:
            issue(f"final freeze audit failed: {error}")
    selected = _parse_seeds(args["seeds"]) if args.get("seeds") else list(manifest["seeds"])
    if not set(selected) <= set(manifest["seeds"]):
        issue("configured seeds outside task manifest")
    task_entries = {task["seed"]: task for task in manifest.get("tasks", [])}
    for seed in selected:
        entry = task_entries.get(seed)
        if entry is None or entry.get("status") != "verified":
            issue("selected task lacks verified manifest entry", seed=seed)
            continue
        path = tasks / entry["file"]
        if not path.is_file() or _hash(path) != entry.get("sha256"):
            issue("task file missing or hash mismatch", seed=seed)
    conditions = args.get("conditions", [])
    if not conditions or len(conditions) != len(set(conditions)):
        issue("configured conditions are empty or duplicated")
    expected_count = len(selected) * len(conditions)
    declared_count = config.get("episodes_expected", expected_count if reference_only else None)
    if declared_count != expected_count or len(rows) != expected_count:
        issue("episode count differs from configured grid", expected=expected_count, observed=len(rows))
    adaptation = config.get("adaptation")
    is_pretrained = adaptation is None and not args.get("adapter")
    model_seed = None if is_pretrained else (adaptation or {}).get("model_seed")
    if not is_pretrained and (not isinstance(model_seed, int) or model_seed != args.get("model_seed")):
        issue("adaptation model seed is missing or inconsistent")
    if adaptation:
        fitted = set(adaptation.get("train_seeds", [])) | set(adaptation.get("validation_seeds", []))
        if fitted & set(selected):
            issue("evaluation seeds overlap recorded adaptation data", seeds=sorted(fitted & set(selected)))
        if manifest["split"] == "final_test" or config.get("adapter_merged_for_inference") is True:
            try:
                validate_adapter_inference(adaptation, config.get("adapter_merged_for_inference"),
                                           config.get("merged_lora_layers"))
            except ValueError as error:
                issue(str(error))
    budget = {field: args.get(field) for field in PLANNING_FIELDS}
    # Earlier development runs used the uniform visual loss before this ablation.
    budget["goal_patch_weight"] = args.get("goal_patch_weight", 0.)
    budget["goal_patch_count"] = args.get("goal_patch_count", 32)
    budget["predictor_precision"] = args.get("predictor_precision", "fp32")
    budget.update(frameskip=base.get("frameskip"), num_hist=base.get("num_hist"))
    positive_ints = ("horizon", "planning_horizon", "candidates", "iterations", "batch_size", "frameskip", "num_hist", "goal_patch_count")
    valid_budget = all(isinstance(budget[field], int) and not isinstance(budget[field], bool)
                       and budget[field] > 0 for field in positive_ints)
    valid_budget = valid_budget and isinstance(budget["goal_patch_weight"], (int, float)) and not isinstance(
        budget["goal_patch_weight"], bool) and isfinite(budget["goal_patch_weight"]) and 0 <= budget["goal_patch_weight"] <= 1
    valid_budget = valid_budget and budget["predictor_precision"] in {"fp32", "fp16"}
    if reference_only:
        budget = {"horizon": args.get("horizon"), "matched_compute": False}
        if not isinstance(budget["horizon"], int) or isinstance(budget["horizon"], bool) or budget["horizon"] < 1:
            issue("missing or invalid reference episode horizon")
        valid_budget = False
    elif not valid_budget:
        issue("missing or invalid planning budget")
    else:
        budget["rollouts_per_planning_call"] = budget["candidates"] * budget["iterations"]
        budget["model_calls_per_planning_call"] = (budget["iterations"] * budget["planning_horizon"]
                                                  * ceil(budget["candidates"] / budget["batch_size"]))
    grid = Counter()
    canonical = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            issue("episode is not a mapping", row=index)
            continue
        problem = _validate_episode(row)
        if problem:
            issue(problem, row=index)
            continue
        if row["policy"] != policy or row["model_seed"] != args.get("model_seed"):
            issue("episode policy/model seed differs from run configuration", row=index)
        if row["split"] != manifest["split"] or row["success_metric"] != manifest["success_metric"]:
            issue("episode split/criterion differs from task manifest", row=index)
        if row["seed"] not in selected or row["condition"] not in conditions:
            issue("episode outside configured seed/condition grid", row=index)
        grid[(row["seed"], row["condition"])] += 1
        if valid_budget:
            calls = row.get("planning_calls")
            if calls != ceil(row["steps"] / budget["frameskip"]) or row["steps"] > budget["horizon"]:
                issue("executed steps/planning calls violate declared control cadence or horizon", row=index)
            for field, per_call in (("model_rollouts", "rollouts_per_planning_call"),
                                    ("model_calls", "model_calls_per_planning_call")):
                if calls is None or row.get(field) != calls * budget[per_call]:
                    issue(f"{field} differs from per-call budget times executed planning calls", row=index)
        if reference_only:
            if row["steps"] > args["horizon"]:
                issue("reference episode exceeds maximum horizon", row=index)
            for field in ("planning_calls", "model_calls", "model_rollouts", "rejections"):
                if row.get(field) != 0:
                    issue(f"no-model reference must report zero {field}", row=index)
        for field in ("final_position_error", "final_angle_error"):
            value = row.get(field)
            if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                issue(f"invalid {field}", row=index)
        if all(isinstance(row.get(field), (int, float)) and not isinstance(row.get(field), bool)
               and isfinite(row[field]) for field in ("final_position_error", "final_angle_error")):
            endpoint_success = row["final_position_error"] < 20 and row["final_angle_error"] < pi / 9
            if row["success"] != endpoint_success:
                issue("success label differs from recorded pose-goal tolerances", row=index)
        canonical.append(dict(row, model_seed=model_seed))
    for seed in selected:
        for condition in conditions:
            if grid[(seed, condition)] != 1:
                issue("missing or duplicate configured episode", seed=seed, condition=condition,
                      count=grid[(seed, condition)])
    return {
        "directory": str(root), "config_sha256": _hash(root / "config.json"),
        "episodes_sha256": _hash(root / "episodes.jsonl"), "config": config,
        "manifest": manifest, "task_manifest_sha256": manifest_hash,
        "selected_seeds": selected, "conditions": conditions, "policy": policy,
        "reference_only": reference_only,
        "adapter_sha256": config.get("adapter_sha256"), "calibration_sha256": config.get("calibration_sha256"),
        "freeze_sha256": config.get("freeze_sha256"),
        "predictor_precision": None if reference_only else args.get("predictor_precision", "fp32"),
        "base_identity": {key: base.get(key) for key in ("checkpoint_sha256", "encoder_sha256", "source_revision", "dino_revision",
                                                        "frameskip", "num_hist", "image_size", "attention_backend", "attention_implementation_sha256")},
        "model_seed": model_seed, "pretrained_cli_seed_normalized": is_pretrained and args.get("model_seed") is not None,
        "budget": budget, "rows": canonical, "diagnostics": diagnostics,
    }


def summarize_runs(
    directories, *, baseline: str, candidates=None, expected_seeds=None,
    expected_model_seeds=None,
    reference_baseline=None,
    task_directory=None,
    bootstrap_samples: int = 10000, bootstrap_seed: int = 0,
) -> dict:
    reference_names = ([reference_baseline] if isinstance(reference_baseline, str)
                       else list(reference_baseline or []))
    if baseline in reference_names:
        raise ValueError("primary baseline cannot also be an unmatched-compute reference")
    runs, diagnostics = [], []
    for directory in directories:
        try:
            run = audit_run(directory, reference_baselines=reference_names, task_directory=task_directory)
            runs.append(run)
            diagnostics.extend(run["diagnostics"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            diagnostics.append({"run": str(directory), "issue": f"cannot audit run: {error}"})
    if not runs:
        return {"complete": False, "diagnostics": diagnostics, "comparisons": {}}
    reference = next((run for run in runs if run["policy"] == baseline),
                     next((run for run in runs if not run["reference_only"]), runs[0]))
    manifest = reference["manifest"]
    seeds = sorted(expected_seeds) if expected_seeds is not None else sorted(manifest["seeds"])
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= set(manifest["seeds"]):
        raise ValueError("expected seeds must be a nonempty unique subset of the task manifest")
    if expected_model_seeds is not None:
        expected_model_seeds = list(expected_model_seeds)
        if (not expected_model_seeds or len(expected_model_seeds) != len(set(expected_model_seeds))
                or not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in expected_model_seeds)):
            raise ValueError("expected model seeds must be unique nonnegative integers")
    conditions = sorted(set(condition for run in runs for condition in run["conditions"]))
    baseline_runs = [run for run in runs if run["policy"] == baseline]
    if not baseline_runs:
        diagnostics.append({"issue": "baseline policy has no run", "policy": baseline})
    candidates = list(candidates) if candidates else sorted({run["policy"] for run in runs if not run["reference_only"]} - {baseline})
    if not candidates or baseline in candidates or len(candidates) != len(set(candidates)):
        raise ValueError("at least one distinct unique candidate policy is required")
    if set(candidates) & set(reference_names):
        raise ValueError("reference baselines are descriptive and cannot be matched-compute candidates")
    for run in runs:
        if run["task_manifest_sha256"] != reference["task_manifest_sha256"]:
            diagnostics.append({"run": run["directory"], "issue": "task manifests differ between compared runs"})
        if not run["reference_only"] and run["budget"] != reference["budget"]:
            diagnostics.append({"run": run["directory"], "issue": "per-call planning budget or maximum episode horizon differs"})
        if run["reference_only"] and run["budget"]["horizon"] != reference["budget"]["horizon"]:
            diagnostics.append({"run": run["directory"], "issue": "reference and main episode horizons differ"})
        for field in EVENT_FIELDS:
            if run["config"]["args"].get(field) != reference["config"]["args"].get(field):
                diagnostics.append({"run": run["directory"], "issue": f"assigned disturbance configuration differs: {field}"})
        for field in (() if run["reference_only"] else BASE_FIELDS):
            if run["config"].get("base", {}).get(field) != reference["config"].get("base", {}).get(field):
                diagnostics.append({"run": run["directory"], "issue": f"base-model/environment provenance differs: {field}"})
    indexed = defaultdict(list)
    for run in runs:
        for row in run["rows"]:
            indexed[(run["policy"], run["model_seed"])].append(row)
    comparisons = {}
    baseline_seeds = {run["model_seed"] for run in baseline_runs}
    for candidate in candidates:
        present_seeds = {run["model_seed"] for run in runs if run["policy"] == candidate}
        declared = expected_model_seeds if present_seeds != {None} else None
        if declared is None and manifest["split"] == "final_test" and any(seed is not None for seed in present_seeds):
            declared = [0, 1, 2]
        candidate_seeds = sorted(set(declared) if declared is not None else present_seeds,
                                 key=lambda seed: -1 if seed is None else seed)
        if not candidate_seeds:
            diagnostics.append({"issue": "candidate policy has no run", "policy": candidate})
        replicates, deltas = {}, defaultdict(list)
        for training_seed in candidate_seeds:
            if training_seed not in present_seeds:
                diagnostics.append({"issue": "missing declared candidate training seed", "policy": candidate,
                                    "model_seed": training_seed})
            source_seed = training_seed if training_seed in baseline_seeds else None
            if source_seed not in baseline_seeds:
                diagnostics.append({"issue": "no matching or pretrained baseline for candidate replicate",
                                    "policy": candidate, "model_seed": training_seed})
            base_rows = [row for row in indexed[(baseline, source_seed)] if row["seed"] in seeds]
            new_rows = [row for row in indexed[(candidate, training_seed)] if row["seed"] in seeds]
            rows = [dict(row, model_seed=training_seed) for row in base_rows] + list(new_rows)
            score = summarize_episodes(
                rows, baseline=baseline, candidate=candidate, expected_seeds=seeds,
                expected_conditions=conditions, expected_model_seeds=[training_seed],
                split=manifest["split"], success_metric=manifest["success_metric"],
            )
            label = "pretrained" if training_seed is None else str(training_seed)
            group = score["replicates"][label]
            group.update(baseline_model_seed=source_seed, baseline_reused_across_training_seeds=source_seed is None)
            for diagnostic in score["diagnostics"]:
                diagnostics.append({"candidate": candidate, "model_seed": training_seed, **diagnostic})
            for condition in conditions:
                by_policy = {}
                for name, selected in ((baseline, base_rows), (candidate, new_rows)):
                    filtered = [row for row in selected if row["condition"] == condition and row["seed"] in seeds]
                    counter = Counter(row["seed"] for row in filtered)
                    by_policy[name] = {row["seed"]: row for row in filtered if counter[row["seed"]] == 1}
                paired_seeds = sorted(set(by_policy[baseline]) & set(by_policy[candidate]))
                pairs = [(by_policy[baseline][seed], by_policy[candidate][seed]) for seed in paired_seeds]
                bootstrap = paired_bootstrap_success(
                    [a["success"] for a, _ in pairs], [b["success"] for _, b in pairs],
                    samples=bootstrap_samples, seed=bootstrap_seed,
                )
                details = group["conditions"][condition]
                details["paired_bootstrap"] = bootstrap
                details["paired_seed_ids"] = paired_seeds
                details["wins"] = [a["seed"] for a, b in pairs if not a["success"] and b["success"]]
                details["losses"] = [a["seed"] for a, b in pairs if a["success"] and not b["success"]]
                details["failure_analysis"] = {
                    policy: _failure_analysis(list(by_policy[policy].values())) for policy in (baseline, candidate)
                }
                details["disturbance_intensity"] = {
                    policy: _disturbance_intensity(list(by_policy[policy].values())) for policy in (baseline, candidate)
                }
                if bootstrap["difference"]["delta"] is not None:
                    deltas[condition].append(bootstrap["difference"]["delta"])
            replicates[label] = group
        comparisons[candidate] = {"replicates": replicates,
                                 "across_training_seeds_descriptive": {
                                     condition: {"replicates": len(values), "mean_delta": mean(values),
                                                 "min_delta": min(values), "max_delta": max(values)}
                                     for condition, values in deltas.items()}}
    reference_results = {}
    for policy in reference_names:
        groups = {}
        reference_rows = [row for run in runs if run["policy"] == policy for row in run["rows"]]
        for condition in conditions:
            selected = [row for row in reference_rows if row["condition"] == condition and row["seed"] in seeds]
            counts = Counter(row["seed"] for row in selected)
            for seed in seeds:
                if counts[seed] != 1:
                    diagnostics.append({"issue": "missing or duplicate reference episode", "policy": policy,
                                        "seed": seed, "condition": condition, "count": counts[seed]})
            valid = [row for row in selected if counts[row["seed"]] == 1]
            groups[condition] = {"summary": _episode_summary(valid), "failure_analysis": _failure_analysis(valid),
                                 "disturbance_intensity": _disturbance_intensity(valid),
                                 "seed_ids": sorted(row["seed"] for row in valid)}
        reference_results[policy] = {"conditions": groups, "matched_compute": False,
                                     "scope": "descriptive no-model reference; task and episode limit matched, compute and policy inputs differ"}
    devices = sorted({run["config"]["args"].get("device", "unknown") for run in runs if not run["reference_only"]})
    return {
        "complete": not diagnostics, "diagnostics": diagnostics, "baseline": baseline,
        "split": manifest["split"], "expected_seeds": seeds, "conditions": conditions,
        "success_metric": manifest["success_metric"], "task_manifest_sha256": reference["task_manifest_sha256"],
        "model_seed_expectation": {"explicit": expected_model_seeds, "final_adaptation_default": [0, 1, 2],
                                   "development_default": "observed training seeds only"},
        "budget": reference["budget"], "budget_rule": "equal allowance per planning call and maximum episode horizon; success early-stopping totals may differ",
        "comparisons": comparisons,
        "reference_baselines": reference_results,
        "runs": [{key: run[key] for key in ("directory", "config_sha256", "episodes_sha256", "policy", "model_seed",
                                             "selected_seeds", "conditions", "reference_only", "pretrained_cli_seed_normalized",
                                             "adapter_sha256", "calibration_sha256", "freeze_sha256", "base_identity", "predictor_precision")} for run in runs],
        "limitations": [
            "Bootstrap resamples paired environment seeds within one condition and trained model seed; nominal intervals are exploratory and not multiplicity-adjusted.",
            "A shared pretrained baseline is reused, not counted as independent trained replicates. Across-training-seed results are descriptive.",
            "Small or constant panels can produce degenerate bootstrap intervals; Wilson and conservative bounded intervals remain available.",
            "Recorded task identities and local adaptation splits do not establish absence of overlap with unknown official pretraining data.",
            "Canonical fixed-target coverage is diagnostic and can be unrelated to sampled image-goal success.",
            "Block shifts may be clipped by walls. Report actual displacement and the predeclared >=30 px descriptive count; weak/unknown events are not removed from assigned-seed success rates.",
            "Results with integrity diagnostics are incomplete evidence and must not be presented as a valid complete paired comparison.",
        ],
        "latency": {"devices": devices, "same_reported_device": len(devices) == 1,
                    "scope": "recorded device label only; capture overhead and hardware differences prohibit unqualified cross-run elapsed-time speedup claims"},
    }


def render_markdown(report: dict) -> str:
    lines = ["# Paired control evaluation", "", f"Integrity: **{'PASS' if report['complete'] else 'INCOMPLETE'}**.", ""]
    if "baseline" in report:
        lines.extend([f"Criterion: `{report['success_metric']}`. Split: `{report['split']}`. "
                      f"Expected environment seeds: {len(report['expected_seeds'])}.", "",
                      "| Candidate | Training seed | Condition | Paired N | Baseline success | Candidate success | Delta (percentage points) | Paired bootstrap 95% CI |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"])

        def percent(value):
            return "n/a" if value is None else f"{100 * value:.1f}"

        for candidate, comparison in report["comparisons"].items():
            for label, replicate in comparison["replicates"].items():
                for condition, group in replicate["conditions"].items():
                    result = group["paired_bootstrap"]
                    interval = result["difference"]["bootstrap_ci95"]
                    ci = "n/a" if interval is None else f"[{percent(interval[0])}, {percent(interval[1])}]"
                    lines.append(f"| {candidate} | {label} | {condition} | {result['n_pairs']} | "
                                 f"{percent(result['baseline']['rate'])}% | {percent(result['candidate']['rate'])}% | "
                                 f"{percent(result['difference']['delta'])} | {ci} |")
        lines.extend(["", report["budget_rule"] + ".", "", "Failure seed IDs, tolerance diagnostics, Wilson intervals, "
                      "bounded difference intervals and resource measurements are in the JSON report.", ""])
        intensity_rows = []
        for candidate, comparison in report["comparisons"].items():
            for label, replicate in comparison["replicates"].items():
                for group in replicate["conditions"].values():
                    for policy, intensity in group["disturbance_intensity"].items():
                        if intensity["assigned_episodes"]:
                            stats = intensity["actual_shift_pixels"]
                            intensity_rows.append(f"| {candidate} / {label} / {policy} | {stats['min']} | {stats['median']} | {stats['max']} | "
                                                  f"{intensity['effective_count']}/{intensity['assigned_episodes']} | {intensity['actual_shift_unknown']} |")
        if intensity_rows:
            lines.extend(["## Assigned block-shift intensity", "", "All assigned episodes remain in success-rate denominators.", "",
                          "| Comparison / training seed / policy | Minimum px | Median px | Maximum px | >=30 px / assigned | Unknown |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |", *intensity_rows, ""])
        if report.get("reference_baselines"):
            lines.extend(["## Descriptive no-model references", "", "Compute and policy inputs are not matched to CEM. "
                          "These rows are not an equal-compute causal comparison.", "",
                          "| Reference | Condition | N | Success | Model calls | Failed seeds |",
                          "| --- | --- | ---: | ---: | ---: | --- |"])
            for policy, reference in report["reference_baselines"].items():
                for condition, group in reference["conditions"].items():
                    success = group["summary"]["success"]
                    lines.append(f"| {policy} | {condition} | {success['total']} | {percent(success['rate'])}% | "
                                 f"{group['summary']['model_calls']['mean']} | {group['failure_analysis']['failed_seeds']} |")
            lines.append("")
        lines.extend(f"- {item}" for item in report["limitations"])
    if report["diagnostics"]:
        lines.extend(["", "## Integrity findings", ""])
        lines.extend(f"- `{json.dumps(item, ensure_ascii=False)}`" for item in report["diagnostics"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--baseline", default="frozen_mpc")
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument("--reference-baseline", nargs="+", help="no-model references listed descriptively, with unmatched compute")
    parser.add_argument("--tasks", type=Path, help="relocated task directory; recorded manifest identity must still match")
    parser.add_argument("--seeds", help="explicit subset for a pilot; default is all task-manifest seeds")
    parser.add_argument("--model-seeds", help="expected adapted model RNG seeds; final_test defaults to 0,1,2")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = summarize_runs(args.runs, baseline=args.baseline, candidates=args.candidates,
                            expected_seeds=_parse_seeds(args.seeds) if args.seeds else None,
                            expected_model_seeds=_parse_seeds(args.model_seeds) if args.model_seeds else None,
                            reference_baseline=args.reference_baseline,
                            task_directory=args.tasks,
                            bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "summary.md").write_text(render_markdown(report))
    print(json.dumps({"complete": report["complete"], "diagnostics": len(report["diagnostics"]), "out": str(args.out)}))
    if not report["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
