"""Dependency-free integrity checks and scoring for world-model experiments.

The functions only score supplied records. Simulator outcomes and this module's
counterfactual regrets must never be supplied to an online planner. Confidence
intervals describe initialization-seed variation for one frozen model replicate;
different training seeds are summarized separately, not pooled as independent
episodes. Split checks audit the supplied manifest, not unknown pretraining data.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from math import comb, isfinite, log, sqrt
from random import Random
from statistics import mean, median
from typing import Any


def _integer(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _finite(value: Any, minimum: float | None = None, maximum: float | None = None) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and isfinite(value) and (minimum is None or value >= minimum)
            and (maximum is None or value <= maximum))


def validate_splits(manifest: Mapping[str, Iterable[int]]) -> dict[str, list[int]]:
    """Return canonical mutually exclusive environment-seed partitions.

    Development and calibration are separate partitions, not aliases for unions
    of the training/validation sets. Duplicate seeds inside a partition are errors
    too. Model-training RNG seeds belong in episode.model_seed, not in this map.
    """
    if not isinstance(manifest, Mapping) or not manifest:
        raise ValueError("split manifest must be a nonempty mapping")
    canonical: dict[str, list[int]] = {}
    owners: dict[int, str] = {}
    for split, values in manifest.items():
        if not isinstance(split, str) or not split:
            raise ValueError("split names must be nonempty strings")
        values = list(values)
        if not all(_integer(seed) for seed in values):
            raise ValueError(f"{split}: environment seeds must be nonnegative integers")
        if len(values) != len(set(values)):
            raise ValueError(f"{split}: duplicate environment seed")
        for seed in values:
            if seed in owners:
                raise ValueError(f"seed {seed} appears in both {owners[seed]} and {split}")
            owners[seed] = split
        canonical[split] = sorted(values)
    return canonical


def _rate(count: int, total: int) -> dict[str, Any]:
    if not total:
        return {"count": count, "total": total, "rate": None, "ci95": None}
    p, z = count / total, 1.959963984540054
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / scale
    return {"count": count, "total": total, "rate": p,
            "ci95": [0.0 if count == 0 else center - half,
                     1.0 if count == total else center + half]}


def _bounded_difference(values: list[float]) -> dict[str, Any]:
    """Conservative Hoeffding interval for independent paired differences in [-1,1]."""
    if not values:
        return {"n_pairs": 0, "delta": None, "delta_ci95": None}
    delta = mean(values)
    half = sqrt(2 * log(40) / len(values))
    return {"n_pairs": len(values), "delta": delta,
            "delta_ci95": [max(-1.0, delta - half), min(1.0, delta + half)]}


def _paired_success(pairs: list[tuple[Mapping, Mapping]]) -> dict[str, Any]:
    differences = [int(b["success"]) - int(a["success"]) for a, b in pairs]
    result = _bounded_difference(differences)
    wins, losses = differences.count(1), differences.count(-1)
    unequal = wins + losses
    pvalue = None if not pairs else min(
        1.0, 2 * sum(comb(unequal, k) for k in range(min(wins, losses) + 1)) / (1 << unequal)
    )
    return {**result, "wins": wins, "losses": losses,
            "ties": differences.count(0), "sign_test_pvalue": pvalue}


def paired_bootstrap_success(
    baseline: Iterable[bool], candidate: Iterable[bool], *, samples: int = 10000, seed: int = 0,
) -> dict[str, Any]:
    """Resample environment-seed pairs, preserving baseline/candidate dependence.

    Call separately for each condition and trained model seed. Percentile
    intervals can collapse on all-success/all-failure small panels, so Wilson
    rate intervals and a conservative bounded paired interval are also retained.
    A shared pretrained baseline reused across model seeds is not a new replicate.
    """
    baseline, candidate = list(baseline), list(candidate)
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate outcomes must have equal length")
    if not all(isinstance(value, bool) for value in baseline + candidate):
        raise ValueError("success outcomes must be booleans")
    if not _integer(samples, 100) or not _integer(seed):
        raise ValueError("samples must be at least 100 and seed must be a nonnegative integer")
    n = len(baseline)
    draws: tuple[list[float], list[float], list[float]] = ([], [], [])
    rng = Random(seed)
    for _ in range(samples if n else 0):
        indices = [rng.randrange(n) for _ in range(n)]
        base = sum(baseline[index] for index in indices) / n
        new = sum(candidate[index] for index in indices) / n
        draws[0].append(base)
        draws[1].append(new)
        draws[2].append(new - base)

    def interval(values):
        if not values:
            return None
        values.sort()

        def percentile(fraction):
            location = fraction * (len(values) - 1)
            lower = int(location)
            upper = min(lower + 1, len(values) - 1)
            return values[lower] + (values[upper] - values[lower]) * (location - lower)

        return [percentile(0.025), percentile(0.975)]

    return {
        "n_pairs": n,
        "baseline": {**_rate(sum(baseline), n), "bootstrap_ci95": interval(draws[0])},
        "candidate": {**_rate(sum(candidate), n), "bootstrap_ci95": interval(draws[1])},
        "difference": {**_bounded_difference([int(b) - int(a) for a, b in zip(baseline, candidate)]),
                       "bootstrap_ci95": interval(draws[2])},
        "bootstrap": {"samples": samples, "rng_seed": seed, "resampling_unit": "paired environment seed",
                      "method": "percentile with linear quantiles; nominal 95%, exploratory and unadjusted",
                      "limitation": "small or constant panels can have degenerate percentile intervals; inspect Wilson and bounded intervals too"},
    }


_COUNT_FIELDS = ("planning_calls", "model_rollouts", "model_calls", "rejections")
_TIME_FIELDS = ("elapsed_s", "planning_time_s")


def _validate_episode(row: Mapping) -> str | None:
    for key in ("policy", "condition", "split", "success_metric"):
        if not isinstance(row.get(key), str) or not row[key]:
            return f"{key} must be a nonempty string"
    if not _integer(row.get("seed")):
        return "seed must be a nonnegative integer"
    if "model_seed" not in row or (row["model_seed"] is not None and not _integer(row["model_seed"])):
        return "model_seed must be a nonnegative integer or null for a frozen external model"
    if not isinstance(row.get("success"), bool):
        return "success must be a boolean"
    if not _integer(row.get("steps"), 1):
        return "steps must be a positive integer"
    for field in ("final_coverage", "max_coverage"):
        if not _finite(row.get(field), 0, 1):
            return f"{field} must be finite and in [0,1]"
    if row["max_coverage"] < row["final_coverage"]:
        return "max_coverage cannot be below final_coverage"
    for field in _COUNT_FIELDS:
        if field in row and not _integer(row[field]):
            return f"{field} must be a nonnegative integer"
    for field in _TIME_FIELDS:
        if field in row and not _finite(row[field], 0):
            return f"{field} must be finite and nonnegative"
    intervention = row.get("intervention_step")
    if intervention is not None and (not _integer(intervention) or intervention >= row["steps"]):
        return "intervention_step must be null or an integer before the final step"
    if "observed_disturbance" in row and not isinstance(row["observed_disturbance"], bool):
        return "observed_disturbance must be a boolean"
    if row.get("observed_disturbance") and intervention is None:
        return "an observed assigned disturbance needs intervention_step"
    if row["condition"] == "clean" and (intervention is not None or row.get("observed_disturbance")):
        return "a clean episode cannot contain an assigned disturbance"
    if row.get("actual_shift_pixels") is not None and not _finite(row["actual_shift_pixels"], 0):
        return "actual_shift_pixels must be null or finite and nonnegative"
    errors = row.get("prediction_errors")
    if errors is not None and (not isinstance(errors, list) or not all(_finite(v, 0) for v in errors)):
        return "prediction_errors must be a list of finite nonnegative errors"
    return None


def _episode_summary(rows: list[Mapping]) -> dict[str, Any]:
    observed = [row for row in rows if row.get("observed_disturbance") is True]
    observation_known = [row for row in rows if "observed_disturbance" in row]
    summary = {
        "success": _rate(sum(row["success"] for row in rows), len(rows)),
        "final_coverage_mean": mean(row["final_coverage"] for row in rows) if rows else None,
        "max_coverage_mean": mean(row["max_coverage"] for row in rows) if rows else None,
        "steps_mean": mean(row["steps"] for row in rows) if rows else None,
        "observed_disturbance": _rate(len(observed), len(observation_known)),
        "disturbance_observation_unknown": len(rows) - len(observation_known),
        # Descriptive conditional result: conditioning can select different seeds per policy.
        "success_given_observed_disturbance": _rate(sum(row["success"] for row in observed), len(observed)),
    }
    for field in (*_COUNT_FIELDS, *_TIME_FIELDS):
        supplied = [row[field] for row in rows if field in row]
        summary[field] = {"n_recorded": len(supplied), "mean": mean(supplied) if supplied else None,
                          "median": median(supplied) if supplied else None,
                          "max": max(supplied) if supplied else None}
    return summary


def summarize_episodes(
    rows: Iterable[Mapping], *, baseline: str, candidate: str,
    expected_seeds: Iterable[int], expected_conditions: Iterable[str],
    expected_model_seeds: Iterable[int | None], split: str = "test",
    split_manifest: Mapping[str, Iterable[int]] | None = None,
    budgets: Mapping[str, float] | None = None,
    success_metric: str | None = None,
) -> dict[str, Any]:
    """Audit a declared full grid and compare paired episodes within each replicate.

    A budget is a maximum per episode for any resource key or steps. An absent
    budgeted field is an integrity failure, not a zero-cost measurement. Invalid,
    missing and duplicated rows are diagnosed; only complete valid pairs enter
    summaries. Across-model means are descriptive and do not multiply sample size.
    """
    if not baseline or not candidate or baseline == candidate:
        raise ValueError("baseline and candidate must be distinct nonempty names")
    if success_metric is not None and (not isinstance(success_metric, str) or not success_metric):
        raise ValueError("success_metric must be a nonempty string when specified")
    seeds, conditions, model_seeds = list(expected_seeds), list(expected_conditions), list(expected_model_seeds)
    if (not seeds or not all(_integer(v) for v in seeds) or len(seeds) != len(set(seeds))):
        raise ValueError("expected_seeds must be unique nonnegative integers")
    if (not conditions or not all(isinstance(v, str) and v for v in conditions)
            or len(conditions) != len(set(conditions))):
        raise ValueError("expected_conditions must be unique nonempty strings")
    if (not model_seeds or not all(v is None or _integer(v) for v in model_seeds)
            or len(model_seeds) != len(set(model_seeds))):
        raise ValueError("expected_model_seeds must be unique nonnegative integers or null")
    diagnostics: list[dict] = []
    partitions = None
    if split_manifest is not None:
        try:
            partitions = validate_splits(split_manifest)
            if set(partitions.get(split, [])) != set(seeds):
                diagnostics.append({"issue": "evaluation seeds differ from the declared split partition"})
        except (TypeError, ValueError) as error:
            diagnostics.append({"issue": str(error)})
    budget_limits = dict(budgets or {})
    for field, limit in budget_limits.items():
        if field not in (*_COUNT_FIELDS, *_TIME_FIELDS, "steps") or not _finite(limit, 0):
            raise ValueError(f"invalid budget: {field}")
    grid: dict[tuple, list[Mapping]] = defaultdict(list)
    ignored = 0
    observed_metrics = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            diagnostics.append({"row": index, "issue": "record is not a mapping"})
            continue
        if row.get("policy") not in (baseline, candidate) or row.get("split") != split:
            ignored += 1
            continue
        issue = _validate_episode(row)
        if issue:
            diagnostics.append({"row": index, "issue": issue})
            continue
        key = (row["model_seed"], row["condition"], row["seed"], row["policy"])
        if key[0] not in model_seeds or key[1] not in conditions or key[2] not in seeds:
            diagnostics.append({"row": index, "issue": "record outside declared evaluation grid"})
            continue
        observed_metrics.add(row["success_metric"])
        if success_metric is not None and row["success_metric"] != success_metric:
            diagnostics.append({"row": index, "issue": "success_metric differs from declared criterion"})
            continue
        for field, limit in budget_limits.items():
            if field not in row:
                diagnostics.append({"row": index, "issue": f"missing budgeted field {field}"})
            elif row[field] > limit:
                diagnostics.append({"row": index, "issue": f"budget exceeded: {field}",
                                    "observed": row[field], "limit": limit})
        grid[key].append(row)
    if len(observed_metrics) > 1:
        diagnostics.append({"issue": "episode success metrics are inconsistent",
                            "metrics": sorted(observed_metrics)})
    replicates = {}
    condition_deltas: dict[str, list[float]] = defaultdict(list)
    for model_seed in model_seeds:
        groups = {}
        for condition in conditions:
            pairs = []
            for seed in sorted(seeds):
                pair = []
                for policy in (baseline, candidate):
                    entries = grid.get((model_seed, condition, seed, policy), [])
                    if len(entries) != 1:
                        diagnostics.append({"model_seed": model_seed, "condition": condition,
                                            "seed": seed, "policy": policy,
                                            "issue": "missing record" if not entries else "duplicate records"})
                    else:
                        pair.append(entries[0])
                if len(pair) == 2:
                    pairs.append(tuple(pair))
            success = _paired_success(pairs)
            groups[condition] = {
                "planned_pairs": len(seeds), "success_difference": success,
                "final_coverage_difference": _bounded_difference(
                    [b["final_coverage"] - a["final_coverage"] for a, b in pairs]),
                "policies": {policy: _episode_summary([pair[i] for pair in pairs])
                             for i, policy in enumerate((baseline, candidate))},
            }
            if success["delta"] is not None:
                condition_deltas[condition].append(success["delta"])
        label = "pretrained" if model_seed is None else str(model_seed)
        replicates[label] = {"model_seed": model_seed, "conditions": groups}
    return {
        "baseline": baseline, "candidate": candidate, "split": split,
        "success_metric": success_metric or (next(iter(observed_metrics)) if len(observed_metrics) == 1 else None),
        "complete": not diagnostics, "diagnostics": diagnostics, "ignored_rows": ignored,
        "split_audit": {"provided": split_manifest is not None, "partitions": partitions,
                        "scope": "supplied environment-seed identifiers only; unknown pretraining data are not audited"},
        "budgets": budget_limits, "replicates": replicates,
        "across_model_seeds_descriptive": {
            condition: {"replicates": len(values), "mean_success_difference": mean(values),
                        "min_success_difference": min(values), "max_success_difference": max(values)}
            for condition, values in condition_deltas.items()
        },
        "uncertainty": {
            "success_rate": "95% Wilson interval, initialization-seed variation within one frozen replicate",
            "paired_difference": "conservative 95% Hoeffding interval for paired differences bounded in [-1,1]",
            "sign_test": "two-sided exact binomial test on discordant success pairs; exploratory, unadjusted",
            "training_seeds": "reported separately; across-model summary is descriptive, not independent pooled episodes",
        },
    }


def calibration_metrics(probabilities: Iterable[float], outcomes: Iterable[bool], *, bins: int = 10) -> dict:
    """Descriptive Brier/log-loss/reliability for declared success probabilities.

    Arbitrary world-model distances, utilities and ensemble variances are not
    probabilities. Fit any probability map on a separate calibration partition.
    No uncertainty interval treats correlated candidates as independent trials.
    """
    probabilities, outcomes = list(probabilities), list(outcomes)
    if not _integer(bins, 1):
        raise ValueError("bins must be a positive integer")
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal length")
    if not all(_finite(p, 0, 1) for p in probabilities):
        raise ValueError("probabilities must be finite and in [0,1]")
    if not all(isinstance(y, bool) for y in outcomes):
        raise ValueError("outcomes must be booleans")
    grouped = [[] for _ in range(bins)]
    for p, outcome in zip(probabilities, outcomes):
        grouped[min(int(p * bins), bins - 1)].append((p, int(outcome)))
    reliability, weighted_error = [], 0.0
    for index, values in enumerate(grouped):
        predicted = mean(p for p, _ in values) if values else None
        actual = mean(y for _, y in values) if values else None
        reliability.append({"lower": index / bins, "upper": (index + 1) / bins,
                            "count": len(values), "mean_probability": predicted,
                            "success_rate": actual})
        if values:
            weighted_error += len(values) * abs(predicted - actual)
    epsilon, n = 1e-12, len(probabilities)
    clipped = [min(1 - epsilon, max(epsilon, p)) for p in probabilities]
    return {
        "count": n,
        "brier": mean((p - int(y)) ** 2 for p, y in zip(probabilities, outcomes)) if n else None,
        "log_loss": -mean(log(p if y else 1 - p) for p, y in zip(clipped, outcomes)) if n else None,
        "log_loss_clip_epsilon": epsilon, "ece": weighted_error / n if n else None,
        "reliability": reliability,
        "scope": "descriptive candidate records; clustered snapshots are not independent samples",
    }


def summarize_candidates(rows: Iterable[Mapping], *, expected_candidate_ids: Iterable[str] | None = None) -> dict:
    """Score evaluator-only counterfactual candidates cloned from identical snapshots.

    Required: policy, model_seed, seed, condition, snapshot_id, candidate_id,
    horizon, predicted_utility, actual_utility and selected. Utilities are higher
    is better. If supplied, predicted_success_probability requires actual_success.
    Each snapshot group must have exactly one selected action and a common horizon.
    """
    expected = None if expected_candidate_ids is None else list(expected_candidate_ids)
    if expected is not None and (not expected or len(expected) != len(set(expected))
                                 or not all(isinstance(v, str) and v for v in expected)):
        raise ValueError("expected_candidate_ids must be unique nonempty strings")
    diagnostics, groups = [], defaultdict(list)
    for index, row in enumerate(rows):
        issue = None
        if not isinstance(row, Mapping):
            diagnostics.append({"row": index, "issue": "record is not a mapping"})
            continue
        for field in ("policy", "condition", "snapshot_id", "candidate_id"):
            if not isinstance(row.get(field), str) or not row[field]:
                issue = f"{field} must be a nonempty string"
        if not _integer(row.get("seed")) or not _integer(row.get("horizon"), 1):
            issue = "seed and horizon must be valid integers"
        if "model_seed" not in row or (row["model_seed"] is not None and not _integer(row["model_seed"])):
            issue = "model_seed must be a nonnegative integer or null"
        if not isinstance(row.get("selected"), bool):
            issue = "selected must be a boolean"
        if not all(_finite(row.get(field)) for field in ("predicted_utility", "actual_utility")):
            issue = "utilities must be finite numbers with higher meaning better"
        if "predicted_success_probability" in row:
            if not _finite(row["predicted_success_probability"], 0, 1) or not isinstance(row.get("actual_success"), bool):
                issue = "a success probability requires [0,1] probability and boolean actual_success"
        if issue:
            diagnostics.append({"row": index, "issue": issue})
            continue
        groups[tuple(row[field] for field in ("policy", "model_seed", "seed", "condition", "snapshot_id"))].append(row)
    if not groups:
        diagnostics.append({"issue": "empty candidate evaluation"})
    evidence, probabilities, outcomes = [], [], []
    for key, candidates in sorted(groups.items(), key=lambda pair: repr(pair[0])):
        identifiers = [row["candidate_id"] for row in candidates]
        issue = None
        if len(identifiers) != len(set(identifiers)):
            issue = "duplicate candidate in snapshot"
        elif expected is not None and set(identifiers) != set(expected):
            issue = "candidate set differs from declared set"
        elif len({row["horizon"] for row in candidates}) != 1:
            issue = "counterfactual horizons differ within snapshot"
        elif sum(row["selected"] for row in candidates) != 1:
            issue = "each snapshot requires exactly one selected candidate"
        if issue:
            diagnostics.append({"snapshot": list(key), "issue": issue})
            continue
        chosen = next(row for row in candidates if row["selected"])
        best = max(row["actual_utility"] for row in candidates)
        top = max(row["predicted_utility"] for row in candidates)
        tied_top = [row for row in candidates if row["predicted_utility"] == top]
        accuracy, comparisons = 0.0, 0
        for i, left in enumerate(candidates):
            for right in candidates[i + 1:]:
                actual_difference = left["actual_utility"] - right["actual_utility"]
                if actual_difference == 0:
                    continue
                predicted_difference = left["predicted_utility"] - right["predicted_utility"]
                comparisons += 1
                accuracy += 0.5 if predicted_difference == 0 else float(actual_difference * predicted_difference > 0)
        evidence.append({
            "policy": key[0], "model_seed": key[1], "seed": key[2], "condition": key[3],
            "snapshot_id": key[4], "candidates": len(candidates), "horizon": chosen["horizon"],
            "selected_candidate": chosen["candidate_id"], "selected_actual_utility": chosen["actual_utility"],
            "oracle_best_utility": best, "selection_regret": best - chosen["actual_utility"],
            "predicted_top_regret_mean_over_ties": mean(best - row["actual_utility"] for row in tied_top),
            "ranking_comparisons": comparisons,
            "pairwise_ranking_accuracy": accuracy / comparisons if comparisons else None,
        })
        for row in candidates:
            if "predicted_success_probability" in row:
                probabilities.append(row["predicted_success_probability"])
                outcomes.append(row["actual_success"])
    summaries = defaultdict(list)
    for row in evidence:
        summaries[(row["policy"], row["model_seed"], row["condition"])].append(row)
    return {
        "complete": not diagnostics, "diagnostics": diagnostics, "snapshots": evidence,
        "snapshot_count": len(evidence),
        "mean_selection_regret": mean(row["selection_regret"] for row in evidence) if evidence else None,
        "by_group": [
            {"policy": key[0], "model_seed": key[1], "condition": key[2],
             "snapshots": len(values), "mean_selection_regret": mean(v["selection_regret"] for v in values),
             "mean_pairwise_ranking_accuracy": mean(
                 v["pairwise_ranking_accuracy"] for v in values if v["pairwise_ranking_accuracy"] is not None
             ) if any(v["pairwise_ranking_accuracy"] is not None for v in values) else None}
            for key, values in summaries.items()
        ],
        "calibration": calibration_metrics(probabilities, outcomes) if probabilities else None,
        "scope": "offline simulator-clone diagnostics only; not online policy observations or confidence bounds",
    }
