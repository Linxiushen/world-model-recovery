"""Verify shipped v2 evidence with Python's standard library, without downloads.

This checks the frozen scientific inputs and complete panel inventory. It does
not rerun physics, inference, statistics, or the separate upstream-cache check.
An optional package manifest also verifies all distributed file bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_FREEZE_SHA256 = "c50122646aa78b8bb8e167a52f158702e637109061b4230f9621ad86789ec9f4"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_path(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("manifest paths must be project-relative")
    return root / path


def require_hash(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"missing or changed artifact: {path}")


def verify(root, *, require_upstream=False, package_manifest=None):
    root = Path(root).resolve()
    freeze_path = root / "results/v2/experiment-freeze.json"
    require_hash(freeze_path, ORIGINAL_FREEZE_SHA256)
    freeze = json.loads(freeze_path.read_text())
    parent = root / "results/v2/protocol-amendment-v2"
    amendment_path = parent / "amendment.json"
    amendment = json.loads(amendment_path.read_text())
    if amendment["original_freeze_sha256"] != ORIGINAL_FREEZE_SHA256:
        raise ValueError("amendment does not bind the original freeze")
    require_hash(checked_path(root, amendment["runner"]), amendment["runner_sha256"])
    task_root = checked_path(root, amendment["original_generation_directory"])
    require_hash(task_root / "manifest.json", amendment["original_generation_manifest_sha256"])
    tasks = json.loads((task_root / "manifest.json").read_text())
    expected_seeds = list(range(20000, 20030))
    eligible = [seed for seed in expected_seeds if seed != 20021]
    if (tasks["complete"] is not False or tasks["seeds"] != expected_seeds
            or tasks["failed_seeds"] != [20021] or amendment["eligible_seeds"] != eligible):
        raise ValueError("original assigned/evaluable population changed")
    verified = [row for row in tasks["tasks"] if row["status"] == "verified"]
    if sorted(row["seed"] for row in verified) != eligible:
        raise ValueError("task inventory changed")
    for row in verified:
        require_hash(checked_path(task_root, row["file"]), row["sha256"])
    if {p.name for p in task_root.glob("task_*.npz")} != {row["file"] for row in verified}:
        raise ValueError("task files differ from original manifest")
    skipped = []
    for name, expected in freeze["source_hashes"].items():
        path = checked_path(root, name)
        if name.startswith(".cache/") and not path.exists() and not require_upstream:
            skipped.append(name)
        else:
            require_hash(path, expected)
    local_inventory = {str(p.relative_to(root)) for folder in ("scripts", "wm_recovery", "integrations")
                       for p in (root / folder).rglob("*.py")}
    expected_inventory = {name for name in freeze["source_hashes"]
                          if name.endswith(".py") and name.split("/")[0] in {"scripts", "wm_recovery", "integrations"}}
    if local_inventory != expected_inventory:
        raise ValueError("frozen Python source inventory changed")
    counts = {}
    receipts = json.loads((parent / "summary/run-receipts.json").read_text())
    normalization_path = root / "results/v2/publication-path-normalization.json"
    normalized = {}
    if normalization_path.exists():
        normalization = json.loads(normalization_path.read_text())
        if normalization.get("schema") != "world_model_publication_paths_v1":
            raise ValueError("unknown publication mapping schema")
        for entry in normalization["changed_files"]:
            if entry["file"] in normalized:
                raise ValueError("duplicate publication mapping entry")
            require_hash(checked_path(root, entry["file"]), entry["public_sha256"])
            normalized[entry["file"]] = entry
    for name, variant in freeze["variants"].items():
        require_hash(checked_path(root, variant["adapter"]), variant["adapter_sha256"])
        run = parent / "control" / name
        config = json.loads((run / "config.json").read_text())
        relative_config = str((run / "config.json").relative_to(root))
        recorded_config = receipts[name]["config_sha256"]
        if digest(run / "config.json") != recorded_config:
            mapping = normalized.get(relative_config, {})
            if mapping.get("original_sha256") != recorded_config:
                raise ValueError("control config differs without a matching public-path mapping")
        require_hash(run / "episodes.jsonl", receipts[name]["episodes_sha256"])
        if config["complete"] is not True or config["amendment_sha256"] != digest(amendment_path):
            raise ValueError("incomplete control run or changed amendment")
        rows = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
        expected = {(seed, condition) for seed in eligible for condition in variant["evaluation"]["conditions"]}
        if len(rows) != 87 or {(r["seed"], r["condition"]) for r in rows} != expected:
            raise ValueError("control panel incomplete or duplicated")
        counts[name] = len(rows)
    forecasts = json.loads((parent / "forecasts.json").read_text())
    if (forecasts["complete"] is not True or [row["seed"] for row in forecasts["tasks"]] != eligible
            or forecasts["amendment_sha256"] != digest(amendment_path)):
        raise ValueError("forecast panel incomplete or changed")
    observations = forecasts["observations"]
    require_hash(checked_path(parent, observations["file"]), observations["sha256"])
    package_files = None
    if package_manifest:
        entries = json.loads(Path(package_manifest).read_text())
        if isinstance(entries, dict):
            entries = entries["files"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("package manifest must contain a nonempty file list")
        names = [entry["file"] for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("duplicate package manifest entry")
        for entry in entries:
            require_hash(checked_path(root, entry["file"]), entry["sha256"])
        package_files = len(entries)
    return {"verified": True, "assigned_tasks": 30, "evaluable_tasks": 29,
            "control_episodes": counts, "forecast_tasks": 29,
            "upstream_sources_not_downloaded": skipped, "package_files_verified": package_files,
            "public_path_derivatives_verified": len(normalized),
            "scope": "Artifact hashes and panel inventory; no model execution or outcome recomputation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--require-upstream", action="store_true")
    parser.add_argument("--package-manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, require_upstream=args.require_upstream,
                            package_manifest=args.package_manifest), indent=2))


if __name__ == "__main__":
    main()
