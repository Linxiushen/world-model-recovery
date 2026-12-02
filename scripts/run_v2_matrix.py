"""Run every frozen v2 variant serially, or resume only fully audited results."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.summarize_v2 import load_run
from wm_recovery.provenance import resolve_freeze_path, resolve_project_path, sha256
from wm_recovery.provenance_v2 import (EVALUATION_KEYS, FINAL_SEEDS_V2,
    validate_freeze_v2, verify_frozen_generation_v2)


def validate_inputs(freeze_path, tasks, root):
    freeze_path, tasks, root = Path(freeze_path).resolve(), Path(tasks).resolve(), Path(root).resolve()
    frozen = validate_freeze_v2(json.loads(freeze_path.read_text()))
    manifest_path = tasks / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("split") != "final_v2" or manifest.get("complete") is not True or manifest.get("failed_seeds"):
        raise ValueError("runner requires a complete final_v2 task manifest")
    binding = manifest.get("freeze_manifest", {})
    digest = sha256(freeze_path)
    if binding.get("sha256") != digest or sha256(resolve_freeze_path(binding, root)) != digest:
        raise ValueError("runner freeze differs from task-bound freeze")
    verify_frozen_generation_v2(freeze_path, manifest["seeds"], root, size=manifest["size"])
    entries = manifest.get("tasks", [])
    if (len(entries) != len(FINAL_SEEDS_V2)
            or sorted(item["seed"] for item in entries) != FINAL_SEEDS_V2
            or len({item["file"] for item in entries}) != len(entries)):
        raise ValueError("task entries do not cover the frozen v2 panel exactly")
    for item in entries:
        filename = item["file"]
        if (item.get("status") != "verified" or Path(filename).name != filename or not filename.endswith(".npz")
                or sha256(tasks / filename) != item.get("sha256")):
            raise ValueError("final task artifact is unverified or changed")
    return frozen, manifest, digest, sha256(manifest_path)


def build_command(name, output, tasks, frozen, root, capture_seeds):
    variant = frozen["variants"][name]
    command = [sys.executable, "-m", "scripts.evaluate_control",
               "--tasks", str(Path(tasks).resolve()), "--out", str(Path(output).resolve()),
               "--experiment-variant", name, "--policy", variant["policy"],
               "--capture-seeds", capture_seeds]
    for key in EVALUATION_KEYS:
        value = variant["evaluation"][key]
        command += ["--" + key.replace("_", "-")]
        command += [str(item) for item in value] if isinstance(value, list) else [str(value)]
    if variant["adapter"] is not None:
        command += ["--adapter", str(resolve_project_path(variant["adapter"], root)),
                    "--model-seed", str(variant["model_seed"])]
    return command


def validate_completed(directory, name, freeze_digest, manifest_digest, root, *, loader=load_run):
    try:
        config, rows = loader(directory, root=root)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"existing run is incomplete or invalid; preserved at {directory}: {error}") from error
    if (config.get("freeze_sha256") != freeze_digest
            or config.get("task_manifest_sha256") != manifest_digest
            or config["args"].get("experiment_variant") != name):
        raise ValueError(f"existing run belongs to another freeze, task manifest or variant: {directory}")
    if not rows or {row["split"] for row in rows.values()} != {"final_v2"}:
        raise ValueError("existing run is not a final_v2 result")
    return config


def run_matrix(freeze_path, tasks, output_root, *, root, capture_seeds="20000,20001,20002", resume=False,
               runner=subprocess.run, loader=load_run, validator=validate_inputs):
    root, tasks, output_root = Path(root).resolve(), Path(tasks).resolve(), Path(output_root).resolve()
    frozen, manifest, freeze_digest, manifest_digest = validator(freeze_path, tasks, root)
    captured = [int(seed) for seed in capture_seeds.split(",")] if capture_seeds else []
    if len(captured) != len(set(captured)) or not set(captured) <= set(FINAL_SEEDS_V2):
        raise ValueError("capture seeds must be a unique subset of the frozen v2 panel")
    # Audit all existing outputs before spending compute on any new variant.
    completed = set()
    for name in frozen["variants"]:
        output = output_root / name
        if output.exists():
            if not resume:
                raise FileExistsError(f"run directory exists; use --resume to audit completed results: {output}")
            validate_completed(output, name, freeze_digest, manifest_digest, root, loader=loader)
            completed.add(name)
        elif any((output_root / (name + suffix)).exists() for suffix in (".stdout.log", ".stderr.log")):
            raise FileExistsError(f"previous attempt logs exist without a completed run; preserved: {name}")
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for name in frozen["variants"]:
        output = output_root / name
        if name in completed:
            records.append({"variant":name, "status":"reused", "output":str(output)})
            print(json.dumps(records[-1]), flush=True)
            continue
        command = build_command(name, output, tasks, frozen, root, capture_seeds)
        print(json.dumps({"starting":name, "command":command}), flush=True)
        with (output_root / (name + ".stdout.log")).open("x") as stdout:
            with (output_root / (name + ".stderr.log")).open("x") as stderr:
                runner(command, cwd=root, stdout=stdout, stderr=stderr, check=True)
        validate_completed(output, name, freeze_digest, manifest_digest, root, loader=loader)
        records.append({"variant":name, "status":"completed", "output":str(output)})
        print(json.dumps(records[-1]), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture-seeds", default="20000,20001,20002")
    parser.add_argument("--resume", action="store_true", help="skip only complete results passing all frozen-run checks")
    args = parser.parse_args()
    run_matrix(args.freeze, args.tasks, args.out, root=Path(__file__).resolve().parents[1],
               capture_seeds=args.capture_seeds, resume=args.resume)


if __name__ == "__main__":
    main()
