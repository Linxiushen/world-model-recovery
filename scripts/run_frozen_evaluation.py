"""Run or resume the declared final matrix with CPU-only integrity checks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.summarize_results import audit_run
from wm_recovery.provenance import (
    resolve_freeze_path, resolve_project_path, sha256, validate_freeze, verify_frozen_generation,
)


def validate_inputs(freeze_path, tasks, root):
    freeze_path, tasks, root = Path(freeze_path).resolve(), Path(tasks).resolve(), Path(root).resolve()
    frozen = validate_freeze(json.loads(freeze_path.read_text()))
    manifest_path = tasks / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("split") != "final_test" or manifest.get("complete") is not True or manifest.get("failed_seeds"):
        raise ValueError("runner requires a complete final-test task manifest")
    binding = manifest.get("freeze_manifest", {})
    digest = sha256(freeze_path)
    if binding.get("sha256") != digest or sha256(resolve_freeze_path(binding, root)) != digest:
        raise ValueError("runner freeze differs from task-bound freeze")
    verify_frozen_generation(freeze_path, manifest["seeds"], root, size=manifest["size"])
    entries = manifest.get("tasks", [])
    if (len(entries) != len(frozen["final_seeds"])
            or sorted(item["seed"] for item in entries) != frozen["final_seeds"]
            or len({item["file"] for item in entries}) != len(entries)):
        raise ValueError("final task entries do not cover the frozen panel exactly")
    for item in entries:
        filename = item["file"]
        if (item.get("status") != "verified" or Path(filename).name != filename or not filename.endswith(".npz")
                or sha256(tasks / filename) != item.get("sha256")):
            raise ValueError("final task artifact is unverified or changed")
    return frozen, manifest, digest, sha256(manifest_path)


def validate_completed_run(directory, policy, model_seed, freeze_digest, manifest_digest, seeds, conditions,
                           *, tasks, auditor=audit_run):
    report = auditor(directory, reference_baselines=["pusher_servo"], task_directory=tasks)
    if report["diagnostics"]:
        raise ValueError(f"Existing run is incomplete or invalid: {directory}: {report['diagnostics']}")
    if report["policy"] != policy or report["model_seed"] != model_seed:
        raise ValueError("existing run belongs to another policy or model seed")
    if report["manifest"]["split"] != "final_test":
        raise ValueError("existing run is not a final-test result")
    if report["freeze_sha256"] != freeze_digest or report["task_manifest_sha256"] != manifest_digest:
        raise ValueError("existing result belongs to a different freeze or task manifest")
    if sorted(report["selected_seeds"]) != sorted(seeds) or report["conditions"] != conditions:
        raise ValueError("existing run does not cover the exact frozen seed/condition panel")
    return report


def validate_existing_summary(directory, reports, manifest_digest, seeds, conditions):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("complete") is not True or summary.get("baseline") != "frozen_mpc":
        raise ValueError("existing summary is incomplete or belongs to a different baseline")
    if (summary.get("task_manifest_sha256") != manifest_digest or summary.get("expected_seeds") != seeds
            or sorted(summary.get("conditions", [])) != sorted(conditions) or summary.get("split") != "final_test"):
        raise ValueError("existing summary belongs to another evaluation panel")
    recorded = summary.get("runs", [])
    expected = {(report["policy"], report["model_seed"]): report for report in reports}
    if len(recorded) != len(expected) or len({(row["policy"], row["model_seed"]) for row in recorded}) != len(expected):
        raise ValueError("existing summary has missing or duplicate run identities")
    for row in recorded:
        key = (row["policy"], row["model_seed"])
        report = expected.get(key)
        if report is None or any(row.get(field) != report[field] for field in
                                 ("config_sha256", "episodes_sha256", "freeze_sha256")):
            raise ValueError("existing summary input hashes no longer match audited runs")
    if not (directory / "summary.md").is_file():
        raise ValueError("existing summary is missing its Markdown artifact")
    return summary


def build_command(policy, model_seed, output, tasks, frozen, root, device):
    options = frozen["evaluation"]
    common = ["--tasks", str(Path(tasks).resolve()), "--out", str(Path(output).resolve())]
    for key in ("horizon", "disturbance_step", "shift_pixels", "camera_pixels"):
        common += ["--" + key.replace("_", "-"), str(options[key])]
    common += ["--conditions", *options["conditions"]]
    if policy == "pusher_servo":
        return [sys.executable, "-m", "scripts.evaluate_servo", *common, "--gain", str(options["gain"])]
    planner = []
    for key in ("planning_horizon", "candidates", "iterations", "batch_size", "proprio_weight",
                "goal_patch_weight", "goal_patch_count", "predictor_precision"):
        planner += ["--" + key.replace("_", "-"), str(options[key])]
    command = [sys.executable, "-m", "scripts.evaluate_control", *common, *planner,
               "--policy", policy, "--device", device, "--capture-seeds", "10000,10001,10002"]
    if model_seed is not None:
        item = frozen["adapters"][str(model_seed)]
        command += ["--adapter", str(resolve_project_path(item["adapter"], root)), "--model-seed", str(model_seed)]
        if policy == "residual_mpc":
            command += ["--calibration", str(resolve_project_path(item["calibration"], root))]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.freeze, args.tasks, args.out = (path.resolve() for path in (args.freeze, args.tasks, args.out))
    root = Path(__file__).resolve().parents[1]
    frozen, manifest, freeze_digest, manifest_digest = validate_inputs(args.freeze, args.tasks, root)
    options = frozen["evaluation"]
    args.out.mkdir(parents=True, exist_ok=True)
    run_specs = [("pusher_servo", None), ("frozen_mpc", None)]
    for seed in sorted(map(int, frozen["adapters"])):
        run_specs.extend([("adapted_mpc", seed), ("residual_mpc", seed)])
    directories, reports = [], []
    for policy, seed in run_specs:
        name = policy if seed is None else f"{policy}_seed{seed}"
        output = args.out / name
        directories.append(str(output))
        if not output.exists():
            command = build_command(policy, seed, output, args.tasks, frozen, root, args.device)
            print(json.dumps({"starting": name, "command": command}), flush=True)
            # Preserve evidence of an earlier failed attempt; never overwrite its log.
            with (args.out / (name + ".log")).open("x") as log:
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            status = "completed"
        else:
            status = "reused"
        report = validate_completed_run(
            output, policy, seed, freeze_digest, manifest_digest, frozen["final_seeds"], options["conditions"],
            tasks=args.tasks,
        )
        reports.append(report)
        print(json.dumps({status: name}), flush=True)
    summary_dir = args.out / "summary"
    if summary_dir.exists():
        validate_existing_summary(summary_dir, reports, manifest_digest, frozen["final_seeds"], options["conditions"])
        print(json.dumps({"reused": str(summary_dir)}), flush=True)
        return
    command = [sys.executable, "-m", "scripts.summarize_results", *directories, "--baseline", "frozen_mpc",
               "--reference-baseline", "pusher_servo", "--model-seeds",
               ",".join(sorted(frozen["adapters"], key=int)), "--tasks", str(args.tasks), "--out", str(summary_dir)]
    subprocess.run(command, cwd=root, check=True)
    validate_existing_summary(summary_dir, reports, manifest_digest, frozen["final_seeds"], options["conditions"])


if __name__ == "__main__":
    main()
