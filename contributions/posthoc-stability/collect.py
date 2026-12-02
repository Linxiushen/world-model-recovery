"""Process completed frozen runs and collect all 630 supplementary diagnostics.

--watch keeps this current local process alive until the requested matrix is
complete; it does not schedule a job, start controllers or access GPU models.
Existing diagnoses are audited and retained, never rerun to remove mismatches.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import diagnose as diagnostic


def expected_runs(freeze):
    result = [("frozen_mpc", "frozen_mpc", None)]
    for seed in sorted(int(value) for value in freeze["adapters"]):
        for policy in ("adapted_mpc", "residual_mpc"):
            result.append((f"{policy}_seed{seed}", policy, seed))
    return result


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def audit_existing(output, run, freeze_sha, *, write_audit=True):
    """Validate old and new output without repeating physics or changing labels."""
    receipt_path = output / "receipt.json"
    receipt_bytes = receipt_path.read_bytes()
    receipt = diagnostic.read_json_bytes(receipt_bytes)
    if receipt.get("complete") is not True or receipt.get("inputs_unchanged") is not True:
        raise ValueError(f"diagnostic incomplete or had changed inputs: {output}")
    if receipt["label"] != "final" or receipt["freeze_sha256"] != freeze_sha:
        raise ValueError("existing diagnostic label/freeze differs")
    archived_source = output / "diagnostic-source.py"
    if diagnostic.digest(archived_source.read_bytes()) != receipt["diagnostic_source_sha256"]:
        raise ValueError("archived diagnostic source differs from recorded hash")
    for name, expected in receipt["output_hashes"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output) or diagnostic.digest(path.read_bytes()) != expected:
            raise ValueError(f"diagnostic output changed: {name}")
    source_changes = []
    for name, before in receipt["input_hashes"].items():
        path = diagnostic.rooted_path(name)
        data = path.read_bytes() if path.is_file() else None
        after = {"exists": data is not None, "sha256": diagnostic.digest(data) if data is not None else None,
                 "bytes": len(data) if data is not None else None}
        if before != after:
            if path.is_relative_to(Path(__file__).resolve().parent) and path.suffix == ".py":
                # Historical analysis versions are preserved, not misrepresented as current.
                source_changes.append({"path": name, "recorded": before, "current": after})
            else:
                raise ValueError(f"original diagnostic input changed: {name}")
    records = [diagnostic.read_json_bytes(line) for line in (output / "episodes.jsonl").read_bytes().splitlines() if line.strip()]
    expected = {(seed, condition) for seed in run["seeds"] for condition in run["conditions"]}
    keys = [(record["seed"], record["condition"]) for record in records]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("diagnostic output lost or duplicated assigned cases")
    for record in records:
        if record["policy"] != run["policy"] or record["model_seed"] != run["args"].get("model_seed"):
            raise ValueError("diagnostic output policy/seed differs from run")
        if record["status"] == "hold_measured" and not record["replay_verified"]:
            raise ValueError("unverified replay has a hold result")
    audit = {"schema": "posthoc_provenance_audit_v1", "complete": True,
             "created_utc": datetime.now(timezone.utc).isoformat(),
             "freeze_sha256": freeze_sha, "original_receipt_sha256": diagnostic.digest(receipt_bytes),
             "original_diagnostic_source_sha256": receipt["diagnostic_source_sha256"],
             "strict_identity_checker_sha256": diagnostic.digest(Path(diagnostic.__file__).read_bytes()),
             "collector_source_sha256": diagnostic.digest(Path(__file__).read_bytes()),
             "run_config_sha256": diagnostic.digest((run["path"] / "config.json").read_bytes()),
             "full_frozen_model_adapter_calibration_and_source_identity_verified": True,
             "original_result_outputs_and_nonanalysis_inputs_unchanged": True,
             "historical_analysis_source_changes": source_changes,
             "diagnostic_replayed_again": False,
             "note": "The original analysis version and every mismatch remain intact. This later audit strengthens provenance checks only."}
    if write_audit:
        atomic_json(output / "provenance-audit.json", audit)
    return records, receipt, audit


def verify_collection_inputs(completed, freeze_sha):
    """Recheck every archived input/output before the final collection is accepted."""
    for name, item in completed.items():
        for filename, expected in item["collection_input_hashes"].items():
            if diagnostic.digest((item["output"] / filename).read_bytes()) != expected:
                raise ValueError(f"collected receipt/audit changed: {name}/{filename}")
        records, _, _ = audit_existing(item["output"], item["run"], freeze_sha, write_audit=False)
        if records != item["records"]:
            raise ValueError(f"collected episode data changed: {name}")


def write_collection(out, completed, pending, freeze, freeze_sha, error=None, *, final_verified=False):
    records, versions, run_errors = [], [], []
    for name in sorted(completed):
        item = completed[name]
        for original in item["records"]:
            record = dict(original)
            record["diagnostic_source_sha256"] = item["receipt"]["diagnostic_source_sha256"]
            record["diagnostic_output"] = diagnostic.display_path(item["output"])
            records.append(record)
        versions.append({"run": name, "diagnostic_output": diagnostic.display_path(item["output"]),
                         "diagnostic_source_sha256": item["receipt"]["diagnostic_source_sha256"],
                         "receipt_sha256": diagnostic.digest((item["output"] / "receipt.json").read_bytes()),
                         "provenance_audit_sha256": diagnostic.digest((item["output"] / "provenance-audit.json").read_bytes())})
        failures = diagnostic.read_json_bytes((item["output"] / "failures.json").read_bytes())
        run_errors.extend({"run_name": name, **entry} for entry in failures.get("run_errors", []))
    unknown = [record for record in records if record["status"] not in {"hold_measured", "not_primary_success"}]
    expected_count = len(expected_runs(freeze)) * len(freeze["final_seeds"]) * len(freeze["evaluation"]["conditions"])
    summary = {"schema": "posthoc_first_hit_stability_collection_v1", "label": "final",
               "complete": final_verified and not pending and error is None and len(records) == expected_count,
               "final_integrity_verified": final_verified,
               "created_utc": datetime.now(timezone.utc).isoformat(), "freeze_sha256": freeze_sha,
               "expected_assigned": expected_count, "processed_assigned": len(records),
               "pending_runs": pending, "processing_error": error,
               "diagnostic_unknown_or_mismatch": len(unknown), "run_errors": run_errors,
               "inputs_unchanged": error is None, "groups": diagnostic.summarize(records),
               "diagnostic_versions": versions, "limitations": diagnostic.LIMITATIONS,
               "version_note": "The first frozen_mpc analysis used the archived initial implementation; later versions strengthened identity/JSONL audit only. Existing episodes were not rerun or relabeled and their strict mismatches are retained.",
               "excluded_policy": {"policy": "pusher_servo", "reason": "no saved action traces", "not_in_learned_assigned_count": True}}
    out.mkdir(parents=True, exist_ok=True)
    episodes_tmp = out / "collection-episodes.jsonl.tmp"
    episodes_tmp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records))
    episodes_tmp.replace(out / "collection-episodes.jsonl")
    atomic_json(out / "collection-failures.json", {"diagnostic_failures": unknown,
        "recorded_primary_failures": [{key: row[key] for key in ("run", "policy", "model_seed", "seed", "condition", "status")}
            for row in records if row["recorded_primary_success"] is False], "run_errors": run_errors})
    report = diagnostic.markdown_report(summary)
    report += "\n" + summary["version_note"] + "\n"
    report += f"\nProcessed {len(records)}/{expected_count} assigned learned-policy episodes. Pending: {', '.join(pending) or 'none'}.\n"
    report += "\nCollection data: `collection-episodes.jsonl`, `collection-failures.json`, `collection-summary.json`. Each run's receipt and provenance audit remain in its subdirectory.\n"
    (out / "COLLECTION_REPORT.md").write_text(report)
    summary["collection_output_hashes"] = {name: diagnostic.digest((out / name).read_bytes()) for name in
                                            ("collection-episodes.jsonl", "collection-failures.json", "COLLECTION_REPORT.md")}
    atomic_json(out / "collection-summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args(argv)
    if not 1 <= args.poll_seconds <= 60:
        parser.error("poll-seconds must be between 1 and 60")
    freeze_path, run_root, out = args.freeze.resolve(), args.run_root.resolve(), args.out_root.resolve()
    if out == run_root or out.is_relative_to(run_root):
        raise ValueError("collection outputs must be outside the original primary run tree")
    inputs = diagnostic.Inputs()
    freeze_bytes = inputs.read(freeze_path)
    freeze, freeze_sha = diagnostic.read_json_bytes(freeze_bytes), diagnostic.digest(freeze_bytes)
    if freeze.get("complete") is not True:
        raise ValueError("freeze incomplete")
    for name, expected in freeze["source_hashes"].items():
        if diagnostic.digest(inputs.read(diagnostic.ROOT / name)) != expected:
            raise ValueError(f"frozen source changed: {name}")
    completed = {}
    requested = expected_runs(freeze)
    out.mkdir(parents=True, exist_ok=True)
    while True:
        changed = False
        pending = [name for name, _, _ in requested if name not in completed]
        try:
            for name, policy, model_seed in requested:
                if name in completed:
                    continue
                path, target = run_root / name, out / name
                config_path = path / "config.json"
                if not config_path.is_file():
                    continue
                try:
                    status = diagnostic.read_json_bytes(config_path.read_bytes())
                except ValueError:
                    continue  # A final atomic completion marker may be getting written.
                if status.get("complete") is not True:
                    continue
                run = diagnostic.load_run(path, inputs, freeze, freeze_sha, "final")
                if run["policy"] != policy or run["args"].get("model_seed") != model_seed:
                    raise ValueError(f"run directory identity differs: {name}")
                if not target.exists():
                    log_path = out / f"{name}.log"
                    with log_path.open("xb") as log:
                        result = subprocess.run([sys.executable, "-B", str(Path(diagnostic.__file__).resolve()),
                            "--runs", str(path), "--freeze", str(freeze_path), "--label", "final", "--out", str(target)],
                            cwd=diagnostic.ROOT, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode not in (0, 2):
                        raise ValueError(f"diagnostic failed before a complete inventory: {name}; see {log_path}")
                records, receipt, audit = audit_existing(target, run, freeze_sha)
                completed[name] = {"records": records, "receipt": receipt, "audit": audit, "output": target,
                                   "run": run, "collection_input_hashes": {
                                       filename: diagnostic.digest((target / filename).read_bytes())
                                       for filename in ("receipt.json", "provenance-audit.json")}}
                pending.remove(name)
                changed = True
                current = write_collection(out, completed, pending, freeze, freeze_sha)
                print(json.dumps({"completed_run": name, "processed_assigned": current["processed_assigned"],
                                  "unknown_or_mismatch": current["diagnostic_unknown_or_mismatch"], "pending": pending}), flush=True)
            if inputs.changed():
                raise ValueError("frozen source or completed run input changed during collection")
            if not pending:
                verify_collection_inputs(completed, freeze_sha)
                final = write_collection(out, completed, pending, freeze, freeze_sha, final_verified=True)
                print(json.dumps({"collection_complete": True, "processed_assigned": final["processed_assigned"]}), flush=True)
                return 0
        except Exception as exc:
            write_collection(out, completed, pending, freeze, freeze_sha, f"{type(exc).__name__}: {exc}")
            raise
        if not changed:
            summary = write_collection(out, completed, pending, freeze, freeze_sha)
        if not args.watch:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
