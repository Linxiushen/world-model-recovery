"""Tests for collecting existing diagnostics without changing their results."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("posthoc_collect", HERE / "collect.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class CollectionTests(unittest.TestCase):
    def test_expected_grid_has_seven_runs_and_no_servo(self):
        runs = collector.expected_runs({"adapters": {"0": {}, "1": {}, "2": {}}})
        self.assertEqual(len(runs), 7)
        self.assertEqual(len({item[0] for item in runs}), 7)
        self.assertNotIn("pusher_servo", [item[1] for item in runs])

    def test_collection_preserves_strict_mismatch_and_version(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "receipt.json").write_text("{}")
            (output / "provenance-audit.json").write_text("{}")
            (output / "failures.json").write_text('{"run_errors": []}')
            record = {"run": "original", "policy": "frozen_mpc", "model_seed": None,
                      "seed": 1, "condition": "block_shift", "status": "replay_mismatch",
                      "recorded_primary_success": False, "replay_verified": False, "hold": None,
                      "mismatches": [{"field": "coverage", "expected": 0.1, "actual": 0.10000000000000002}]}
            completed = {"frozen_mpc": {"output": output, "records": [record],
                         "receipt": {"diagnostic_source_sha256": "original-version"}}}
            freeze = {"adapters": {}, "final_seeds": [1], "evaluation": {"conditions": ["block_shift"]}}
            summary = collector.write_collection(output, completed, [], freeze, "freeze", final_verified=True)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["diagnostic_unknown_or_mismatch"], 1)
            saved = json.loads((output / "collection-episodes.jsonl").read_text())
            self.assertEqual(saved["mismatches"], record["mismatches"])
            self.assertEqual(saved["diagnostic_source_sha256"], "original-version")
            self.assertEqual(summary["groups"][0]["assigned"], 1)

    def test_final_receipt_mutation_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            receipt = output / "receipt.json"
            receipt.write_bytes(b"before")
            completed = {"run": {"output": output, "collection_input_hashes": {
                "receipt.json": collector.diagnostic.digest(receipt.read_bytes())}}}
            receipt.write_bytes(b"after")
            with self.assertRaisesRegex(ValueError, "receipt/audit changed"):
                collector.verify_collection_inputs(completed, "freeze")

    def test_final_validation_reaudits_earlier_trace_and_capture_inputs(self):
        item = {"output": Path("unused"), "run": {}, "records": [], "collection_input_hashes": {}}
        with patch.object(collector, "audit_existing", side_effect=ValueError("original trace changed")) as audit:
            with self.assertRaisesRegex(ValueError, "trace changed"):
                collector.verify_collection_inputs({"run": item}, "freeze")
            audit.assert_called_once_with(item["output"], item["run"], "freeze", write_audit=False)


if __name__ == "__main__":
    unittest.main()
