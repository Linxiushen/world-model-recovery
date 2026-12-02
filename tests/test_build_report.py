"""Report boundaries: missing/mismatched evidence must never look complete."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from scripts.build_report import build_payload, h, public_value, read_json


def training(seed):
    return {"label": f"adapter-seed{seed}", "model_seed": seed, "issues": [],
            "metadata": {"base_identity": {"checkpoint_sha256": "a" * 64}},
            "adapter_sha256": str(seed) * 64, "complete": True}


def summary():
    return {"complete": True, "diagnostics": [], "expected_seeds": [10000, 10001],
            "conditions": ["clean"], "comparisons": {
                "adapted_mpc": {"replicates": {str(seed): {} for seed in range(3)}}},
            "runs": [{"policy": "adapted_mpc", "model_seed": seed,
                      "adapter_sha256": str(seed) * 64} for seed in range(3)]}


class ReportBoundaryTests(unittest.TestCase):
    def test_adapter_mismatch_or_absent_identity_prevents_complete_report(self):
        report = summary()
        inputs = [training(seed) for seed in range(3)]
        self.assertTrue(build_payload(report, inputs, "f" * 64)["complete"])
        report["runs"][1]["adapter_sha256"] = "c" * 64
        mismatch = build_payload(report, inputs, "f" * 64)
        self.assertFalse(mismatch["complete"])
        self.assertTrue(any("评测权重与训练目录不一致" in issue for issue in mismatch["issues"]))
        report["runs"][1]["adapter_sha256"] = None
        missing = build_payload(report, inputs, "f" * 64)
        self.assertFalse(missing["complete"])
        self.assertTrue(any("不能确认训练权重匹配" in issue for issue in missing["issues"]))

    def test_fixture_missing_training_seed_and_upstream_failure_remain_incomplete(self):
        original = summary()
        inputs = [training(seed) for seed in range(3)]
        for change in ({"fixture_only": True}, {"complete": False}, {"diagnostics": [{"issue": "missing run"}]}):
            report = deepcopy(original)
            report.update(change)
            self.assertFalse(build_payload(report, inputs, "f" * 64)["complete"])
        report = deepcopy(original)
        report["comparisons"]["adapted_mpc"]["replicates"].pop("2")
        self.assertFalse(build_payload(report, inputs, "f" * 64)["complete"])

    def test_nonfinite_json_is_rejected_before_render(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for value in ('{"metric": NaN}', '{"metric": 1e999}'):
                path.write_text(value)
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    read_json(path)

    def test_public_paths_and_untrusted_labels_do_not_become_active_markup(self):
        data = {"directory": "/Users/example/private-run", "delta": 0.125,
                "issue": "cannot read /Users/example/private-run/log.json"}
        cleaned = public_value(data)
        self.assertEqual(cleaned["delta"], data["delta"])
        self.assertEqual(cleaned["directory"], "private-run")
        self.assertNotIn("/Users/", cleaned["issue"])
        self.assertEqual(h('<script>alert("x")</script>'), '&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;')


if __name__ == "__main__":
    unittest.main()
