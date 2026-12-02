import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_results import _disturbance_intensity, audit_run, render_markdown, summarize_runs


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


class RunSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tasks = self.root / "tasks"
        self.tasks.mkdir()
        entries = []
        for seed in [300, 301]:
            # Hash audit deliberately does not execute or deserialize a simulator.
            path = self.tasks / f"task_{seed}.npz"
            path.write_bytes(f"deterministic fixture {seed}".encode())
            entries.append({"seed": seed, "status": "verified", "file": path.name,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        dump(self.tasks / "manifest.json", {"complete": True, "failed_seeds": [],
                                             "split": "development", "success_metric": "dino_pose_goal",
                                             "seeds": [300, 301], "tasks": entries})
        self.base = self.make_run("base", "frozen_mpc", None, [False, True])
        self.new0 = self.make_run("new0", "adapted_mpc", 0, [True, True])

    def make_run(self, name, policy, model_seed, outcomes):
        root = self.root / name
        root.mkdir()
        args = {"tasks": str(self.tasks), "seeds": "", "conditions": ["clean"],
                "policy": policy, "model_seed": 0 if model_seed is None else model_seed,
                "adapter": None if model_seed is None else "adapter.pt", "device": "cpu",
                "horizon": 10, "planning_horizon": 2, "candidates": 4, "iterations": 2,
                "batch_size": 2, "proprio_weight": 1.0, "disturbance_step": 0,
                "goal_patch_weight": 0., "goal_patch_count": 32,
                "shift_pixels": 35.0, "camera_pixels": 4.0}
        config = {"args": args, "base": {"checkpoint_sha256": "base", "encoder_sha256": "encoder",
                                         "source_revision": "source", "dino_revision": "dino",
                                         "source_files_sha256": {"env": "envhash"}, "frameskip": 5, "num_hist": 3},
                  "complete": True, "episodes_expected": 2,
                  "adaptation": None if model_seed is None else {"model_seed": model_seed, "train_seeds": [0], "validation_seeds": [100]},
                  "task_manifest_sha256": hashlib.sha256((self.tasks / "manifest.json").read_bytes()).hexdigest()}
        dump(root / "config.json", config)
        rows = []
        for seed, success in zip([300, 301], outcomes):
            # Early success uses one planning call; failure uses the full two.
            calls = 1 if success else 2
            rows.append({"policy": policy, "model_seed": args["model_seed"], "seed": seed,
                         "condition": "clean", "split": "development", "success_metric": "dino_pose_goal",
                         "success": success, "steps": 3 if success else 10,
                         "final_coverage": 0.2, "max_coverage": 0.4,
                         "planning_calls": calls, "model_rollouts": calls * 8, "model_calls": calls * 8,
                         "planning_time_s": calls * 0.1, "elapsed_s": calls * 0.2,
                         "intervention_step": None, "observed_disturbance": False, "rejections": 0,
                         "prediction_errors": [0.1], "final_position_error": 5 if success else 50,
                         "final_angle_error": 0.1})
        (root / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return root

    def summary(self, directories=None, **options):
        return summarize_runs(directories or [self.base, self.new0], baseline="frozen_mpc",
                              bootstrap_samples=100, **options)

    def test_success_early_stop_totals_are_allowed_and_pairing_is_correct(self):
        report = self.summary()
        self.assertTrue(report["complete"], report["diagnostics"])
        group = report["comparisons"]["adapted_mpc"]["replicates"]["0"]["conditions"]["clean"]
        self.assertEqual(group["paired_bootstrap"]["difference"]["delta"], .5)
        self.assertEqual(group["wins"], [300])
        self.assertEqual(group["failure_analysis"]["frozen_mpc"]["failed_seeds"], [300])
        self.assertEqual(group["failure_analysis"]["frozen_mpc"]["failure_criteria"], {"position_tolerance_missed": 1})
        self.assertIn("PASS", render_markdown(report))
        self.assertTrue(report["runs"][0]["pretrained_cli_seed_normalized"])
        json.dumps(report, allow_nan=False)

    def test_one_pretrained_baseline_is_reused_without_pooling_training_seeds(self):
        new1 = self.make_run("new1", "adapted_mpc", 1, [False, False])
        report = self.summary([self.base, self.new0, new1], expected_model_seeds=[0, 1])
        self.assertTrue(report["complete"], report["diagnostics"])
        comparison = report["comparisons"]["adapted_mpc"]
        self.assertEqual(set(comparison["replicates"]), {"0", "1"})
        for group in comparison["replicates"].values():
            self.assertIsNone(group["baseline_model_seed"])
            self.assertEqual(group["conditions"]["clean"]["paired_bootstrap"]["n_pairs"], 2)
        across = comparison["across_training_seeds_descriptive"]["clean"]
        self.assertEqual(across["mean_delta"], 0)
        self.assertNotIn("ci95", across)

    def test_incomplete_config_and_missing_grid_are_flagged(self):
        config_path = self.new0 / "config.json"
        config = json.loads(config_path.read_text())
        config["complete"] = False
        dump(config_path, config)
        episode_path = self.new0 / "episodes.jsonl"
        episode_path.write_text(episode_path.read_text().splitlines()[0] + "\n")
        report = self.summary()
        self.assertFalse(report["complete"])
        issues = [item["issue"] for item in report["diagnostics"]]
        self.assertIn("config is not marked complete", issues)
        self.assertIn("missing or duplicate configured episode", issues)

    def test_per_call_budget_mismatch_is_not_hidden_by_equal_total(self):
        config_path = self.new0 / "config.json"
        config = json.loads(config_path.read_text())
        config["args"]["candidates"] = 8
        dump(config_path, config)
        report = self.summary()
        self.assertFalse(report["complete"])
        self.assertTrue(any("per-call planning budget" in item["issue"] for item in report["diagnostics"]))
        self.assertTrue(any("model_rollouts differs" in item["issue"] for item in report["diagnostics"]))

    def test_patch_loss_ablation_must_match_for_primary_model_comparison(self):
        path = self.new0 / "config.json"
        config = json.loads(path.read_text())
        config["args"]["goal_patch_weight"] = .5
        dump(path, config)
        report = self.summary()
        self.assertFalse(report["complete"])
        self.assertTrue(any("per-call planning budget" in item["issue"] for item in report["diagnostics"]))

    def test_legacy_precision_defaults_to_fp32_and_mixed_precision_is_not_matched(self):
        self.assertEqual(self.summary()["budget"]["predictor_precision"], "fp32")
        path = self.new0 / "config.json"
        config = json.loads(path.read_text())
        config["args"]["predictor_precision"] = "fp16"
        dump(path, config)
        report = self.summary()
        self.assertFalse(report["complete"])
        self.assertTrue(any("per-call planning budget" in item["issue"] for item in report["diagnostics"]))

    def test_task_content_and_manifest_tampering_are_detected(self):
        (self.tasks / "task_300.npz").write_bytes(b"changed")
        manifest_path = self.tasks / "manifest.json"
        manifest_path.write_text(manifest_path.read_text() + "\n")
        report = self.summary()
        self.assertFalse(report["complete"])
        issues = [item["issue"] for item in report["diagnostics"]]
        self.assertIn("task file missing or hash mismatch", issues)
        self.assertIn("live task manifest hash differs from recorded run", issues)

    def test_requested_missing_training_replicate_is_not_silently_dropped(self):
        report = self.summary(expected_model_seeds=[0, 1, 2])
        self.assertFalse(report["complete"])
        missing = [item["model_seed"] for item in report["diagnostics"]
                   if item["issue"] == "missing declared candidate training seed"]
        self.assertEqual(missing, [1, 2])

    def test_adaptation_split_overlap_is_rejected(self):
        config_path = self.new0 / "config.json"
        config = json.loads(config_path.read_text())
        config["adaptation"]["train_seeds"] = [300]
        dump(config_path, config)
        report = self.summary()
        self.assertFalse(report["complete"])
        self.assertTrue(any("overlap recorded adaptation" in item["issue"] for item in report["diagnostics"]))

    def test_duplicate_run_records_do_not_create_extra_sample_size(self):
        report = self.summary([self.base, self.new0, self.new0])
        self.assertFalse(report["complete"])
        group = report["comparisons"]["adapted_mpc"]["replicates"]["0"]["conditions"]["clean"]
        self.assertEqual(group["paired_bootstrap"]["n_pairs"], 0)

    def test_no_model_reference_is_descriptive_and_does_not_relax_cem_budget(self):
        servo = self.make_run("servo", "pusher_servo", None, [False, False])
        config_path = servo / "config.json"
        config = json.loads(config_path.read_text())
        config["policy"] = config["args"].pop("policy")
        for key in ("model_seed", "adapter", "planning_horizon", "candidates", "iterations", "batch_size", "proprio_weight"):
            config["args"].pop(key)
        config.pop("base")
        config.pop("episodes_expected")
        dump(config_path, config)
        path = servo / "episodes.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.update(model_seed=None, planning_calls=0, model_calls=0, model_rollouts=0, planning_time_s=0.)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = self.summary([servo, self.base, self.new0], reference_baseline="pusher_servo")
        self.assertTrue(report["complete"], report["diagnostics"])
        self.assertNotIn("pusher_servo", report["comparisons"])
        reference = report["reference_baselines"]["pusher_servo"]
        self.assertFalse(reference["matched_compute"])
        self.assertEqual(reference["conditions"]["clean"]["summary"]["success"]["rate"], 0)
        self.assertIn("Descriptive no-model references", render_markdown(report))
        self.assertFalse(self.summary([servo, self.base, self.new0])["complete"])

    def test_shift_intensity_keeps_weak_and_unknown_assigned_events(self):
        rows = [{"condition": "block_shift", "actual_shift_pixels": value} for value in [.073, 30., 35., None]]
        rows.append({"condition": "camera_shift", "actual_shift_pixels": 4.})
        report = _disturbance_intensity(rows)
        self.assertEqual(report["assigned_episodes"], 4)
        self.assertEqual(report["recorded_episodes"], 3)
        self.assertEqual(report["actual_shift_unknown"], 1)
        self.assertEqual(report["effective_count"], 2)
        self.assertEqual(report["weak_recorded_count"], 1)
        self.assertEqual(report["actual_shift_pixels"], {"min": .073, "median": 30., "max": 35.})

    def test_explicit_pilot_subset_does_not_flag_other_valid_run_episodes(self):
        report = self.summary(expected_seeds=[300])
        self.assertTrue(report["complete"], report["diagnostics"])
        group = report["comparisons"]["adapted_mpc"]["replicates"]["0"]["conditions"]["clean"]
        self.assertEqual(group["paired_seed_ids"], [300])


if __name__ == "__main__":
    unittest.main()
