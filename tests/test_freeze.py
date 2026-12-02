import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.freeze_experiment import create_freeze
from scripts.summarize_results import _verify_recorded_freeze
from scripts.run_frozen_evaluation import build_command, validate_completed_run, validate_existing_summary, validate_inputs
from wm_recovery.provenance import (
    FINAL_SEEDS, UPSTREAM_SOURCE_FILES, sha256, validate_freeze, verify_frozen_generation,
    freeze_binding, resolve_project_path, validate_adapter_inference, verify_frozen_run, verify_frozen_runtime,
)


class FreezeContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("wm_recovery/p.py", "scripts/eval.py", "integrations/dino_wm/attention.py", "pyproject.toml", "uv.lock"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# immutable fixture\n")
        for name in UPSTREAM_SOURCE_FILES:
            path = self.root / ".cache/dino_wm" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# pinned upstream fixture\n")
        self.identity = {
            "checkpoint_sha256": "a" * 64, "encoder_sha256": "b" * 64,
            "source_revision": "c" * 40, "dino_revision": "d" * 40,
            "frameskip": 5, "num_hist": 3, "image_size": 224,
        }
        self.evaluation = {
            "horizon": 75, "planning_horizon": 2, "candidates": 16, "iterations": 2,
            "batch_size": 8, "proprio_weight": .2, "gain": .25,
            "goal_patch_weight": 0., "goal_patch_count": 32,
            "predictor_precision": "fp32",
            "conditions": ["clean", "block_shift", "camera_shift"],
            "disturbance_step": 0, "shift_pixels": 35., "camera_pixels": 4.,
        }
        self.adapters, self.calibrations = [], []
        for seed in range(3):
            metadata = {
                "base_identity": self.identity, "base_checkpoint_sha256": "a" * 64,
                "base_encoder_sha256": "b" * 64, "model_seed": seed, "selected_epoch": 3,
                "train_seeds": [0, 1], "validation_seeds": [100, 101],
                "train_cache_manifest_sha256": "1" * 64, "validation_cache_manifest_sha256": "2" * 64,
                "attention_backend": "sdpa",
                "adapted_layers": ["predictor.layer0", "predictor.layer1"],
            }
            adapter = self.root / f"adapter-{seed}.json"
            adapter.write_text(json.dumps({"metadata": metadata}))
            calibration = {
                "schema": "observed_forecast_residual_alarm_v1", "complete": True,
                "split": "calibration", "seeds": [200, 201], "adapter_sha256": sha256(adapter),
                "base_identity": self.identity, "base_checkpoint_sha256": "a" * 64,
                "base_encoder_sha256": "b" * 64, "cache_manifest_sha256": "3" * 64,
                "attention_backend": "sdpa", "quantile": .95, "n_windows": 20,
                "visual_residual_threshold": .1,
                "adapter_merged_for_inference": True, "merged_lora_layers": ["predictor.layer0", "predictor.layer1"],
            }
            calpath = self.root / f"calibration-{seed}.json"
            calpath.write_text(json.dumps(calibration))
            self.adapters.append(adapter)
            self.calibrations.append(calpath)
        self.frozen = self.create()
        self.freeze_path = self.root / "freeze.json"
        self.freeze_path.write_text(json.dumps(self.frozen))
        self.manifest = {"split": "final_test", "seeds": FINAL_SEEDS,
                         "freeze_manifest": {"path": str(self.freeze_path), "sha256": sha256(self.freeze_path)}}
        self.runtime = {**self.identity, "attention_backend": "sdpa",
                        "source_files_sha256": self.frozen["upstream_source_hashes"],
                        "attention_implementation_sha256": sha256(self.root / "integrations/dino_wm/attention.py")}

    def create(self, adapters=None, calibrations=None, evaluation=None):
        return create_freeze(
            self.adapters if adapters is None else adapters,
            self.calibrations if calibrations is None else calibrations,
            self.evaluation if evaluation is None else evaluation, self.root,
            metadata_loader=lambda path: json.loads(path.read_text())["metadata"],
        )

    def args(self, policy="frozen_mpc", **extra):
        values = {**self.evaluation, "policy": policy, "model_seed": None, "adapter": None, "calibration": None}
        values.update(extra)
        return SimpleNamespace(**values)

    def alter_calibration(self, field, value):
        path = self.calibrations[0]
        data = json.loads(path.read_text())
        data[field] = value
        path.write_text(json.dumps(data))

    def test_valid_generation_execution_and_runtime_bind_to_same_freeze(self):
        expected = sha256(self.freeze_path)
        self.assertEqual(verify_frozen_generation(self.freeze_path, FINAL_SEEDS, self.root, size=224), expected)
        self.assertEqual(verify_frozen_run(self.manifest, self.args(), self.root), expected)
        self.assertEqual(verify_frozen_runtime(self.manifest, self.runtime, self.root), expected)
        self.assertEqual(verify_frozen_run(self.manifest, self.args("adapted_mpc", model_seed=1,
                                                                   adapter=self.adapters[1]), self.root), expected)
        self.assertEqual(verify_frozen_run(self.manifest, self.args("residual_mpc", model_seed=2,
                                                                   adapter=self.adapters[2], calibration=self.calibrations[2]), self.root), expected)
        self.assertEqual(verify_frozen_run(self.manifest, self.args("pusher_servo"), self.root), expected)

    def test_final_generation_rejects_partial_seed_panel_and_changed_image_size(self):
        with self.assertRaisesRegex(ValueError, "seeds/size"):
            verify_frozen_generation(self.freeze_path, FINAL_SEEDS[:1], self.root, size=224)
        with self.assertRaisesRegex(ValueError, "seeds/size"):
            verify_frozen_generation(self.freeze_path, FINAL_SEEDS, self.root, size=64)

    def test_source_change_blocks_generation_and_control(self):
        (self.root / "scripts/eval.py").write_text("# changed implementation\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            verify_frozen_generation(self.freeze_path, FINAL_SEEDS, self.root, size=224)
        with self.assertRaisesRegex(ValueError, "source changed"):
            verify_frozen_run(self.manifest, self.args(), self.root)

    def test_new_source_is_detected_by_inventory(self):
        (self.root / "scripts/extra.py").write_text("# new runtime module\n")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            verify_frozen_run(self.manifest, self.args(), self.root)

    def test_mutated_freeze_binding_is_rejected(self):
        self.freeze_path.write_text(self.freeze_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "manifest missing or changed"):
            verify_frozen_run(self.manifest, self.args(), self.root)

    def test_runtime_encoder_and_attention_identity_are_checked_for_frozen_baseline(self):
        with self.assertRaisesRegex(ValueError, "model/encoder"):
            verify_frozen_runtime(self.manifest, dict(self.runtime, encoder_sha256="e" * 64), self.root)
        with self.assertRaisesRegex(ValueError, "attention execution"):
            verify_frozen_runtime(self.manifest, dict(self.runtime, attention_backend="upstream"), self.root)

    def test_upstream_source_drift_is_not_hidden_by_constant_revision(self):
        runtime = copy.deepcopy(self.runtime)
        runtime["source_files_sha256"]["models/vit.py"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "upstream implementation"):
            verify_frozen_runtime(self.manifest, runtime, self.root)
        (self.root / ".cache/dino_wm/models/vit.py").write_text("# accidental local upstream edit\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            verify_frozen_generation(self.freeze_path, FINAL_SEEDS, self.root, size=224)

    def test_policy_budget_and_calibration_cannot_change_after_freeze(self):
        with self.assertRaisesRegex(ValueError, "option differs.*candidates"):
            verify_frozen_run(self.manifest, self.args(candidates=24), self.root)
        with self.assertRaisesRegex(ValueError, "option differs.*goal_patch_weight"):
            verify_frozen_run(self.manifest, self.args(goal_patch_weight=.5), self.root)
        with self.assertRaisesRegex(ValueError, "option differs.*predictor_precision"):
            verify_frozen_run(self.manifest, self.args(predictor_precision="fp16"), self.root)
        with self.assertRaisesRegex(ValueError, "baseline cannot"):
            verify_frozen_run(self.manifest, self.args(adapter=self.adapters[0]), self.root)
        with self.assertRaisesRegex(ValueError, "non-alarm"):
            verify_frozen_run(self.manifest, self.args("adapted_mpc", model_seed=0,
                              adapter=self.adapters[0], calibration=self.calibrations[0]), self.root)
        self.calibrations[0].write_text("{}")
        with self.assertRaisesRegex(ValueError, "calibration differs"):
            verify_frozen_run(self.manifest, self.args("residual_mpc", model_seed=0,
                              adapter=self.adapters[0], calibration=self.calibrations[0]), self.root)

    def test_freeze_requires_three_declared_training_replicates(self):
        with self.assertRaisesRegex(ValueError, "seeds 0, 1 and 2"):
            self.create(self.adapters[:2], self.calibrations[:2])
        with self.assertRaisesRegex(ValueError, "duplicate training seed"):
            self.create([self.adapters[0]] * 3, [self.calibrations[0]] * 3)

    def test_calibration_cannot_share_training_or_final_seeds(self):
        self.alter_calibration("seeds", [0])
        with self.assertRaisesRegex(ValueError, "partitions overlap"):
            self.create()
        self.alter_calibration("seeds", [10000])
        with self.assertRaisesRegex(ValueError, "final seed leakage"):
            self.create()

    def test_calibration_threshold_and_completion_are_validated(self):
        self.alter_calibration("visual_residual_threshold", float("nan"))
        with self.assertRaisesRegex(ValueError, "invalid calibration"):
            self.create()
        self.alter_calibration("visual_residual_threshold", .1)
        self.alter_calibration("complete", False)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.create()

    def test_old_unmerged_calibration_and_partial_merge_are_rejected(self):
        self.alter_calibration("adapter_merged_for_inference", False)
        with self.assertRaisesRegex(ValueError, "merge must cover"):
            self.create()
        metadata = self.frozen["adapters"]["0"]["metadata"]
        with self.assertRaisesRegex(ValueError, "merge must cover"):
            validate_adapter_inference(metadata, True, ["predictor.layer0"])
        validate_adapter_inference(metadata, True, ["predictor.layer1", "predictor.layer0"])

    def test_calibration_precision_must_match_final_execution_for_all_training_seeds(self):
        self.assertEqual(self.frozen["evaluation"]["predictor_precision"], "fp32")
        self.assertTrue(self.frozen["adapters"]["0"]["calibration_precision_defaulted_from_legacy_fp32"])
        with self.assertRaisesRegex(ValueError, "precision differs"):
            self.create(evaluation=dict(self.evaluation, predictor_precision="fp16"))
        for path in self.calibrations:
            data = json.loads(path.read_text())
            data["predictor_precision"] = "fp16"
            path.write_text(json.dumps(data))
        frozen = self.create(evaluation=dict(self.evaluation, predictor_precision="fp16"))
        self.assertEqual({item["calibration_identity"]["predictor_precision"] for item in frozen["adapters"].values()}, {"fp16"})
        with self.assertRaisesRegex(ValueError, "unsupported frozen predictor precision"):
            self.create(evaluation=dict(self.evaluation, predictor_precision="bf16"))

    def test_artifact_substitution_is_rejected(self):
        self.adapters[0].write_text(self.adapters[0].read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "different adapter"):
            self.create()

    def test_replicate_data_differences_and_invalid_disturbances_are_rejected(self):
        self.alter_calibration("seeds", [202])
        with self.assertRaisesRegex(ValueError, "same train/validation/calibration data"):
            self.create()
        with self.assertRaisesRegex(ValueError, "before the episode horizon"):
            self.create(evaluation=dict(self.evaluation, disturbance_step=75))
        with self.assertRaisesRegex(ValueError, "patch weight"):
            self.create(evaluation=dict(self.evaluation, goal_patch_weight=1.1))

    def test_development_does_not_require_final_freeze(self):
        self.assertIsNone(verify_frozen_run({"split": "development"}, self.args(), self.root))
        self.assertIsNone(verify_frozen_runtime({"split": "development"}, {}, self.root))

    def test_new_freeze_is_rejected_after_final_tasks_have_been_opened(self):
        path = self.root / "artifacts/final-task-attempt/manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"split": "final_test", "complete": False, "seeds": FINAL_SEEDS}))
        with self.assertRaisesRegex(ValueError, "already accessed"):
            self.create()

    def test_final_manifest_in_public_results_also_blocks_new_freeze(self):
        path = self.root / "results/2026-12-01/tasks-final/manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"split": "final_test", "complete": True, "seeds": FINAL_SEEDS}))
        with self.assertRaisesRegex(ValueError, "already accessed.*results"):
            self.create()

    def test_summary_checks_recorded_freeze_without_relying_on_live_source(self):
        config = {"freeze_sha256": sha256(self.freeze_path), "args": self.evaluation,
                  "base": self.runtime, "adapter_sha256": None, "calibration_sha256": None, "threshold": None,
                  "source_hashes": {name: value for name, value in self.frozen["source_hashes"].items()
                                    if name.endswith(".py") and not name.startswith(".cache/")}}
        _verify_recorded_freeze(config, self.manifest, "frozen_mpc")
        (self.root / "scripts/eval.py").write_text("# reporting after a later checkout change\n")
        _verify_recorded_freeze(config, self.manifest, "frozen_mpc")
        config["freeze_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "freeze binding"):
            _verify_recorded_freeze(config, self.manifest, "frozen_mpc")

    def test_project_relative_freeze_and_artifact_paths_survive_relocation(self):
        manifest = dict(self.manifest, freeze_manifest=freeze_binding(self.freeze_path, self.root))
        self.assertEqual(manifest["freeze_manifest"]["path"], "freeze.json")
        self.assertEqual(self.frozen["adapters"]["0"]["adapter"], "adapter-0.json")
        with tempfile.TemporaryDirectory() as destination:
            relocated = Path(destination) / "copied-project"
            shutil.copytree(self.root, relocated)
            self.freeze_path.unlink()
            adapter = resolve_project_path(self.frozen["adapters"]["0"]["adapter"], relocated)
            self.assertEqual(verify_frozen_run(manifest, self.args("adapted_mpc", model_seed=0, adapter=adapter), relocated),
                             manifest["freeze_manifest"]["sha256"])
            self.assertEqual(verify_frozen_runtime(manifest, self.runtime, relocated), manifest["freeze_manifest"]["sha256"])

    def make_final_task_fixture(self):
        """Synthetic hash-only files; never generate or load actual final images."""
        tasks = self.root / "artifacts/tasks-final-fixture"
        tasks.mkdir(parents=True)
        entries = []
        for seed in FINAL_SEEDS:
            path = tasks / f"task_{seed}.npz"
            path.write_bytes(f"synthetic hash fixture {seed}".encode())
            entries.append({"seed": seed, "file": path.name, "sha256": sha256(path), "status": "verified"})
        manifest = {**self.manifest, "size": 224, "complete": True, "failed_seeds": [], "tasks": entries,
                    "success_metric": "dino_pose_goal"}
        (tasks / "manifest.json").write_text(json.dumps(manifest))
        return tasks, manifest

    def make_completed_run_fixture(self):
        tasks, manifest = self.make_final_task_fixture()
        output = self.root / "final-results/frozen_mpc"
        output.mkdir(parents=True)
        config = {"complete": True, "freeze_sha256": sha256(self.freeze_path),
                  "args": {**self.evaluation, "tasks": str(tasks), "policy": "frozen_mpc", "model_seed": None,
                           "adapter": None, "calibration": None, "device": "cpu", "seeds": ""},
                  "base": self.runtime, "adaptation": None, "adapter_sha256": None, "calibration_sha256": None,
                  "threshold": None, "task_manifest_sha256": sha256(tasks / "manifest.json"), "episodes_expected": 90,
                  "source_hashes": {name: value for name, value in self.frozen["source_hashes"].items()
                                    if name.endswith(".py") and not name.startswith(".cache/")}}
        (output / "config.json").write_text(json.dumps(config))
        rows = []
        for seed in FINAL_SEEDS:
            for condition in self.evaluation["conditions"]:
                rows.append({"policy": "frozen_mpc", "model_seed": None, "seed": seed, "condition": condition,
                             "split": "final_test", "success_metric": "dino_pose_goal", "success": True,
                             "steps": 3, "final_coverage": .2, "max_coverage": .3, "planning_calls": 1,
                             "model_rollouts": 32, "model_calls": 8, "planning_time_s": .1, "elapsed_s": .2,
                             "rejections": 0, "intervention_step": None if condition == "clean" else 0,
                             "observed_disturbance": condition != "clean", "prediction_errors": [],
                             "final_position_error": 5., "final_angle_error": .1})
        (output / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return tasks, manifest, output

    def test_runner_checks_freeze_binding_and_all_task_hashes_before_launch(self):
        tasks, manifest = self.make_final_task_fixture()
        result = validate_inputs(self.freeze_path, tasks, self.root)
        self.assertEqual(result[2], self.manifest["freeze_manifest"]["sha256"])
        other = self.root / "other-freeze.json"
        other.write_text(json.dumps(dict(self.frozen, created_utc="different recording")))
        with self.assertRaisesRegex(ValueError, "task-bound freeze"):
            validate_inputs(other, tasks, self.root)
        (tasks / manifest["tasks"][0]["file"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact.*changed"):
            validate_inputs(self.freeze_path, tasks, self.root)

    def test_runner_resume_audits_rows_and_exact_policy_identity(self):
        tasks, manifest, output = self.make_completed_run_fixture()
        options = (sha256(self.freeze_path), sha256(tasks / "manifest.json"), FINAL_SEEDS, self.evaluation["conditions"])
        report = validate_completed_run(output, "frozen_mpc", None, *options, tasks=tasks)
        self.assertEqual(len(report["rows"]), 90)
        with self.assertRaisesRegex(ValueError, "another policy"):
            validate_completed_run(output, "adapted_mpc", 0, *options, tasks=tasks)
        path = output / "episodes.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "incomplete or invalid"):
            validate_completed_run(output, "frozen_mpc", None, *options, tasks=tasks)

    def test_runner_commands_resolve_artifacts_and_include_patch_parameters(self):
        command = build_command("residual_mpc", 0, self.root / "run", self.root / "tasks",
                                self.frozen, self.root, "cpu")
        self.assertEqual(command[command.index("--adapter") + 1], str(self.adapters[0].resolve()))
        self.assertEqual(command[command.index("--calibration") + 1], str(self.calibrations[0].resolve()))
        self.assertEqual(command[command.index("--goal-patch-weight") + 1], "0.0")
        self.assertEqual(command[command.index("--goal-patch-count") + 1], "32")
        self.assertEqual(command[command.index("--predictor-precision") + 1], "fp32")

    def test_existing_summary_is_reused_only_for_exact_audited_input_hashes(self):
        tasks, manifest, output = self.make_completed_run_fixture()
        digest = sha256(tasks / "manifest.json")
        report = validate_completed_run(output, "frozen_mpc", None, sha256(self.freeze_path), digest,
                                        FINAL_SEEDS, self.evaluation["conditions"], tasks=tasks)
        directory = self.root / "summary"
        directory.mkdir()
        summary = {"complete": True, "baseline": "frozen_mpc", "split": "final_test", "task_manifest_sha256": digest,
                   "expected_seeds": FINAL_SEEDS, "conditions": sorted(self.evaluation["conditions"]),
                   "runs": [{key: report[key] for key in ("policy", "model_seed", "config_sha256", "episodes_sha256", "freeze_sha256")}]}
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "summary.md").write_text("Synthetic schema fixture.\n")
        validate_existing_summary(directory, [report], digest, FINAL_SEEDS, self.evaluation["conditions"])
        summary["runs"][0]["episodes_sha256"] = "0" * 64
        (directory / "summary.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "input hashes"):
            validate_existing_summary(directory, [report], digest, FINAL_SEEDS, self.evaluation["conditions"])


if __name__ == "__main__":
    unittest.main()
