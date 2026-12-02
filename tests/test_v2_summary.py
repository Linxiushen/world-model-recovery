import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_v2 import load_run, paired_difference, render_report, summarize
from wm_recovery.provenance import UPSTREAM_SOURCE_FILES, freeze_binding, sha256, source_paths
from wm_recovery.provenance_v2 import FINAL_SEEDS_V2


class V2SummaryTests(unittest.TestCase):
    def test_paired_wins_losses_and_constant_interval(self):
        result = paired_difference([True, True, True], [False, False, False])
        self.assertEqual(result["wins"], 3)
        self.assertEqual(result["nominal_95ci"], [1., 1.])
        self.assertEqual(result["exact_paired_p"], .25)
        result = paired_difference([True, False], [False, True])
        self.assertEqual(result["difference"], 0.)
        self.assertEqual((result["wins"], result["losses"]), (1, 1))
        self.assertEqual(result["exact_paired_p"], 1.)

    def test_exact_test_does_not_inherit_optimistic_small_sample_bootstrap(self):
        result = paired_difference([True]*4 + [False]*26, [False]*30)
        self.assertGreater(result["nominal_95ci"][0], 0.)
        self.assertEqual(result["exact_paired_p"], .125)
        self.assertEqual((result["wins"], result["losses"], result["ties"]), (4, 0, 26))

    def test_exact_test_is_symmetric_and_all_ties_are_uninformative(self):
        left, right = [True]*6+[False]*4, [False]*8+[True]*2
        a, b = paired_difference(left, right), paired_difference(right, left)
        self.assertEqual(a["exact_paired_p"], b["exact_paired_p"])
        self.assertEqual(a["difference"], -b["difference"])
        self.assertEqual(paired_difference(left, left)["exact_paired_p"], 1.)
        with self.assertRaisesRegex(ValueError, "binary"):
            paired_difference([2], [0])

    def test_unmatched_task_comparison_is_rejected(self):
        runs = {"a": ({}, {("clean", 300): {}}), "b": ({}, {("clean", 301): {}})}
        with self.assertRaisesRegex(ValueError, "panels differ"):
            summarize(runs, "a")

    def test_equal_length_different_tasks_cannot_be_paired(self):
        runs = {"a": ({}, {("clean", 300): {}, ("block_shift", 301): {}}),
                "b": ({}, {("clean", 301): {}, ("block_shift", 300): {}})}
        with self.assertRaisesRegex(ValueError, "panels differ"):
            summarize(runs, "a")


class V2SummaryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("wm_recovery/planning.py", "scripts/evaluate_control.py", "integrations/dino_wm/attention.py", "pyproject.toml", "uv.lock"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# immutable fixture\n")
        for name in UPSTREAM_SOURCE_FILES:
            path = self.root / ".cache/dino_wm" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# upstream fixture\n")
        self.identity = dict(checkpoint_sha256="a"*64, encoder_sha256="b"*64,
            source_revision="c"*40, dino_revision="d"*40, frameskip=5, num_hist=3, image_size=224)
        self.runtime = {**self.identity, "attention_backend": "sdpa",
            "attention_implementation_sha256": sha256(self.root / "integrations/dino_wm/attention.py"),
            "source_files_sha256": {n: sha256(self.root / ".cache/dino_wm" / n) for n in UPSTREAM_SOURCE_FILES}}
        self.evaluation = dict(horizon=75, planning_horizon=2, candidates=16, iterations=2,
            batch_size=8, proprio_weight=.2, proprio_objective="embedding", goal_patch_weight=0.,
            goal_patch_count=32, predictor_precision="fp16", conditions=["clean", "block_shift", "camera_shift"],
            disturbance_step=0, shift_pixels=35., camera_pixels=4.)
        self.source_hashes = {str(p.relative_to(self.root)): sha256(p) for p in source_paths(self.root)}
        self.recorded_sources = {name: value for name, value in self.source_hashes.items()
            if name.endswith(".py") and Path(name).parts[0] in {"wm_recovery", "scripts", "integrations"}}
        self.freeze = {"schema": "world_model_recovery_freeze_v2", "complete": True,
            "final_seeds": FINAL_SEEDS_V2, "base_identity": self.identity,
            "attention_backend": self.runtime["attention_backend"],
            "attention_implementation_sha256": self.runtime["attention_implementation_sha256"],
            "source_hashes": self.source_hashes, "upstream_source_hashes": self.runtime["source_files_sha256"],
            "variants": {"pretrained": {"policy":"frozen_mpc", "model_seed":None, "adapter":None,
                "adapter_sha256":None, "adaptation":None, "evaluation":self.evaluation,
                "development_config_sha256":"1"*64, "development_task_manifest_sha256":"2"*64,
                "development_seeds":[300,301]}}}
        self.freeze_path = self.root / "freeze.json"
        self.freeze_path.write_text(json.dumps(self.freeze))
        self.run = self.write_run("final_v2", FINAL_SEEDS_V2)

    def write_run(self, split, seeds):
        task_dir = self.root / "artifacts" / ("tasks-" + split)
        task_dir.mkdir(parents=True)
        manifest = {"complete":True, "split":split, "seeds":seeds}
        if split == "final_v2":
            manifest["freeze_manifest"] = freeze_binding(self.freeze_path, self.root)
        task_path = task_dir / "manifest.json"
        task_path.write_text(json.dumps(manifest))
        folder = self.root / "results" / split
        folder.mkdir(parents=True)
        args = {**self.evaluation, "tasks":str(task_dir.relative_to(self.root)), "seeds":"",
            "policy":"frozen_mpc", "model_seed":None, "adapter":None, "calibration":None,
            "experiment_variant":"pretrained" if split == "final_v2" else None}
        config = {"complete":True, "episodes_expected":len(seeds)*3, "args":args, "base":self.runtime,
            "task_manifest_sha256":sha256(task_path), "source_hashes":self.recorded_sources,
            "freeze_sha256":sha256(self.freeze_path) if split == "final_v2" else None,
            "adapter_sha256":None, "adaptation":None, "threshold":None, "calibration_sha256":None,
            "adapter_merged_for_inference":False, "merged_lora_layers":[]}
        (folder / "config.json").write_text(json.dumps(config))
        rows = [dict(seed=seed, condition=condition, split=split, policy="frozen_mpc", model_seed=None,
                     success_metric="dino_pose_goal", success=bool(seed % 2), steps=75,
                     final_position_error=20., final_angle_error=.2, planning_time_s=10., model_rollouts=480)
                for seed in seeds for condition in self.evaluation["conditions"]]
        self.write_rows(folder, rows)
        return folder

    @staticmethod
    def write_rows(folder, rows):
        (folder / "episodes.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))

    def config(self, folder=None):
        return json.loads(((folder or self.run) / "config.json").read_text())

    def save_config(self, config, folder=None):
        ((folder or self.run) / "config.json").write_text(json.dumps(config))

    def rows(self):
        return [json.loads(line) for line in (self.run / "episodes.jsonl").read_text().splitlines()]

    def test_complete_frozen_run_loads_and_renders_exact_statistics(self):
        loaded = load_run(self.run, root=self.root)
        self.assertEqual(len(loaded[1]), 90)
        summary = summarize({"pretrained":loaded}, "pretrained")
        page = render_report(summary, self.run)
        self.assertIn("胜/负/平 0/0/30", page)
        self.assertIn("精确配对 p=1", page)
        self.assertIn("nominal 95% CI", page)
        self.assertIn("成功要求 75 个微步", page)

    def test_row_identity_and_success_metric_are_checked(self):
        original = self.rows()
        for key, value in [("policy","adapted_mpc"), ("model_seed",0), ("split","development"), ("success_metric","coverage")]:
            rows = copy.deepcopy(original); rows[0][key] = value; self.write_rows(self.run, rows)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "episode policy/model_seed"):
                load_run(self.run, root=self.root)

    def test_nonfinite_metrics_and_out_of_budget_steps_are_rejected(self):
        original = self.rows()
        rows = copy.deepcopy(original); rows[0]["planning_time_s"] = float("nan"); self.write_rows(self.run, rows)
        with self.assertRaisesRegex(ValueError, "invalid episode metric"):
            load_run(self.run, root=self.root)
        rows = copy.deepcopy(original); rows[0]["steps"] = 76; self.write_rows(self.run, rows)
        with self.assertRaisesRegex(ValueError, "step or model"):
            load_run(self.run, root=self.root)

    def test_same_size_wrong_seed_panel_and_missing_condition_are_rejected(self):
        original = self.rows()
        rows = copy.deepcopy(original)
        for row in rows:
            if row["seed"] == 20000:
                row["seed"] = 999
        self.write_rows(self.run, rows)
        with self.assertRaisesRegex(ValueError, "condition/seed matrix"):
            load_run(self.run, root=self.root)
        self.write_rows(self.run, original[:-1])
        config = self.config(); config["episodes_expected"] -= 1; self.save_config(config)
        with self.assertRaisesRegex(ValueError, "condition/seed matrix"):
            load_run(self.run, root=self.root)

    def test_partial_final_panel_cannot_be_hidden_by_consistent_smaller_count(self):
        config = self.config(); config["args"]["seeds"] = "20000"; config["episodes_expected"] = 3; self.save_config(config)
        self.write_rows(self.run, [row for row in self.rows() if row["seed"] == 20000])
        with self.assertRaisesRegex(ValueError, "complete untouched 30-task panel"):
            load_run(self.run, root=self.root)

    def test_task_manifest_hash_and_freeze_digest_are_checked(self):
        config = self.config(); config["task_manifest_sha256"] = "0"*64; self.save_config(config)
        with self.assertRaisesRegex(ValueError, "task manifest.*changed"):
            load_run(self.run, root=self.root)
        path = self.root / config["args"]["tasks"] / "manifest.json"
        config["task_manifest_sha256"] = sha256(path); config["freeze_sha256"] = "0"*64; self.save_config(config)
        with self.assertRaisesRegex(ValueError, "run freeze digest"):
            load_run(self.run, root=self.root)

    def test_unknown_variant_runtime_identity_and_recorded_source_are_checked(self):
        original = self.config()
        bad = copy.deepcopy(original); bad["args"]["experiment_variant"] = None; self.save_config(bad)
        with self.assertRaisesRegex(ValueError, "not declared"):
            load_run(self.run, root=self.root)
        bad = copy.deepcopy(original); bad["base"]["encoder_sha256"] = "e"*64; self.save_config(bad)
        with self.assertRaisesRegex(ValueError, "model/encoder"):
            load_run(self.run, root=self.root)
        bad = copy.deepcopy(original); bad["source_hashes"] = {}; self.save_config(bad)
        with self.assertRaisesRegex(ValueError, "recorded run source"):
            load_run(self.run, root=self.root)

    def test_live_source_change_blocks_final_summary(self):
        (self.root / "wm_recovery/planning.py").write_text("# edited after freeze\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            load_run(self.run, root=self.root)

    def test_encoder_and_attention_mismatch_block_paired_summary(self):
        dev = self.write_run("development", [300,301])
        baseline = load_run(dev, root=self.root)
        for key, value in [("encoder_sha256","e"*64), ("attention_backend","upstream")]:
            altered = copy.deepcopy(baseline); altered[0]["base"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity mismatch"):
                summarize({"a":baseline,"b":altered}, "a")

    def test_development_source_variation_is_disclosed_and_horizon_is_dynamic(self):
        dev = self.write_run("development", [300,301])
        a = load_run(dev, root=self.root)
        a[0]["args"]["horizon"] = 50
        b = copy.deepcopy(a); b[0]["source_hashes"]["wm_recovery/planning.py"] = "e"*64
        summary = summarize({"a":a,"b":b}, "a")
        page = render_report(summary, dev)
        self.assertIn("成功要求 50 个微步", page)
        self.assertIn("开发运行的源码哈希存在差异", page)
        self.assertIn("不能作为未见任务上的最终检验", page)
        b[0]["args"]["horizon"] = 75
        with self.assertRaisesRegex(ValueError, "horizons differ"):
            summarize({"a":a,"b":b}, "a")


if __name__ == "__main__":
    unittest.main()
