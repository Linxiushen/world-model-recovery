import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from scripts.evaluate_task_forecasts import (
    GENERATION_SOURCES, METRICS, PROTOCOL, _unchanged_inputs, collect_reference,
    encode_reference, load_panel, summarize_forecasts, validate_protocol,
)
import test_freeze_v2
from test_rollout_training import tiny_wm
from scripts import evaluate_task_forecasts as forecasts
from wm_recovery.provenance import freeze_binding, sha256
from wm_recovery.provenance_v2 import FINAL_SEEDS_V2
from wm_recovery.tasks import POLICY_KEYS, TASK_SCHEMA


class ForecastPanelTests(unittest.TestCase):
    def setUp(self):
        fixture = test_freeze_v2.V2FreezeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.root = fixture, fixture.root
        for name in GENERATION_SOURCES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text("# synthetic provenance fixture\n")
        self.frozen = fixture.create()
        fixture.path.write_text(json.dumps(self.frozen))
        self.directory = self.root / "artifacts/tasks-forecast-fixture"
        self.directory.mkdir()
        entries = []
        for seed in FINAL_SEEDS_V2:
            path = self.directory / f"task_{seed:06d}.npz"
            path.write_text(f"synthetic unit-test fixture {seed}")
            entries.append({"seed": seed, "file": path.name, "status": "verified", "sha256": sha256(path)})
        self.manifest = {"schema": TASK_SCHEMA, "complete": True, "split": "final_v2",
                         "seeds": FINAL_SEEDS_V2, "failed_seeds": [], "size": 224,
                         "freeze_manifest": freeze_binding(fixture.path, self.root), "tasks": entries,
                         "source_hashes": {name: sha256(self.root / name) for name in GENERATION_SOURCES},
                         "policy_input_keys": list(POLICY_KEYS), "selection_uses_model_predictions": False}
        self.write_manifest()

    def write_manifest(self):
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest))

    def load(self):
        def fake_task(path):
            return SimpleNamespace(seed=int(path.stem.split("_")[-1]), split="final_v2",
                                   arrays={"size": np.array(224)}, reference_horizon=25)
        with mock.patch("scripts.evaluate_task_forecasts.load_task", side_effect=fake_task):
            return load_panel(self.directory, self.fixture.path, self.root)

    def test_full_panel_and_auxiliary_protocol_bound_before_task_loading(self):
        manifest, frozen, digest, tasks, manifest_hash = self.load()
        self.assertEqual(len(tasks), 30)
        self.assertEqual(frozen["auxiliary_prediction_evaluation"], PROTOCOL)
        self.assertEqual(digest, sha256(self.fixture.path))
        _unchanged_inputs(manifest, digest, self.directory, self.root, manifest_hash)
        (self.directory / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            _unchanged_inputs(manifest, digest, self.directory, self.root, manifest_hash)

    def test_partial_wrong_split_and_changed_task_are_rejected(self):
        original = copy.deepcopy(self.manifest)
        for key, value in (("seeds", FINAL_SEEDS_V2[:2]), ("split", "development"), ("complete", False)):
            self.manifest = {**original, key: value}
            self.write_manifest()
            with self.assertRaisesRegex(ValueError, "full 30-task"):
                self.load()
        self.manifest = original
        self.write_manifest()
        (self.directory / self.manifest["tasks"][0]["file"]).write_text("tampered")
        with self.assertRaisesRegex(ValueError, "hash changed"):
            self.load()

    def test_changed_sources_adapters_and_auxiliary_protocol_block_access(self):
        source = self.root / "scripts/build_tasks.py"
        original = source.read_text()
        source.write_text("changed source")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.load()
        source.write_text(original)
        adapter = self.fixture.adapter
        original = adapter.read_text()
        adapter.write_text("changed adapter")
        with self.assertRaisesRegex(ValueError, "adapter artifact changed"):
            self.load()
        adapter.write_text(original)
        for field, value in (("task_count", 29), ("predictor_precision", "fp16"), ("all_final_seeds_required", 1)):
            changed = copy.deepcopy(self.frozen)
            changed["auxiliary_prediction_evaluation"][field] = value
            with self.assertRaisesRegex(ValueError, "protocol"):
                validate_protocol(changed)
        with self.assertRaisesRegex(ValueError, "protocol"):
            validate_protocol({})


class ReferenceForecastTests(unittest.TestCase):
    def test_entrypoint_shares_one_encoding_per_task_across_all_variants(self):
        raw = {"history_rgb": np.zeros((3, 2, 2, 3), np.uint8),
               "history_proprio": np.zeros((3, 4), np.float32),
               "history_actions": np.ones((2, 5, 2), np.float32),
               "requested_actions": np.ones((10, 2)), "applied_actions": np.ones((10, 2), np.float32),
               "target_rgb": np.zeros((2, 2, 2, 3), np.uint8), "target_proprio": np.zeros((2, 4), np.float32)}
        encodings = []
        def factory(**kwargs):
            wm = tiny_wm()
            def encode(rgb, proprio):
                encodings.append(1)
                return {"visual": torch.zeros(1, 5, 1, 384), "proprio": torch.zeros(1, 5, 10)}
            wm.encode_obs = encode
            return wm
        frozen = {"attention_backend": "sdpa", "source_hashes": {}, "variants": {
            name: {"adapter": None, "adapter_sha256": None, "adaptation": None}
            for name in ("first", "second")}}
        tasks = [SimpleNamespace(seed=seed) for seed in FINAL_SEEDS_V2]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "synthetic-comparison.json"
            argv = ["evaluate_task_forecasts", "--tasks", directory, "--freeze", "synthetic-unused.json", "--out", str(out)]
            with mock.patch("sys.argv", argv), \
                    mock.patch.object(forecasts, "load_panel", return_value=({}, frozen, "a" * 64, tasks, "b" * 64)), \
                    mock.patch.object(forecasts, "DinoWM", side_effect=factory) as models, \
                    mock.patch.object(forecasts, "verify_frozen_runtime_v2"), \
                    mock.patch.object(forecasts, "_unchanged_inputs"), \
                    mock.patch.object(forecasts, "collect_reference", side_effect=lambda task: copy.deepcopy(raw)) as replays, \
                    contextlib.redirect_stdout(io.StringIO()):
                forecasts.main()
            self.assertEqual(models.call_count, 2)
            self.assertEqual(replays.call_count, 30)
            self.assertEqual(len(encodings), 30)
            report = json.loads(out.read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["tasks"]), 30)
            for row in report["tasks"]:
                self.assertEqual(row["metrics"]["first"], row["metrics"]["second"])
            sidecar = out.parent / report["observations"]["file"]
            self.assertEqual(sha256(sidecar), report["observations"]["sha256"])
            with np.load(sidecar, allow_pickle=False) as observations:
                self.assertEqual(observations["target_rgb"].shape, (30, 2, 2, 2, 3))

    def test_actual_applied_actions_and_exact_step5_step10_observations_are_encoded_once(self):
        class Env:
            count = 0
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def step(self, action):
                self.count += 1
                obs = {"rgb": np.full((2, 2, 3), self.count, np.uint8),
                       "proprio": np.full(4, self.count, np.float32)}
                return obs, 0., False, False, {"applied_action": np.clip(action, -.25, .25),
                    "exogenous_transition": False, "sensor_shift_active": False}
        class Task:
            arrays = {"reference_actions": np.ones((25, 2), dtype=np.float64) * 2,
                      "hidden_state": "must never enter encoding or prediction"}
            restore_args = None
            def policy_inputs(self):
                return {"history_rgb": np.zeros((3, 2, 2, 3), np.uint8),
                        "history_proprio": np.zeros((3, 4), np.float32),
                        "history_actions": np.ones((2, 5, 2), np.float32) * -.5,
                        "goal_rgb": "unused", "goal_proprio": "unused"}
            def restore(self, **kwargs):
                self.restore_args = kwargs
                return Env()
        task = Task()
        raw = collect_reference(task)
        self.assertEqual(task.restore_args["episode_horizon"], 75)
        self.assertEqual(task.restore_args["disturbance"].kind, "none")
        np.testing.assert_array_equal(raw["target_rgb"][:, 0, 0, 0], [5, 10])
        self.assertTrue(np.all(raw["applied_actions"] == .25))
        self.assertTrue(np.all(raw["requested_actions"] == 2))
        calls = []
        def encode(rgb, proprio):
            calls.append((rgb.copy(), proprio.copy()))
            return {"visual": torch.as_tensor(rgb[:, :, :1, :1, :1].reshape(1, 5, 1, 1), dtype=torch.float32).expand(1, 5, 1, 384),
                    "proprio": torch.zeros(1, 5, 10)}
        observed, target, actions = encode_reference(SimpleNamespace(encode_obs=encode), raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(observed["visual"].shape[1], 3)
        torch.testing.assert_close(target["visual"][0, :, 0, 0], torch.tensor([5., 10.]))
        self.assertTrue(torch.all(actions[:, :2] == -.5))
        self.assertTrue(torch.all(actions[:, 2:] == .25))

    def test_paired_bootstrap_uses_30_tasks_and_rejects_partial_or_nonfinite_panel(self):
        rows = [{"seed": seed, "metrics": {name: {key: (index + 1) * .1 + delta for key in METRICS}
                                               for name, delta in (("v1", .2), ("motion", 0.))}}
                for index, seed in enumerate(FINAL_SEEDS_V2)]
        result = summarize_forecasts(rows, ["v1", "motion"])
        self.assertEqual(result["n_tasks"], 30)
        self.assertEqual(result["bootstrap_unit"], "task")
        diff = result["paired_differences"][0]["metrics"]["step2_visual_mse"]
        self.assertAlmostEqual(diff["mean"], .2)
        np.testing.assert_allclose(diff["nominal_95ci"], [.2, .2])
        with self.assertRaisesRegex(ValueError, "30-task"):
            summarize_forecasts(rows[:-1], ["v1", "motion"])
        rows[0]["metrics"]["v1"]["step1_visual_mse"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_forecasts(rows, ["v1", "motion"])


if __name__ == "__main__":
    unittest.main()
