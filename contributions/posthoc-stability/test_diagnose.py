"""Integrity and real-physics replay tests; all fixtures are development data."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("posthoc_diagnose", HERE / "diagnose.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
ROOT = diagnostic.ROOT
DEV = ROOT / "artifacts/dev-residual-fp16"


class ReplayIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = json.loads((DEV / "config.json").read_text())["args"]
        cls.episode = next(json.loads(row) for row in (DEV / "episodes.jsonl").read_text().splitlines()
                           if json.loads(row)["seed"] == 300 and json.loads(row)["condition"] == "clean")
        cls.rows = json.loads((DEV / "clean_300.json").read_text())
        cls.task = diagnostic.load_task(ROOT / "artifacts/tasks-development/task_000300.npz")
        with np.load(DEV / "clean_300.npz", allow_pickle=False) as archive:
            cls.capture = {key: archive[key] for key in archive.files}

    def test_real_prefix_action_replay_and_zero_hold(self):
        result = diagnostic.replay_episode(self.task, self.episode, self.rows, self.args, self.capture)
        self.assertEqual(result["status"], "hold_measured")
        self.assertEqual(result["mismatches"], [])
        self.assertEqual(result["first_hit_step"], self.episode["steps"])
        self.assertEqual(len(result["hold"]["samples"]), 20)
        self.assertEqual(result["hold"]["simulated_seconds"], 2.)
        self.assertEqual(result["rgb_frames_checked"], len(self.rows) + 2)

    def test_scalar_tampering_prevents_hold(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["position_error"] += 1e-10
        result = diagnostic.replay_episode(self.task, self.episode, rows, self.args, self.capture)
        self.assertEqual(result["status"], "replay_mismatch")
        self.assertIsNone(result["hold"])
        self.assertIn("row[0].position_error", [item["field"] for item in result["mismatches"]])

    def test_one_rgb_pixel_tampering_prevents_hold(self):
        capture = {key: value.copy() for key, value in self.capture.items()}
        capture["actual"][1, 0, 0, 0] ^= 1
        result = diagnostic.replay_episode(self.task, self.episode, self.rows, self.args, capture)
        self.assertEqual(result["status"], "replay_mismatch")
        self.assertIsNone(result["hold"])
        self.assertEqual(result["mismatches"][0]["field"], "capture.actual[1]")
        self.assertEqual(result["mismatches"][0]["unequal_elements"], 1)

    def test_row_success_tampering_is_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]["success"] = False
        episode = dict(self.episode, success=False)
        # A corrupted failure label must not gain a shorter evaluation horizon.
        with self.assertRaisesRegex(ValueError, "ended before"):
            diagnostic.replay_episode(self.task, episode, rows, self.args)

    def test_first_hit_before_saved_terminal_step_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]["applied_actions"].append([0., 0.])
        rows[-1]["step"] += 1
        episode = dict(self.episode, steps=self.episode["steps"] + 1)
        result = diagnostic.replay_episode(self.task, episode, rows, self.args)
        self.assertEqual(result["status"], "replay_mismatch")
        self.assertIsNone(result["hold"])
        self.assertIn("episode.first_hit_step", [item["field"] for item in result["mismatches"]])

    def test_action_precision_is_never_silently_rounded(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["applied_actions"][0][0] += 1e-12
        with self.assertRaisesRegex(ValueError, "exact float32"):
            diagnostic.validate_trace(rows, self.episode, self.args["horizon"])

    def test_partial_chunk_boundaries_and_step_count_are_checked(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["step"] -= 1
        with self.assertRaisesRegex(ValueError, "boundaries"):
            diagnostic.validate_trace(rows, self.episode, self.args["horizon"])

    def test_missing_trace_retains_assigned_case(self):
        with tempfile.TemporaryDirectory() as folder:
            run = {"path": Path(folder), "args": self.args, "policy": "residual_mpc",
                   "seeds": [300], "conditions": ["clean"], "split": "development",
                   "episode_index": {(300, "clean"): [self.episode]}}
            with redirect_stdout(io.StringIO()):
                records = diagnostic.analyze_run(run, diagnostic.Inputs())
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0]["recorded_primary_success"])
            self.assertEqual(records[0]["status"], "missing_trace")
            group = diagnostic.summarize(records)[0]
            self.assertEqual(group["assigned"], 1)
            self.assertEqual(group["recorded_primary_successes"], 1)
            self.assertEqual(group["diagnostic_unknown_or_mismatch"], 1)
            self.assertIsNone(group["conditional_all20_retention"])

    def test_missing_episode_and_servo_exclusion_remain_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            episode = dict(self.episode, policy="pusher_servo", model_seed=None)
            run = {"path": Path(folder), "args": {}, "policy": "pusher_servo", "seeds": [300, 301],
                   "conditions": ["clean"], "split": "development",
                   "episode_index": {(300, "clean"): [episode]}}
            with redirect_stdout(io.StringIO()):
                records = diagnostic.analyze_run(run, diagnostic.Inputs())
            self.assertEqual([r["status"] for r in records], ["excluded_no_action_trace", "missing_episode"])
            self.assertEqual(diagnostic.summarize(records)[0]["assigned"], 2)

    def test_input_mutation_and_late_optional_file_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            known, absent = Path(folder) / "known", Path(folder) / "absent"
            known.write_bytes(b"before")
            inputs = diagnostic.Inputs(Path(folder))
            inputs.read(known)
            inputs.read(absent, optional=True)
            known.write_bytes(b"after")
            absent.write_bytes(b"late")
            self.assertEqual({item["path"] for item in inputs.changed()}, {"known", "absent"})

    def test_incomplete_run_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "config.json").write_text('{"complete": false}')
            with self.assertRaisesRegex(ValueError, "not complete"):
                diagnostic.load_run(path, diagnostic.Inputs(), {}, "unused", "development")

    def test_final_identity_requires_base_adapter_calibration_and_all_settings(self):
        config = json.loads((DEV / "config.json").read_text())
        freeze = json.loads((ROOT / "results/2026-12-01/experiment-freeze.json").read_text())
        diagnostic.validate_final_identity(config, freeze)
        variants = []
        wrong_base = copy.deepcopy(config)
        wrong_base["base"]["checkpoint_sha256"] = "wrong"
        variants.append(wrong_base)
        wrong_seed = copy.deepcopy(config)
        wrong_seed["args"]["model_seed"] = 1
        variants.append(wrong_seed)
        wrong_calibration = copy.deepcopy(config)
        wrong_calibration["calibration_sha256"] = "wrong"
        variants.append(wrong_calibration)
        missing_setting = copy.deepcopy(config)
        del missing_setting["args"]["horizon"]
        variants.append(missing_setting)
        missing_source = copy.deepcopy(config)
        del missing_source["source_hashes"]["scripts/evaluate_control.py"]
        variants.append(missing_source)
        for variant in variants:
            with self.subTest(config=variants.index(variant)), self.assertRaises(ValueError):
                diagnostic.validate_final_identity(variant, freeze)

    def test_corrupted_jsonl_retains_error_and_complete_assigned_grid(self):
        broken_identity = dict(self.episode)
        del broken_identity["success_metric"]
        data = b'{broken json\n' + json.dumps(broken_identity).encode() + b'\n'
        assigned = {(300, "clean"), (301, "clean")}
        index, errors, invalid_keys = diagnostic.index_episodes(data, assigned, "residual_mpc", 0, "development")
        self.assertEqual(len(errors), 2)
        self.assertEqual(invalid_keys, {(300, "clean")})
        with tempfile.TemporaryDirectory() as folder:
            run = {"path": Path(folder), "args": self.args, "policy": "residual_mpc", "seeds": [300, 301],
                   "conditions": ["clean"], "split": "development", "episode_index": index,
                   "invalid_keys": invalid_keys}
            with redirect_stdout(io.StringIO()):
                records = diagnostic.analyze_run(run, diagnostic.Inputs())
            self.assertEqual([r["status"] for r in records], ["invalid_episode", "missing_episode"])
            self.assertEqual(diagnostic.summarize(records)[0]["assigned"], 2)


if __name__ == "__main__":
    unittest.main()
