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

from scripts import calibrate_alarm
from wm_recovery.planning import LatentCEM
from wm_recovery.precision import predictor_autocast, validate_predictor_precision


class PrecisionTests(unittest.TestCase):
    def test_fp32_overrides_outer_autocast_then_restores_it(self):
        value = torch.ones(2, 2)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            self.assertEqual((value @ value).dtype, torch.bfloat16)
            with predictor_autocast("cpu"):
                self.assertFalse(torch.is_autocast_enabled("cpu"))
                self.assertEqual((value @ value).dtype, torch.float32)
            self.assertEqual((value @ value).dtype, torch.bfloat16)
        self.assertFalse(torch.is_autocast_enabled("cpu"))

    def test_context_restored_after_predictor_failure(self):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                with predictor_autocast(torch.device("cpu")):
                    raise RuntimeError("prediction failed")
            self.assertTrue(torch.is_autocast_enabled("cpu"))

    def test_fp16_only_accepts_mps_or_cuda(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "MPS or CUDA"):
                predictor_autocast(device, "fp16")
        for precision in ("bf16", "FP32", None):
            with self.subTest(precision=precision), self.assertRaisesRegex(ValueError, "fp32 or fp16"):
                predictor_autocast("cpu", precision)
        self.assertEqual(validate_predictor_precision("cuda:1", "fp16"), "cuda")

    def test_fp16_dispatch_without_initializing_gpu(self):
        for device, kind in (("mps", "mps"), ("cuda:1", "cuda")):
            with self.subTest(device=device), mock.patch("wm_recovery.precision.torch.autocast") as autocast:
                predictor_autocast(device, "fp16")
                autocast.assert_called_once_with(device_type=kind, dtype=torch.float16, enabled=True)

    def test_planner_defaults_to_fp32_for_prediction_and_cost(self):
        seen = []
        class Model:
            device = "cpu"
            frameskip = 5
            def predict_from_latents(self, observed, actions):
                seen.append(("prediction", torch.is_autocast_enabled("cpu")))
                features = observed["visual"] @ torch.eye(2)
                return {"visual": features.expand(len(actions), -1, -1, -1)}
            def goal_cost(self, predicted, goal, proprio_weight):
                seen.append(("cost", torch.is_autocast_enabled("cpu")))
                return (predicted["visual"] - goal["visual"]).square().mean((1, 2, 3))
        planner = LatentCEM(Model(), horizon=1, candidates=2, elites=1, batch_size=1)
        observed = {"visual": torch.ones(1, 1, 2, 2)}
        goal = {"visual": torch.zeros(1, 1, 2, 2)}
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            scores, forecasts, calls = planner.score_candidates(
                observed, np.empty((1, 0, 5, 2), np.float32), np.zeros((2, 1, 5, 2), np.float32), goal)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
        self.assertEqual(planner.predictor_precision, "fp32")
        self.assertEqual(seen, [("prediction", False), ("cost", False)] * 2)
        self.assertEqual(calls, 2)
        np.testing.assert_array_equal(scores, [1., 1.])
        self.assertTrue(all(item["visual"].dtype == torch.float32 for item in forecasts))
        with self.assertRaisesRegex(ValueError, "MPS or CUDA"):
            LatentCEM(Model(), predictor_precision="fp16")

    def test_calibration_records_default_and_scopes_prediction(self):
        identity = {"checkpoint_sha256": "a" * 64, "encoder_sha256": "b" * 64,
                    "source_revision": "c" * 40, "dino_revision": "d" * 40,
                    "frameskip": 5, "num_hist": 3, "image_size": 224}
        manifest = {"base": identity, "seeds": [200], "source_manifest_sha256": "e" * 64}
        wm = SimpleNamespace(device=torch.device("cpu"), metadata=identity, model=torch.nn.Linear(2, 2))
        def prediction_errors(*args):
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            value = torch.ones(2, 2)
            self.assertEqual((value @ value).dtype, torch.float32)
            return {"visual_mse": torch.tensor([.125])}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calibration.json"
            argv = ["calibrate_alarm", "--device", "cpu", "--data", directory, "--out", str(output)]
            with mock.patch("sys.argv", argv), \
                 mock.patch.object(calibrate_alarm, "DinoWM", return_value=wm), \
                 mock.patch.object(calibrate_alarm, "load_cache", return_value=(manifest, [], [(0, 0)])), \
                 mock.patch.object(calibrate_alarm, "batch_tensors", return_value=({}, {}, None)), \
                 mock.patch.object(calibrate_alarm, "prediction_errors", side_effect=prediction_errors), \
                 mock.patch.object(calibrate_alarm, "sha256_file", return_value="f" * 64), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                calibrate_alarm.main()
                self.assertTrue(torch.is_autocast_enabled("cpu"))
            payload = json.loads(output.read_text())
            self.assertEqual(payload["predictor_precision"], "fp32")
            self.assertEqual(payload["visual_residual_threshold"], .125)
            self.assertEqual(payload["n_windows"], 1)

    def test_calibration_rejects_cpu_fp16_before_loading(self):
        argv = ["calibrate_alarm", "--device", "cpu", "--predictor-precision", "fp16",
                "--data", "unused", "--out", "unused"]
        with mock.patch("sys.argv", argv), mock.patch.object(calibrate_alarm, "load_cache") as load:
            with self.assertRaisesRegex(ValueError, "MPS or CUDA"):
                calibrate_alarm.main()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
