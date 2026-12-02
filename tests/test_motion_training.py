import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from scripts import train_motion_adapter as motion
from scripts import train_rollout_adapter as rollout
from scripts.cache_latents import sha256_file
from test_rollout_training import identity, tiny_wm
from wm_recovery.adaptation import attach_lora, save_adapter


def example_episode():
    visual = np.broadcast_to(np.arange(7, dtype=np.float32)[:, None, None], (7, 40, 384)).copy()
    visual[:, :32] *= 3
    return {"visual": visual, "proprio": np.zeros((7, 10), np.float32),
            "actions": np.ones((6, 5, 2), np.float32), "external": np.zeros(6, bool)}


class MotionTrainingTests(unittest.TestCase):
    def test_fixed_spatial_and_temporal_weights_and_gradients(self):
        errors = {f"step{step}_{key}": torch.tensor(float(value), requires_grad=True)
                  for step in (1, 2) for key, value in
                  (("visual_mse", step), ("moving_patch_mse", 3 * step), ("proprio_mse", 2 * step))}
        loss = motion.motion_loss(errors)
        self.assertAlmostEqual(float(loss.detach()), 3 + 3 * rollout.PROPRIO_WEIGHT, places=6)
        loss.backward()
        for step in (1, 2):
            self.assertEqual(float(errors[f"step{step}_visual_mse"].grad), .25)
            self.assertEqual(float(errors[f"step{step}_moving_patch_mse"].grad), .25)
            self.assertAlmostEqual(float(errors[f"step{step}_proprio_mse"].grad), rollout.PROPRIO_WEIGHT / 2)

    def test_targets_change_supervision_but_never_either_rollout_prediction(self):
        observed, target, actions = rollout.batch_tensors([example_episode()], [(0, 0)], [0], "cpu")
        wm = tiny_wm()
        errors = motion.prediction_errors(wm, observed, target, actions)
        original_predictions = [value.detach().clone() for value in wm.model.outputs]
        changed_target = {key: value.clone() for key, value in target.items()}
        changed_target["visual"][:, 0, :32] += 50
        changed_target["visual"][:, 1, 8:] -= 40
        changed_target["proprio"] += 70
        wm.model.outputs = []
        changed_errors = motion.prediction_errors(wm, observed, changed_target, actions)
        self.assertEqual(len(wm.model.outputs), 2)
        for expected, actual in zip(original_predictions, wm.model.outputs):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertNotEqual(float(errors["total_loss"].detach()), float(changed_errors["total_loss"].detach()))
        self.assertIn("uniform_total_loss", errors)

    def test_validation_means_use_same_loss_across_uneven_batches(self):
        episodes, indices = [example_episode()], [(0, 0), (0, 1), (0, 2)]
        wm = tiny_wm()
        observed, target, actions = rollout.batch_tensors(episodes, indices, [0, 1, 2], "cpu")
        expected = motion.prediction_errors(wm, observed, target, actions)
        actual = motion.evaluate(wm, episodes, indices, batch_size=2)
        for key in expected:
            self.assertAlmostEqual(actual[key], float(expected[key].detach().mean()), places=4)

    def test_main_selects_motion_objective_and_preserves_initialization_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, out = root / "train", root / "validation", root / "candidate"
            for path in (train, validation):
                path.mkdir()
                (path / "manifest.json").write_text("{}")
            source = tiny_wm()
            attach_lora(source.model.predictor, rank=2)
            initial = root / "initial.pt"
            metadata = {"base_checkpoint_sha256": identity()["checkpoint_sha256"],
                        "base_encoder_sha256": identity()["encoder_sha256"], "base_identity": identity(),
                        "train_seeds": [0], "validation_seeds": [100],
                        "objective": "equal_one_and_two_step_autoregressive_v1"}
            save_adapter(source.model.predictor, initial, metadata)
            argv = ["train_motion_adapter", "--train", str(train), "--validation", str(validation),
                    "--out", str(out), "--init-adapter", str(initial), "--device", "cpu", "--rank", "2",
                    "--epochs", "1", "--steps-per-epoch", "1", "--batch-size", "2"]
            def cache(path, split):
                return ({"base": identity(), "seeds": [0 if split == "train" else 100]},
                        [example_episode()], [(0, 0), (0, 1), (0, 2)])
            evaluations = [{"total_loss": 10., "uniform_total_loss": 20.},
                           {"total_loss": 9., "uniform_total_loss": 22.}] + [
                           {"total_loss": 9., "uniform_total_loss": 22.}] * 3
            original_initializer = rollout.initialize_adapter
            with mock.patch("sys.argv", argv), \
                    mock.patch.object(motion, "DinoWM", side_effect=lambda **kw: tiny_wm()), \
                    mock.patch.object(rollout, "load_cache", side_effect=cache), \
                    mock.patch.object(rollout, "initialize_adapter", wraps=original_initializer) as initializer, \
                    mock.patch.object(motion, "evaluate", side_effect=evaluations), \
                    contextlib.redirect_stdout(io.StringIO()):
                motion.main()
            self.assertEqual(initializer.call_args.args[3:], ([0], [100]))
            report = json.loads((out / "training.json").read_text())
            self.assertTrue(report["complete"])
            saved = report["metadata"]
            self.assertEqual(saved["selected_epoch"], 1)
            self.assertEqual(saved["moving_patch_visual_weight"], .5)
            self.assertEqual(saved["full_patch_visual_weight"], .5)
            self.assertEqual(saved["step_weights"], [.5, .5])
            self.assertEqual(saved["moving_patch_count"], 32)
            self.assertTrue(saved["target_motion_is_supervision_only"])
            self.assertFalse(saved["second_step_teacher_forcing"])
            self.assertEqual(saved["initialization"]["sha256"], sha256_file(initial))
            self.assertEqual(saved["train_cache_manifest_sha256"], sha256_file(train / "manifest.json"))
            checkpoint = torch.load(out / "adapter.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["metadata"]["selected_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
