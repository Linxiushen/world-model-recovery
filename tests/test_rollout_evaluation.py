import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from scripts.cache_latents import sha256_file
from scripts.evaluate_rollout import main, validate_adapter
from test_rollout_training import identity, tiny_wm


class RolloutEvaluationTests(unittest.TestCase):
    def test_full_validation_and_selected_controls_are_recorded_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            filename = root / "episode_000100.npz"
            np.savez(filename, visual=np.zeros((7, 1, 384), np.float32),
                     proprio=np.zeros((7, 10), np.float32), actions=np.ones((6, 5, 2), np.float32),
                     external=np.zeros(6, bool), seed=np.array(100), split=np.array("validation"))
            manifest = {"schema": "dino_observation_cache_v1", "complete": True, "split": "validation",
                        "seeds": [100], "base": identity(), "source_manifest_sha256": "e" * 64,
                        "episodes": [{"file": filename.name, "seed": 100, "frames": 7, "sha256": sha256_file(filename)}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            out = root / "comparison.json"
            argv = ["evaluate_rollout", "--validation", str(root), "--out", str(out),
                    "--controls", "true", "no_action", "--batch-size", "2"]
            with mock.patch("sys.argv", argv), mock.patch("scripts.evaluate_rollout.DinoWM", side_effect=lambda **kw: tiny_wm()):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            result = json.loads(out.read_text())
            self.assertTrue(result["complete"])
            self.assertEqual(result["validation_windows"], 3)
            self.assertEqual(result["step_weights"], [.5, .5])
            self.assertEqual(result["validation_cache_manifest_sha256"], sha256_file(root / "manifest.json"))
            self.assertEqual(set(result["results"][0]["metrics"]), {"true", "no_action"})

    def test_adapter_provenance_rejects_training_overlap_and_other_selection_seeds(self):
        metadata = {"base_identity": identity(), "base_encoder_sha256": identity()["encoder_sha256"],
                    "train_seeds": [0], "validation_seeds": [100]}
        validate_adapter(metadata, identity(), [100, 101])
        for field, value in (("train_seeds", [100]), ("validation_seeds", [102])):
            wrong = copy.deepcopy(metadata)
            wrong[field] = value
            with self.assertRaises(ValueError):
                validate_adapter(wrong, identity(), [100, 101])


if __name__ == "__main__":
    unittest.main()
