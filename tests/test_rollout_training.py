import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from integrations.dino_wm import DinoWM
from scripts.cache_latents import sha256_file
from scripts.train_rollout_adapter import (
    PROPRIO_WEIGHT, batch_tensors, evaluate, initialize_adapter, load_cache, prediction_errors,
)
from wm_recovery.adaptation import LoRALinear, attach_lora, save_adapter


def identity():
    return {"checkpoint_sha256": "a" * 64, "encoder_sha256": "b" * 64,
            "source_revision": "c" * 40, "dino_revision": "d" * 40,
            "frameskip": 5, "num_hist": 3, "image_size": 16}


class TinyModel(nn.Module):
    """A known action-conditioned transition under the production rollout API."""
    concat_dim = 1
    num_proprio_repeat = num_action_repeat = 1

    def __init__(self):
        super().__init__()
        self.predictor = nn.Sequential(nn.Linear(404, 404, bias=False))
        with torch.no_grad():
            self.predictor[0].weight.copy_(torch.eye(404))
            self.predictor[0].weight[:394, 394] = 1
        self.outputs = []

    def encode_act(self, actions):
        return actions

    def predict(self, packed):
        predicted = self.predictor(packed)
        if predicted.requires_grad:
            predicted.retain_grad()
        self.outputs.append(predicted)
        return predicted

    def replace_actions_from_z(self, packed, actions):
        packed[..., -10:] = actions.unsqueeze(2)
        return packed

    def separate_emb(self, packed):
        return {"visual": packed[..., :384], "proprio": packed[:, :, 0, 384:394]}, packed[..., -10:]


def tiny_wm():
    wm = object.__new__(DinoWM)
    wm.device = torch.device("cpu")
    wm.frameskip, wm.num_hist = 5, 3
    wm.action_mean, wm.action_std = torch.zeros(2), torch.ones(2)
    wm.metadata = identity()
    wm.model = TinyModel()
    return wm


class RolloutTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        n = 6
        self.episode = {
            "visual": np.broadcast_to(np.arange(n + 1, dtype=np.float32)[:, None, None], (n + 1, 1, 384)).copy(),
            "proprio": np.broadcast_to(np.arange(n + 1, dtype=np.float32)[:, None], (n + 1, 10)).copy(),
            "actions": np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None], (n, 5, 2)).copy(),
            "external": np.zeros(n, dtype=bool), "seed": np.array(0), "split": np.array("train"),
        }
        self.manifest = {"schema": "dino_observation_cache_v1", "complete": True, "split": "train",
                         "seeds": [0], "base": identity(), "source_manifest_sha256": "e" * 64,
                         "episodes": [{"file": "episode_000000.npz", "seed": 0, "frames": n + 1}]}
        self.write_cache()

    def tearDown(self):
        self.tmp.cleanup()

    def write_cache(self):
        path = self.root / "episode_000000.npz"
        np.savez(path, **self.episode)
        self.manifest["episodes"][0]["sha256"] = sha256_file(path)
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))

    def test_four_transition_windows_and_last_target_alignment(self):
        _, episodes, indices = load_cache(self.root, "train")
        self.assertEqual(indices, [(0, 0), (0, 1), (0, 2)])
        observed, target, actions = batch_tensors(episodes, indices, [2], "cpu")
        torch.testing.assert_close(observed["visual"][0, :, 0, 0], torch.tensor([2., 3., 4.]))
        torch.testing.assert_close(target["visual"][0, :, 0, 0], torch.tensor([5., 6.]))
        torch.testing.assert_close(actions[0, :, 0, 0], torch.tensor([2., 3., 4., 5.]))
        # An event on the second forecast transition excludes the whole window.
        self.episode["external"][3] = True
        self.write_cache()
        with self.assertRaisesRegex(ValueError, "two-step windows"):
            load_cache(self.root, "train")

    def test_event_outside_window_does_not_exclude_valid_history(self):
        self.episode["external"][0] = True
        self.write_cache()
        self.assertEqual(load_cache(self.root, "train")[2], [(0, 1), (0, 2)])

    def test_cache_hash_identity_and_completion_are_checked(self):
        with (self.root / "episode_000000.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_cache(self.root, "train")
        self.write_cache()
        for field, value in (("complete", False), ("split", "validation")):
            saved = copy.deepcopy(self.manifest)
            self.manifest[field] = value
            self.write_cache()
            with self.assertRaises(ValueError):
                load_cache(self.root, "train")
            self.manifest = saved
        self.manifest["base"]["num_hist"] = 2
        self.write_cache()
        with self.assertRaisesRegex(ValueError, "three-frame"):
            load_cache(self.root, "train")

    def test_second_step_uses_predicted_state_and_correct_future_action(self):
        _, episodes, indices = load_cache(self.root, "train")
        observed, target, actions = batch_tensors(episodes, indices, [0], "cpu")
        actions[:, :2] = 20  # Past chunks cannot replace the current chunk.
        actions[:, 2], actions[:, 3] = 1, 2
        wm = tiny_wm()
        result = wm.predict_from_latents(observed, actions)
        torch.testing.assert_close(result["visual"][0, -2:, 0, 0], torch.tensor([3., 5.]))
        target["visual"][:, 0] = 100  # A different first target must not enter step two.
        errors = prediction_errors(wm, observed, target, actions)
        self.assertAlmostEqual(float(errors["step2_visual_mse"].detach()), 1.)
        actions[:, 3] = 4
        changed = wm.predict_from_latents(observed, actions)
        self.assertEqual(float(changed["visual"][0, -2, 0, 0].detach()), 3.)
        self.assertEqual(float(changed["visual"][0, -1, 0, 0].detach()), 7.)

    def test_both_losses_train_lora_and_step_two_backpropagates_through_step_one(self):
        _, episodes, indices = load_cache(self.root, "train")
        observed, target, actions = batch_tensors(episodes, indices, [0], "cpu")
        for step in (1, 2):
            wm = tiny_wm()
            initialize_adapter(wm, 2)
            errors = prediction_errors(wm, observed, target, actions)
            errors[f"step{step}_visual_mse"].mean().backward()
            self.assertGreater(float(wm.model.predictor[0].b.grad.abs().sum()), 0.)
            self.assertIsNone(wm.model.predictor[0].base.weight.grad)
            self.assertGreater(float(wm.model.outputs[0].grad[..., :384].abs().sum()), 0.)
            if step == 2:
                self.assertGreater(float(wm.model.outputs[1].grad[..., :384].abs().sum()), 0.)
            expected = sum(errors[f"step{s}_visual_mse"] + PROPRIO_WEIGHT * errors[f"step{s}_proprio_mse"]
                           for s in (1, 2)) / 2
            torch.testing.assert_close(errors["total_loss"], expected)

    def test_controls_preserve_past_and_replace_both_future_chunks(self):
        _, episodes, indices = load_cache(self.root, "train")
        wm = SimpleNamespace(device="cpu", model=SimpleNamespace(eval=lambda: None))
        for control in ("no_action", "shuffled"):
            seen = []
            def capture(wm, observed, target, actions):
                seen.append(actions.clone())
                return {"total_loss": torch.zeros(len(actions))}
            with mock.patch("scripts.train_rollout_adapter.prediction_errors", side_effect=capture):
                evaluate(wm, episodes, indices, 3, control)
            _, _, original = batch_tensors(episodes, indices, range(3), "cpu")
            torch.testing.assert_close(seen[0][:, :2], original[:, :2])
            expected = torch.zeros_like(original[:, 2:]) if control == "no_action" else original[[2, 0, 1], 2:]
            torch.testing.assert_close(seen[0][:, 2:], expected)

    def test_initial_adapter_requires_matching_identity_rank_and_train_partition(self):
        source = tiny_wm()
        attach_lora(source.model.predictor, rank=2)
        with torch.no_grad():
            source.model.predictor[0].b.fill_(.01)
        path = self.root / "adapter.pt"
        metadata = {"base_checkpoint_sha256": identity()["checkpoint_sha256"],
                    "base_encoder_sha256": identity()["encoder_sha256"],
                    "base_identity": identity(), "train_seeds": [0], "validation_seeds": [100]}
        save_adapter(source.model.predictor, path, metadata)
        loaded = tiny_wm()
        layers, provenance = initialize_adapter(loaded, 2, path, [0, 1], [100])
        self.assertEqual(layers, ["0"])
        self.assertEqual(provenance["sha256"], sha256_file(path))
        torch.testing.assert_close(loaded.model.predictor[0].b, source.model.predictor[0].b)
        for rank, seeds, mismatch in ((4, [0], False), (2, [1], False), (2, [0], True)):
            candidate = tiny_wm()
            if mismatch:
                candidate.metadata["encoder_sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                initialize_adapter(candidate, rank, path, seeds, [100])
            self.assertFalse(any(isinstance(module, LoRALinear) for module in candidate.model.modules()))
        with self.assertRaisesRegex(ValueError, "current validation"):
            initialize_adapter(tiny_wm(), 2, path, [0], [101])


if __name__ == "__main__":
    unittest.main()
