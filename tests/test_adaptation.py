import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from wm_recovery.adaptation import (
    LoRALinear, attach_lora, load_adapter, merge_lora_for_inference, save_adapter, trainable_parameters,
)


class AdapterTests(unittest.TestCase):
    def test_inference_merge_preserves_nonzero_adapter_and_bias(self):
        torch.manual_seed(29)
        model = nn.Sequential(nn.Linear(5, 7), nn.GELU(), nn.Sequential(nn.Linear(7, 3, bias=False)))
        paths = attach_lora(model, rank=2, alpha=3.)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.b.normal_(std=.2)
        model.eval()
        inputs = torch.randn(2, 4, 5)
        expected = model(inputs).detach()
        self.assertEqual(merge_lora_for_inference(model), paths)
        self.assertFalse(any(isinstance(module, LoRALinear) for module in model.modules()))
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        torch.testing.assert_close(model(inputs), expected, rtol=1e-5, atol=1e-6)
        weights = {name: p.clone() for name, p in model.named_parameters()}
        self.assertEqual(merge_lora_for_inference(model), [])
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)

    def test_initial_identity_and_only_adapters_train(self):
        torch.manual_seed(2)
        model = nn.Sequential(nn.Linear(5, 7), nn.Tanh(), nn.Linear(7, 3))
        inputs = torch.randn(9, 5)
        original = model(inputs).detach().clone()
        base = {k: v.detach().clone() for k, v in model.named_parameters()}
        attach_lora(model, rank=2)
        torch.testing.assert_close(model(inputs), original, rtol=0, atol=0)
        optimizer = torch.optim.Adam(trainable_parameters(model), lr=.03)
        for _ in range(10):
            loss = ((model(inputs) - 1) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertFalse(torch.equal(model(inputs), original))
        for name, tensor in base.items():
            parent, suffix = name.rsplit(".", 1)
            actual = dict(model.named_parameters())[parent + ".base." + suffix]
            torch.testing.assert_close(actual, tensor, rtol=0, atol=0)
            self.assertIsNone(actual.grad)

    def test_roundtrip_and_wrong_base_rejected(self):
        torch.manual_seed(5)
        first = nn.Sequential(nn.Linear(5, 3))
        second = nn.Sequential(nn.Linear(5, 3))
        second.load_state_dict(first.state_dict())
        attach_lora(first, rank=2)
        with torch.no_grad():
            first[0].b.fill_(.2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            save_adapter(first, path, {"base_checkpoint_sha256": "abc", "seed": 0})
            with self.assertRaisesRegex(ValueError, "different base"):
                load_adapter(second, path, "def")
            metadata = load_adapter(second, path, "abc")
            self.assertEqual(metadata["seed"], 0)
            inputs = torch.randn(9, 5)
            torch.testing.assert_close(first(inputs), second(inputs))


if __name__ == "__main__":
    unittest.main()
