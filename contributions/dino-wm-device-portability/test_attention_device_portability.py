"""CPU-only regression coverage; no checkpoints, CUDA, or simulator required."""
import unittest

import torch

from models.vit import ViTPredictor


class AttentionDevicePortabilityTests(unittest.TestCase):
    def make_predictor(self):
        torch.manual_seed(17)
        return ViTPredictor(
            num_patches=4, num_frames=3, dim=16, depth=2, heads=2,
            dim_head=8, mlp_dim=32, dropout=0.0, emb_dropout=0.0,
        )

    def attention_masks(self, model):
        return [(name, buffer) for name, buffer in model.named_buffers()
                if name.endswith(".bias")]

    def test_cpu_construction_forward_and_backward(self):
        model = self.make_predictor()
        inputs = torch.randn(2, 12, 16, requires_grad=True)
        output = model(inputs)
        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual(output.device.type, "cpu")
        self.assertTrue(torch.isfinite(output).all())
        (output * torch.randn_like(output)).mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_mask_keeps_frame_level_causality(self):
        model = self.make_predictor().eval()
        masks = self.attention_masks(model)
        self.assertEqual(len(masks), 2)
        frames = torch.arange(12) // 4
        expected = (frames[:, None] >= frames[None, :])[None, None]
        for _, mask in masks:
            torch.testing.assert_close(mask.bool(), expected)
        inputs = torch.randn(1, 12, 16)
        changed = inputs.clone()
        changed[:, 8:] += 100 * torch.randn_like(changed[:, 8:])
        with torch.no_grad():
            original = model(inputs)
            altered = model(changed)
        torch.testing.assert_close(original[:, :8], altered[:, :8], rtol=0, atol=0)
        self.assertGreater(float((original[:, 8:] - altered[:, 8:]).abs().max()), 1e-5)

    def test_mask_follows_module_dtype_and_device(self):
        model = self.make_predictor().to(dtype=torch.float64)
        masks = self.attention_masks(model)
        self.assertEqual(len(masks), 2)
        self.assertTrue(all(mask.dtype == torch.float64 for _, mask in masks))
        self.assertEqual(model(torch.randn(1, 12, 16, dtype=torch.float64)).dtype,
                         torch.float64)
        # Meta provides a second device without requiring any accelerator.
        model.to("meta")
        self.assertTrue(all(p.device.type == "meta" for p in model.parameters()))
        self.assertTrue(all(mask.device.type == "meta" for _, mask in self.attention_masks(model)))

    def test_nonpersistent_mask_preserves_state_dict_contract(self):
        original = self.make_predictor().eval()
        state = original.state_dict()
        for name, _ in self.attention_masks(original):
            self.assertNotIn(name, state)
        restored = self.make_predictor().eval()
        result = restored.load_state_dict(state, strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        inputs = torch.randn(1, 12, 16)
        with torch.no_grad():
            torch.testing.assert_close(original(inputs), restored(inputs), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
