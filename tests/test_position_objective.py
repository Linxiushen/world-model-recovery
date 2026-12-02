import os
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from integrations.dino_wm.adapter import DinoWM
from wm_recovery.planning import LatentCEM


class LinearProprioModel:
    device = "cpu"
    frameskip = 5
    num_hist = 3
    goal_cost = staticmethod(DinoWM.goal_cost)

    def __init__(self):
        layer = torch.nn.Conv1d(4, 6, 1, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([
                [1., 0., 0., 0.], [0., 1., 0., 0.],
                [0., 0., 1., 0.], [0., 0., 0., 1.],
                [1., 0., 1., 0.], [0., 1., 0., 1.],
            ], dtype=torch.float64)[:, :, None])
            layer.bias.copy_(torch.arange(6, dtype=torch.float64) / 4)
        self.model = SimpleNamespace(proprio_encoder=SimpleNamespace(patch_embed=layer))
        self.forecast_batches = []

    def embed(self, raw, dtype=torch.float64, device="cpu"):
        layer = self.model.proprio_encoder.patch_embed
        raw = torch.as_tensor(raw, dtype=torch.float64)
        return (raw @ layer.weight[:, :, 0].T + layer.bias).to(device=device, dtype=dtype)

    def forecast(self, raw, dtype=torch.float64, device="cpu", visual=0.):
        proprio = self.embed(raw, dtype, device)
        return {"proprio": proprio,
                "visual": torch.full((*proprio.shape[:2], 4, 2), visual, dtype=dtype, device=device)}

    def predict_from_latents(self, observed, actions):
        self.forecast_batches.append(actions.copy())
        xy = actions[:, -1].mean(1)
        raw = np.concatenate([xy, xy * 2], axis=-1)[:, None]
        return self.forecast(raw, dtype=torch.float32)


class PositionObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.wm = LinearProprioModel()
        self.planner = LatentCEM(self.wm, proprio_objective="position")

    def test_independent_prediction_and_goal_velocity_changes_are_invariant(self):
        rng = np.random.default_rng(51)
        pred_raw = rng.normal(size=(16, 1, 4))
        goal_raw = rng.normal(size=(1, 1, 4))
        _, baseline = self.planner.goal_components(self.wm.forecast(pred_raw), self.wm.forecast(goal_raw))
        pred_raw[:, :, 2:] += rng.normal(size=(16, 1, 2)) * 100
        goal_raw[:, :, 2:] += rng.normal(size=(1, 1, 2)) * 100
        _, changed = self.planner.goal_components(self.wm.forecast(pred_raw), self.wm.forecast(goal_raw))
        torch.testing.assert_close(changed, baseline, rtol=1e-12, atol=1e-12)

    def test_both_position_dimensions_remain_penalized(self):
        goal = self.wm.forecast([[[0., 0., 0., 0.]]])
        for raw in ([[[1., 0., 7., -9.]]], [[[0., 1., -9., 7.]]]):
            _, cost = self.planner.goal_components(self.wm.forecast(raw), goal)
            self.assertGreater(cost.item(), .1)

    def test_matches_velocity_minimization_and_preserves_off_manifold_error(self):
        goal = self.wm.forecast([[[0., 0., 0., 0.]]])
        predicted = self.wm.forecast([[[1., 2., 7., -9.]]])
        predicted["proprio"][:, :, 0] += .7
        difference = (predicted["proprio"] - goal["proprio"])[0, 0]
        velocity = self.wm.model.proprio_encoder.patch_embed.weight[:, 2:4, 0]
        fitted = torch.linalg.lstsq(velocity, difference).solution
        expected = (difference - velocity @ fitted).square().mean()
        _, actual = self.planner.goal_components(predicted, goal)
        torch.testing.assert_close(actual[0], expected)

    def test_visual_term_is_unchanged_with_and_without_patch_weighting(self):
        predicted = self.wm.forecast([[[1., 2., 7., -9.]]], visual=2.)
        goal = self.wm.forecast([[[0., 0., 1., 2.]]])
        generator = torch.Generator().manual_seed(17)
        predicted["visual"] = torch.randn(1, 1, 4, 2, generator=generator)
        for patch_weight in (0., .7):
            objectives = [LatentCEM(self.wm, proprio_objective=obj, goal_patch_weight=patch_weight)
                          for obj in ("embedding", "position")]
            for planner in objectives:
                planner.goal_patch_indices = torch.tensor([0, 1])
                planner.goal_patch_scale = .5
            visual = [planner.goal_components(predicted, goal)[0] for planner in objectives]
            torch.testing.assert_close(*visual, rtol=0, atol=0)
            if patch_weight == 0.:
                expected = self.wm.goal_cost(predicted, goal, 0.)
                torch.testing.assert_close(visual[1], expected, rtol=0, atol=0)
            self.assertGreater(visual[0].item(), 0.)

    def test_half_and_double_inputs_and_outer_autocast(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                predicted = self.wm.forecast([[[1., 2., 4., -8.]]], dtype=dtype)
                changed = self.wm.forecast([[[1., 2., -4., 16.]]], dtype=dtype)
                goal = self.wm.forecast([[[0., 0., 2., 4.]]], dtype=dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    _, actual = self.planner.goal_components(predicted, goal)
                    _, shifted = self.planner.goal_components(changed, goal)
                    self.assertTrue(torch.is_autocast_enabled("cpu"))
                torch.testing.assert_close(actual, shifted, rtol=1e-6, atol=1e-6)
                self.assertEqual(actual.dtype, torch.float64 if dtype == torch.float64 else torch.float32)
                self.assertEqual(actual.device, predicted["proprio"].device)

    @unittest.skipUnless(os.environ.get("WM_TEST_ACCELERATOR") == "1", "explicit accelerator test opt-in")
    def test_forecasts_on_accelerator_use_same_objective(self):
        devices = []
        if torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")
        if not devices:
            self.skipTest("no accelerator available")
        cpu_predicted = self.wm.forecast([[[1., 2., 7., -9.]]], dtype=torch.float32)
        cpu_goal = self.wm.forecast([[[0., 0., 1., 2.]]], dtype=torch.float32)
        _, expected = self.planner.goal_components(cpu_predicted, cpu_goal)
        for device in devices:
            with self.subTest(device=device):
                predicted = {k: v.to(device) for k, v in cpu_predicted.items()}
                goal = {k: v.to(device) for k, v in cpu_goal.items()}
                _, actual = self.planner.goal_components(predicted, goal)
                self.assertEqual(actual.device.type, device)
                torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-6)

    @unittest.skipUnless(os.environ.get("WM_TEST_ACCELERATOR") == "1", "explicit accelerator test opt-in")
    def test_projection_initializes_from_real_mps_encoder_weights(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is unavailable")
        predicted = self.wm.forecast([[[1., 2., 7., -9.]]], dtype=torch.float32)
        goal = self.wm.forecast([[[0., 0., 1., 2.]]], dtype=torch.float32)
        _, expected = self.planner.goal_components(predicted, goal)
        self.wm.model.proprio_encoder.patch_embed = self.wm.model.proprio_encoder.patch_embed.float().to("mps")
        self.wm.device = torch.device("mps")
        planner = LatentCEM(self.wm, proprio_objective="position", predictor_precision="fp16")
        self.assertEqual(planner._velocity_basis.device.type, "cpu")
        self.assertEqual(planner._velocity_basis.dtype, torch.float64)
        with torch.autocast("mps", dtype=torch.float16):
            _, actual = planner.goal_components({k: v.to("mps") for k, v in predicted.items()},
                                               {k: v.to("mps") for k, v in goal.items()})
        self.assertEqual(actual.device.type, "mps")
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-6)

    def test_default_embedding_keeps_original_cost_path(self):
        planner = LatentCEM(self.wm, horizon=2, candidates=4, elites=2, proprio_weight=.2)
        observed = self.wm.forecast([[[0., 0., 0., 0.]]], dtype=torch.float32)
        candidates = np.zeros((4, 2, 5, 2), dtype=np.float32)
        with mock.patch.object(self.wm, "goal_cost", wraps=self.wm.goal_cost) as original:
            actual, _, _ = planner.score_candidates(observed, np.empty((1, 0, 5, 2)), candidates, observed)
        original.assert_called_once()
        expected = self.wm.goal_cost(self.wm.predict_from_latents(observed, candidates), observed, .2)
        np.testing.assert_array_equal(actual, expected.detach().numpy())

    def test_same_planning_budget_and_component_receipt(self):
        observed = self.wm.forecast([[[0., 0., 0., 0.]]], dtype=torch.float32)
        goal = self.wm.forecast([[[.25, .25, 1., 1.]]], dtype=torch.float32)
        plans = []
        for objective in ("embedding", "position"):
            planner = LatentCEM(self.wm, horizon=2, candidates=4, elites=2, iterations=2,
                               batch_size=2, proprio_weight=.2, proprio_objective=objective)
            plans.append(planner.plan(observed, np.empty((0, 5, 2)), goal, np.zeros(4), np.ones(4)))
        for plan in plans:
            self.assertEqual(plan.model_rollouts, 8)
            self.assertEqual(plan.model_calls, 8)
            self.assertAlmostEqual(plan.predicted_cost,
                                   plan.predicted_visual_cost + .2 * plan.predicted_proprio_cost, places=6)

    def test_rejects_unknown_objective_and_incompatible_encoder(self):
        with self.assertRaisesRegex(ValueError, "proprio_objective"):
            LatentCEM(self.wm, proprio_objective="velocity")
        self.wm.model.proprio_encoder.patch_embed = torch.nn.Conv1d(3, 6, 1)
        with self.assertRaisesRegex(ValueError, "four-input"):
            LatentCEM(self.wm, proprio_objective="position")

    def test_rejects_position_indistinguishable_from_velocity(self):
        layer = self.wm.model.proprio_encoder.patch_embed
        with torch.no_grad():
            layer.weight[:, :2].copy_(layer.weight[:, 2:4])
        with self.assertRaisesRegex(ValueError, "separate position"):
            LatentCEM(self.wm, proprio_objective="position")


if __name__ == "__main__":
    unittest.main()
