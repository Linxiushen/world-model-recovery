import unittest

import numpy as np

from wm_recovery.environment import Disturbance, PushTEnvironment


class PushTEnvironmentTests(unittest.TestCase):
    def test_deterministic_reset_and_policy_observation(self):
        with PushTEnvironment(size=64, horizon=30, terminate_on_success=False) as env:
            first = env.reset(8)
            for _ in range(5):
                env.step([0.15, -0.1])
            second = env.reset(8)
            self.assertEqual(set(first), {"rgb", "proprio"})
            self.assertEqual(first["rgb"].shape, (64, 64, 3))
            self.assertEqual(first["proprio"].shape, (4,))
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])

    def test_snapshot_replay_preserves_contact_and_future(self):
        with PushTEnvironment(size=64, horizon=60, terminate_on_success=False) as env:
            env.reset(12, initial_state=[256, 400, 256, 260, 0, 0, 0])
            for _ in range(13):
                env.step([0, -0.2])
            snapshot = env.snapshot()
            original = env.observe()
            first_future = []
            for action in ([0.12, -0.1], [-0.1, -0.1], [0.0, 0.15]):
                obs, _, _, _, info = env.step(action)
                first_future.append((obs, info["coverage"], env.telemetry()["state"]))
            restored = env.restore(snapshot)
            for key in original:
                np.testing.assert_array_equal(original[key], restored[key])
            for action, (expected, coverage, state) in zip(
                ([0.12, -0.1], [-0.1, -0.1], [0.0, 0.15]), first_future
            ):
                actual, _, _, _, info = env.step(action)
                np.testing.assert_array_equal(expected["rgb"], actual["rgb"])
                np.testing.assert_array_equal(state, env.telemetry()["state"])
                self.assertEqual(coverage, info["coverage"])

    def test_fixed_event_is_marked_once_and_restored(self):
        with PushTEnvironment(size=64, horizon=6, terminate_on_success=False,
                              disturbance=Disturbance("block_shift", 2, (30, 0))) as env:
            env.reset(3)
            flags = []
            for _ in range(4):
                _, _, _, _, info = env.step([0, 0])
                flags.append(info["exogenous_transition"])
            self.assertEqual(flags, [False, False, True, False])
            snapshot = env.snapshot()
            expected = env.telemetry()["state"]
            env.step([0.2, 0.1])
            env.restore(snapshot)
            np.testing.assert_array_equal(expected, env.telemetry()["state"])

    def test_clipped_applied_action_and_horizon(self):
        with PushTEnvironment(size=64, horizon=1, terminate_on_success=False) as env:
            obs = env.reset(5)
            _, _, terminated, truncated, info = env.step([3, -2])
            np.testing.assert_array_equal(info["applied_action"], [1, -1])
            np.testing.assert_allclose(info["target_position"], obs["proprio"][:2] + [100, -100])
            self.assertTrue(info["action_clipped"])
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            with self.assertRaises(RuntimeError):
                env.step([0, 0])

    def test_goal_semantics_are_explicit(self):
        with PushTEnvironment(size=64, goal_kind="coverage") as env:
            with self.assertRaises(ValueError):
                env.reset(0, goal=[256, 400, 256, 256, 0, 0, 0])
        with PushTEnvironment(size=64, goal_kind="state") as env:
            goal = [256, 400, 256, 256, 0, 0, 0]
            env.reset(0, goal=goal, initial_state=goal)
            self.assertTrue(env.telemetry()["state_goal_success"])
            self.assertFalse(env.telemetry()["coverage_success"])

    def test_macro_transition_actions_and_observations_are_aligned(self):
        from scripts.collect_data import collect_episode

        with PushTEnvironment(size=64, horizon=10, terminate_on_success=False) as env:
            data = collect_episode(env, 1, frames=2, frameskip=5, split="train")
            self.assertEqual(data["applied_action"].shape, (2, 5, 2))
            self.assertEqual(data["rgb"].shape, (2, 64, 64, 3))
            np.testing.assert_array_equal(data["next_rgb"][0], data["rgb"][1])
            np.testing.assert_array_equal(data["next_proprio"][0], data["proprio"][1])
            np.testing.assert_array_equal(data["next_privileged_state"][0], data["privileged_state"][1])
            self.assertEqual(data["exogenous_transition"].tolist(), [False, False])
            self.assertEqual(data["truncated"].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
