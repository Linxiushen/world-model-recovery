import tempfile
import unittest
from pathlib import Path

import numpy as np

from wm_recovery.environment import Disturbance, PushTEnvironment
from wm_recovery.tasks import ImageGoalTask, POLICY_KEYS, TASK_SCHEMA, load_task, pose_goal_success


def contact_task():
    """Known physical fixture, separate from learned-policy performance evaluation."""
    initial_override = np.array([256, 400, 256, 260, 0, 0, 0], dtype=np.float64)
    prefix = np.tile([0.0, -0.1], (10, 1))
    reference = np.tile([0.0, -0.2], (25, 1))
    with PushTEnvironment(size=64, horizon=35, terminate_on_success=False) as env:
        obs = env.reset(300, initial_state=initial_override)
        states, observations = [env.telemetry()["state"]], [obs]
        for action in np.vstack([prefix, reference]):
            obs, _, _, _, _ = env.step(action)
            observations.append(obs)
            states.append(env.telemetry()["state"])
    with PushTEnvironment(size=64, terminate_on_success=False) as goal_env:
        goal_env.reset(300, goal=states[-1])
        goal = goal_env.goal_observation
        goal_state = goal_env.telemetry()["goal_state"]
    return ImageGoalTask({
        "schema": np.array(TASK_SCHEMA), "success_metric": np.array("dino_pose_goal"),
        "reset_seed": np.array(300), "split": np.array("development"), "size": np.array(64),
        "frameskip": np.array(5), "history_length": np.array(3),
        "reset_initial_state": initial_override, "reset_state": states[0],
        "prefix_actions": prefix, "initial_state": states[10],
        "initial_rgb": observations[10]["rgb"], "initial_proprio": observations[10]["proprio"],
        "history_rgb": np.stack([observations[t]["rgb"] for t in [0, 5, 10]]),
        "history_proprio": np.stack([observations[t]["proprio"] for t in [0, 5, 10]]),
        "history_actions": prefix.reshape(2, 5, 2).astype(np.float32),
        "goal_reset_state": states[-1], "goal_state": goal_state,
        "goal_rgb": goal["rgb"], "goal_proprio": goal["proprio"],
        "reference_actions": reference, "reference_applied_actions": reference.copy(),
        "reference_endpoint_state": states[-1], "reference_endpoint_rgb": observations[-1]["rgb"],
    })


class ImageGoalTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = contact_task()

    def test_policy_inputs_exclude_object_state_and_future_reference(self):
        inputs = self.task.policy_inputs()
        self.assertEqual(set(inputs), set(POLICY_KEYS))
        for key in inputs:
            self.assertNotIn("state", key)
            self.assertNotIn("reference", key)
        inputs["goal_rgb"].fill(0)
        self.assertTrue(self.task.arrays["goal_rgb"].any())

    def test_exact_prefix_and_reference_replay(self):
        report = self.task.verify_reference()
        self.assertTrue(report["exact_prefix_replay"])
        self.assertTrue(report["exact_reference_replay"])
        self.assertTrue(report["reference_goal_success"])
        self.assertFalse(report["initial_goal_success"])

    def test_disturbance_time_is_relative_to_online_episode(self):
        with self.task.restore(episode_horizon=3,
                               disturbance=Disturbance("block_shift", 1, (30, 0))) as env:
            self.assertEqual(env.steps, self.task.prefix_len)
            flags = []
            for _ in range(3):
                _, _, _, _, info = env.step([0, 0])
                flags.append(info["exogenous_transition"])
            self.assertEqual(flags, [False, True, False])

    def test_npz_roundtrip_uses_no_pickled_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.npz"
            np.savez_compressed(path, **self.task.arrays)
            loaded = load_task(path)
            self.assertEqual(loaded.seed, 300)
            self.assertEqual(loaded.split, "development")
            self.assertTrue(loaded.verify_reference()["reference_goal_success"])

    def test_initially_satisfied_goals_are_rejected(self):
        data = dict(self.task.arrays)
        data["goal_state"] = data["initial_state"].copy()
        with self.assertRaisesRegex(ValueError, "already satisfies"):
            ImageGoalTask(data)

    def test_goal_requires_object_motion_even_when_pusher_moves(self):
        data = dict(self.task.arrays)
        data["goal_state"] = data["initial_state"].copy()
        data["goal_state"][0] += 100
        with self.assertRaisesRegex(ValueError, "object motion"):
            ImageGoalTask(data)

    def test_history_must_contain_executed_actions(self):
        data = dict(self.task.arrays)
        data["history_actions"] = data["history_actions"].copy()
        data["history_actions"][0, 0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "preceding applied"):
            ImageGoalTask(data)

    def test_pose_metric_wraps_angle_and_includes_pusher(self):
        goal = np.zeros(7)
        state = goal.copy()
        state[4] = 4 * np.pi + 0.1
        self.assertTrue(pose_goal_success(state, goal))
        state[0] = 21
        self.assertFalse(pose_goal_success(state, goal))


if __name__ == "__main__":
    unittest.main()
