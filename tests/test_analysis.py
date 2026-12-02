import json
import unittest

from wm_recovery.analysis import calibration_metrics, paired_bootstrap_success, summarize_candidates, summarize_episodes, validate_splits


def episode(policy, seed, success, *, model_seed=1, condition="clean", **extra):
    return dict(policy=policy, model_seed=model_seed, seed=seed, condition=condition,
                split="test", success_metric="dino_pose_goal", success=success, steps=100,
                final_coverage=.98 if success else .2, max_coverage=.99 if success else .3,
                planning_calls=5, model_rollouts=100, elapsed_s=2.0,
                intervention_step=None, observed_disturbance=False, **extra)


class EpisodeIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.options = dict(baseline="base", candidate="new", expected_seeds=[10, 11],
                            expected_conditions=["clean"], expected_model_seeds=[1],
                            split_manifest={"train": [0, 1], "calibration": [5], "test": [10, 11]})
        self.rows = [episode("base", 10, False), episode("new", 10, True),
                     episode("base", 11, True), episode("new", 11, True)]

    def test_paired_improvement_and_resource_records(self):
        result = summarize_episodes(self.rows, **self.options)
        self.assertTrue(result["complete"])
        group = result["replicates"]["1"]["conditions"]["clean"]
        self.assertEqual(group["success_difference"]["delta"], .5)
        self.assertEqual(group["success_difference"]["wins"], 1)
        self.assertEqual(group["policies"]["new"]["success"]["rate"], 1)
        self.assertLess(group["policies"]["new"]["success"]["ci95"][0], 1)
        self.assertEqual(group["policies"]["new"]["planning_calls"]["mean"], 5)
        self.assertEqual(result, summarize_episodes(reversed(self.rows), **self.options))
        json.dumps(result, allow_nan=False)

    def test_missing_both_sides_and_duplicates_are_not_invisible(self):
        result = summarize_episodes(self.rows[:2] + [self.rows[0]], **self.options)
        self.assertFalse(result["complete"])
        self.assertEqual([r["issue"] for r in result["diagnostics"]].count("missing record"), 2)
        self.assertIn("duplicate records", [r["issue"] for r in result["diagnostics"]])
        self.assertEqual(result["replicates"]["1"]["conditions"]["clean"]["success_difference"]["n_pairs"], 0)

    def test_partition_leakage_and_unknown_pretraining_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "both calibration and test"):
            validate_splits({"calibration": [10], "test": [10]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_splits({"train": [1, 1], "test": [10]})
        options = dict(self.options, split_manifest={"train": [10], "test": [10, 11]})
        self.assertFalse(summarize_episodes(self.rows, **options)["complete"])
        result = summarize_episodes(self.rows, **dict(self.options, split_manifest=None))
        self.assertFalse(result["split_audit"]["provided"])
        self.assertIn("unknown pretraining", result["split_audit"]["scope"])

    def test_training_replicates_are_not_pooled_as_extra_environments(self):
        rows = self.rows + [episode("base", seed, True, model_seed=2) for seed in [10, 11]]
        rows += [episode("new", seed, False, model_seed=2) for seed in [10, 11]]
        report = summarize_episodes(rows, **dict(self.options, expected_model_seeds=[1, 2]))
        self.assertTrue(report["complete"])
        self.assertEqual(report["replicates"]["1"]["conditions"]["clean"]["success_difference"]["n_pairs"], 2)
        across = report["across_model_seeds_descriptive"]["clean"]
        self.assertEqual(across["mean_success_difference"], -.25)
        self.assertEqual(across["min_success_difference"], -1)
        self.assertNotIn("ci95", across)

    def test_budget_overruns_missing_measurements_and_bad_success_are_flagged(self):
        rows = [dict(row) for row in self.rows]
        rows[1]["model_rollouts"] = 200
        del rows[3]["model_rollouts"]
        result = summarize_episodes(rows, budgets={"model_rollouts": 100}, **self.options)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["diagnostics"]), 2)
        rows[0]["success"] = 1
        self.assertFalse(summarize_episodes(rows, **self.options)["complete"])

    def test_goal_pose_and_canonical_coverage_cannot_be_mixed_as_success(self):
        rows = [dict(row) for row in self.rows]
        rows[1]["success_metric"] = "canonical_coverage_95"
        result = summarize_episodes(rows, **self.options)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["success_metric"])
        explicit = summarize_episodes(rows, success_metric="dino_pose_goal", **self.options)
        self.assertFalse(explicit["complete"])
        self.assertTrue(any("declared criterion" in issue["issue"] for issue in explicit["diagnostics"]))

    def test_observed_fault_denominator_is_separate_from_assigned_outcomes(self):
        rows = [dict(row, condition="shift", intervention_step=25) for row in self.rows]
        rows[0]["observed_disturbance"] = True
        rows[1]["observed_disturbance"] = True
        result = summarize_episodes(rows, **dict(self.options, expected_conditions=["shift"]))
        group = result["replicates"]["1"]["conditions"]["shift"]
        self.assertEqual(group["success_difference"]["n_pairs"], 2)
        self.assertEqual(group["policies"]["base"]["success"]["total"], 2)
        self.assertEqual(group["policies"]["base"]["success_given_observed_disturbance"]["total"], 1)

    def test_invalid_physical_shift_measurement_is_not_a_valid_episode(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["actual_shift_pixels"] = -1.0
        report = summarize_episodes(rows, **self.options)
        self.assertFalse(report["complete"])
        self.assertTrue(any("actual_shift_pixels" in item["issue"] for item in report["diagnostics"]))


class CandidateScoringTests(unittest.TestCase):
    def candidates(self):
        return [dict(policy="wm", model_seed=None, seed=100, condition="shift", snapshot_id="s0",
                     candidate_id=name, horizon=5, predicted_utility=p, actual_utility=a, selected=selected)
                for name, p, a, selected in [("left", .9, .1, True), ("right", .2, .8, False)]]

    def test_high_confidence_looking_score_is_not_automatically_a_probability(self):
        result = summarize_candidates(self.candidates(), expected_candidate_ids=["left", "right"])
        self.assertTrue(result["complete"])
        self.assertIsNone(result["calibration"])
        self.assertAlmostEqual(result["mean_selection_regret"], .7)
        self.assertEqual(result["snapshots"][0]["pairwise_ranking_accuracy"], 0)

    def test_snapshot_candidate_completeness_horizons_and_selection(self):
        records = self.candidates()
        self.assertFalse(summarize_candidates(records[:1], expected_candidate_ids=["left", "right"])["complete"])
        records[1]["horizon"] = 10
        self.assertFalse(summarize_candidates(records)["complete"])
        records[1]["horizon"] = 5
        records[1]["selected"] = True
        self.assertFalse(summarize_candidates(records)["complete"])
        self.assertFalse(summarize_candidates([])["complete"])

    def test_probability_calibration_handles_endpoints_and_empty_bins(self):
        metrics = calibration_metrics([0, 1], [False, False], bins=4)
        self.assertEqual(metrics["brier"], .5)
        self.assertEqual(metrics["ece"], .5)
        self.assertEqual(metrics["reliability"][-1]["count"], 1)
        self.assertIsNone(metrics["reliability"][1]["mean_probability"])
        json.dumps(metrics, allow_nan=False)
        self.assertIsNone(calibration_metrics([], [])["brier"])
        with self.assertRaises(ValueError):
            calibration_metrics([1.4], [True])
        with self.assertRaises(ValueError):
            calibration_metrics([.5], [1])

    def test_tied_predictions_and_actual_outcomes_are_not_fake_ranking_wins(self):
        records = self.candidates()
        records[1]["predicted_utility"] = .9
        result = summarize_candidates(records)
        self.assertEqual(result["snapshots"][0]["pairwise_ranking_accuracy"], .5)
        records[1]["actual_utility"] = .1
        result = summarize_candidates(records)
        self.assertIsNone(result["snapshots"][0]["pairwise_ranking_accuracy"])


class PairedBootstrapTests(unittest.TestCase):
    def test_resampling_preserves_pairing_and_reports_seed(self):
        result = paired_bootstrap_success([True, False, True, False], [True, False, True, False],
                                          samples=500, seed=21)
        self.assertEqual(result["difference"]["bootstrap_ci95"], [0, 0])
        self.assertLess(result["baseline"]["bootstrap_ci95"][0], result["baseline"]["bootstrap_ci95"][1])
        self.assertEqual(result["bootstrap"]["rng_seed"], 21)
        self.assertEqual(result, paired_bootstrap_success([True, False, True, False], [True, False, True, False],
                                                         samples=500, seed=21))

    def test_all_success_panel_retains_noncollapsed_wilson_interval(self):
        result = paired_bootstrap_success([False] * 3, [True] * 3, samples=100)
        self.assertEqual(result["candidate"]["bootstrap_ci95"], [1, 1])
        self.assertLess(result["candidate"]["ci95"][0], 1)
        self.assertLess(result["difference"]["delta_ci95"][0], 1)

    def test_empty_and_invalid_bootstrap_inputs(self):
        self.assertIsNone(paired_bootstrap_success([], [], samples=100)["difference"]["bootstrap_ci95"])
        with self.assertRaises(ValueError):
            paired_bootstrap_success([True], [], samples=100)
        with self.assertRaises(ValueError):
            paired_bootstrap_success([1], [True], samples=100)


if __name__ == "__main__":
    unittest.main()
