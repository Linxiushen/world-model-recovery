# Paired control evaluation

Integrity: **PASS**.

Criterion: `dino_pose_goal`. Split: `final_test`. Expected environment seeds: 30.

| Candidate | Training seed | Condition | Paired N | Baseline success | Candidate success | Delta (percentage points) | Paired bootstrap 95% CI |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| residual_mpc | 0 | block_shift | 30 | 16.7% | 23.3% | 6.7 | [-6.7, 20.0] |
| residual_mpc | 0 | camera_shift | 30 | 60.0% | 63.3% | 3.3 | [0.0, 10.0] |
| residual_mpc | 0 | clean | 30 | 63.3% | 66.7% | 3.3 | [0.0, 10.0] |
| residual_mpc | 1 | block_shift | 30 | 16.7% | 16.7% | 0.0 | [-10.0, 10.0] |
| residual_mpc | 1 | camera_shift | 30 | 60.0% | 53.3% | -6.7 | [-20.0, 6.7] |
| residual_mpc | 1 | clean | 30 | 63.3% | 60.0% | -3.3 | [-10.0, 0.0] |
| residual_mpc | 2 | block_shift | 30 | 16.7% | 13.3% | -3.3 | [-10.0, 0.0] |
| residual_mpc | 2 | camera_shift | 30 | 60.0% | 53.3% | -6.7 | [-23.3, 10.0] |
| residual_mpc | 2 | clean | 30 | 63.3% | 60.0% | -3.3 | [-10.0, 0.0] |

equal allowance per planning call and maximum episode horizon; success early-stopping totals may differ.

Failure seed IDs, tolerance diagnostics, Wilson intervals, bounded difference intervals and resource measurements are in the JSON report.

## Assigned block-shift intensity

All assigned episodes remain in success-rate denominators.

| Comparison / training seed / policy | Minimum px | Median px | Maximum px | >=30 px / assigned | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| residual_mpc / 0 / adapted_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 0 / residual_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 1 / adapted_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 1 / residual_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 2 / adapted_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 2 / residual_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |

- Bootstrap resamples paired environment seeds within one condition and trained model seed; nominal intervals are exploratory and not multiplicity-adjusted.
- A shared pretrained baseline is reused, not counted as independent trained replicates. Across-training-seed results are descriptive.
- Small or constant panels can produce degenerate bootstrap intervals; Wilson and conservative bounded intervals remain available.
- Recorded task identities and local adaptation splits do not establish absence of overlap with unknown official pretraining data.
- Canonical fixed-target coverage is diagnostic and can be unrelated to sampled image-goal success.
- Block shifts may be clipped by walls. Report actual displacement and the predeclared >=30 px descriptive count; weak/unknown events are not removed from assigned-seed success rates.
- Results with integrity diagnostics are incomplete evidence and must not be presented as a valid complete paired comparison.
