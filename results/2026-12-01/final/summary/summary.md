# Paired control evaluation

Integrity: **PASS**.

Criterion: `dino_pose_goal`. Split: `final_test`. Expected environment seeds: 30.

| Candidate | Training seed | Condition | Paired N | Baseline success | Candidate success | Delta (percentage points) | Paired bootstrap 95% CI |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| adapted_mpc | 0 | block_shift | 30 | 13.3% | 16.7% | 3.3 | [-10.0, 16.7] |
| adapted_mpc | 0 | camera_shift | 30 | 73.3% | 60.0% | -13.3 | [-26.7, -3.3] |
| adapted_mpc | 0 | clean | 30 | 63.3% | 63.3% | 0.0 | [-13.3, 13.3] |
| adapted_mpc | 1 | block_shift | 30 | 13.3% | 16.7% | 3.3 | [-10.0, 16.7] |
| adapted_mpc | 1 | camera_shift | 30 | 73.3% | 60.0% | -13.3 | [-26.7, -3.3] |
| adapted_mpc | 1 | clean | 30 | 63.3% | 63.3% | 0.0 | [-13.3, 13.3] |
| adapted_mpc | 2 | block_shift | 30 | 13.3% | 16.7% | 3.3 | [-10.0, 16.7] |
| adapted_mpc | 2 | camera_shift | 30 | 73.3% | 60.0% | -13.3 | [-26.7, -3.3] |
| adapted_mpc | 2 | clean | 30 | 63.3% | 63.3% | 0.0 | [-10.0, 10.0] |
| residual_mpc | 0 | block_shift | 30 | 13.3% | 23.3% | 10.0 | [-3.3, 23.3] |
| residual_mpc | 0 | camera_shift | 30 | 73.3% | 63.3% | -10.0 | [-23.3, 0.0] |
| residual_mpc | 0 | clean | 30 | 63.3% | 66.7% | 3.3 | [-10.0, 16.7] |
| residual_mpc | 1 | block_shift | 30 | 13.3% | 16.7% | 3.3 | [-6.7, 13.3] |
| residual_mpc | 1 | camera_shift | 30 | 73.3% | 53.3% | -20.0 | [-36.7, -6.7] |
| residual_mpc | 1 | clean | 30 | 63.3% | 60.0% | -3.3 | [-16.7, 10.0] |
| residual_mpc | 2 | block_shift | 30 | 13.3% | 13.3% | 0.0 | [-13.3, 13.3] |
| residual_mpc | 2 | camera_shift | 30 | 73.3% | 53.3% | -20.0 | [-33.3, -6.7] |
| residual_mpc | 2 | clean | 30 | 63.3% | 60.0% | -3.3 | [-16.7, 6.7] |

equal allowance per planning call and maximum episode horizon; success early-stopping totals may differ.

Failure seed IDs, tolerance diagnostics, Wilson intervals, bounded difference intervals and resource measurements are in the JSON report.

## Assigned block-shift intensity

All assigned episodes remain in success-rate denominators.

| Comparison / training seed / policy | Minimum px | Median px | Maximum px | >=30 px / assigned | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| adapted_mpc / 0 / frozen_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| adapted_mpc / 0 / adapted_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| adapted_mpc / 1 / frozen_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| adapted_mpc / 1 / adapted_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| adapted_mpc / 2 / frozen_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| adapted_mpc / 2 / adapted_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 0 / frozen_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 0 / residual_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 1 / frozen_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 1 / residual_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 2 / frozen_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |
| residual_mpc / 2 / residual_mpc | 2.100000001490571 | 35.0 | 35.00000000000003 | 29/30 | 0 |

## Descriptive no-model references

Compute and policy inputs are not matched to CEM. These rows are not an equal-compute causal comparison.

| Reference | Condition | N | Success | Model calls | Failed seeds |
| --- | --- | ---: | ---: | ---: | --- |
| pusher_servo | block_shift | 30 | 6.7% | 0 | [10001, 10002, 10003, 10004, 10005, 10006, 10008, 10009, 10010, 10011, 10012, 10013, 10014, 10015, 10016, 10017, 10018, 10019, 10020, 10021, 10022, 10023, 10024, 10025, 10026, 10027, 10028, 10029] |
| pusher_servo | camera_shift | 30 | 23.3% | 0 | [10001, 10004, 10005, 10006, 10009, 10010, 10011, 10012, 10013, 10014, 10015, 10016, 10017, 10018, 10020, 10021, 10022, 10023, 10024, 10025, 10026, 10028, 10029] |
| pusher_servo | clean | 30 | 23.3% | 0 | [10001, 10004, 10005, 10006, 10009, 10010, 10011, 10012, 10013, 10014, 10015, 10016, 10017, 10018, 10020, 10021, 10022, 10023, 10024, 10025, 10026, 10028, 10029] |

- Bootstrap resamples paired environment seeds within one condition and trained model seed; nominal intervals are exploratory and not multiplicity-adjusted.
- A shared pretrained baseline is reused, not counted as independent trained replicates. Across-training-seed results are descriptive.
- Small or constant panels can produce degenerate bootstrap intervals; Wilson and conservative bounded intervals remain available.
- Recorded task identities and local adaptation splits do not establish absence of overlap with unknown official pretraining data.
- Canonical fixed-target coverage is diagnostic and can be unrelated to sampled image-goal success.
- Block shifts may be clipped by walls. Report actual displacement and the predeclared >=30 px descriptive count; weak/unknown events are not removed from assigned-seed success rates.
- Results with integrity diagnostics are incomplete evidence and must not be presented as a valid complete paired comparison.
