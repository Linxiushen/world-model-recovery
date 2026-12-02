# Supplementary first-hit stability diagnostic

Analysis label: **final**. CPU-only, post-freeze analysis; no primary result was changed.

| Policy / adaptation seed | Condition | Assigned | Primary hits (recorded) | Replay-verified hits | All 20 retained | Final step retained | Unknown | Excluded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| residual_mpc / 0 | block_shift | 30 | 7 | 7 | 7/7 | 7/7 | 1 | 0 |
| residual_mpc / 0 | camera_shift | 30 | 19 | 18 | 18/18 | 18/18 | 1 | 0 |
| residual_mpc / 0 | clean | 30 | 20 | 19 | 19/19 | 19/19 | 2 | 0 |

Both retention columns use replay-verified primary successes as their denominators. Different policies have different successful subsets; these conditional comparisons are descriptive, not causal.

- Post-hoc descriptive diagnostic; primary first-hit labels and rates are unchanged.
- Ground truth verifies first hit and defines hold start; visual recognition or oracle-free stopping is not tested.
- Zero relative action retargets the current pusher position each microstep through PD control; it is not zero force or a fixed absolute hold.
- Conditional retention uses policy-specific successful subsets and is not a causal policy comparison.
- No original full simulator snapshots were stored; exact saved telemetry and available RGB checks are not full-state checksums.
- The unexecuted CEM chunk and original policy continuation are not evaluated.
- pusher_servo is excluded from recorded-action replay because it did not save action traces.
- Unknown/mismatched cases remain explicit; an observed retained-hit count over assigned cases is not a complete stability rate when unknowns exist.

Diagnostic processing complete: `True`. Inputs unchanged: `True`. JSONL input errors: `0`.
Per-episode checks, hold samples and failures are in `episodes.jsonl` and `failures.json`; input/source hashes and software versions are in `receipt.json`.
