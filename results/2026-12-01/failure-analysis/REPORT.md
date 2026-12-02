# Post hoc terminal-motion diagnostic

Descriptive recorded-action analysis after freeze; no changes to primary scores, controls or example selection. Terminal behavior does not identify the cause of failure.

All 15 actually applied actions in the final three full chunks have Euclidean norm <=1e-9. Can reflect clipping; not proof of intended zero commands.

A residual below threshold is not a task-progress guarantee. Alarm eligibility additionally depends on available history; reported below-threshold counts are descriptive, not alarm implementation faults.

| Run | Condition | Failures / assigned | Failures with zero final 15 applied actions | Failures ending below alarm threshold | Episodes with alarms |
|---|---|---:|---:|---:|---:|
| frozen_mpc | clean | 11/30 | 2 | None | 0 |
| frozen_mpc | block_shift | 26/30 | 5 | None | 0 |
| frozen_mpc | camera_shift | 8/30 | 1 | None | 0 |
| adapted_mpc_seed0 | clean | 11/30 | 0 | None | 0 |
| adapted_mpc_seed0 | block_shift | 25/30 | 2 | None | 0 |
| adapted_mpc_seed0 | camera_shift | 12/30 | 2 | None | 0 |
| residual_mpc_seed0 | clean | 10/30 | 0 | 10 | 14 |
| residual_mpc_seed0 | block_shift | 23/30 | 1 | 23 | 29 |
| residual_mpc_seed0 | camera_shift | 11/30 | 0 | 0 | 30 |
| adapted_mpc_seed1 | clean | 11/30 | 0 | None | 0 |
| adapted_mpc_seed1 | block_shift | 25/30 | 4 | None | 0 |
| adapted_mpc_seed1 | camera_shift | 12/30 | 0 | None | 0 |
| residual_mpc_seed1 | clean | 12/30 | 0 | 12 | 12 |
| residual_mpc_seed1 | block_shift | 25/30 | 2 | 25 | 29 |
| residual_mpc_seed1 | camera_shift | 14/30 | 0 | 0 | 30 |
| adapted_mpc_seed2 | clean | 11/30 | 0 | None | 0 |
| adapted_mpc_seed2 | block_shift | 25/30 | 2 | None | 0 |
| adapted_mpc_seed2 | camera_shift | 12/30 | 2 | None | 0 |
| residual_mpc_seed2 | clean | 12/30 | 0 | 12 | 12 |
| residual_mpc_seed2 | block_shift | 26/30 | 4 | 23 | 29 |
| residual_mpc_seed2 | camera_shift | 14/30 | 1 | 0 | 30 |
