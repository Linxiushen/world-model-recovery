# Control v2 experiment

This is an independent continuation of the completed v1 image-goal PushT study. It uses the same official DINO-WM weights and local data; v1 results remain historical evidence. No hardware, paid API, or cloud GPU is used.

## Hypotheses

1. Match learning to planning: train a rank-4 predictor LoRA on both one-step prediction and the next autoregressive prediction, equally weighted. The second step receives the first prediction rather than a teacher target. Select checkpoints by held-out validation loss. The main controlled comparison keeps the complete CEM budget and cost unchanged.
2. Match the proprioceptive objective to task success: marginalize the linear encoder velocity subspace from the terminal embedding error. The image-goal cost, candidate generation, action limits, and planning budget stay fixed. This does not remove velocity-dependent visual features or convert the cost into exact XY distance. A position objective improvement is a planner result, not evidence that model weights improved.

## Data and selection

- Train environment seeds 0–39; validation 100–107.
- Development tasks 300–309. Both v1 and v2 may use them for method selection.
- The already observed v1 final panel 10000–10029 is excluded from tuning and new claims.
- Reserve untouched final panel 20000–20029, generated only after the v2 code, models and settings are frozen.
- Development selection prioritizes total successes on clean and block-shift conditions. Camera shift is a separate robustness check. Report every explored variant, not only the selected one.
- Training seed 0 is an initial pilot. Task bootstrap intervals do not measure uncertainty across training seeds.

Each run writes hashes for its source, task manifest, model and adapter. Early development baseline runs started before optional v2 planner/trace instrumentation was added; their own source hashes are retained. The default embedding scoring path is preserved and tested. All final variants run with the same frozen source, which is the basis of confirmatory comparisons.

## Evaluation

All models receive only RGB observations, pusher proprioception, goal RGB/proprioception and previously applied actions. The evaluator separately observes simulator state to report first-hit success within 75 microsteps (joint position error <20 pixels, angle error <π/9). It may stop inside a five-action chunk. No visual completion detector is claimed.

Three conditions use the same task seeds: clean, +35 pixel object translation and +4 pixel image translation. The latter shifts current observations while the saved goal stays in the original image coordinates. Training better dynamics alone need not fix this mismatch. Paired success differences use task bootstrap intervals, with no multiplicity correction; conditions are correlated and cannot be pooled as independent tasks.

Tasks are locally generated, contact-filtered and reachable from an offline privileged explorer. The deployed planner cannot access that explorer or task object state. This is not the official paper benchmark, real-robot evidence, language-conditioned control or foundation-model pretraining. Upstream pretraining overlap remains unknown.

## Execution

The immutable upstream cache and v1 latent datasets can be reused read-only. New model training writes to its own output directory.

```sh
python -m scripts.train_rollout_adapter --train artifacts/cache/train --validation artifacts/cache/validation --out models/v2-seed0
python -m scripts.evaluate_control --tasks artifacts/tasks-development --out artifacts/v2/dev-rollout --adapter models/v2-seed0/adapter.pt --policy adapted_mpc --model-seed 0 --conditions clean block_shift camera_shift --planning-horizon 2 --candidates 16 --iterations 2 --batch-size 8 --proprio-weight 0.2 --predictor-precision fp16
```

Use `--proprio-objective position` for the independently attributed planner ablation. Freeze completed development variants with `python -m scripts.freeze_v2 --variant NAME=DEV/config.json --out results/v2/experiment-freeze.json`. Generate `final_v2` tasks only with that freeze; final evaluation requires the matching `--experiment-variant NAME`. The freeze rejects changed source, changed adapters, mismatched settings, or a partial final panel.

## Completed development and independent evaluation

The position-only objective did not improve development success: clean/block/camera remained 6/10, 3/10, 4/10. The two-step adapter produced 6/10, 2/10, 5/10. A single bounded fallback continued from its validation-selected checkpoint for another 250 updates, assigning half of each visual loss to the top-32 moving patches. It produced the same 6/10, 2/10, 5/10 development outcomes. The control promotion gate therefore failed; v1 remains the reference/default pending independent characterization.

The motion pipeline consumes 750 training updates (500 initial + 250 continuation), compared with v1's 500. Its selected parameter lineage is 450 initial + 250 continuation updates. No equal-training-budget or motion-loss-only causal improvement claim is justified. Inference planning budgets are equal.

The final task generator produced 29 of 30 assigned tasks. Seed 20021 failed the fixed eligibility search before any final model evaluation. The original incomplete manifest and source/model freeze are preserved. See [the explicit protocol change](../results/v2/PROTOCOL_CHANGE.md) for the separately hashed evaluator that retains all 29 valid tasks, records the one generation failure, and reports the changed denominator. It does not replace the failed seed or call it a model failure.

Frozen models are also compared on the same clean reference-action trajectory prefixes. They receive the initial three observations and the actual future actions, and predict observations five and ten microsteps later. This auxiliary open-loop forecast test is distinct from task control and uses common observations/actions across models. Task-level paired intervals are nominal, not corrected for multiple metrics.

To reproduce the original v1 source freeze, check out the public `v1-source` tag. Its scientific source comes from the original local commit `e34fd388363afd8923143eb4a33dfdc6c4fd04d1`; the public export omits local cache links. Current v2 code intentionally differs, and the v1 source guard must not be disabled to hide that difference. For v2 installation and fresh-directory execution, use [the reproduction guide](REPRODUCING.md).

In the independent panel, assigned block shift seed 20013 was clipped by the boundary to 0.193394475 pixels instead of the requested 35 pixels. Both models received the same intervention and this task remains in all assigned-condition results. Do not describe every task as a realized 35-pixel shift.
