# Experiment ledger — started 2026-12-01

## Scope and attribution

Local simulation on Apple M5 / 24 GB, using the official DINO-WM PushT model.
No hardware purchase, paid API or cloud GPU was used. The previous
`grasp-recovery-bench` is a separate project and supplies no result to this one.
No new-project public upload, external message or DINO-WM PR submission has
occurred in this work.

## Data and training

- Official source, encoder and checkpoint pinned and verified. Preprocessing
  checked against upstream; cached inference checked against the official path.
- Formal v4 contact data: 40 training trajectories / 2,400 macro transitions;
  eight validation / 480 and eight calibration / 480. Raw data and latent cache
  manifests bind partition, seed, shape, finiteness, continuity and hashes.
- Three rank-4 LoRA runs completed, 235,392 trainable parameters each. Each used
  500 optimizer updates at batch four; the epoch field means a 50-update
  validation round. All selected round ten, without a convergence claim.
- Initial visual validation MSE 0.0977640; selected seed 0/1/2 values
  0.0916634 / 0.0916940 / 0.0920485. These are prediction results, not control
  success results. Matched actions beat shuffled and physical-zero controls.
- Models copied to models/seed0..2 with exact SHA-256 identities. Original
  base weights remain untouched. LoRA is merged only in memory for inference.

## Development choices made before final task generation

- Development task seeds 300–309 retained after deterministic reachability
  checks. Goal/reference generation sees object state; online planning does not.
- A fixed initial-goal top-patch cost ablation produced the same total 9/20
  successes as the uniform-cost candidate. Uniform cost (weight zero) retained.
- Predictor FP16 was selected only after a predeclared gate: same 9/20 successful
  development cases as FP32, at most 2% validation-MSE increase, matched-action
  controls still better. All three measured FP16/FP32 MSE ratios were about one.
  This is not numerical equivalence; the encoder stays FP32.
- Residual calibration was recomputed for each merged adapter with the selected
  predictor precision. Old FP32 calibration files remain explicitly separate.
- SDPA/LoRA merging have CPU numerical/gradient checks and MPS probes. The
  164→92 ms predictor timing is a microbenchmark, not an end-to-end speed claim.
- The fixed-cadence residual method clears history/warm start after observed
  error. It is not a pre-execution risk gate and does not increase plan frequency.

## Frozen final experiment

The original freeze is results/2026-12-01/experiment-freeze.json, SHA-256:

`f86712e802a5f570521ad5016a9f1b096c5501683ce2c4cce5be4e0af1467296`

All final seeds 10000–10029 were generated only after that freeze. All 30 are
verified, initially unsatisfied and reference-reachable; none were dropped.
The source, model, calibration, precision and planner configuration remain
fixed throughout the one declared final matrix: 30 tasks × three conditions ×
eight policy variants = 720 episodes. The runner verifies each completed run
before accepting it and builds the final primary comparison automatically.

The main test criterion is evaluator-ground-truth first hit within 75 microsteps.
The same task panel and base checkpoint are reused across variants; these are
not 720 independent environment seeds. Early stopping can occur within a chunk,
so final forecast/actual timestamps are displayed separately when needed.

## Supplementary analyses and delivery

- The 27-slot gallery is predeclared: tasks 10000/10001/10002, three conditions,
  frozen/adapted seed0/residual seed0. All 27 real recordings are available;
  successes and failures remain. Gallery sources and rendering hashes are checked.
- Direct residual-versus-adapted comparisons isolate the history-reset change
  using the existing paired logs and the same summarizer. No new control run or
  parameter selection is involved.
- First-hit holding is an explicitly post hoc CPU action-replay diagnostic.
  It requires exact recorded telemetry/RGB agreement before extending a success
  by 20 zero-relative-action steps. Mismatches remain unknown; original scores
  and actions are never changed. Source versions and final input rechecks remain.
- Terminal-motion analysis is descriptive and post hoc. It cannot identify a
  causal optimizer failure from zero applied commands or establish task progress
  from a low forecast residual.
- A separate locked virtual environment passed 95 main tests, 17 diagnostic
  tests and CPU model smoke using the verified official cache. This is same-Mac
  environment reproduction, not an independent external user's adoption.
- A minimal upstream device-buffer patch is prepared. The unpatched CPU test
  fails, patched tests pass (four cases), and patch apply/reverse checks pass.
  No DINO-WM PR has been submitted or accepted.

The authoritative completed outcomes, uncertainty and limitations are recorded
in RESULTS.md and the final machine-generated summaries. Review and public
candidate archives must be created only after all runs and analyses finish.
