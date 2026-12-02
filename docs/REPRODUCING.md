# Reproducing the experiment

Run commands from the project root. The verified machine is an Apple M5 with
24 GB unified memory, using MPS. No physical robot, paid API or cloud GPU is
required. Python 3.12 and uv are needed. CPU integration is checked separately;
the full matrix is slow on CPU. CUDA is not benchmarked here.

## 1. View the evidence without a model download

```bash
python3 -m http.server 8800 --bind 127.0.0.1
# Open http://127.0.0.1:8800/results/2026-12-01/report/report.html
```

The report is static and the gallery replays recorded trajectories. Neither
requires a model server. Raw inputs, hashes, failure cases and JSON summaries
are included. A release ZIP contains PACKAGE-MANIFEST.json with every file hash.

## 2. Install and check model wiring

```bash
uv sync --frozen --python 3.12
uv run python -m unittest discover -s tests -q
uv run python -m integrations.dino_wm.fetch
uv run python -m integrations.dino_wm.smoke --device mps --out artifacts/my-smoke
```

Official source and model downloads exceed 1 GB. The fetcher checks pinned
revisions and the archive checksum; the adapter checks actual checkpoint and
encoder identities. Source licenses and official weight locations are recorded
in integrations/dino_wm/README.md. Keep upstream weights outside Git.

Our independent installation check creates a new virtual environment from the
locked dependencies, reuses the already verified official model cache, and runs
CPU tests/model inference. That verifies a separate environment on this Mac; it
is not an independent user's replication, fresh Internet download, Linux check,
or CUDA check. See the installation evidence in results/2026-12-01/installation/.

## 3. Run one development episode with the included adapter

This is a quick end-to-end check, not a final evaluation subset. It builds the
separate development panel and runs only seed 300 under the clean condition.

```bash
uv run python -m scripts.build_tasks --out artifacts/reproduction/tasks-development --seeds 300:310 --split development
uv run python -m scripts.evaluate_control \
  --tasks artifacts/reproduction/tasks-development \
  --out artifacts/reproduction/one-episode \
  --seeds 300 --conditions clean --policy adapted_mpc --model-seed 0 \
  --adapter models/seed0/adapter.pt \
  --horizon 75 --planning-horizon 2 --candidates 16 --iterations 2 \
  --batch-size 8 --proprio-weight .2 --goal-patch-weight 0 \
  --predictor-precision fp16 --device mps --capture-seeds 300
uv run python -m scripts.render_demo \
  --trace artifacts/reproduction/one-episode/clean_300.npz \
  --out artifacts/reproduction/one-episode-demo
```

The goal is the grey object's pose in the provided goal image. The green mark is
a separate simulator reference. The initial frame is an observation, not a
forecast. For a partial final chunk, forecast and actual timestamps differ and
no prediction error is reported for that unmatched pair.

## 4. Re-run the frozen 720-episode matrix

Use the included model files and included final task panel. Do not replace the
adapters with newly trained weights under the original freeze.

```bash
uv run python -m scripts.run_frozen_evaluation \
  --freeze results/2026-12-01/experiment-freeze.json \
  --tasks results/2026-12-01/tasks-final \
  --out artifacts/reproduction/final --device mps
```

All model policies use the frozen budgets: 75 microsteps, five separately specified actions
per chunk, two-chunk planning horizon, 16 candidates, two CEM iterations, batch 8,
proprioception weight .2, uniform visual cost and FP16 predictor. The encoder
remains FP32. Conditions are clean, +35-pixel requested block displacement and
+4-image-pixel camera translation, applied at online step zero.

The runner verifies source-file membership and hashes, task hashes, base model,
adapters, calibration and configuration before execution. It runs the
pusher-only reference, the pretrained model and adaptation/alarm variants for
seeds 0, 1 and 2. Completed runs can be reused only after an integrity audit.
Incomplete output is preserved and rejected; do not overwrite it. Use another
output directory for a fresh attempt. Platform floating-point differences can
change planning choices, so exact outcome equality is not assumed.

The final task seeds were generated only after the saved freeze. For task regeneration, use a separate output directory and the original freeze:

```bash
uv run python -m scripts.build_tasks \
  --out artifacts/reproduction/tasks-final \
  --seeds 10000:10030 --split final_test \
  --freeze-manifest results/2026-12-01/experiment-freeze.json
```

The outputs must remain separate from the shipped task directory. This is a
replication of the already observed panel, not a new held-out test.

## 5. Audit the original logs without running a model

```bash
uv run python -m scripts.summarize_results \
  results/2026-12-01/final/pusher_servo \
  results/2026-12-01/final/frozen_mpc \
  results/2026-12-01/final/adapted_mpc_seed0 \
  results/2026-12-01/final/residual_mpc_seed0 \
  results/2026-12-01/final/adapted_mpc_seed1 \
  results/2026-12-01/final/residual_mpc_seed1 \
  results/2026-12-01/final/adapted_mpc_seed2 \
  results/2026-12-01/final/residual_mpc_seed2 \
  --baseline frozen_mpc --reference-baseline pusher_servo --model-seeds 0,1,2 \
  --tasks results/2026-12-01/tasks-final --out artifacts/reproduction/statistics
```

This rejects missing/duplicate/incompatible episodes, reports paired intervals
within each condition and adaptation seed, and lists the unequal-compute servo
reference separately. It does not treat the shared pretrained baseline as three
independent replicas. Consult the post hoc stability contribution's README for
its independent action-replay and holding diagnostic.

## 6. Regenerate data and retrain the adapters

The review ZIP with --include-data includes the raw synthetic data. If starting
from source alone, generate it in new directories:

```bash
uv run python -m scripts.collect_data --out artifacts/retrain/data/train --seeds 0:40 --split train --frames 60 --frameskip 5
uv run python -m scripts.collect_data --out artifacts/retrain/data/validation --seeds 100:108 --split validation --frames 60 --frameskip 5
uv run python -m scripts.collect_data --out artifacts/retrain/data/calibration --seeds 200:208 --split calibration --frames 60 --frameskip 5
uv run python -m scripts.cache_latents --data artifacts/retrain/data/train --out artifacts/retrain/cache/train --device mps
uv run python -m scripts.cache_latents --data artifacts/retrain/data/validation --out artifacts/retrain/cache/validation --device mps
uv run python -m scripts.cache_latents --data artifacts/retrain/data/calibration --out artifacts/retrain/cache/calibration --device mps
```

The offline explorer may use object state to generate contact data. Object state
is removed before training and never enters online action selection.

For each adaptation seed 0, 1, 2, use the same budget; shown for seed 0:

```bash
uv run python -m scripts.train_adapter \
  --train artifacts/retrain/cache/train --validation artifacts/retrain/cache/validation \
  --out artifacts/retrain/seed0 --epochs 10 --steps-per-epoch 50 \
  --batch-size 4 --rank 4 --lr .0002 --seed 0 --device mps
uv run python -m scripts.calibrate_alarm \
  --data artifacts/retrain/cache/calibration --adapter artifacts/retrain/seed0/adapter.pt \
  --out artifacts/retrain/seed0/calibration-fp16.json --predictor-precision fp16 --device mps
```

The log field epoch means a validation round of 50 sampled updates. Total budget
is 500 updates × batch 4 = 2,000 window draws with replacement, not ten complete
passes through 2,320 windows. Selection is by validation loss; all three original
models selected round 10. No convergence claim is made.

Calibration uses separate seeds and the same merged-LoRA/FP16 inference path as
final control. Its 95th-percentile threshold detects observed prediction error;
it is not a task-success probability or a pre-action safety gate.

New training can produce different hashes and outcomes. Never edit the original
freeze to accept new weights or tune on its final tasks. Method development
requires a new experiment version, explicitly declared unseen task partition,
new freeze and new evaluation. Keep the original results intact.

## 7. Rebuild the report and package

```bash
uv run python -m scripts.build_report \
  --summary results/2026-12-01/final/summary \
  --training models/seed0 models/seed1 models/seed2 \
  --demo results/2026-12-01/final-gallery --out artifacts/reproduction/report
uv run python -m scripts.package_release --out dist/my-review-code-models-results.zip
```

All output paths must be new. The package includes source, tests, documentation,
models, results and contributions; official base weights and virtual environments
are excluded. Optional raw data is approximately 17 MB before ZIP compression.

**The packager reads optional data only from `artifacts/data`, and silently omits
it when that directory is absent.** The supplied review ZIP is checked to contain
this data. A source-only user who regenerated data in the `artifacts/retrain/data`
location above must first copy it into the expected location, refusing to
replace existing data:

```bash
python3 -c 'import shutil; shutil.copytree("artifacts/retrain/data", "artifacts/data")'
uv run python -m scripts.package_release --out dist/my-review-with-data.zip --include-data
```

Check PACKAGE-MANIFEST.json for artifacts/data/train, validation and calibration
entries; the flag alone is not evidence that data was included. Do not package
while evaluation/diagnostic outputs are still being written.
