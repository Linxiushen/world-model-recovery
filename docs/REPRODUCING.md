# Reproducing World Model Recovery

Run commands from the project root. The default public branch contains the v2
source and both historical v1 and v2 results. The verified accelerator is Apple
M5 / MPS with 24 GB unified memory. CPU model wiring was checked separately;
full CPU evaluation is slow. CUDA is an available device option, not a tested
performance or outcome claim. No robot, paid model API or cloud GPU is required.

## v2: inspect and verify without a model download

```bash
git clone https://github.com/Linxiushen/world-model-recovery.git
cd world-model-recovery
python3 release_tools/verify_release.py
python3 -m http.server 8800 --bind 127.0.0.1
# http://127.0.0.1:8800/results/v2/index.html
# http://127.0.0.1:8800/results/v2/final-gallery/index.html
```

The standard-library verifier checks frozen local source, adapter and task
hashes, the amendment runner, complete control panels, recorded episode hashes,
and shared forecast observation files. Before the official fetch, it explicitly
lists upstream source files absent from the cache. It does not rerun physics,
model inference or statistical estimation. A Release ZIP's file manifest can
also be checked with `--package-manifest PACKAGE-MANIFEST.json`.

The HTML report and its 18 fixed replay cases require no model server. These
are recorded simulator trajectories, not live browser inference. All 174 control
episodes and 29 common forecast tasks are included. The original assignment had
30 tasks; seed 20021 could not be generated under the frozen search budget.
The [amendment](../results/v2/PROTOCOL_CHANGE.md) evaluates all 29 constructible
tasks without replacing the missing seed or scoring it as a model failure.

Public path normalization changes only declared configuration/directory metadata.
The publication map records original and public hashes; numerical measurements,
frozen source, model weights, task files, original freeze and amendment runner
remain unchanged. Original run/delivery receipts describe the bytes audited
before release; some document hashes predate the updated release documentation.
The current package manifest binds the distributed files.

## v2: install and check the original source/model inputs

```bash
uv sync --frozen --python 3.12
uv run python -m unittest discover -s tests -q
uv run python -m integrations.dino_wm.fetch
uv run python release_tools/verify_release.py --require-upstream
uv run python release_tools/reproduce_v2.py --verify-only
uv run python -m integrations.dino_wm.smoke --device mps --out artifacts/my-smoke
```

The official source and model downloads exceed 1 GB. The fetch command verifies
pinned source revisions and the base archive digest. The first model load also
downloads and verifies the DINOv2 encoder. The adapter checks the actual base and
encoder identities. Base weights and downloaded source stay under `.cache/`;
they are not redistributed in this project. See the
[provenance and licensing notes](../integrations/dino_wm/README.md).

Use `--device cpu` for a CPU smoke. The published control comparison used an
FP16 predictor with an FP32 encoder on MPS; forecast error evaluation used FP32.
Different devices can change planning choices. A successful wiring check is
not a guarantee of identical success counts on another machine.

## v2: one development episode with the candidate adapter

This is a quick end-to-end wiring check on development seed 300, not a subset of
the independent final evaluation. It does not require training data or latent
caches. Use a new output directory each time.

```bash
uv run python -m scripts.build_tasks --out artifacts/reproduction/tasks-development --seeds 300:301 --split development
uv run python -m scripts.evaluate_control \
  --tasks artifacts/reproduction/tasks-development \
  --out artifacts/reproduction/one-episode \
  --seeds 300 --conditions clean --policy adapted_mpc --model-seed 0 \
  --adapter models/v2-motion-seed0/adapter.pt \
  --horizon 75 --planning-horizon 2 --candidates 16 --iterations 2 \
  --batch-size 8 --proprio-weight .2 --goal-patch-weight 0 \
  --proprio-objective embedding --predictor-precision fp16 \
  --device mps --capture-seeds 300
uv run python -m scripts.render_demo \
  --trace artifacts/reproduction/one-episode/clean_300.npz \
  --out artifacts/reproduction/one-episode-demo
```

Use `models/seed0/adapter.pt` for the v1 default on the same development task,
with a different output directory. The grey object's pose in the goal image is
the target. The green mark is a separate simulator reference. The initial image
is an observation, and a truncated final action chunk can leave prediction and
actual timestamps unmatched; the replay reports that difference.

## v2: rerun all frozen forecasts and control episodes

```bash
uv run python release_tools/reproduce_v2.py \
  --out artifacts/reproduction/v2 --device mps
```

This runs the shared 29-task prediction comparison, then 29 tasks × three
conditions × two models = 174 control episodes. It can take substantial time.
For just one stage, use `--mode forecasts` or `--mode control` with its own new
output directory. A control run also generates its statistical summary.

The wrapper imports the unchanged, hash-pinned original amendment runner and
copies `amendment.json` byte-for-byte into the new output directory. Only output
placement changes: the original runner still checks the frozen source, model,
task and planning settings against the project root. No original result is
overwritten, and incomplete output is preserved. A failed run requires a new
directory; automatic resumption is not implemented. `reproduction.json` records
the wrapper/runner/amendment identities and marks completion only after success.

Do not use `scripts.evaluate_control` directly on the incomplete original v2
manifest: that entry point correctly rejects an incomplete panel. Do not edit
the original manifest to mark it complete, replace seed 20021, or change frozen
weights to satisfy the guard. The explicit amendment is the valid execution
path for this published 29-task comparison.

Rerunning this already observed panel is replication, not a new independent
test. New modeling decisions require a newly declared unseen task partition.
All paired intervals in the published v2 comparison include zero; v1 remains
the default. The block intervention requests 35 pixels, but seed 20013 was
boundary-clipped to 0.193394475 pixels for both models and stays in the results.

## v2: regenerate training data and train new adapters

These commands write new data and new models. They do not replace the supplied
frozen artifacts. Source-only users can generate the train and validation data
locally; an optional raw-data release bundle avoids regeneration. Latent caches
are regenerated with the pinned encoder and are never required for inference.

```bash
uv run python -m scripts.collect_data --out artifacts/retrain/data/train --seeds 0:40 --split train --frames 60 --frameskip 5
uv run python -m scripts.collect_data --out artifacts/retrain/data/validation --seeds 100:108 --split validation --frames 60 --frameskip 5
uv run python -m scripts.cache_latents --data artifacts/retrain/data/train --out artifacts/retrain/cache/train --device mps
uv run python -m scripts.cache_latents --data artifacts/retrain/data/validation --out artifacts/retrain/cache/validation --device mps
uv run python -m scripts.train_rollout_adapter \
  --train artifacts/retrain/cache/train --validation artifacts/retrain/cache/validation \
  --out artifacts/retrain/two-step --epochs 10 --steps-per-epoch 50 \
  --batch-size 4 --rank 4 --lr .0002 --seed 0 --device mps
uv run python -m scripts.train_motion_adapter \
  --train artifacts/retrain/cache/train --validation artifacts/retrain/cache/validation \
  --init-adapter artifacts/retrain/two-step/adapter.pt \
  --out artifacts/retrain/motion --epochs 5 --steps-per-epoch 50 \
  --batch-size 4 --rank 4 --lr .0001 --seed 0 --device mps
```

Training uses simulator seeds 0–39 and validation 100–107; development tasks use
300–309. The published two-step run selected update 450 of its 500 updates.
Motion continuation selected its 250th update. Total training compute was 750
updates, while the selected parameter lineage was 450+250=700. V1 used 500
updates; this is not an equal-training-budget or motion-loss-only causal study.
Only training RNG seed 0 was tested for v2. New weights must be evaluated under
a new protocol, not substituted into the original freeze.

## Historical v1 instructions

The remainder applies only to the historical v1 source. Use a separate clone or
checkout so the v2 source guard is not bypassed:

```bash
git clone --branch v1-source https://github.com/Linxiushen/world-model-recovery.git world-model-recovery-v1
cd world-model-recovery-v1
```

`v1-source` is the sanitized public source snapshot corresponding to the original
local public candidate `e34fd388363afd8923143eb4a33dfdc6c4fd04d1`. Public commit
identifiers differ because local path-bearing history was not published.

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
