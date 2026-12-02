# Post-hoc first-hit stability diagnostic

This is an independent analysis written **after the primary experiment freeze**.
It does not change a controller, its saved actions, the primary first-hit metric,
or the original run files. The analysis is descriptive and must not be used to
select policies, calibration, precision, task seeds or presentation examples.

The tool restores each recorded task through the complete original action
prefix, then executes only the saved `applied_actions`. It requires exact
agreement for every saved row's success, position error, wrapped angle error and
coverage, for first-hit time and terminal episode telemetry, for disturbance
timing/actual offset, and for every available recorded RGB frame. It checks the
failed episodes too. Missing traces, missing expected captures, replay errors
and duplicated/missing episode records remain visible in the assigned inventory.

Only a fully verified primary success receives 20 additional `[0.0, 0.0]`
relative commands in the same simulator instance. These are two seconds at
10 Hz, retaining velocities and contact history. Each command targets the
pusher's current position through the existing PD controller; it is neither
zero force nor a hold of one fixed absolute target.

The two measurements are continuous retention at **all 20 samples** and
retention at **sample 20**. They differ when a trajectory leaves and reenters
tolerance. Per-episode output also includes first exit, successful hold-step
count, maximum pose errors and the 20 evaluator-only telemetry samples.

## Run

Use the existing project environment from the repository root. No model,
encoder, adapter inference, GPU, or model download is needed. The upstream
simulator imports PyTorch, but this tool selects CPU as its default device and
uses one CPU thread. It refuses runs whose `config.json` is not complete.

```sh
.venv/bin/python -B contributions/posthoc-stability/diagnose.py \
  --runs artifacts/dev-residual-fp16 \
  --freeze results/2026-12-01/experiment-freeze.json \
  --label development \
  --out results/2026-12-01/posthoc-stability/development-validation
```

For a **completed** final run:

```sh
.venv/bin/python -B contributions/posthoc-stability/diagnose.py \
  --runs results/2026-12-01/final/frozen_mpc \
  --freeze results/2026-12-01/experiment-freeze.json \
  --label final \
  --out results/2026-12-01/posthoc-stability/frozen_mpc
```

The output directory must not exist. For reproduction, choose another directory;
the tool never overwrites original runs or previous diagnostics. Multiple
completed run directories can follow `--runs`. A supplied `pusher_servo` run is
explicitly excluded from holding, while preserving its assigned cases in the
inventory, because it has no recorded action traces. Reconstructing servo actions
would be a different diagnostic.

To collect the full seven learned-policy runs, processing only completed inputs:

```sh
.venv/bin/python -B contributions/posthoc-stability/collect.py \
  --freeze results/2026-12-01/experiment-freeze.json \
  --run-root results/2026-12-01/final \
  --out-root results/2026-12-01/posthoc-stability --watch
```

Omit `--watch` for one pass. Watching stays in the current CPU process and polls
only completion metadata every 30 seconds. No controller or training run is
started. The collection retains the source version of every existing diagnosis
and audits its inputs and outputs before reuse. It never reruns a completed
diagnosis to make a mismatch disappear. `collection-summary.json` records the
processed/expected count, pending runs, original mismatches and source versions;
completion means that the full 630 assigned learned-policy cases were processed,
not that all replay checks passed. Before accepting final completion, the
collector rechecks every run's original trace/capture inputs, diagnostic output
hashes and receipt/audit hashes without rerunning physics. An integrity error
makes the collection incomplete with `inputs_unchanged=false`.

The initial `frozen_mpc` diagnostic used the earlier implementation, preserved
in its `diagnostic-source.py`. Later hardening adds full model/calibration
identity checks and JSONL corruption accounting; replay, exact equality and
holding criteria are unchanged. `provenance-audit.json` applies the stronger
identity checks retrospectively without changing the initial results.

## Outputs and interpretation

- `receipt.json`: freeze SHA-256, run/config/task/trace/capture and frozen-source
  hashes, diagnostic source and test-source hashes, software versions, input
  mutation check, and output hashes.
- `diagnostic-source.py`: the exact analysis executable used for this output.
- `episodes.jsonl`: every assigned seed and condition, recorded primary label,
  replay status, precise mismatch details or hold measurements.
- `failures.json`: diagnostic failures, original primary failures and any input
  changes detected during processing.
- `summary.json` and `REPORT.md`: separate policy × adaptation seed × condition
  counts; conditional retention among verified successes; observed retained-hit
  counts over all assigned cases with unknown cases reported separately.

Exit status 0 means the requested inventory was processed without replay errors
or input changes; 2 means errors/unknown cases or input changes are present.
Preflight failures stop execution. In output, `complete` describes processing,
not universal replay success: always inspect `diagnostic_unknown_or_mismatch`
and `run_errors`. Corrupt JSONL rows are recorded alongside the full assigned
inventory. Final runs must match the complete frozen model, adapter, calibration,
planning configuration and source identity, even when action replay succeeds.
Results with changed inputs have `complete=false` and must not be used.

Conditional rates have policy-specific success subsets. They are **not causal
policy comparisons** and do not replace the primary success rates. Do not pool
adaptation seeds as independent task samples. Missing replay is unknown, not
failure or zero retention. No stored full-state snapshot/checksum exists, so
exact saved telemetry and image agreement is a narrower reproducibility claim.

The evaluator's ground truth defines the first hit and holding start. This does
not show visual success recognition, oracle-free stopping, completion of the
unexecuted CEM chunk, or the outcome of letting the original policy continue.

## Implementation checks

```sh
.venv/bin/python -B -m unittest discover \
  -s contributions/posthoc-stability -p 'test_*.py' -v
```

The package includes the original development fixture under `fixtures/artifacts/`.
On a fresh extraction, restore those two small fixture folders before running the
test command above (existing identical files are preserved; conflicts fail):

```sh
python3 - <<'PYFIXTURE'
from pathlib import Path
import hashlib, json, shutil
source = Path('contributions/posthoc-stability/fixtures')
manifest = json.loads((source / 'manifest.json').read_text())
for name, digest in manifest.items():
    src, dst = source / name, Path(name)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest, name
    if dst.exists():
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == digest, name
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
PYFIXTURE
```

Tests use only this completed development fixture. They exercise real physics
replay, exact telemetry and single-pixel tamper detection, action precision,
partial-chunk boundaries, missing-case accounting, active-run refusal and input
mutation detection. No frozen source files are edited by this analysis.
