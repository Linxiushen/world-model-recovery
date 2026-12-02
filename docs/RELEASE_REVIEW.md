# Delivery review — 2026-12-02

This is a local, reviewable research release candidate. The new project has not
been uploaded publicly; no DINO-WM PR, community message, independent adoption
or recruiting outcome is claimed.

## Verified evidence

| Item | Verified state |
|---|---|
| Source and runtime identity | Original freeze unchanged; code/config/base-model/encoder/adapters/FP16 calibration identities verified by the full runner |
| Final tasks | All 30 requested seeds generated after freeze; exact reference replay, no initially successful task and no dropped seed |
| Primary matrix | 720/720 episodes; main and matched-adapter reset summaries both complete=true with no integrity diagnostics |
| Model artifacts | Three real 959,443-byte LoRA files; 235,392 trainable parameters each; three training/control/calibration records |
| Training quality | Validation visual MSE reductions 6.24%, 6.21%, 5.85%; matched/shuffled/physical-zero controls retained |
| Control conclusion | No established positive control gain; camera-shift adaptation regression and seed-dependent reset outcomes disclosed |
| Fixed gallery | 27/27 traces, predeclared seeds and conditions; source/render hashes, partial timestamps and browser behavior checked |
| Post hoc holding | 630/630 assigned learned-policy cases processed; final integrity check passed; 13 strict replay mismatches retained as unknown |
| Main environment tests | 95 passing in a separately installed locked virtual environment |
| Diagnostic tests | 17 passing after restoring only the bundled development fixtures into that isolated installation |
| CPU integration | Official model loaded and rollout checked in the separate environment; existing verified cache reused |
| Upstream patch | Minimal causal-mask device buffer fix; unpatched failure, four patched passing CPU tests, apply/reverse checks; not submitted |

The 720 rows reuse 30 tasks. They are not 720 independent tasks. Training seeds
share a base checkpoint and task panel. Nominal bootstrap intervals are
exploratory and not multiplicity-adjusted; Wilson and conservative bounded
intervals remain in the JSON. Ground-truth first-hit stopping is explicit.

## Reproduction and packaging boundaries

The source-root CLI is the supported entry point. The project wheel does not
include the `scripts` namespace, so installing a wheel outside the source tree
is not a supported CLI deployment. Run the documented commands from an extracted
source root. Apple MPS and CPU integration are checked; CUDA and another machine
have not been validated. The isolated installation is not third-party adoption.

The optional packager data flag reads only `artifacts/data`; the reproduction
guide explains this behavior, safe restoration and manifest verification.
The source contains 29 hash-verified development fixture files plus their
manifest. Explicit Git ignore exceptions retain them; raw cache/virtual
environments and upstream weights remain ignored.

The local review archive keeps original logs. The public candidate is produced
from a clean Git archive with `results/**/*.log` omitted, plus the verified raw
synthetic data. No original episode, model, task, freeze or diagnostic record is
rewritten to hide a mismatch or change a result. The omitted logs contain local
runtime paths; machine-readable outcome/provenance records use relative paths.
No credential was found in the source/metadata scan.

Every packaged file is listed with SHA-256 in PACKAGE-MANIFEST.json. Archive
checks, source commit identity, actual file counts, sizes and whole-ZIP hashes
are recorded separately in `dist/delivery-verification.json`. The final report's
own QA/postprocessing receipts describe its visible content and any artifact-only
presentation changes. No frozen controller source was edited for presentation.

## Limits on the claims

The original DINO-WM/DINOv2 authors supply the base model and encoder. This
project supplies an integration, LoRA adaptation, closed-loop control experiment,
failure analysis and a reproducible delivery. LoRA, CEM and SDPA are existing
methods; no novel foundation model or general algorithm is claimed.

The task is image-goal 2D pushing. It has no language conditioning, real-robot
transfer or physical grasping demonstration. The local task distribution differs
from the paper's benchmark; pretraining overlap is unknown. Decoder appearance
is not a substitute for measured control quality.

The model results are complete, including negative findings. Community standing
requires actual external use, replication or accepted contribution; a prepared
archive and draft PR text do not establish those outcomes.
