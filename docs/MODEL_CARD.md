# Model and system card

This is a simulation research prototype for image-goal pushing. It uses the
released DINO-WM PushT world model with a frozen DINOv2 ViT-S/14 visual encoder.
The base model was developed by its original authors. Our trainable contribution
is a small LoRA adaptation of the action-conditioned transition predictor;
our system contribution is observable-error-triggered history reset and an audited
prediction-to-execution experiment. It is not a new foundation model, a language
agent, a physical robot demonstration, or a reproduction of the paper's default
benchmark result.

## Inputs and decisions

The policy normally receives three RGB frames, pusher position/velocity, the two
previous five-action chunks, and a goal image with pusher proprioception. After
an alarm it temporarily receives only the latest frame, rebuilding history over
subsequent observations. The world model
forecasts the effects of candidate actions. CEM chooses a plan, executes its first
five microactions, and observes the result. The alarm variant compares the
predicted first future frame's visual features against the actual observation.
When its independently calibrated residual threshold is exceeded, it discards
stale history and the previous planning warm start before the next planning call.
All model policies replan after each chunk. The alarm is not a success probability.

The green mark in PushT images is the simulator's fixed reference. In these
experiments, the target is the grey object's pose in the supplied **goal image**.
Canonical green-target coverage is only a diagnostic and is not task success.

## Adaptation data and supervision

Training uses 40 independently reset simulator trajectories (2,400 macro
transitions). Validation and calibration each use eight separate trajectories
(480 transitions). Each macro transition contains five separately specified relative pusher
actions. A privileged explorer generates offline motion data and reachable goals;
its block coordinates and contacts are not passed into the model or online
planner. Training targets are frozen DINO features and embedded proprioception.

LoRA trains low-rank residual matrices on frozen predictor linear layers. Three
adaptation RNG seeds share the same released base checkpoint; they must not be
reported as three independently pretrained foundation models. Selection uses
validation prediction loss, never final control outcomes.

The fixed budget is 500 optimizer updates at batch size four: 2,000 window
draws sampled with replacement from 2,320 eligible training windows. The log
field `epoch` denotes ten 50-update validation rounds, not ten complete data
passes. This short adaptation budget is not a claim of training convergence.

## Scope and limitations

This environment is 2D rigid-body pushing with synthetic images. It provides no
evidence of real-robot transfer, grasping skill, language comprehension or general
multimodal intelligence. The local task distribution is contact-filtered and
reachable by an offline reference; it is not the official benchmark episode list.
Upstream pretraining seed overlap is unknown. A fixed-direction block translation
can help or hurt a task and does not guarantee that a failure has occurred; the
reported criterion is goal completion under an assigned disturbance. Decoded future images are
visualizations of the latent predictor; the decoder is not used for action
selection and image quality alone does not establish dynamics or control quality.

Check the run-specific results, raw episode logs, prediction controls and paired
confidence intervals before making any performance claim. All costs reported
here are measured local runtime, not estimates of real-time robot performance.

## Provenance and licenses

See `integrations/dino_wm/README.md` for pinned code revisions, official download
locations and SHA256 checks. The released checkpoint actually records epoch 2;
configuration training targets are not evidence of its completed training epochs.
Project source is MIT. DINO-WM code is MIT and DINOv2 is Apache-2.0; third-party
notices remain with their originals. Fetch pretrained weights from their official
hosts rather than treating our source license as permission to relicense them.

## Included trained artifacts

Each adapter contains only the learned LoRA residual matrices, not the official
base model. Each file is 959,443 bytes and contains 235,392 trainable parameters.
The exact model and inference-calibration identities are in
[models/manifest.json](../models/manifest.json) and the
[experiment freeze](../results/2026-12-01/experiment-freeze.json).

| Adaptation seed | Selected validation round | Initial visual MSE | Selected visual MSE | Relative reduction |
|---|---:|---:|---:|---:|
| 0 | 10 | 0.0977640 | 0.0916634 | 6.24% |
| 1 | 10 | 0.0977640 | 0.0916940 | 6.21% |
| 2 | 10 | 0.0977640 | 0.0920485 | 5.85% |

These are validation prediction errors under FP32 training evaluation. Final
control uses FP16 predictor autocast with a fresh precision-matched calibration;
the encoder remains FP32. The FP16/FP32 validation MSE ratios were approximately
1.000 for all three seeds. The development panel had the same 9/20 successful
cases in both precisions. This is an empirical acceptance check, not a claim of
numerical equivalence or lossless conversion. Inference merges LoRA into memory;
base and adapter files remain unchanged.

Matched actions outperform current-chunk shuffled and physical-zero controls
on validation. Those controls establish action dependence on this data; they do
not establish general physical understanding, long-horizon reliability or
closed-loop superiority. Final control outcomes and uncertainty are in
[RESULTS.md](../RESULTS.md). All three seeds are reported even if a seed performs
worse than the pretrained base.

The primary success detector has privileged evaluator access and stops at first
entry into the specified joint pusher/block position and block-angle tolerance.
The policy has no learned success detector. A separate post hoc zero-action hold
analysis is descriptive and must not be presented as policy-driven autonomous
stopping. There is no formal safety or out-of-distribution guarantee.
