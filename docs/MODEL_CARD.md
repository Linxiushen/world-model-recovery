# Model and system card

This is a simulation research prototype for image-goal pushing. It uses the
released DINO-WM PushT world model with a frozen DINOv2 ViT-S/14 visual encoder.
The base model was developed by its original authors. Our trainable contribution
is a small LoRA adaptation of the action-conditioned transition predictor;
our system contribution is audited prediction-to-execution experiments. The v1
study includes observable-error-triggered history reset; v2 tests two-step
autoregressive and motion-weighted dynamics adaptation. It is not a new foundation model, a language
agent, a physical robot demonstration, or a reproduction of the paper's default
benchmark result.

## Current v2 result and model choice

**The default remains the v1 seed-0 adapter.** Neither the development promotion
gate nor the independent evaluation established a stable advantage for the v2
candidate. The two-step and motion adapters are released as experimental
artifacts, including their training records and negative results.

| Condition | v1 seed 0 | v2 motion seed 0 | Paired success difference, nominal 95% CI |
|---|---:|---:|---:|
| Clean | 16/29 | 18/29 | +6.90 pp, [-6.90, +20.69] |
| Block shift | 6/29 | 6/29 | 0.00 pp, [-10.34, +10.34] |
| Camera shift | 14/29 | 15/29 | +3.45 pp, [-10.34, +17.24] |

This is 174 closed-loop episodes on 29 common tasks: 30 seeds were assigned,
but seed 20021 failed the frozen generation search. It was not replaced or scored
as a model failure. The [amendment](../results/v2/PROTOCOL_CHANGE.md) was made
before any final model outcomes. All control intervals cross zero. The independent
two-step forecast loss decreased by only 0.0495%; all seven paired forecast
metric intervals also cross zero. Only adaptation seed 0 was trained for v2.

The fixed requested block shift is 35 pixels; boundary clipping reduced seed
20013 to 0.193394475 pixels for both models. It remains in the denominator.
See [v2 results](../V2_RESULTS.md), [raw statistics](../results/v2/protocol-amendment-v2/summary/summary.json)
and [fixed replays](../results/v2/final-gallery/index.html).

## Inputs and decisions

The policy normally receives three RGB frames, pusher position/velocity, the two
previous five-action chunks, and a goal image with pusher proprioception. In the
historical v1 alarm variant, an alarm temporarily leaves only the latest frame, rebuilding history over
subsequent observations. The world model
forecasts the effects of candidate actions. CEM chooses a plan, executes its first
five microactions, and observes the result. The alarm variant compares the
predicted first future frame's visual features against the actual observation.
When its independently calibrated residual threshold is exceeded, it discards
stale history and the previous planning warm start before the next planning call.
All model policies replan after each chunk. The alarm is not a success probability.
The v2 comparison uses adapted MPC without the residual alarm or history reset.
Both compared models use a two-chunk planning horizon, 16 candidates, two CEM
iterations and a 75-microstep task budget.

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

LoRA trains rank-4 residual matrices on frozen predictor linear layers, with
235,392 trainable parameters per adapter. The three historical v1
adaptation RNG seeds share the same released base checkpoint; they must not be
reported as three independently pretrained foundation models. Selection uses
validation prediction loss, never final control outcomes.

The historical v1 budget is 500 optimizer updates at batch size four: 2,000 window
draws sampled with replacement from 2,320 eligible training windows. The log
field `epoch` denotes ten 50-update validation rounds, not ten complete data
passes. This short adaptation budget is not a claim of training convergence.

V2 uses 2,280 training windows and 456 validation windows with two future action
chunks. The two-step adapter trains for 500 updates at batch size four, selecting
update 450 by validation loss. Both future losses have weight 0.5, and the second
prediction uses the first predicted state rather than a teacher target. The
motion candidate continues that selected checkpoint for 250 further updates,
selecting its final update. Each step weights global visual MSE and the top-32
moving-patch MSE equally, plus proprioceptive MSE at weight 10/384.

The candidate therefore costs 750 optimizer updates in total, with a deployed
parameter lineage of 450+250=700 updates; v1 costs 500 updates. These are unequal
training budgets, so any difference cannot be attributed solely to the motion
loss. Training environment seeds are 0–39 and validation environment seeds
100–107 for both recipes.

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
notices remain with their originals. The official [DINO-WM OSF release project](https://osf.io/bmw48/)
declares CC BY 4.0 (checked 2026-12-02). The published adapter bundle uses
CC BY 4.0 with explicit upstream attribution and a description of the adaptation.
This does not change the MIT source-code license. Fetch pretrained weights from
their official hosts; the adapter bundle contains no base weights, encoder or
decoder. See [adapter attribution](../release_assets/huggingface-model/ATTRIBUTION.md).

## Included trained artifacts

Each adapter contains only learned LoRA residual matrices and metadata, not the
official base model. Five adapters are included:

| File | Bytes | Role |
|---|---:|---|
| models/seed0/adapter.pt | 959,443 | Default v1 reference |
| models/seed1/adapter.pt | 959,443 | Historical v1 seed comparison |
| models/seed2/adapter.pt | 959,443 | Historical v1 seed comparison |
| models/v2-seed0/adapter.pt | 959,827 | Experimental two-step adapter |
| models/v2-motion-seed0/adapter.pt | 963,795 | Experimental motion continuation |

The exact v1 model and inference-calibration identities are in
[models/manifest.json](../models/manifest.json) and the
[v1 experiment freeze](../results/2026-12-01/experiment-freeze.json). The v2 identities
and model-selection metadata are in the [v2 freeze](../results/v2/experiment-freeze.json)
and [adapter manifest](../release_assets/huggingface-model/adapter-manifest.json).

## Historical v1 validation and control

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
