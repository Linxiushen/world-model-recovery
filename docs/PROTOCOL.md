# Experimental protocol

Status: protocol and scoring contract. This document does not assert a trained
model improvement, a complete DINO-WM reproduction, or physical-robot performance.
Freeze a run manifest before final scoring and keep development evidence separate.

## Questions and claims

The primary causal question is whether a learned action-conditioned prediction
changes decisions in a way that improves actual closed-loop control after a
disturbance. Secondary questions concern action ranking, calibration and latency.
A plausible-looking predicted image, small latent loss, high training fit, or
large number of simulator episodes alone does not answer the primary question.

Start with a documented standard PushT task and preserve the checkpoint's goal criterion.
Use the same observation, action convention, initialization distribution and goal
representation as the checkpoint. Record any departure from the upstream setup,
especially model weights, camera rendering, pusher state normalization, action
repeat, planning horizon, candidate count and CEM iterations. A reduced planning
budget is a new local baseline, not the published default result.

For the current DINO-WM pilot, the primary task is its image/pose-goal criterion,
named `dino_pose_goal`. Canonical fixed-target overlap is a separate diagnostic
and may be unrelated to a sampled goal image. Do not report canonical 95% coverage
as though it were the sampled-goal task's success. Record both under explicit
names, and compare one declared `success_metric` at a time.

For the frozen final experiment, this is specifically a **ground-truth first-hit
metric within 75 microactions**. After every executed microaction, the evaluator
checks whether the Euclidean error of the concatenated pusher XY and block XY
is strictly below 20 pixels and the wrapped block-angle error is strictly below
pi/9. An episode succeeds if this happens at any step 1 through 75. The evaluator
then stops immediately, including in the middle of a five-action CEM chunk;
unexecuted actions from that chunk are not scored as executed. At 10 Hz, the
maximum control horizon is 7.5 seconds, excluding planning computation.

This early stopping uses privileged simulator success. The planner does not
receive the Boolean signal, object state or geometric error to select a new
action, but the evaluator uses success to decide that no further actions will
be executed. The reported success therefore does **not** establish visually
self-detected completion, autonomous stopping without an environment oracle,
completion after executing an entire five-action chunk, or remaining inside
the goal tolerance after first arrival. Both learned policies and the pusher-only
reference use the same evaluator stopping rule. Preserve this definition and all
frozen primary results; a later stability diagnostic must remain supplementary.

The related [upstream issue #26](https://github.com/gaoyuezhou/dino_wm/issues/26)
raises concerns about environment-derived success entering action masking and
planning termination. This local implementation uses its own control wrapper:
the success signal is an evaluator termination condition, not a CEM cost,
candidate-ranking signal or residual-alarm input. That narrower information
flow still requires the explicit oracle-stopping qualification above.

The sampled goal must require at least 25 pixels of object translation or 0.25
radians of object rotation from the initial state. This guard excludes goals
satisfied merely by moving the pusher. Apply it during deterministic task
generation before evaluating any model; record the rejected sample count and
thresholds. All policies receive exactly the same retained tasks.

### Deterministic image-goal task generator

`scripts/build_tasks.py` constructs a **local filtered task distribution**, not
the official DINO-WM benchmark episode list. It preserves upstream physics,
rendering, action convention and pose-goal tolerance. The offline privileged
explorer proposes reachable goals; its object-state access is not an online
policy capability. Search examines one trajectory for at most 600 microsteps,
considers starts from step 10 every five steps, and selects the earliest eligible
25-microstep window. At least one contact must occur during its first five steps;
the object-motion guard above and initially-unsuccessful guard both apply.
Record every rejected candidate and retain each requested seed or explicitly
mark generation failed. Selection never depends on any model's performance.

Task NPZ files save the reset seed, optional initial override, full float64
command prefix and reference actions. Exact prefix replay preserves collision
history that setting only body positions would lose. The three observation
history frames are at start-10, start-5 and start; two previous model actions
contain the ten actually applied microactions. Upstream goal rendering settles
one physics substep; save both the requested goal-reset state and the actual
rendered goal state. Verify that the exact reference replay reaches that rendered
goal. Reference actions, object states, filtering criteria and contact telemetry
are evaluator-only. `ImageGoalTask.policy_inputs()` returns only observation
history, proprioception, past applied actions and goal RGB/proprioception.

`ImageGoalTask.restore()` interprets a requested disturbance step relative to
the online episode, adds the prefix length internally and returns an environment
whose absolute `steps` still includes the prefix. Evaluation reports must
subtract that prefix. The final goal image remains in its original frame for
camera-shift tests. Final-task generation requires a saved model/policy/budget
freeze manifest. Development task artifacts do not establish learned success.

## Information boundary

Online policies may receive RGB observation history, measured pusher
proprioception, their previous applied actions, and a goal image or language goal.
The goal must have been available before control begins. If the system receives
an oracle geometric target rather than an image/language goal, label that input.

Block pose, overlap, target-pose distance, collision/contact state, actual
disturbance timing, simulator snapshots and counterfactual results are evaluator
data. Keep them out of the planner, uncertainty gate, fallbacks and policy prompt.
Log the policy observation keys. A fallback using object pose is an oracle
baseline and cannot establish a deployable improvement over the visual policy.

The one disclosed control-flow exception is evaluator-driven first-hit
termination. Do not describe the complete evaluated system as operating without
ground-truth success feedback merely because that feedback is absent from the
planner's input dictionary. No claim of visual success recognition is tested.

Reset policy state per episode. Fitted normalization, confidence mappings and
thresholds use training, validation or calibration data only. Freeze the mapping
before test collection. A latent distance, disagreement or predicted utility is
not a probability; call it uncertainty or a score until it has a declared
calibration target and held-out calibration procedure.

A held-out quantile threshold on prediction residuals is a calibrated alarm rule
without being a success probability. Report its false-alarm/trigger rates and
conditional outcomes; do not feed raw residuals to Brier/ECE metrics.

## Data and splits

Keep environment episode identifiers separate from model-training RNG seeds.
The manifest declares mutually exclusive `train`, `validation`, `calibration`,
`development` and `final_test` environment-seed sets and dataset/checkpoint hashes.
Hash-split whole episodes, not adjacent image pairs: otherwise neighboring frames
leak between partitions. Independently generated layouts can still duplicate
one another; seed disjointness is a necessary bookkeeping check, not proof that
an unknown pretrained checkpoint never saw similar data.

The pilot split assignment was fixed on 2026-12-01 before final evaluation:

| Partition | Environment seeds (Python stop-exclusive notation) |
| --- | --- |
| Train | `0:80` |
| Validation | `100:116` |
| Calibration | `200:220` |
| Development | `300:310` |
| Official-adapter prediction smoke development | `41700:41710` |
| Official-adapter candidate-ranking smoke development | `41800:41803` |
| Final test | `10000:10030` |

The extra development ranges are already inspected and may never be relabeled
as untouched tests. `integrations/dino_wm/smoke.py` used 41700--41709 for
true/shuffled/zero-action prediction probes and 41800--41802 for eight-candidate
reachable-goal ranking probes. Their receipt is
`results/2026-12-01/baseline-smoke/manifest.json`. They are development diagnostics,
not independently held-out control benchmarks.

At final-evaluation protocol preparation, seeds 10000--10029 had not been
accessed. Freeze the selected model, adapter/checkpoint hashes, goal generator,
calibration, budgets and perturbation conditions before generating their tasks
or executing control. Keep the freeze manifest and generation/evaluation
receipts. This local separation makes no assertion about the official
checkpoint's pretraining overlap: its original episode identities are unknown.

These are different task-generation data from the old Sawyer project, despite
some integer identifiers coinciding. The 30-seed final panel is modest evidence;
report uncertainty rather than claiming broad reliability. For a newly adapted
predictor, use model-training seeds 0, 1 and 2. Pass `split="final_test"` to the
scorer for this panel. Do not access it for model/threshold/goal-generator tuning.

New methods cannot reuse previously inspected final seeds as untouched tests.
Report official checkpoints with unknown pretraining episode identities honestly.
Inspect failed development cases freely; freeze model, thresholds, budgets and
test conditions before running a final panel. Do not tune after seeing the panel
and continue to call the same panel held out.

World-model transition labels are `(observation_t, applied_action_t,
observation_t+1)`. A commanded action may be clipped or overridden; preserve both
requested and applied actions. A teleport, external impulse or image shift is an
exogenous intervention, not a consequence of the robot action. Mark the boundary
and either condition the model explicitly on that intervention or exclude it from
ordinary dynamics loss. It can remain an out-of-distribution evaluation event.

Teacher-only data covers a narrow action distribution. Include controlled action
exploration if making claims about counterfactual action prediction. Keep actions
and next frames aligned after frame skipping/action repeats. Cache features with
encoder, transform and source-data hashes so stale embeddings cannot silently be
reused after changing the observation pipeline.

## Disturbances and paired control

Use a fixed-step disturbance as the primary assigned intervention, at the same
control time for every policy, with seed-determined displacement and severity.
Declare what happens if an episode succeeds before that time. Keep such episodes
in assigned-seed success counts and separately report whether the intervention
occurred. Do not artificially prolong only the successful policy to expose it.

Log command, observed physical effect and achieved task success separately. A
world-state translation and a force impulse are different interventions. A camera
shift alters policy observation, not physical geometry. For camera perturbations,
declare whether the goal image shifts with the current camera or remains in its
original frame; these test different failures.

The current physical intervention requests a fixed +35-pixel horizontal block
translation. Walls can clip that motion. Preserve the event's requested and
actual offsets, before/after poses and actual displacement norm. Report actual
block-shift minimum/median/maximum, missing measurements, and the descriptive
count with at least 30 pixels of actual displacement. This threshold was chosen
during development, before final evaluation. Keep weak and unknown-intensity
events in all assigned-seed success denominators; do not select final cases by
realized disturbance strength. Camera offsets are image pixels and do not enter
the physical >=30-pixel grouping.
The intervention also clears block linear/angular velocity, force and torque.
The >=30-pixel grouping describes translation amplitude only; a clipped shift
can still change momentum, and its task is never dropped from success rates.
The pusher-only reference updates its proportional controller every microstep;
model policies execute five-action chunks. It is a descriptive low-cost
reference, not a matched-inference comparison.

Every compared model policy receives the same initialization seeds, task goals,
condition grid, time horizon, action frequency and available sensor stream.
Report goal success over all assigned seeds. Conditional success after observed
disturbance is descriptive because condition exposure can still differ by policy.
PushT has no grasp; do not reuse grasp/regrasp terminology or metrics from Sawyer.

## Baselines and budgets

At minimum, compare a reactive/no-world-model control baseline, frozen-model
fixed-budget MPC or best-of-N, and the proposed calibrated rejection/replanning
policy. Add uncalibrated error-triggered replanning if calibration is claimed as
the source of improvement. The fallback itself needs an ablation: otherwise the
benefit may come from a second policy rather than world-model reliability.

Use action-shuffled and no-action models/predictors as negative controls. Compare
multi-step predicted outcomes and actual control, not only one-step loss.

Record planning calls, total imagined rollouts, model calls, elapsed time and
rejections. Match total inference/control budget for the primary comparison.
Adaptive replanning can spend the saved budget at different times, but its total
allowance must be the same. If budgets differ, publish the quality/cost curve.
Count rejected plans and fallback inference in the same budget. Separate encoder
cache setup, warm-up, steady-state planning and simulator-render time. Device
synchronization is required for accelerator timing; asynchronous dispatch time
alone under-reports latency. Do not compare GPU and CPU latency as an algorithmic
speedup.

For the fixed-cadence CEM comparisons, equality means the same candidate count,
iterations, model planning horizon, control stride, batch size, cost weights and
maximum episode horizon. A successful episode stops early and may use fewer
total planning calls/rollouts than a failed episode. Do not require observed
totals to be equal or prolong success to spend unused allowance. Audit each
recorded total against its actual planning-call count and the per-call allowance.
Keep task manifests, checkpoint/encoder provenance and assigned disturbances
identical across paired runs. Changed per-call budgets require a separately
labeled comparison, even if resulting total calls happen to match.

The development planner ablation is **observable goal-conditioned patch
weighting**, not object segmentation from simulator state. At the first plan,
rank DINO patches by the visible initial-observation versus goal feature error;
keep the top K indices fixed throughout the episode, including after history
resets. Let the fixed scale be the initial all-patch mean divided by the initial
top-K mean (denominator clamped at 1e-8). The visual planning cost is
`(1-w) * mean_all(error) + w * scale * mean_topK(error)`, plus the unchanged
proprioceptive cost. This matches the initial cost scale; it does not claim that
the two costs remain numerically equivalent later. Default `w=0`, `K=32`;
the final values are selected only from development comparisons and frozen
identically for all primary CEM model comparisons. Report changes to this
objective as planner ablations, not as evidence that model weights improved.

The current residual alarm acts **after** execution: when an eligible observed
five-microaction forecast residual exceeds the calibrated threshold, retain only
the latest observation and clear the previous CEM warm start. The next plan runs
at the same fixed cadence. This is a residual-triggered history reset, not a
pre-execution rejection of risky candidate actions or a higher replanning rate.
The legacy `rejections` counter records these history resets. Alarm eligibility
requires a complete action chunk and three observation-history frames. Calibrated
teacher-trajectory quantiles give no guaranteed false-alarm rate under the
planner's different state/action distribution; measure clean-control triggers.

Final adapter inference merges each LoRA residual into its base Linear weight.
Numerical roundoff can differ from executing separate residual operators, so
calibration must use the same merged implementation. Freeze and run records
identify the adapter file hash, `adapter_merged_for_inference=true` and the exact
set of `merged_lora_layers`, which must match training metadata's adapted layers.
These are adapter execution fields, separate from the frozen base-model identity.

Predictor execution precision is a separate frozen setting: `fp32` by default,
or predictor-only `fp16` autocast with the visual encoder remaining FP32. Equal
selected actions in one speed probe do not establish numerical equivalence.
`results/2026-12-01/runtime-selection-plan.json` predeclares the development
selection gate: at least 9/20 successes on seeds 300--309 under clean and
block-shift conditions, and true-action validation visual MSE at most 1.02
times matched FP32 inference. Compare the same merged model on the same 464
validation windows; the visual metric averages all 196 patches. Matched actions
must also retain lower visual MSE than shuffled and physical-zero current-action
controls. Use FP32 if any requirement fails. The measured receipts satisfy these development gates; FP16 was selected before
final task generation. This establishes the declared local quality/cost choice,
not numerical equivalence or a control-gain claim.

All three final calibration artifacts must use the chosen predictor precision,
and all primary CEM comparisons must use that same precision. Record it in run
arguments, frozen evaluation settings and calibration identity. Legacy development
runs and calibration files lacking this newly introduced field are interpreted
as FP32; a frozen calibration identity records that default explicitly. Such a
legacy FP32 calibration can never supply a threshold for FP16 control.

## Offline counterfactual analysis

Freeze a snapshot set independently of the evaluated policy, or explicitly label
policy-visited snapshot analyses as conditional. Restore complete simulator state
for each candidate, including velocities, random state and contact-relevant state.
Verify restoring/replaying identical state and actions yields identical outcomes.

Use the same candidate actions and execution horizon for all ranking methods.
The evaluator executes all candidate actions from cloned snapshots and records
their realized utility. Those oracle outcomes must never choose online actions,
fit test-time thresholds or select the presentation examples before scoring.
Report action-ranking agreement, selected-action regret against the candidate-set
oracle, and the rate of rejecting both helpful and harmful choices. The oracle
only bounds the finite candidate set, not the globally optimal policy.

Candidate utilities may be arbitrary real-valued scores. Only a genuine declared
success probability can be assessed with Brier score/reliability plots. Calibration
requires a Boolean outcome at a stated horizon and a separate calibration set.
Scores from multiple candidates at one snapshot are correlated; report clustered
uncertainty if making statistical claims, rather than treating them as independent
episodes. `analysis.py` leaves these candidate metrics descriptive.

## JSONL scoring contract

Each episode row requires `policy` (string), `model_seed` (integer or null for an
external frozen checkpoint), `seed` (environment integer), `condition`, `split`,
`success_metric` (nonempty criterion name), `success` (Boolean), `steps`,
`final_coverage` and `max_coverage` (both in [0,1]).
Optional resource fields are nonnegative `planning_calls`, `model_rollouts`,
`model_calls`, `rejections`, `elapsed_s`, `planning_time_s`. Optional evidence is
`intervention_step`, `observed_disturbance` and a list of `prediction_errors`.
Omitting disturbance evidence is reported as unknown, not as an unobserved event.

`summarize_episodes` takes the expected seed, condition and model-seed grid,
baseline/candidate labels, an optional split manifest and per-episode budgets.
It flags inconsistent success criteria, missing/duplicate/invalid rows, leakage in supplied partitions and budget
overruns. Summaries use complete valid pairs. It reports each model seed separately
and an explicitly descriptive across-model summary; repeated training runs do not
multiply the initialization sample size. Success-rate intervals are Wilson and
paired difference intervals are conservative bounded Hoeffding intervals.

`scripts/summarize_results.py` reads one or more `evaluate_control` run directories
and writes a machine-readable `summary.json` plus `summary.md`. It checks
`config.complete`, the complete configured episode grid, task-manifest and task
file hashes, per-call budget accounting, matching checkpoint/encoder provenance,
goal-success labels against recorded tolerances and adaptation/evaluation seed
overlap. It exits with status 2 when the evidence is incomplete and preserves
the diagnostics. Successful early stopping with smaller resource totals is
valid. The default environment panel is every seed in the task manifest; an
explicit `--seeds` selection is a labeled pilot subset. Final adapted-model
comparisons expect training seeds 0, 1 and 2 unless explicitly declared otherwise.

The run summarizer adds 10,000 deterministic paired percentile-bootstrap samples
with RNG seed 0 by default. The resampling unit is the environment-seed pair,
within one condition and one model-training seed. Both policy success rates and
their difference use the same resampled indices. Keep Wilson and conservative
bounded intervals alongside bootstrap intervals: an all-success or all-failure
small panel can have a misleadingly zero-width empirical bootstrap interval.
These nominal 95% intervals and sign tests are exploratory and unadjusted for
multiple conditions/policies. Conditions and training replicas are not pooled
as additional independent environment seeds.

A frozen external checkpoint has `model_seed=null`. Earlier frozen runs that
used the evaluator CLI's old default `model_seed=0` are explicitly normalized
from `config.adaptation=null` plus absence of an adapter; retain that normalization
in the summary provenance. One recorded pretrained baseline can be paired with
each independent adaptation seed. It remains one shared baseline, so comparisons
across training seeds are dependent and the across-seed mean/range is descriptive.
Failure reports list seed IDs, missed position/rotation tolerances and observed
disturbances. Residuals are summarized once per episode; they are diagnostic
associations and do not establish a causal failure explanation.

`--reference-baseline pusher_servo` lists an optional observable pusher-only
controller separately. It receives goal pusher proprioception, does not use
object pose or a learned world model, and reports zero model/planning calls.
Its tasks, disturbance assignment and maximum episode horizon are matched,
but compute and policy inputs are not. Report it as a descriptive low-cost
reference; a difference against this weak controller alone does not isolate
the value of learned dynamics. Keep the frozen/adapted CEM comparisons under
the strict common-budget checks above.

An offline candidate row requires `policy`, `model_seed`, `seed`, `condition`,
`snapshot_id`, `candidate_id`, `horizon`, `predicted_utility`, `actual_utility` and
`selected`. Larger utility is better. Each snapshot has exactly one selected
candidate and one horizon. If `predicted_success_probability` is supplied,
`actual_success` is required. Supply the expected candidate ID set to detect
missing candidates. Clone state and candidate action hashes belong in the run
manifest/trace metadata even though the scorer does not read simulator internals.

## Release gate

Development smoke panels establish feasibility, not a general improvement claim.
Before claiming model-quality gains: reproduce a documented standard task, freeze
the final setup, run at least three independent training replicates for newly
trained models, evaluate disjoint conditions/seeds, report failed cases and
compute, and inspect negative controls. Publish code/config/data/model hashes,
per-episode records and uncut illustrative traces. Clearly distinguish upstream
results, local adaptations and newly measured results.

Independent replication and actual external use are separate impact evidence.
A repository release, model upload or small documentation PR does not by itself
establish adoption or scientific novelty.
