# How the embodied control loop works

The task is specified by an image of the desired T-object pose and the desired
pusher state. There is no language model in this loop. The learned model answers:
“If I apply this sequence of actions, what visual and proprioceptive features
should I observe?” A planner uses that prediction to choose actions.

```mermaid
flowchart LR
  O[RGB observation and pusher state] --> E[Frozen DINOv2 and state embedding]
  G[Goal image and goal pusher state] --> E
  A[Candidate action chunks] --> W[DINO-WM predictor with optional LoRA]
  E --> W
  W --> C[CEM predicted goal cost]
  C --> X[Execute first five microactions]
  X --> P[Pymunk physics]
  P --> O
  W --> R[Forecast residual after execution]
  O --> R
  R --> H[Optional history and warm-start reset]
  H --> W
```

The diagram shows the online information path. The evaluator separately reads
object state to score first arrival and terminate an episode; that termination
is privileged and must not be confused with a learned success detector.

## A planning cycle

1. Encode the current history and the goal. Normally history contains three
   observations and the two intervening five-action chunks.
2. Sample 16 candidate sequences, each spanning two future chunks. The world
   model predicts each sequence's consequences. CEM keeps five elites and
   repeats once, using visual feature error plus weighted proprioceptive error.
3. Execute the first chunk, observing through the simulator. A chunk contains
   five separately specified consecutive actions, not one held action. The evaluator can
   stop a successful episode before all five execute.
4. Compare a full-chunk forecast with the matching observed time. A residual
   alarm is eligible only with three history frames. Above its calibration
   threshold, discard stale history and the previous CEM warm start.
5. Replan at the same cadence. Every model policy observes again after its
   executed chunk; the reset variant does not get a higher planning frequency.

For an ordinary full planning call, 16 candidates × two CEM iterations give
32 imagined candidate rollouts. Each has a two-chunk horizon. Batching changes
execution efficiency, not this search budget. Actual episode totals depend on
whether the goal is reached early.

## Code map

| Concern | Code | Boundary |
|---|---|---|
| Official model, normalization, feature rollout | `integrations/dino_wm/adapter.py` | No object-pose prediction input |
| Device-compatible attention | `integrations/dino_wm/attention.py` | Same learned weights and causal mask |
| LoRA installation, loading, merge | `wm_recovery/adaptation.py` | Base weights fixed; merge only in memory |
| Candidate search | `wm_recovery/planning.py` | No environment import or object telemetry |
| Simulator and disturbance wrapper | `wm_recovery/environment.py` | Policy observation and evaluator telemetry separated |
| Offline reachable task generation | `wm_recovery/tasks.py` | Privileged reference actions never enter online planning |
| Training | `scripts/train_adapter.py` | Train split for gradients; validation for model selection |
| Residual calibration | `scripts/calibrate_alarm.py` | Separate calibration split and matching inference precision |
| Frozen controls | `scripts/evaluate_control.py` | Records all actions, errors, alarms, runtime and stopping |
| Reproducibility contract | `wm_recovery/provenance.py` | Source/model/calibration/task/config identity checks |

## What is learned and what is specified

DINOv2, the original transition predictor, embeddings and decoder come from the
upstream release. This project trains rank-4 residual matrices inside the
predictor. It does not pretrain a world model or train the visual encoder.
CEM, the cost formula, calibration quantile and history-reset rule are specified
algorithms. The decoded future image is a diagnostic visualization; planning
uses latent features rather than the decoded pixels.

The offline actor sees object state while generating useful motion data. Its
privilege is recorded in the data card. Cached training inputs and the online
policy do not receive those object coordinates. The evaluation success signal
also has privileged access, but it does not select candidate actions.

## Why lower prediction loss may not improve control

The validation loss averages feature error on offline trajectories. Control
requires comparing the consequences of different candidate actions in states
visited by the planner. Better average one-step prediction does not guarantee
better action ranking, better rare-contact predictions, or less error after
several imagined steps. The small search budget and goal cost can also limit
control even with a useful predictor.

Likewise, a residual alarm asks whether an observation was surprising. A model
can predict an unproductive stationary state accurately. Such a state may have
low residual while remaining far from the goal. A history reset alone provides
neither a new task-progress objective nor a new exploration policy.

These are reasons to distinguish metrics and hypotheses, not proven causal
explanations of every failure. The final paired results and the explicitly
post hoc terminal-motion analysis supply the actual measured evidence. Testing
a different training objective or planner requires a new experiment and an
unseen task partition; this frozen test panel is not a tuning set.
