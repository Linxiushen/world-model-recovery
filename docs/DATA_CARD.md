# Simulation data card

All images and motion were generated in the pinned DINO-WM PushT Pymunk
simulator. There is no human video, hardware capture or customer data.

| Partition | Environment seeds | Episodes | Macro transitions | Purpose |
|---|---|---:|---:|---|
| Train | 0–39 | 40 | 2,400 | LoRA gradients |
| Validation | 100–107 | 8 | 480 | Select adaptation epoch |
| Calibration (v1) | 200–207 | 8 | 480 | Residual alarm threshold |
| Development tasks | 300–309 | 10 | Variable online episodes | Planner development |
| Integration probes | 41700–41709, 41800–41802 | 13 | Separate smoke/probes | Adapter correctness |
| Frozen final tasks (v1) | 10000–10029 | 30 | Variable online length | Historical 720-control-episode comparison |
| Assigned final tasks (v2) | 20000–20029 | 30 assigned, 29 generated | Variable online length | Independent 174-control-episode comparison |

The v2 panel is distinct from the already observed v1 panel. The v2 assigned
seed 20021 could not produce an eligible task within the frozen 600-microstep
search. All 29 constructible tasks are included under the explicit amendment
described below. The two versions share training/validation trajectories; v2
does not introduce a new training dataset or claim more diverse training data.

One macro transition is **five consecutive actions**, not a single held action.
Each data trajectory has 60 macro transitions / 300 microsteps. The recorded
observation contains RGB and pusher [x, y, vx, vy]. The next observation is stored
explicitly and must exactly match the following record's input. Relative actions
are in pixels / 100. Applied actions, not unclipped requests, enter the predictor.

`ContactExplorer` v4 has privileged simulator-state access solely to generate
useful offline contact data. The cache strips block positions, canonical coverage
and collision counters. No such variables enter LoRA training or online action
selection. External interventions are labelled; training excludes windows crossing
them. Current train/validation/calibration data are clean trajectories.

Every source and cache shard has a SHA256, embedded partition/seed, declared
shape and finite-value check. Manifests explicitly transition from incomplete to
complete; loading rejects partial or mixed partitions. Source RGB/proprioception
continuity and encoder identity are checked. DINO features are cached in float16
and restored to float32 for training, so cache quantization is part of the setup.

The initial pilot data use earlier explorer iterations and remain separate.
Neither pilot caches nor pilot adapter results are formal training evidence.

## Quality observed for the formal training partition

The generation audit found 99.92% of training frames had the whole T-shaped object
inside the physical canvas. In 32.63% of macro transitions the block moved more
than five pixels. Every training trajectory moved the block by at least 113.9
pixels at some point. These checks establish useful motion and data consistency;
they do not establish learned control quality.

## Task filtering and limitations

The task generator uses the earliest eligible contact window with a reachable
25-microstep goal and requires block translation of at least 25 pixels or rotation
of at least 0.25 radians. Initial states already satisfying the goal are rejected.
Filtering is deterministic and independent of model predictions. Requested seeds
are retained or explicitly reported as generation failures; failed tasks cannot
be silently removed from the denominator.

Goal filtering creates a local contact-rich distribution. Claims apply to this
distribution and its specified disturbances, not arbitrary PushT starts or the
paper's benchmark. Our split identifiers are disjoint, but disjointness from the
upstream pretrained model's dataset is unknown.

The full action prefix is replayed to restore simulator contact history. Offline
reference actions prove reachability and never enter the online planner. A final
run must bind its task manifest, exact code, model files, alarm calibration,
planning budget and disturbance configuration to a saved freeze manifest.

## Historical v1 generation receipt

All 30 declared final seeds 10000–10029 were generated after configuration freeze,
verified by exact prefix/reference replay, and retained. The final manifest has
complete=true and no failed seeds. Every goal is initially unsatisfied and
reachable by its held-out 25-microstep reference action sequence. That sequence
is unavailable to the online planner. See
[the final task manifest](../results/2026-12-01/tasks-final/manifest.json).

Block shifts also clear object velocity, angular velocity, force and torque.
Boundary constraints can reduce requested translation; assigned outcomes keep
all seeds, while actual displacement is recorded separately. Camera shifts are
image translations, not changes in physical camera geometry. They shift online
observations while the supplied goal remains the original target image.

## V2 generation amendment and evaluation inputs

The original v2 manifest remains complete=false: it records 30 assignments and
29 valid tasks. Seed 20021 failed because 101 candidate windows lacked early
contact and 13 had insufficient object motion. No task was substituted, and this
generation failure is not a model failure. Before any final forecasts or control
outcomes, a separately hashed [amendment](../results/v2/PROTOCOL_CHANGE.md)
specified a conditional comparison on every constructible task, with 30 assigned,
29 evaluable and one missing assignment disclosed together.

Both frozen models receive the same 29 tasks in clean, block-shift and
camera-shift conditions, producing 174 closed-loop episodes. In block-shift
seed 20013, the boundary clips the requested 35-pixel translation to
0.193394475 pixels; both models receive that same intervention and the task stays
in its assigned condition. The missing task and clipping limit the interpretation
of robustness claims. All paired control intervals include zero.

The auxiliary forecast comparison uses the same initial three observations and
the same applied reference action chunks for both models, targeting observations
at microsteps 5 and 10. Its 29 common input trajectories and seven paired metrics
are recorded separately from closed-loop control. Reference future actions are
used only in this explicitly open-loop forecast test; they never enter the
online planner. All seven forecast difference intervals include zero.

Three fixed seeds, 20000–20002, supply all three conditions and both model variants
for 18 replay cases. Selection is independent of success; failures remain visible.
The original [task manifest](../results/v2/tasks-final/manifest.json),
[amendment](../results/v2/protocol-amendment-v2/amendment.json),
[forecast inputs and metrics](../results/v2/protocol-amendment-v2/forecasts.json)
and [control records](../results/v2/protocol-amendment-v2/summary/episodes.csv)
retain the exact evaluated panel. It is now observed data; future tuning needs a
new untouched task panel for independent claims.

## Data distribution and provenance

The optional review data bundle includes all raw train/validation/calibration
shards (approximately 17 MB uncompressed) and their manifests. Large latent
caches are regenerated with the supplied encoder and are not packaged. Cache
manifest hashes in model metadata identify the exact original training inputs;
a newly generated cache or newly trained adapter must not silently replace them.
