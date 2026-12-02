# Simulation data card

All images and motion were generated in the pinned DINO-WM PushT Pymunk
simulator. There is no human video, hardware capture or customer data.

| Partition | Environment seeds | Episodes | Macro transitions | Purpose |
|---|---|---:|---:|---|
| Train | 0–39 | 40 | 2,400 | LoRA gradients |
| Validation | 100–107 | 8 | 480 | Select adaptation epoch |
| Calibration | 200–207 | 8 | 480 | Residual alarm threshold |
| Development tasks | 300–309 | 10 | Variable online episodes | Planner development |
| Integration probes | 41700–41709, 41800–41802 | 13 | Separate smoke/probes | Adapter correctness |
| Frozen final tasks | 10000–10029 | 30 | Frozen evaluation | Final paired comparison |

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

## Final generation receipt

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

The optional review data bundle includes all raw train/validation/calibration
shards (approximately 17 MB uncompressed) and their manifests. Large latent
caches are regenerated with the supplied encoder and are not packaged. Cache
manifest hashes in model metadata identify the exact original training inputs;
a newly generated cache or newly trained adapter must not silently replace them.
