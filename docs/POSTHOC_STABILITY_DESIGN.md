# Supplementary first-hit stability diagnostic — design only

Status of this design: proposed while the frozen final matrix was running,
before this diagnostic was implemented or holding outcomes measured. The later,
separately authorized implementation is in
[`contributions/posthoc-stability/`](../contributions/posthoc-stability/README.md).
Its receipts distinguish development validation from final-run diagnostics. This is a
post-hoc supplementary analysis, not a new primary endpoint, test-set selection
rule or change to any frozen policy. The primary result remains first entry into
the ground-truth pose tolerance within 75 microactions.

## Question and scope

For a primary-success episode, does the achieved pose remain within that same
tolerance for the next 20 microactions when given zero relative actions? The
20-step horizon is fixed before measuring this diagnostic. At 10 Hz it is two
seconds of simulated control, independent of planning wall time.

The command is exactly `[0.0, 0.0]` in the existing relative-action API. This
requests the pusher's current position through the upstream PD controller at
each control step. It is not a zero-force command, passive mechanical settling,
an emergency stop or holding one fixed absolute pusher target. Residual pusher
velocity, controller response and object contact can still cause motion.

## Eligibility and immutable inputs

Wait until the frozen matrix and run configurations are complete. Snapshot and
hash the freeze, task manifest, each relevant task NPZ, run config, episodes
JSONL and per-episode action trace. Never consume a trace while it is being
written. Do not alter the original results or frozen Python sources.

Include every completed CEM-policy episode in the audit inventory. Episodes
that failed the primary endpoint have `not_primary_success` status; they do not
silently disappear. For successful episodes, require the saved
`<condition>_<seed>.json` trace with all executed `applied_actions`. A missing,
corrupt or inconsistent trace is an explicit diagnostic failure/unknown.

The current `pusher_servo` writer does not save per-step actions. Its primary
outcomes cannot be included in an analysis claiming exact replay of recorded
actions. Re-executing its known deterministic controller would be a separately
labeled reconstruction method, requiring its own parity checks; that is outside
this proposed recorded-action diagnostic. Do not silently substitute the
privileged reference trajectory stored in the task NPZ.

## Exact replay and validation

1. Use the frozen environment implementation and the recorded task, condition,
   intervention time and requested offset. Restore through
   `ImageGoalTask.restore`, including its full reset-to-task action prefix. Set
   `episode_horizon=95` and keep `terminate_on_success=False`; this permits 20
   additional steps even when the original first hit occurred at step 75.
   Changing the truncation horizon does not change the physics. Do not restore
   only body positions or an incomplete hand-built state.
2. Replay only the flattened saved `applied_actions`, in original order. Their
   total length must equal the episode's recorded `steps`. Every trace boundary
   must agree with its cumulative step count. Original CEM commands are float32,
   bounded within the environment limit and serialized as round-trippable JSON
   numbers, so replaying the applied values preserves those control values.
   Verify this assumption against the frozen action conventions; never substitute
   decoded model predictions or unexecuted candidate actions.
3. During replay, check goal success after every microaction. The first successful
   microstep must equal the original recorded terminal step. It must not occur
   earlier, and the replay must finish inside the same pose tolerance. Compare
   recorded per-chunk position error, wrapped angle error and coverage, as well
   as intervention timing and actual applied offset, against replay telemetry.
   Check available captured RGB/proprioception only where recorded; images were
   not captured for every episode.
4. On the original environment and software stack, require exact reproduction
   of saved scalar telemetry. A replay mismatch is an explicit excluded-from-hold
   diagnostic status, not permission to retune tolerances, change the original
   primary label or drop the case from the audit denominator. Across-platform
   replay may require a separate, prospectively specified numerical-tolerance
   audit; do not silently call approximate matching exact.
5. From the verified first-hit state, issue 20 zero relative actions. Continue
   the same simulator instance, preserving velocities and contact caches. The
   assigned disturbance occurs only once; the current frozen setup assigns it
   at online step 0, so no new event is introduced during holding. Camera-shift
   observation behavior remains unchanged.

No predictor, encoder, adapter, planning search or GPU is needed. The replay and
holding phases use only the CPU simulator and evaluator telemetry.

## Reported measurements

For every replay-verified successful episode, record:

- `hold_all20_success`: all 20 post-hit samples satisfy the unchanged pose tolerance.
- `hold_final20_success`: sample 20 satisfies it; this differs from continuous
  retention because a trajectory could leave and then re-enter the tolerance.
- `first_exit_microstep`: the first post-hit step 1--20 outside tolerance, or null.
- `hold_success_steps`: the number of successful post-hit samples out of 20.
- Maximum position and wrapped-angle error during holding. Optional block and
  pusher displacement from the first-hit state are evaluator diagnostics only.

Group results by policy, training seed and assigned condition. Publish the full
counts of assigned episodes, primary successes, replay-verified successes,
missing traces/replay mismatches and stable holds. Report both the conditional
retention rate among replay-verified primary successes and an explicitly
supplementary retained-first-hit count over all assigned episodes. Cases lacking
valid replay remain unknown; never count them as zero or omit them invisibly.

Different policies may succeed on different seed subsets. Conditional retention
rates therefore have selected, potentially incomparable denominators. Any
same-seed comparison restricted to joint primary successes is also conditional
and descriptive. Do not pool repeated adaptation seeds as independent task
samples or use this post-hoc diagnostic to select the winning policy, precision,
calibration threshold, goal generator or reported test cases.

## Information boundary and practical limits

There is no new information flow into the already completed policies: their
actions are immutable recordings, and their original first-hit score is kept.
Ground truth is used by the evaluator to verify the hit and define the start
and outcome of the holding intervention. This still does not demonstrate that
a deployed visual agent can recognize success, decide when to stop, or recover
after leaving the target.

Replaying a successful hit and commanding zero also does not reveal what would
have happened if the original five-action chunk or policy had continued. That
would be a distinct continuation experiment and must not be inferred from this
diagnostic. No full original simulator snapshots or per-step body states were
saved, so restoration depends on deterministic prefix/action replay. The saved
scalar telemetry provides meaningful parity checks but is not a complete saved
state checksum. Report software versions and replay failures honestly.

The separately authorized implementation keeps diagnostic source and outputs
outside the frozen `scripts/`, `wm_recovery/` and `integrations/` source inventory.
Its receipts hash the separate analysis source and all input receipts. It does
not mutate the freeze, original episodes or primary summary.
