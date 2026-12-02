# Official DINO-WM development smoke

This records a local run of the official released PushT model on Apple M5 / MPS.
It is an integration and action-sensitivity probe, not the published benchmark.
`manifest.json` lists every development seed and SHA256 of each artifact.

The image strip reads left to right: initial observation, actual future,
matched-action prediction, shuffled-action prediction. It was visually inspected.

The 10 prediction scenes gave mean visual latent MSE 0.06913 for matched actions,
0.22719 for shuffled actions, and 0.16407 for zero actions. All 10 matched-action
predictions beat the corresponding shuffled-action prediction. This supports
correct action wiring in these small probes, not broader robustness claims.

Cached rollout agreed with upstream direct rollout to max absolute 3.81e-6.
Single-frame encoding had median 23 ms and prediction for 3 candidates × 2 macro
steps had median 142 ms after the first timing sample. The model's saved epoch
field is 2; a 100-epoch config setting must not be described as completed training.

The three additional action-ranking probes use easy reachable goals and each
include the goal-generating candidate among eight choices. They do not measure
long-horizon search or standard PushT success rates. Development seeds are
41700–41709 and 41800–41802; overlap with upstream pretraining data is unknown.

See `integrations/dino_wm/README.md` in the repository for pinned upstream sources,
checkpoint checksums, exact preprocessing, action units and license notices.
