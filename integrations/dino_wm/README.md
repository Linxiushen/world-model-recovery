# Official DINO-WM PushT integration

This adapter loads the released **DINO-WM PushT** model, including its learned
action/proprioception embeddings, transition transformer and image decoder.
It does not train a replacement simulator or expose block pose to the model.
The visual encoder is the released DINOv2 ViT-S/14.

## Reproduce

From the `world_model_recovery` repository root, in the project environment:

```bash
python -m integrations.dino_wm.fetch
python -m integrations.dino_wm.smoke --device mps --out .cache/dino_wm/smoke
```

Use `--device cpu` on machines without Apple MPS. The output directory must
not exist, so that a new run cannot silently overwrite earlier evidence.
The checkpoint archive is approximately 953 MB; the DINOv2 encoder weights
add approximately 88 MB. Sources and weights stay under the ignored cache.
The encoder downloads from the official Meta endpoint on its first load;
its SHA256 is checked before loading on every run. The pinned encoder digest is
`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.

The fetch command pins source revisions and verifies the checkpoint archive
size and SHA256 before extracting only its PushT files. The upstream model
uses Python pickles; only load the verified upstream archive, not arbitrary
user-supplied checkpoint files.

## Sources and provenance

| Artifact | Source / revision |
|---|---|
| Paper | [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983) |
| DINO-WM code | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm), `0a9492fa12044b852ae9e001cc74604b79c8bb0c` |
| Released checkpoint | [Official OSF release](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28), `outputs/pusht/checkpoints/model_latest.pth` |
| Archive SHA256 | `425b0d8c2a4194d3ec996b553575f69409aa5714176b063d8401789db9179482` |
| DINOv2 code | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| Encoder weights | [Official ViT-S/14 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) |

DINO-WM's repository carries the MIT license, copyright 2025 gaoyuezhou.
DINOv2 carries Apache-2.0. Upstream files retain their own notices, including
the decoder's third-party Apache notice. We download the released weights
from their original host; a repository code license alone is not a separate
claim about checkpoint redistribution rights.

## Exact observation and action conventions

- RGB input is `uint8`, shaped `HWC`, `BHWC` or `BTHWC`.
- Images are resized to 224 pixels and normalized using mean/std 0.5. The
  upstream world model then resizes to 196 pixels for 14 × 14 DINO tokens.
  ImageNet normalization is **not** used for this checkpoint.
- Proprioception is agent `[x, y, vx, vy]` in simulator pixel units. Block
  pose is deliberately absent from the prediction API.
- An environment action is relative target displacement in pixels / 100.
  Normalization uses the published dataset mean `[-0.0087, 0.0068]` and
  standard deviation `[0.2019, 0.2002]`.
- One model action concatenates **five consecutive environment actions**;
  it is not one action held for five steps. Inputs are `B,H,5,2` or
  `B,(H*5),2`, converted to normalized `B,H,10`.
- A rollout includes the initial observations and the predicted future.
  Proprioception outputs are learned embeddings, not decoded raw coordinates.

```python
import torch
from integrations.dino_wm import DinoWM

wm = DinoWM(device="mps")
with torch.inference_mode():
    latent = wm.encode_obs(observation)  # {rgb, proprio} or {visual, proprio}
    future = wm.predict_from_latents(latent, candidate_actions)
    goal = wm.encode_obs(goal_observation)
    costs = wm.goal_cost(future, goal)
    frames = wm.decode_latents(future)  # uint8 B,T,H,W,C
```

The prediction method preserves gradients for training/action optimization;
evaluation callers should use `torch.no_grad()` or `torch.inference_mode()`.
The DINO visual encoder is frozen. `wm.model` exposes the official modules
for explicitly controlled adaptation by the parent project.

## Compatibility changes and verification scope

The adapter registers the upstream attention mask as a nonpersistent buffer
so that CPU/MPS device placement works. The default `attention_backend="sdpa"`
uses PyTorch scaled dot-product attention with the same block-causal mask,
learned weights and dropout probability; physics is unchanged. Choose
`attention_backend="upstream"` for the original explicit attention computation.
Cached-latent rollout follows the official
`VWorldModel.rollout` sequence, and the smoke script checks numerical parity.
It imports the official PushT implementation directly, avoiding optional
MuJoCo, Slurm and video-dataset dependencies unrelated to PushT inference.

The reference `smoke` command explicitly uses upstream attention. The SDPA
port was checked against it on both CPU and MPS: maximum output differences
were 1.72e-5 for a one-candidate CPU probe, 3.29e-5 for an eight-candidate CPU
reproduction and 2.29e-5 for the eight-candidate MPS probe, all with three
history frames and within the recorded absolute-plus-relative tolerances.
CPU LoRA and input-gradient differences were below 1.3e-9; changing future
frames did not affect an earlier frame, and training with dropout produced
finite gradients. Dropout draws need not follow the same RNG sequence as the
unfused implementation, so identical-seed training is not expected to be
bitwise identical between backends.

On M5, an eight-candidate, three-history-frame predictor call took a median
164 ms with upstream attention and 92 ms with SDPA, over five calls after two
warmups (1.79×). This is a predictor microbenchmark, not an end-to-end control
speedup. Reproduce the CPU checks and selected-device timing with:

```bash
python -m integrations.dino_wm.attention_probe --device mps --out sdpa-probe.json
```

The development smoke executes actual PushT actions, compares matched,
shuffled and zero-action predictions, and records latency and action-ranking
probes. Seeds 41700–41709 are development seeds; their disjointness from the
upstream training dataset is not established. Random reachable goals and
eight-candidate ranking are not the paper's benchmark protocol. These probes
must not be reported as a reproduction of published benchmark success rates.

### Recorded development run

The first run on 2026-12-01 used Apple M5 / MPS, Python 3.12.14, PyTorch
2.15.0 and NumPy 2.5.5. Its machine-readable evidence is
[the packaged smoke report](../../results/2026-12-01/baseline-smoke/report.json),
and its [image strip](../../results/2026-12-01/baseline-smoke/initial_actual_predicted_shuffled.png) (left to right:
initial observation, actual future, matched-action prediction, shuffled-action
prediction). The strip was visually inspected after generation.

| Probe | Result |
|---|---:|
| Cached rollout vs. official rollout maximum absolute difference | 0.000003815 |
| Mean visual latent MSE, matched actions | 0.06913 |
| Mean visual latent MSE, shuffled actions | 0.22719 |
| Mean visual latent MSE, zero actions | 0.16407 |
| Matched actions outperform shuffled actions | 10 / 10 development scenes |
| Median single-frame encoding, excluding warmup | 23 ms |
| Median prediction for three candidates × two model steps | 142 ms |
| Maximum process resident memory reported by macOS | 818 MB |

Three additional eight-candidate reachable-goal ranking probes each selected
the action sequence that generated the goal. That very small, easy candidate
test checks that model-based action selection is wired correctly; it does
not establish long-horizon control or robustness to distribution shifts.

The released checkpoint's saved `epoch` field is **2**, even though its
Hydra configuration contains a 100-epoch training setting. The run reports
the saved field rather than assuming that the configured schedule completed.
The loaded model has 52,319,499 total parameters, with 20,122,600 in its
transition predictor.

A shareable copy of the recorded smoke, seed manifest, native-resolution
frames, independent preprocessing comparison and source/weight provenance
audit is in `results/2026-12-01/baseline-smoke/`. It contains no personal paths.
