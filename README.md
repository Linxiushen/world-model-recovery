# World Model Recovery

[**Interactive demo / 在线回放**](https://huggingface.co/spaces/Linxiushen/world-model-recovery-demo) · [**Adapter weights**](https://huggingface.co/Linxiushen/world-model-recovery) · [**Reproduce v2**](docs/REPRODUCING.md) · [**Results**](V2_RESULTS.md)

**A pixel-goal embodied control experiment you can run on an Apple Silicon laptop.**
Given a current observation and a goal image, a DINO-WM world model predicts the
effects of candidate actions. A planner executes five actions, observes again,
and replans. This project tests whether lightweight dynamics adaptation and an
observed-error history reset improve that closed loop.

世界模型辅助的二维推动实验：真实训练、真实物理仿真、预测与执行对照。
使用官方 [DINO-WM](https://github.com/gaoyuezhou/dino_wm) 权重和
[DINOv2](https://github.com/facebookresearch/dinov2) 编码器，新增小型 LoRA
动力学适配与残差告警实验。无需购买机械臂或使用付费模型 API。

**Latest: v2 model-improvement experiment (2026-12-02).** Two-step autoregressive
LoRA and motion-weighted continuation are trained and evaluated. Across 174
independent closed-loop episodes, v1 → candidate successes are **16→18 / 29**
(clean), **6→6 / 29** (block shift), and **14→15 / 29** (camera shift). All paired
uncertainty intervals include zero; **v1 remains the default**. Of 30 assigned
tasks, one failed the frozen generation search; all 29 constructible tasks were
evaluated under an explicit amendment, without a replacement seed.

- [v2 中文结果](V2_RESULTS.md) · [可视化报告](results/v2/index.html)
- [18 个固定样本回放](results/v2/final-gallery/index.html) · [方法与限制](docs/V2_EXPERIMENT.md)
- [原始统计](results/v2/protocol-amendment-v2/summary/summary.json) · [协议修订](results/v2/PROTOCOL_CHANGE.md)

The sections below describe the historical v1 experiment. Its frozen source is
available at the [`v1-source` tag](https://github.com/Linxiushen/world-model-recovery/tree/v1-source);
v2 intentionally changes training/planning source and must not bypass v1's
source-hash checks when reproducing those earlier results.

**Historical v1 outcome:** all 720 episodes are complete. Adaptation lowered validation
visual MSE by 5.85–6.24%, but control gains were not established; camera-shift
performance regressed, and history-reset outcomes varied across training seeds.
See the full results and uncertainty before using this as a recovery method.

## See and inspect

- [中文实验报告](results/2026-12-01/report/report.html)
- [固定样本交互回放](results/2026-12-01/final-gallery/index.html)：同三个任务、三种条件、三种策略，成功和失败均保留。
- [结果与解释](RESULTS.md) · [原始统计](results/2026-12-01/final/summary/summary.json)
- [运行机制与代码地图](docs/ARCHITECTURE.md) · [可复现实验说明](docs/REPRODUCING.md)
- [模型卡](docs/MODEL_CARD.md) · [数据卡](docs/DATA_CARD.md)

To view the downloaded report and animations, serve the project folder and open
the link printed below:

```bash
python3 -m http.server 8800 --bind 127.0.0.1
# http://127.0.0.1:8800/results/2026-12-01/report/report.html
```

The page plays recorded simulator trajectories; it does not run a live policy.
Playback speed is not measured control speed. The grey T in the goal image is
the target; the simulator's green mark is a separate fixed reference.

## What is implemented

```text
RGB + pusher proprioception + goal image
                 ↓
          frozen DINOv2 encoder
                 ↓
  action-conditioned predictor (+ optional LoRA)
                 ↓
     CEM: imagine candidates → choose five actions
                 ↓
       Pymunk physics → fresh observation ──────┐
                 ↓                            │
  optional residual alarm → clear stale history│
                 └────────────────────────────┘
```

The online policy receives pixels, its own position/velocity, action history and
the goal. Object position is available only to the offline data generator and
the evaluator. No object pose or reference action enters online planning.

| Component | Concrete implementation |
|---|---|
| Base model | Pinned official DINO-WM PushT checkpoint; frozen DINOv2 ViT-S/14 |
| Adaptation | Rank-4 LoRA, 235,392 trainable parameters; three 0.96 MB adapters |
| Training | 2,400 macro transitions; 500 updates × batch 4 per adaptation seed |
| Control | Two-chunk horizon; 16 candidates × two CEM iterations; observe every five microactions |
| Recovery hypothesis | Independently calibrated forecast residual clears history and planner warm start after an error |
| Compute | Apple M5, 24 GB; MPS; FP32 encoder and FP16 predictor |
| Evaluation | 30 fixed tasks × three conditions × eight variants = 720 episodes |

The three trained seeds share one base model. The residual controller replans at
the same frequency as the other model policies; it does not reject risky actions
before execution. A low residual can coexist with failure to make progress.

## Start from the included adapters

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. The first model
download is over 1 GB. The official large weights are fetched from their authors,
not included in this repository's source license.

```bash
uv sync --frozen --python 3.12
uv run python -m integrations.dino_wm.fetch
uv run python -m unittest discover -s tests -q
uv run python -m integrations.dino_wm.smoke --device mps --out artifacts/my-smoke
```

For the latest v2 panel, use the included adapters and the amended 29-task runner:

```bash
python3 release_tools/verify_release.py
uv run python release_tools/reproduce_v2.py --verify-only
uv run python release_tools/reproduce_v2.py \
  --out artifacts/reproduction/v2 --device mps
```

Use a new output directory. This command runs the full matrix and can take hours;
the [reproduction guide](docs/REPRODUCING.md) also provides a one-episode check,
training commands and CPU-only result verification. CUDA has not been benchmarked.

## Interpret the evidence correctly

The primary outcome is **first entry into a goal-pose tolerance within 75
microsteps**, detected by the evaluator using simulator ground truth. It is not
visual self-assessment, autonomous stopping, or stable goal holding. The separate
[post hoc stability diagnostic](contributions/posthoc-stability/README.md)
replays recorded actions and extends successful runs with zero relative actions;
it does not replace the primary metric.

The tasks are locally generated, contact-filtered and reachable. This is not a
reproduction of the paper's benchmark numbers. Pretraining-data overlap is
unknown. A fixed block shift can help or hurt and may be clipped by a wall.
All assigned seeds remain in the denominator. Adaptation prediction loss,
closed-loop success and alarm benefit are reported separately, including
negative results and paired uncertainty intervals.

This is image-goal control in a 2D simulator. It does not establish language
understanding, real-robot transfer, general multimodal reasoning or an original
foundation model.

## Reuse and contribute

Useful entry points are the [model adapter](integrations/dino_wm/README.md),
[training and planning code](wm_recovery/), [experiment protocol](docs/PROTOCOL.md)
and [minimal upstream device portability patch](contributions/dino-wm-device-portability/README.md).
The upstream patch has local verification and a prepared PR description; it has
not been submitted or accepted. See [portfolio and distribution mapping](docs/PORTFOLIO.md)
for the GitHub/Hugging Face asset split and concrete adoption criteria.
See [contribution guidance](CONTRIBUTING.md) for reproducible reports and scoped changes.

When reporting a reproduction, include the freeze hash, model hash, hardware,
runtime versions and complete episode logs. Failure cases, replication results
and tests on a newly declared task partition are valuable contributions.

Source code is MIT. Preserve upstream notices and checkpoint terms; see
[provenance and licenses](integrations/dino_wm/README.md). This project uses AI
assistance for implementation, analysis and documentation. Results should be
verified from the supplied code and evidence, not from authorship claims.

Public distribution note: derived summary run-directory metadata is normalized to
project-relative paths. Numerical results and original experiment inputs remain
unchanged. See the [v1 mapping](results/2026-12-01/report/publication-path-normalization.json)
and the v2 publication mapping included with the public release. Model weights
have their own [attribution and license terms](release_assets/huggingface-model/ATTRIBUTION.md).
