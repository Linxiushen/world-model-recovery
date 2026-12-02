---
license: cc-by-4.0
language:
  - en
  - zh
library_name: pytorch
tags:
  - world-model
  - embodied-ai
  - robotics
  - lora
  - pusht
  - model-based-control
  - reproducibility
---

# World Model Recovery: DINO-WM adapters

Five small rank-4 LoRA adapters for reproducible image-goal PushT experiments.
They adapt the action-conditioned transition predictor of the official
[DINO-WM](https://github.com/gaoyuezhou/dino_wm) model, with a frozen
[DINOv2](https://github.com/facebookresearch/dinov2) visual encoder.

**Research preview: v1 seed 0 remains the default.** The v2 motion candidate has
small positive control point estimates, but all paired control and forecast
intervals include zero. It is not an established upgrade.

[Code and reproduction](https://github.com/Linxiushen/world-model-recovery) ·
[Interactive replay](https://huggingface.co/spaces/Linxiushen/world-model-recovery-demo) ·
[Full v2 results](https://github.com/Linxiushen/world-model-recovery/blob/main/V2_RESULTS.md)

中文：本仓库提供真实训练的轻量适配权重、校验值与完整结果。模型在二维推动仿真中根据图像目标预测动作后果，再由规划器执行和重规划。当前没有稳定提升的证据；保留成功、失败和实验局限。

## What is included

Each adapter has 235,392 trainable parameters. Files contain learned LoRA
residual matrices and metadata only. No DINO-WM base checkpoint, DINOv2 encoder,
decoder, or merged full model is included.

| File | Bytes | Training | Status |
|---|---:|---|---|
| models/seed0/adapter.pt | 959,443 | v1 single-step, seed 0, 500 updates | Default reference |
| models/seed1/adapter.pt | 959,443 | v1 single-step, seed 1, 500 updates | Historical v1 comparison |
| models/seed2/adapter.pt | 959,443 | v1 single-step, seed 2, 500 updates | Historical v1 comparison |
| models/v2-seed0/adapter.pt | 959,827 | Two-step autoregressive, seed 0; 500 updates, selected at 450 | Experimental |
| models/v2-motion-seed0/adapter.pt | 963,795 | 250 updates from the selected two-step adapter | Experimental candidate |

The motion candidate costs 750 updates in total, with a selected parameter lineage
of 450+250=700. Its training budget is not equal to v1's 500 updates. The motion
loss combines global visual and top-32 moving-patch MSE equally at each future
step, plus proprioceptive MSE at 10/384; two future steps have equal weight.
The second forecast is autoregressive, without a teacher target for that step.
See [adapter-manifest.json](adapter-manifest.json) for exact SHA256 values.

## Load a verified adapter

Use the project runner and Python 3.12. The first setup downloads over 1 GB from
the original upstream hosts. Apple MPS and CPU are supported by the integration;
CUDA has not been benchmarked for this project.

```bash
git clone https://github.com/Linxiushen/world-model-recovery.git
cd world-model-recovery
uv sync --frozen --python 3.12
uv run python -m integrations.dino_wm.fetch
```

From that project directory:

```bash
uv run --with huggingface_hub python - <<'PY'
import hashlib
import json
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from integrations.dino_wm import DinoWM
from wm_recovery.adaptation import load_adapter, merge_lora_for_inference

repo_id = "Linxiushen/world-model-recovery"
filename = "models/seed0/adapter.pt"  # default; v2 candidates are experimental
manifest_path = hf_hub_download(repo_id, "adapter-manifest.json")
manifest = json.loads(Path(manifest_path).read_text())
entry = next(item for item in manifest["files"] if item["path"] == filename)
adapter_path = hf_hub_download(repo_id, filename)
assert hashlib.sha256(Path(adapter_path).read_bytes()).hexdigest() == entry["sha256"]

device = "mps" if torch.backends.mps.is_available() else "cpu"
wm = DinoWM(device=device, attention_backend="sdpa")
metadata = load_adapter(wm.model.predictor, adapter_path,
                        wm.metadata["checkpoint_sha256"])
merged_layers = merge_lora_for_inference(wm.model.predictor)
wm.model.eval()
wm.model.requires_grad_(False)
print({"adapter": filename, "device": device,
       "model_seed": metadata["model_seed"], "merged_layers": len(merged_layers)})
PY
```

This loads the base, validates the adapter's base-model identity, and merges the
residuals into memory. It does not alter the downloaded files. Loading uses
PyTorch's weights-only path and verifies adapter keys and shapes. These are custom
project adapters, not a Transformers or PEFT AutoModel checkpoint.
For a complete control run and frozen-panel reproduction, use the project's
[reproduction guide](https://github.com/Linxiushen/world-model-recovery/blob/main/docs/REPRODUCING.md).

## Independent v2 evaluation

| Condition | v1 seed 0 | Motion candidate | Candidate minus v1, nominal 95% paired CI |
|---|---:|---:|---:|
| Clean | 16/29 | 18/29 | +6.90 pp, [-6.90, +20.69] |
| Block shift | 6/29 | 6/29 | 0.00 pp, [-10.34, +10.34] |
| Camera shift | 14/29 | 15/29 | +3.45 pp, [-10.34, +17.24] |

The 174 episodes use the same 29 tasks, three conditions and planning budgets for
both models: horizon 2, 16 candidates × 2 CEM iterations, maximum 75 microsteps.
The original 30 assignments included seed 20021, which failed the fixed task
generation search. Before any model outcomes, an explicit amendment retained all
29 constructible tasks. The failed seed was not replaced or counted as a model
failure. Block-shift seed 20013 was clipped by a boundary to 0.193394475 pixels
instead of the requested 35 pixels; it remains in both models' results.

The independent open-loop test uses identical initial histories and applied
reference future actions to forecast microsteps 5 and 10. The two-step aggregate
loss changes from 0.1769825 to 0.1768949 (0.0495% lower). All seven paired forecast
intervals include zero. V2 uses one adaptation RNG seed; task bootstrap intervals
do not quantify uncertainty over training seeds. No multiplicity correction was
applied. The development promotion gate also failed.

The historical v1 study has three adaptation seeds and 720 control episodes on
a separate task panel. Its validation prediction improvements did not establish
control gains. See the [historical results](https://github.com/Linxiushen/world-model-recovery/blob/main/RESULTS.md).

## Inputs, data and limits

Training environment seeds 0–39 provide 40 synthetic trajectories and 2,400
five-action macro transitions; validation uses seeds 100–107. The model sees
RGB, pusher position/velocity and actions. An offline explorer uses simulator
state to generate useful data, but object pose never enters the online planner.
V2 final seeds are 20000–20029 with the disclosed generation failure; they are
distinct from v1's already observed 10000–10029 panel. Pretraining-data overlap
with the upstream base model is unknown.

Success is evaluator-detected first entry into a goal-pose tolerance, not learned
visual stopping or stable goal holding. The task distribution is locally generated,
contact-filtered and reachable. This is a 2D image-goal simulation; it does not
establish language understanding, physical grasping, real-robot transfer, general
multimodal reasoning, or the original paper's benchmark performance. Replay pages
show recorded trajectories, not an online inference service.

## Attribution and license

Published adapter weights use **CC BY 4.0**; project source code uses **MIT**.
The official DINO-WM OSF release project declares CC BY 4.0, DINO-WM code is MIT,
and DINOv2 code is Apache-2.0. Their original terms and attribution remain in force.
The source-code license is not a license to relabel the upstream weights.

Credit the DINO-WM authors and DINOv2 authors for the pretrained foundation, and
World Model Recovery contributors for these adaptation and evaluation artifacts.
Describe the changed components as rank-4 predictor adaptation; the original
authors do not endorse this project. See [ATTRIBUTION.md](ATTRIBUTION.md),
[LICENSE](LICENSE), and [the DINO-WM paper](https://arxiv.org/abs/2411.04983).
Implementation, analysis and documentation used AI assistance; inspect the supplied
code and experimental records when assessing the work.
