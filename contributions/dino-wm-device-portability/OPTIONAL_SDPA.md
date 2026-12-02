# Separate optional optimization: SDPA

The review patch intentionally contains only mask construction and buffer
registration. It does not change the attention implementation.

The parent project separately evaluated PyTorch scaled dot-product attention
using the same block-causal mask, projections, scale and dropout probability.
On an Apple M5, batch 8 with 3 history frames and 196 tokens per frame took a
median 164.1 ms with explicit attention and 91.8 ms with SDPA over five measured
calls after two warmups. The maximum MPS output difference was 2.29e-5.
CPU LoRA input-gradient and parameter-gradient differences were at most 1.3e-9;
future-frame perturbations did not change earlier-frame outputs. Dropout uses
the same probability and train/eval semantics but not necessarily identical RNG
masks.

These are local numerical and predictor microbenchmark results, not published
task-success improvements, general hardware speedup guarantees, or evidence of
upstream acceptance. Details and reproduction commands are stored separately
in `results/2026-12-01/attention-optimization/` and
`integrations/dino_wm/attention_probe.py` in the parent project. SDPA can be
proposed independently if maintainers want that broader change.
