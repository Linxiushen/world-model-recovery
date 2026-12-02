# Equivalent attention implementation

The official PushT predictor is unchanged in parameters and causal structure.
Its six attention modules can use PyTorch SDPA with the original block mask,
projection layers and train/eval dropout probability. LoRA wrappers remain in
place. The default adapter uses SDPA; `attention_backend="upstream"` preserves
the original implementation for reference.

An Apple M5 MPS probe with batch 8 and history 3 gave median 164.1 ms upstream
versus 91.8 ms SDPA (1.79×), over five measured calls after two warmups. Maximum
output difference was 2.29e-5. This is a local predictor microbenchmark, not an
end-to-end control speedup. The initial one-candidate CPU difference was 1.72e-5;
a subsequent eight-candidate CPU reproduction gave 3.29e-5 and passed the explicit
absolute-plus-relative tolerance.

CPU LoRA output and gradient checks passed. Maximum input-gradient difference
was 1.30e-9 and LoRA-gradient difference 7.13e-10. Modifying future frames had
zero influence on the first frame. Gradients with training dropout were finite.
Dropout randomness is equivalent in distribution, not in its exact RNG mask.

`manifest.json` identifies each report, implementation and reproduction command.
All checks used the real released model. They do not establish better task
success or robustness; those need the separate closed-loop evaluations.
