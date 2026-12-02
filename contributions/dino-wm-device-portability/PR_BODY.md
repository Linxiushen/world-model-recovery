Constructing `ViTPredictor` currently allocates each attention mask on CUDA,
which fails on a CPU-only installation before the caller can select a device.
The mask is also an ordinary tensor attribute, so subsequent `model.to(...)`
calls do not move it with the parameters.

Register the existing mask as a nonpersistent buffer on the default device.
This preserves the attention computation and keeps the mask out of
`state_dict`, matching the existing checkpoint key set.

Validation: four CPU-only tests cover forward/backward execution, frame-level
causality, dtype/device movement, and strict state-dict round trips. They require
only PyTorch and einops, with no pretrained weights or simulator. The tests fail
on the unpatched pinned source and pass after applying the patch.

This constructor change does not automatically migrate full-module pickle
checkpoints created by older versions: those objects retain their previously
serialized attributes. Such migration should be handled separately from this
minimal construction/device fix.
