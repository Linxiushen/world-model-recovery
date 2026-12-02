"""Optional equivalent SDPA implementation for the upstream attention module."""
from types import MethodType

import torch.nn.functional as F


def sdpa_forward(self, inputs):
    batch, tokens, _ = inputs.shape
    normalized = self.norm(inputs)
    q, k, v = self.to_qkv(normalized).chunk(3, dim=-1)
    q, k, v = (item.reshape(batch, tokens, self.heads, -1).transpose(1, 2) for item in (q, k, v))
    allowed = self.bias[:, :, :tokens, :tokens] != 0
    output = F.scaled_dot_product_attention(
        q, k, v, attn_mask=allowed,
        dropout_p=self.dropout.p if self.training else 0.0, scale=self.scale,
    )
    return self.to_out(output.transpose(1, 2).reshape(batch, tokens, -1))


def enable_sdpa(model):
    """Keep the block-causal mask, parameters, LoRA wrappers and dropout rate."""
    changed = 0
    for module in model.modules():
        if module.__class__.__module__ == "models.vit" and module.__class__.__name__ == "Attention":
            module.forward = MethodType(sdpa_forward, module)
            changed += 1
    if not changed:
        raise ValueError("no upstream DINO-WM attention layers found")
    return changed
