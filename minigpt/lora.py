"""Part 4 Phase 1: LoRA (low-rank adaptation) for ModernGPT.

Source: docs/english/part4_phase01_lora.md. `LoRALinear` is the lesson's class; the helpers around it
freeze the whole base model, insert adapters by module name, save / load only the adapter, and merge it back.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTN = ("q_proj", "k_proj", "v_proj", "out_proj")
FFN = ("gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * x A^T B^T, base frozen, A random, B zero (the lesson's code)."""

    def __init__(self, base_layer, rank=8, alpha=16):
        super().__init__()
        self.base = base_layer
        in_features, out_features = base_layer.in_features, base_layer.out_features
        self.rank = rank
        self.scaling = alpha / rank
        for p in self.base.parameters():                 # freeze the original pretrained weight
            p.requires_grad = False
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_output = self.base(x)                       # original linear path
        lora_hidden = F.linear(x, self.lora_A)           # [.., r]
        lora_output = F.linear(lora_hidden, self.lora_B)  # [.., out]
        return base_output + self.scaling * lora_output

    def delta_weight(self):
        return self.scaling * (self.lora_B @ self.lora_A)    # [out, in], rank <= r


def apply_lora(model, targets=("q_proj", "v_proj"), rank=8, alpha=16, freeze_base=True):
    """Replace every nn.Linear whose attribute name is in `targets` with a LoRALinear.

    freeze_base=True also freezes everything else (embedding / tied LM head, RMSNorm); the lesson's
    LoRALinear alone only freezes the layers it wraps."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False
    swaps = []
    for parent in model.modules():
        for name, child in parent.named_children():
            if name in targets and isinstance(child, nn.Linear):
                swaps.append((parent, name, child))
    for parent, name, child in swaps:
        setattr(parent, name, LoRALinear(child, rank=rank, alpha=alpha))
    return model


def lora_state_dict(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora(model, state):
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys and all("lora_" not in k for k in missing.missing_keys)
    return model


@torch.no_grad()
def merge_lora(model):
    """W' = W + (alpha / r) B A, then put the plain nn.Linear back: same structure as the base model."""
    swaps = [(parent, name, child) for parent in model.modules()
             for name, child in parent.named_children() if isinstance(child, LoRALinear)]
    for parent, name, child in swaps:
        child.base.weight += child.delta_weight().to(child.base.weight.dtype)
        setattr(parent, name, child.base)
    return model


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
