"""Part 5 Phase 1: one configuration and one model factory for the whole project.

Source: docs/english/part5_phase01_project_setup.md. Every Part 5 experiment builds its models here, so dense,
LoRA, MoE and student models share one definition of the backbone, the tokenizer vocabulary and the checkpoints.
"""

from dataclasses import asdict, dataclass

import torch

from .lora import apply_lora
from .modern_gpt import ModernGPT
from .moe import MoEFFN


@dataclass
class MiniGPTConfig:
    vocab_size: int = 6400
    max_seq_len: int = 512
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2          # GQA (Part 1 Phase 8); the lesson's config is plain MHA (n_kv_heads = n_heads)
    d_ff: int = 1024
    dropout: float = 0.0         # ModernGPT has no dropout (MiniMind's default is 0.0 too)

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    def model_kwargs(self):
        d = asdict(self)
        d.pop("dropout")
        return d


BASE = MiniGPTConfig()                                                       # the Part 2 / 3 model, 5.44 M
STUDENT = MiniGPTConfig(d_model=128, n_layers=4, n_heads=4, n_kv_heads=1, d_ff=512)

CKPT = {"pretrained": "outputs/minigpt_pretrained.pth",                       # Part 2 Phase 3+4
        "sft": "outputs/minigpt_sft.pth",                                     # Part 3 Phase 2 (full fine-tuning)
        "lora": "outputs/part5_lora_merged.pth",                              # Part 5 Phase 2
        "moe": "outputs/part5_moe_sft.pth",                                   # Part 5 Phase 3
        "student": "outputs/part5_student.pth"}                               # Part 5 Phase 4


def build_model(cfg=BASE, ffn="dense", num_experts=8, top_k=2, d_ff_expert=None, aux_coef=0.01,
                lora_targets=None, rank=8, alpha=16):
    """dense | moe backbone, optionally with LoRA adapters (on the attention / FFN / expert linears)."""
    model = ModernGPT(**cfg.model_kwargs())
    if ffn == "moe":
        for blk in model.blocks:
            blk.mlp = MoEFFN(cfg.d_model, d_ff_expert or cfg.d_ff, num_experts, top_k, aux_coef=aux_coef)
    if lora_targets:
        apply_lora(model, lora_targets, rank=rank, alpha=alpha)
    return model


def load_checkpoint(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def count_parameters(model):
    """The lesson's helper."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
