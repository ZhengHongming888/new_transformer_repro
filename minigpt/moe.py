"""Part 4 Phase 2: Mixture-of-Experts FFN for ModernGPT.

Source: docs/english/part4_phase02_moe.md. The lesson's teaching MoEFeedForward (GELU experts, a boolean mask per
expert) lives in the experiment; this module is the version used for training: SwiGLU experts like the dense
ModernGPT FFN, token dispatch by sorting on the expert id (counts -> prefix-sum offsets -> contiguous slices),
the Switch-style auxiliary load-balancing loss, and MiniMind's straight-through trick for top-1 routing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_gpt import ModernGPT, SwiGLU


class MoEFFN(nn.Module):
    def __init__(self, d_model, d_ff, num_experts=8, top_k=2, norm_topk_prob=True, aux_coef=0.01, straight_through=True):
        super().__init__()
        self.num_experts, self.top_k, self.norm_topk_prob = num_experts, top_k, norm_topk_prob
        self.aux_coef, self.straight_through = aux_coef, straight_through
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(num_experts)])
        self.aux_loss = torch.zeros(())
        self.last_counts = torch.zeros(num_experts, dtype=torch.long)
        self.last_idx = None

    def route(self, x_flat):
        probs = F.softmax(self.gate(x_flat).float(), dim=-1)                    # [N, E]
        w, idx = torch.topk(probs, self.top_k, dim=-1)                          # [N, k]
        if self.norm_topk_prob:
            if self.top_k > 1:
                w = w / w.sum(-1, keepdim=True)
            elif self.straight_through:                                         # MiniMind: 1.0 forward, gradient of p
                w = w - w.detach() + 1.0
            else:
                w = w / w.sum(-1, keepdim=True)                                 # == 1, no gradient to the router
        return probs, w, idx

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        probs, w, idx = self.route(x_flat)
        N, k = idx.shape
        flat_e = idx.reshape(-1)                                                # [N*k] expert of each assignment
        order = torch.argsort(flat_e, stable=True)                              # group the assignments by expert
        counts = torch.bincount(flat_e, minlength=self.num_experts)             # histogram
        offsets = torch.cumsum(counts, 0) - counts                              # exclusive prefix sum
        tok = order // k                                                        # source token of each sorted assignment
        ws = w.reshape(-1)[order].unsqueeze(-1).to(x.dtype)
        y = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            n = counts[e].item()
            if n == 0:
                continue
            sl = slice(offsets[e].item(), offsets[e].item() + n)
            y.index_add_(0, tok[sl], (self.experts[e](x_flat[tok[sl]]) * ws[sl]).to(y.dtype))
        self.last_counts, self.last_idx = counts.detach(), idx.detach()
        if self.training and self.aux_coef > 0:
            f = counts.float() / (N * k)                                        # fraction of assignments per expert
            self.aux_loss = self.aux_coef * self.num_experts * (f * probs.mean(0)).sum()
        else:
            self.aux_loss = probs.new_zeros(())
        return y.view(B, T, C)


def make_moe_gpt(cfg, d_ff_expert, num_experts=8, top_k=2, **kw):
    """ModernGPT with every block's SwiGLU replaced by an MoEFFN (attention, norms, embedding unchanged)."""
    model = ModernGPT(**cfg)
    for blk in model.blocks:
        blk.mlp = MoEFFN(cfg["d_model"], d_ff_expert, num_experts, top_k, **kw)
    return model


def moe_layers(model):
    return [m for m in model.modules() if isinstance(m, MoEFFN)]


def aux_loss(model):
    return sum((m.aux_loss for m in moe_layers(model)), torch.zeros(()))


@torch.no_grad()
def upcycle_dense_to_moe(dense, moe_model, noise=0.0, seed=0):
    """Dense -> MoE checkpoint conversion ("sparse upcycling"): copy everything that exists in both models, then
    copy each block's dense SwiGLU into every expert. With noise = 0 all experts are identical and the renormalised
    routing weights sum to 1, so the MoE model computes exactly the dense function; `noise` (relative std) breaks the
    symmetry so the experts can diverge. The router keeps its fresh initialisation."""
    g = torch.Generator().manual_seed(seed)
    sd = dense.state_dict()
    own = moe_model.state_dict()
    moe_model.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=False)
    for blk_d, blk_m in zip(dense.blocks, moe_model.blocks):
        for e in blk_m.mlp.experts:
            for name in ("gate_proj", "up_proj", "down_proj"):
                w = getattr(blk_d.mlp, name).weight
                getattr(e, name).weight.copy_(w + noise * w.std() * torch.randn(w.shape, generator=g))
    return moe_model
