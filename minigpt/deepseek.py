"""Part 7 Phase 2: DeepSeek-style building blocks for MiniGPT: Multi-head Latent Attention and DeepSeekMoE.

Source: docs/english/part7_phase02_deepseek_architecture.md. Both modules plug into ModernGPT's blocks with the same
interfaces as GroupedQueryAttention (forward(x, position_ids, past_key_value, use_cache) -> (out, present)) and SwiGLU
(forward(x) -> y), so the Part 6 trainers run on them unchanged.

MLA (DeepSeek-V2 / V3):  c_kv = RMSNorm(x W_DKV)               the cached latent  [B, T, kv_rank]
                         k_rope = RoPE(x W_KR)                  one RoPE key shared by all heads  [B, T, rope_dim]
                         k_nope, v = c_kv W_UK, c_kv W_UV       per-head content keys / values (never cached)
                         q = RMSNorm(x W_DQ) W_UQ -> [q_nope; q_rope]
                         score = (q_nope . k_nope + q_rope . k_rope) / sqrt(d_nope + d_rope)
    absorb=True computes the same thing without materialising k_nope / v: q_nope W_UK^T is dotted with c_kv directly,
    and the attention-weighted latent is multiplied by W_UV at the end.
DeepSeekMoE:  y = sum_shared E_s(x) + sum_{i in top-k} g_i E_i(x), many narrow routed experts plus always-on shared
    experts; routing either softmax + a Switch-style auxiliary loss, or DeepSeek-V3's sigmoid scores with a
    per-expert bias that only affects the selection and is nudged towards balance after every step (no aux loss).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_gpt import ModernGPT, RMSNorm, SwiGLU, apply_rope


class MLA(nn.Module):
    def __init__(self, d_model, n_heads, d_nope=32, d_rope=8, d_v=32, kv_rank=64, q_rank=64, absorb=False):
        super().__init__()
        self.H, self.dn, self.dr, self.dv, self.r = n_heads, d_nope, d_rope, d_v, kv_rank
        self.absorb = absorb
        self.q_a = nn.Linear(d_model, q_rank, bias=False)
        self.q_norm = RMSNorm(q_rank)
        self.q_b = nn.Linear(q_rank, n_heads * (d_nope + d_rope), bias=False)
        self.kv_a = nn.Linear(d_model, kv_rank + d_rope, bias=False)          # W_DKV and W_KR in one matrix
        self.kv_norm = RMSNorm(kv_rank)
        self.kv_b = nn.Linear(kv_rank, n_heads * (d_nope + d_v), bias=False)  # W_UK and W_UV in one matrix
        self.out_proj = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.last = {}

    def project(self, x, position_ids):
        B, T, _ = x.shape
        q = self.q_b(self.q_norm(self.q_a(x))).view(B, T, self.H, self.dn + self.dr).transpose(1, 2)
        q_nope, q_rope = q[..., :self.dn], apply_rope(q[..., self.dn:], position_ids)     # [B, H, T, dn], [B, H, T, dr]
        kv = self.kv_a(x)
        c_kv = self.kv_norm(kv[..., :self.r])                                               # [B, T, r]
        k_rope = apply_rope(kv[:, None, :, self.r:], position_ids)[:, 0]                   # [B, T, dr]
        return q_nope, q_rope, c_kv, k_rope

    def up_weights(self):
        w = self.kv_b.weight.view(self.H, self.dn + self.dv, self.r)
        return w[:, :self.dn], w[:, self.dn:]                                 # W_UK [H, dn, r], W_UV [H, dv, r]

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        B, T, _ = x.shape
        q_nope, q_rope, c_kv, k_rope = self.project(x, position_ids)
        past_len = 0
        if past_key_value is not None:
            pc, pr = past_key_value
            past_len = pc.size(-2)
            c_kv, k_rope = torch.cat([pc, c_kv], 1), torch.cat([pr, k_rope], 1)
        present = (c_kv, k_rope) if use_cache else None                       # the whole cache: [B, S, r] + [B, S, dr]
        S = c_kv.size(1)
        mask = torch.triu(torch.ones(T, S, dtype=torch.bool, device=x.device), diagonal=past_len + 1)
        scale = 1.0 / math.sqrt(self.dn + self.dr)
        s_rope = q_rope @ k_rope[:, None].transpose(-1, -2)                    # [B, H, T, S]
        W_uk, W_uv = self.up_weights()
        self.last = {}
        if self.absorb:
            q_lat = torch.einsum("bhtd,hdr->bhtr", q_nope, W_uk)               # q_nope W_UK: query in latent space
            s = (q_lat @ c_kv[:, None].transpose(-1, -2) + s_rope) * scale
            a = torch.softmax(s.masked_fill(mask, float("-inf")), -1)
            o = torch.einsum("bhtr,hvr->bhtv", a @ c_kv[:, None], W_uv)       # (A c_kv) W_UV
        else:
            kvb = self.kv_b(c_kv).view(B, S, self.H, self.dn + self.dv).transpose(1, 2)
            k_nope, v = kvb[..., :self.dn], kvb[..., self.dn:]                # expanded K^C, V^C [B, H, S, d]
            s = (q_nope @ k_nope.transpose(-1, -2) + s_rope) * scale
            a = torch.softmax(s.masked_fill(mask, float("-inf")), -1)
            o = a @ v
            self.last.update(k_nope=k_nope, v=v)
        self.last.update(q_nope=q_nope, q_rope=q_rope, c_kv=c_kv, k_rope=k_rope, scores=s, out_heads=o)
        return self.out_proj(o.transpose(1, 2).reshape(B, T, self.H * self.dv)), present


class DeepSeekMoE(nn.Module):
    def __init__(self, d_model, d_expert, n_routed=8, n_shared=0, top_k=2, scoring="softmax", aux_coef=0.01,
                 bias_gamma=0.0, routed_scaling=1.0):
        super().__init__()
        self.E, self.k, self.n_shared, self.scoring = n_routed, top_k, n_shared, scoring
        self.aux_coef, self.bias_gamma, self.routed_scaling = aux_coef, bias_gamma, routed_scaling
        self.gate = nn.Linear(d_model, n_routed, bias=False)
        self.register_buffer("e_bias", torch.zeros(n_routed))                # selection-only bias (aux-loss-free)
        self.experts = nn.ModuleList([SwiGLU(d_model, d_expert) for _ in range(n_routed)])
        self.shared = SwiGLU(d_model, d_expert * n_shared) if n_shared else None  # n shared experts == one wide SwiGLU
        self.aux_loss = torch.zeros(())
        self.last_counts = torch.zeros(n_routed, dtype=torch.long)
        self.disabled = None                                                  # optional set of routed experts to mask

    def route(self, xf):
        logits = self.gate(xf).float()
        if self.disabled:
            logits[:, list(self.disabled)] = float("-inf")
        if self.scoring == "softmax":
            s = F.softmax(logits, -1)
            w, idx = torch.topk(s, self.k, -1)
        else:                                                                 # DeepSeek-V3: sigmoid, bias for selection only
            s = torch.sigmoid(logits)
            idx = torch.topk(s + self.e_bias, self.k, -1).indices
            w = s.gather(-1, idx)
        w = w / w.sum(-1, keepdim=True) * self.routed_scaling
        return s, w, idx

    def forward(self, x):
        B, T, C = x.shape
        xf = x.reshape(-1, C)
        s, w, idx = self.route(xf)
        flat_e = idx.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=self.E)
        offsets = torch.cumsum(counts, 0) - counts
        tok = order // self.k
        ws = w.reshape(-1)[order].unsqueeze(-1).to(x.dtype)
        y = torch.zeros_like(xf)
        for e in range(self.E):
            n = counts[e].item()
            if n:
                sl = slice(offsets[e].item(), offsets[e].item() + n)
                y.index_add_(0, tok[sl], (self.experts[e](xf[tok[sl]]) * ws[sl]).to(y.dtype))
        if self.shared is not None:
            y = y + self.shared(xf).to(y.dtype)
        self.last_counts = counts.detach()
        if self.training and self.scoring == "softmax" and self.aux_coef > 0:
            f = counts.float() / (xf.size(0) * self.k)
            self.aux_loss = self.aux_coef * self.E * (f * s.mean(0)).sum()
        else:
            self.aux_loss = s.new_zeros(())
        return y.view(B, T, C)

    @torch.no_grad()
    def update_bias(self):
        """DeepSeek-V3's auxiliary-loss-free balancing: raise the bias of under-loaded experts, lower over-loaded ones."""
        if self.bias_gamma > 0:
            c = self.last_counts.float()
            self.e_bias += self.bias_gamma * torch.sign(c.mean() - c)


def ds_moe_layers(model):
    return [m for m in model.modules() if isinstance(m, DeepSeekMoE)]


def ds_aux_loss(model):
    return sum((m.aux_loss for m in ds_moe_layers(model)), torch.zeros(()))


def make_minideepseek(cfg, attn="mha", ffn="dense", d_ff=None, mla_kw=None, moe_kw=None):
    """ModernGPT with every block's attention and / or FFN swapped. attn: 'mha' (n_kv_heads = n_heads), 'gqa' (cfg's
    n_kv_heads), 'mla'; ffn: 'dense' (SwiGLU d_ff) or 'moe' (DeepSeekMoE(**moe_kw))."""
    c = dict(cfg)
    if attn == "mha":
        c["n_kv_heads"] = c["n_heads"]
    if d_ff is not None:
        c["d_ff"] = d_ff
    model = ModernGPT(**c)
    for blk in model.blocks:
        if attn == "mla":
            blk.attention = MLA(c["d_model"], c["n_heads"], **(mla_kw or {}))
        if ffn == "moe":
            blk.mlp = DeepSeekMoE(c["d_model"], **moe_kw)
    return model
