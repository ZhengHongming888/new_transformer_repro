"""ModernGPT from Part 1 Phase 10 (verified by experiments/phase10_modern_gpt/exp10_modern_gpt.py).

RMSNorm + GQA + RoPE + SwiGLU + KV cache, with the embedding tied to the LM head.
Part 2 trains this exact model; the architecture is not changed.
"""

import math

import torch
import torch.nn as nn


# ============================================================
# sec 2  lesson code: RMSNorm
# ============================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(input_dtype)


# ============================================================
# sec 3  lesson code: SwiGLU
# ============================================================
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        gate = torch.nn.functional.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


# ============================================================
# Phase 8 GQA + Phase 9 RoPE, with the interface the lesson asks for:
# forward(x, position_ids, past_key_value, use_cache) -> (attn_out, present)
# ============================================================
def apply_rope(x, position_ids, base=10000):
    D = x.shape[-1]
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    freqs = torch.outer(position_ids.float(), inv_freq)
    cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
    xe, xo = x[..., 0::2], x[..., 1::2]
    return torch.stack([xe * cos - xo * sin, xe * sin + xo * cos], dim=-1).flatten(-2)


def repeat_kv(x, n_rep):
    B, Hkv, T, D = x.shape
    if n_rep == 1:
        return x
    return x.unsqueeze(2).expand(B, Hkv, n_rep, T, D).reshape(B, Hkv * n_rep, T, D)


class GroupedQueryAttention(nn.Module):

    def __init__(self, d_model, num_heads, num_kv_heads):
        super().__init__()
        assert d_model % num_heads == 0 and num_heads % num_kv_heads == 0
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        B, T, C = x.shape
        # 1. Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # 2. RoPE on Q and K
        q = apply_rope(q, position_ids)
        k = apply_rope(k, position_ids)
        # 3. append the rotated K/V to the cache
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(-2)
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        present = (k, v) if use_cache else None
        # 4. GQA attention
        scores = q @ repeat_kv(k, self.num_kv_groups).transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, k.size(-2), device=x.device, dtype=torch.bool), diagonal=past_len + 1)
        attn = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        out = attn @ repeat_kv(v, self.num_kv_groups)
        # 5. merge heads + output projection
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, T, C))
        # 6. always return (attn_out, present)
        return out, present


# ============================================================
# sec 4  lesson code: ModernTransformerBlock
# ============================================================
class ModernTransformerBlock(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, n_kv_heads):
        super().__init__()
        self.input_norm = RMSNorm(d_model)
        self.attention = GroupedQueryAttention(d_model=d_model, num_heads=n_heads, num_kv_heads=n_kv_heads)
        self.post_attention_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        attn_out, present = self.attention(self.input_norm(x), position_ids=position_ids,
                                           past_key_value=past_key_value, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_norm(x))
        if use_cache:
            return x, present
        return x


# ============================================================
# sec 5  lesson code: ModernGPT
# ============================================================
class ModernGPT(nn.Module):
    def __init__(self, vocab_size, d_model, d_ff, n_heads, n_kv_heads, n_layers, max_seq_len):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            ModernTransformerBlock(d_model, d_ff, n_heads, n_kv_heads)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Optional: tie embedding and LM head weights
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        B, T = input_ids.shape
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
        position_ids = torch.arange(past_len, past_len + T, device=input_ids.device)
        x = self.token_embedding(input_ids)
        presents = []
        for i, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[i]
            if use_cache:
                x, present = block(x, position_ids, past_key_value=past, use_cache=True)
                presents.append(present)
            else:
                x = block(x, position_ids, past_key_value=past, use_cache=False)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        if use_cache:
            return logits, presents
        return logits
