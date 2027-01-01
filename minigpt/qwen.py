"""Part 7 Phase 4: Qwen3.5 / 3.6-style hybrid attention for MiniGPT: Gated DeltaNet + gated (full) attention.

Source: docs/english/part7_phase04_qwen_hybrid_attention.md. Follows the layer structure of Qwen3.6-35B-A3B (its
config.json and checkpoint tensor names, Part 7 Phase 01) at a small size:

Gated DeltaNet (linear attention with a matrix state per value head, S [B, H, d_k, d_v]):
    q, k, v = SiLU(causal depthwise conv1d(x W_qkv))             short convolution, kernel 4, with a conv state for decode
    q, k    = L2-normalised per head, q scaled by 1 / sqrt(d_k); q, k heads repeated to the value heads if H_v > H_k
    beta_t  = sigmoid(x W_b)                                     write strength
    alpha_t = exp(g_t), g_t = -exp(A_log) * softplus(x W_a + dt_bias)   forget gate (decay), per head
    S_t     = alpha_t S_{t-1} + beta_t k_t (v_t - alpha_t S_{t-1}^T k_t)^T      the gated delta rule
    o_t     = S_t^T q_t ;  y = W_o (RMSNorm(o) * SiLU(x W_z))    gated output norm
  gated_delta_rule_recurrent runs it token by token (decode); gated_delta_rule_chunk computes the same outputs and final
  state chunk by chunk with matrix products (prefill): inside a chunk the new values U solve the unit lower-triangular
  system (I + A) U = beta V - (beta gamma) K S_0, A_ts = beta_t (gamma_t / gamma_s) k_t . k_s for s < t.
Gated attention: GQA softmax attention with per-head RMS-normalised q / k, RoPE on part of each head (partial rotary),
    and an output gate: q_proj returns [query; gate] per head, y = W_o (attention(q, k, v) * sigmoid(gate)).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_gpt import RMSNorm, SwiGLU, apply_rope, repeat_kv


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gated_delta_rule_recurrent(q, k, v, g, beta, state=None):
    """q, k [B, T, H, dk]; v [B, T, H, dv]; g (log decay), beta [B, T, H]; state [B, H, dk, dv] -> o [B, T, H, dv], state."""
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    q = q * dk ** -0.5
    S = torch.zeros(B, H, dk, dv, dtype=v.dtype, device=v.device) if state is None else state
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]                                # forget: alpha_t S_{t-1}
        kv_mem = torch.einsum("bhk,bhkv->bhv", k[:, t], S)                    # what the memory returns for k_t
        delta = (v[:, t] - kv_mem) * beta[:, t, :, None]                       # beta_t (v_t - alpha_t S^T k_t)
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, t], delta)                 # rank-1 write
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))                 # read with q_t
    return torch.stack(out, 1), S


def gated_delta_rule_chunk(q, k, v, g, beta, state=None, chunk=64):
    """Same inputs and outputs as the recurrent form, computed chunk by chunk (parallel inside a chunk)."""
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    dt = v.dtype
    pad = (-T) % chunk
    q, k, v = (F.pad(t.transpose(1, 2), (0, 0, 0, pad)) for t in (q, k, v))  # [B, H, T', d]
    g, beta = (F.pad(t.transpose(1, 2), (0, pad)) for t in (g, beta))         # [B, H, T']
    q = q * dk ** -0.5
    n = q.size(2) // chunk
    q, k, v = (t.reshape(B, H, n, chunk, -1) for t in (q, k, v))
    g, beta = g.reshape(B, H, n, chunk), beta.reshape(B, H, n, chunk)
    G = g.cumsum(-1)                                                          # log gamma_t inside each chunk
    lower = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=v.device))
    strict = torch.tril(lower, -1)
    diff = G[..., :, None] - G[..., None, :]                                  # log(gamma_t / gamma_s)
    D_incl = diff.masked_fill(~lower, float("-inf")).exp()
    D_strict = diff.masked_fill(~strict, float("-inf")).exp()
    A = beta[..., :, None] * (k @ k.transpose(-1, -2)) * D_strict             # [B, H, n, C, C], strictly lower
    I = torch.eye(chunk, dtype=dt, device=v.device)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=v.device) if state is None else state
    out = []
    for i in range(n):
        gam = G[:, :, i].exp()                                                # [B, H, C]
        rhs = beta[:, :, i, :, None] * (v[:, :, i] - gam[..., None] * (k[:, :, i] @ S))
        U = torch.linalg.solve_triangular(I + A[:, :, i], rhs, upper=False, unitriangular=True)
        o = (gam[..., None] * q[:, :, i]) @ S + ((q[:, :, i] @ k[:, :, i].transpose(-1, -2)) * D_incl[:, :, i]) @ U
        out.append(o)
        g_end = G[:, :, i, -1]
        S = g_end.exp()[..., None, None] * S + ((G[:, :, i, -1:] - G[:, :, i]).exp()[..., None] * k[:, :, i]).transpose(-1, -2) @ U
    o = torch.cat(out, 2)[:, :, :T] if n else v.new_zeros(B, H, 0, dv)
    return o.transpose(1, 2), S


class GatedRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x, z):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return x * F.silu(z)


class GatedDeltaNet(nn.Module):
    def __init__(self, d_model, n_k_heads=4, n_v_heads=4, d_k=32, d_v=32, conv_kernel=4, chunk=64):
        super().__init__()
        assert n_v_heads % n_k_heads == 0
        self.hk, self.hv, self.dk, self.dv, self.kernel, self.chunk = n_k_heads, n_v_heads, d_k, d_v, conv_kernel, chunk
        self.key_dim, self.val_dim = n_k_heads * d_k, n_v_heads * d_v
        self.conv_dim = 2 * self.key_dim + self.val_dim
        self.in_proj_qkv = nn.Linear(d_model, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d_model, self.val_dim, bias=False)
        self.in_proj_b = nn.Linear(d_model, n_v_heads, bias=False)
        self.in_proj_a = nn.Linear(d_model, n_v_heads, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, conv_kernel, groups=self.conv_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(n_v_heads))
        self.A_log = nn.Parameter(torch.empty(n_v_heads).uniform_(0, 16).log())
        self.norm = GatedRMSNorm(d_v)
        self.out_proj = nn.Linear(self.val_dim, d_model, bias=False)
        self.mode = "auto"                                                    # auto | recurrent | chunk

    def forward(self, x, position_ids=None, past_key_value=None, use_cache=False):
        B, T, _ = x.shape
        conv_state, S = past_key_value if past_key_value is not None else (None, None)
        mixed = self.in_proj_qkv(x).transpose(1, 2)                           # [B, conv_dim, T]
        prev = conv_state if conv_state is not None else mixed.new_zeros(B, self.conv_dim, self.kernel - 1)
        full = torch.cat([prev, mixed], -1)
        new_conv = full[..., -(self.kernel - 1):]
        mixed = F.silu(self.conv1d(full)).transpose(1, 2)                     # causal: [B, T, conv_dim]
        q, k, v = mixed.split([self.key_dim, self.key_dim, self.val_dim], -1)
        q, k = (l2norm(t.reshape(B, T, self.hk, self.dk)) for t in (q, k))
        v = v.reshape(B, T, self.hv, self.dv)
        if self.hv > self.hk:
            q, k = (t.repeat_interleave(self.hv // self.hk, dim=2) for t in (q, k))
        beta = torch.sigmoid(self.in_proj_b(x)).to(v.dtype)
        g = (-self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)).to(v.dtype)
        cd = torch.float64 if v.dtype == torch.float64 else torch.float32       # the state is kept in fp32 (like Qwen)
        q, k, v, g, beta = (t.to(cd) for t in (q, k, v, g, beta))
        if S is not None:
            S = S.to(cd)
        recurrent = self.mode == "recurrent" or (self.mode == "auto" and T <= 2)
        fn = gated_delta_rule_recurrent if recurrent else (lambda *a: gated_delta_rule_chunk(*a, chunk=self.chunk))
        with torch.autocast(x.device.type, enabled=False):
            o, S = fn(q, k, v, g, beta, S)
        z = self.in_proj_z(x).reshape(B, T, self.hv, self.dv)
        y = self.out_proj(self.norm(o.to(z.dtype), z).reshape(B, T, self.val_dim))
        self.last = dict(q=q, k=k, v=v, beta=beta, g=g, o=o)
        return y, ((new_conv, S) if use_cache else None)


class GatedAttention(nn.Module):
    def __init__(self, d_model, n_heads=8, n_kv_heads=2, head_dim=32, rotary_dim=None):
        super().__init__()
        self.H, self.Hkv, self.hd = n_heads, n_kv_heads, head_dim
        self.rot = rotary_dim or head_dim
        self.q_proj = nn.Linear(d_model, n_heads * head_dim * 2, bias=False)   # query and output gate
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(head_dim), RMSNorm(head_dim)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

    def rope(self, x, pos):
        return torch.cat([apply_rope(x[..., :self.rot], pos), x[..., self.rot:]], -1)

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        B, T, _ = x.shape
        qg = self.q_proj(x).view(B, T, self.H, 2 * self.hd)
        q, gate = qg[..., :self.hd], qg[..., self.hd:]
        q = self.rope(self.q_norm(q).transpose(1, 2), position_ids)
        k = self.rope(self.k_norm(self.k_proj(x).view(B, T, self.Hkv, self.hd)).transpose(1, 2), position_ids)
        v = self.v_proj(x).view(B, T, self.Hkv, self.hd).transpose(1, 2)
        past_len = 0
        if past_key_value is not None:
            past_len = past_key_value[0].size(2)
            k, v = torch.cat([past_key_value[0], k], 2), torch.cat([past_key_value[1], v], 2)
        s = q @ repeat_kv(k, self.H // self.Hkv).transpose(-1, -2) / math.sqrt(self.hd)
        mask = torch.triu(torch.ones(T, k.size(2), dtype=torch.bool, device=x.device), diagonal=past_len + 1)
        o = torch.softmax(s.masked_fill(mask, float("-inf")), -1) @ repeat_kv(v, self.H // self.Hkv)
        o = o.transpose(1, 2) * torch.sigmoid(gate)                          # [B, T, H, hd] * output gate
        self.last = dict(q=q, k=k, v=v, scores=s, gate=gate)
        return self.o_proj(o.reshape(B, T, self.H * self.hd)), ((k, v) if use_cache else None)


class MiniQwenBlock(nn.Module):
    def __init__(self, kind, d_model, d_ff, gdn_kw, attn_kw, mlp=None):
        super().__init__()
        self.kind = kind
        self.input_norm, self.post_attention_norm = RMSNorm(d_model), RMSNorm(d_model)
        self.attention = GatedDeltaNet(d_model, **gdn_kw) if kind == "G" else GatedAttention(d_model, **attn_kw)
        self.mlp = mlp if mlp is not None else SwiGLU(d_model, d_ff)

    def forward(self, x, position_ids, past=None, use_cache=False):
        a, present = self.attention(self.input_norm(x), position_ids, past, use_cache)
        x = x + a
        return x + self.mlp(self.post_attention_norm(x)), present


class MiniQwen(nn.Module):
    """layout: one letter per layer, G = Gated DeltaNet, A = gated attention; e.g. 'GGGAGGGA' (Qwen3.6: 'GGGA' * 10).
    The cache is a dict: 'layers' (per layer (conv_state, S) or (K, V)) and 'seen' (tokens processed so far)."""

    def __init__(self, vocab_size=6400, d_model=256, d_ff=1024, layout="GGGAGGGA", gdn_kw=None, attn_kw=None,
                 mlp_factory=None):
        super().__init__()
        gdn_kw = gdn_kw or dict(n_k_heads=4, n_v_heads=4, d_k=32, d_v=32)
        attn_kw = attn_kw or dict(n_heads=8, n_kv_heads=2, head_dim=32)
        self.layout = layout
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([MiniQwenBlock(c, d_model, d_ff, gdn_kw, attn_kw, mlp_factory() if mlp_factory else None)
                                     for c in layout])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        seen = 0 if past_key_values is None else past_key_values["seen"]
        T = input_ids.size(1)
        pos = torch.arange(seen, seen + T, device=input_ids.device)
        x = self.token_embedding(input_ids)
        layers = []
        for i, blk in enumerate(self.blocks):
            x, present = blk(x, pos, None if past_key_values is None else past_key_values["layers"][i], use_cache)
            layers.append(present)
        logits = self.lm_head(self.final_norm(x))
        return (logits, dict(layers=layers, seen=seen + T)) if use_cache else logits


def cache_bytes(cache, bytes_per=None):
    """Bytes of every cache tensor, split into KV cache (grows with T) and GDN states (fixed)."""
    kv = st = 0
    for layer in cache["layers"]:
        b = sum(t.numel() * (bytes_per or t.element_size()) for t in layer)
        if layer[0].dim() == 4:
            kv += b
        else:
            st += b
    return kv, st
