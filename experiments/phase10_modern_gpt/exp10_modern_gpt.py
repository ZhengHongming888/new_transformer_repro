"""Phase 10 (Modern GPT) / Experiment 10: RMSNorm + SwiGLU + GQA + RoPE + KV cache, as in the Phase 10 lesson.

Source: docs/english/phase10_modern_gpt.md (Chinese: docs/chinese/phase10_modern_gpt.md).

    sec 2   RMSNorm: formula, == torch.nn.RMSNorm, no mean subtraction, scale invariant, shape kept
    sec 3   SwiGLU: (SiLU(x Wg) * x Wu) Wd, shapes, SiLU = x * sigmoid(x), parameter count vs GELU FFN
    sec 4   ModernTransformerBlock (pre-norm); the attention must always return (out, present)
    sec 5   ModernGPT with weight tying
    sec 6   the shape table [2,4] -> ... -> [2,4,100]
    sec 7   where the FLOPs go (FlopCounterMode)
    sec 8   integration tests 1-3, plus a sweep over every split point, training and cached generation
    exercises (4)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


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
        self.trace = None

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        B, T, C = x.shape
        # 1. Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        if self.trace is not None:
            self.trace.update(q_proj=q.shape, k_proj=k.shape, v_proj=v.shape)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # 2. RoPE on Q and K
        q = apply_rope(q, position_ids)
        k = apply_rope(k, position_ids)
        if self.trace is not None:
            self.trace.update(rope_q=q.shape, rope_k=k.shape)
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
        if self.trace is not None:
            self.trace["attn_out"] = out.shape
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


cfg = dict(vocab_size=100, d_model=8, d_ff=32, n_heads=2, n_kv_heads=1, n_layers=2, max_seq_len=16)

# ============================================================
header("sec 2: RMSNorm")
torch.manual_seed(0)
x = torch.randn(2, 4, 8) * 3 + 1
rms = RMSNorm(8)
y = rms(x)
manual = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
print("shape:", list(x.shape), "-> statistic", list(x.pow(2).mean(-1, keepdim=True).shape), "->", list(y.shape))
assert y.shape == x.shape and torch.allclose(y, manual, atol=1e-6)
ref = nn.RMSNorm(8, eps=1e-6)
print(f"vs torch.nn.RMSNorm: max diff {(ref(x) - y).abs().max():.1e}")
assert torch.allclose(ref(x), y, atol=1e-6)
print("per-token RMS of the output (should be 1):", y.pow(2).mean(-1).sqrt().flatten()[:4].tolist())
assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(2, 4), atol=1e-4)
print("per-token mean of the output (NOT forced to 0):", y.mean(-1).flatten()[:4].tolist())
assert y.mean(-1).abs().max() > 0.05
xz = x - x.mean(-1, keepdim=True)
assert torch.allclose(RMSNorm(8, eps=0)(xz), F.layer_norm(xz, (8,), eps=0), atol=1e-5)
print("for zero-mean input RMSNorm == LayerNorm (without bias): RMSNorm only drops the mean step")
assert torch.allclose(rms(5 * x), y, atol=1e-5)
print("scale invariant: RMSNorm(5x) == RMSNorm(x); parameters: weight only,",
      sum(p.numel() for p in rms.parameters()), "vs LayerNorm", sum(p.numel() for p in nn.LayerNorm(8).parameters()))
xb = x.to(torch.bfloat16)
assert rms(xb).dtype == torch.bfloat16
print("bf16 input is normalised in fp32 and cast back to bf16 (the .float() / .to(input_dtype) lines)")

# ============================================================
header("sec 3: SwiGLU")
torch.manual_seed(0)
sw = SwiGLU(8, 32)
xs = torch.randn(2, 4, 8)
g, u = sw.gate_proj(xs), sw.up_proj(xs)
prod = F.silu(g) * u
out = sw.down_proj(prod)
for name, t, want in (("Input", xs, [2, 4, 8]), ("Gate Projection", g, [2, 4, 32]), ("Up Projection", u, [2, 4, 32]),
                      ("Elementwise Multiply", prod, [2, 4, 32]), ("Down Projection", out, [2, 4, 8])):
    print(f"  {name:<21s} {list(t.shape)}")
    assert list(t.shape) == want
assert torch.equal(sw(xs), out)
zz = torch.linspace(-4, 4, 9)
assert torch.allclose(F.silu(zz), zz * torch.sigmoid(zz))
print("SiLU(x) = x * sigmoid(x):", [round(v, 3) for v in F.silu(zz).tolist()])
with torch.no_grad():
    sw.gate_proj.weight[0].zero_()                    # gate row 0 -> SiLU(0) = 0 -> feature 0 switched off
assert torch.all(sw.gate_proj(xs)[..., 0] == 0) and torch.all((F.silu(sw.gate_proj(xs)) * sw.up_proj(xs))[..., 0] == 0)
print("a gate of 0 switches the matching up feature off: the gate selects features per token")
gelu_ffn = nn.Sequential(nn.Linear(8, 32, bias=False), nn.GELU(), nn.Linear(32, 8, bias=False))
n_g, n_s = sum(p.numel() for p in gelu_ffn.parameters()), sum(p.numel() for p in SwiGLU(8, 32).parameters())
d_ff_match = int(2 / 3 * 32)
print(f"params with d_ff 32: GELU FFN {n_g}, SwiGLU {n_s} ({n_s / n_g:.1f}x);"
      f" SwiGLU with d_ff = 2/3 * 32 ~ {d_ff_match}: {sum(p.numel() for p in SwiGLU(8, d_ff_match).parameters())}")
assert n_s == 3 * 8 * 32 and n_g == 2 * 8 * 32
print("so real models shrink d_ff (e.g. ~8/3 d_model instead of 4 d_model) to keep the FFN cost similar")

# ============================================================
header("sec 4: the block needs an attention that always returns (out, present)")


class Phase8StyleAttention(GroupedQueryAttention):
    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        out, present = super().forward(x, position_ids, past_key_value, use_cache)
        return (out, present) if use_cache else out              # Phase 7/8 interface


blk = ModernTransformerBlock(8, 32, 2, 1)
pos4 = torch.arange(4)
print("block output:", list(blk(xs, pos4).shape))
old_attn = Phase8StyleAttention(8, 2, 1)
old_attn.load_state_dict(blk.attention.state_dict())
blk_old = ModernTransformerBlock(8, 32, 2, 1)
blk_old.attention = old_attn
y_new = blk(xs, pos4)
y_old = blk_old(xs, pos4)
print(f"batch 2 with the Phase 7/8 return convention (use_cache=False returns a bare tensor):"
      f" no error, but output differs by {(y_old - y_new).abs().max():.2f}")
assert y_old.shape == y_new.shape and not torch.allclose(y_old, y_new)
print("  `attn_out, present = out` silently unpacks the batch dimension of out [2,4,8]:")
print("  attn_out becomes sequence 0 only and is broadcast-added to both sequences")
for bsz in (1, 3):
    try:
        blk_old(torch.randn(bsz, 4, 8), pos4)
        raise SystemExit("expected an unpack error")
    except ValueError as e:
        print(f"  batch {bsz}: ValueError ({str(e)[:45]})")
print("so this phase's attention returns (out, None) when use_cache=False, as the lesson requires")

# ============================================================
header("sec 5/6: ModernGPT and the shape table")
torch.manual_seed(0)
model = ModernGPT(**cfg)
input_ids = torch.randint(0, 100, (2, 4))
seen = {}
hooks = [model.token_embedding.register_forward_hook(lambda m, i, o: seen.setdefault("Token Embedding", o.shape) and None),
         model.blocks[0].input_norm.register_forward_hook(lambda m, i, o: seen.setdefault("RMSNorm", o.shape) and None),
         model.blocks[0].mlp.gate_proj.register_forward_hook(lambda m, i, o: seen.setdefault("SwiGLU Gate / Up", o.shape) and None),
         model.blocks[0].mlp.down_proj.register_forward_hook(lambda m, i, o: seen.setdefault("SwiGLU Down", o.shape) and None),
         model.final_norm.register_forward_hook(lambda m, i, o: seen.setdefault("Final RMSNorm", o.shape) and None),
         model.lm_head.register_forward_hook(lambda m, i, o: seen.setdefault("LM Head", o.shape) and None)]
model.blocks[0].attention.trace = {}
logits = model(input_ids)
tr = model.blocks[0].attention.trace
model.blocks[0].attention.trace = None
for h in hooks:
    h.remove()
print(logits.shape)
rows = [("Input IDs", input_ids.shape, [2, 4]), ("Token Embedding", seen["Token Embedding"], [2, 4, 8]),
        ("RMSNorm", seen["RMSNorm"], [2, 4, 8]), ("Q Projection", tr["q_proj"], [2, 4, 8]),
        ("K Projection", tr["k_proj"], [2, 4, 4]), ("V Projection", tr["v_proj"], [2, 4, 4]),
        ("RoPE(Q)", tr["rope_q"], [2, 2, 4, 4]), ("RoPE(K)", tr["rope_k"], [2, 1, 4, 4]),
        ("Attention Output", tr["attn_out"], [2, 4, 8]), ("SwiGLU Gate / Up", seen["SwiGLU Gate / Up"], [2, 4, 32]),
        ("SwiGLU Down", seen["SwiGLU Down"], [2, 4, 8]), ("Final RMSNorm", seen["Final RMSNorm"], [2, 4, 8]),
        ("LM Head", seen["LM Head"], [2, 4, 100])]
for name, got, want in rows:
    print(f"  {name:<17s} {list(got)}")
    assert list(got) == want, name
assert logits.shape == (2, 4, 100)                                # integration test 1
assert model.lm_head.weight is model.token_embedding.weight
n = sum(p.numel() for p in model.parameters())
per_block = sum(p.numel() for p in model.blocks[0].parameters())
print(f"parameters: {n} = embedding/LM head (tied) {100 * 8} + {cfg['n_layers']} blocks x {per_block} + final norm 8")
assert n == 100 * 8 + 2 * per_block + 8
assert per_block == (8 * 8 + 8 * 4 + 8 * 4 + 8 * 8) + 3 * 8 * 32 + 2 * 8
assert not any("position" in k for k in model.state_dict())
print("no position table and no biases: positions come only from RoPE")

# ============================================================
header("sec 7: where the FLOPs go (d_model 512, d_ff 1376, Hq 8, Hkv 2, 4 layers, V 1000)")
big = ModernGPT(vocab_size=1000, d_model=512, d_ff=1376, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=4096)
for T_ in (512, 1):
    ids = torch.randint(0, 1000, (1, T_))
    with FlopCounterMode(display=False) as fc:
        if T_ == 1:
            _, c = big(torch.randint(0, 1000, (1, 1024)), use_cache=True)
            fc.flop_counts.clear()
            big(ids, past_key_values=c, use_cache=True)
        else:
            big(ids)
    by_mod = fc.get_flop_counts()
    total = fc.get_total_flops()
    parts = {"q/k/v/o proj": 0, "attention (QK^T, PV)": 0, "SwiGLU": 0, "LM head": 0}
    for mod, d in by_mod.items():
        f_ = sum(d.values())
        if mod.count(".") == 4 and ".attention." in mod:          # ModernGPT.blocks.i.attention.x_proj
            parts["q/k/v/o proj"] += f_
        elif mod.count(".") == 3 and mod.endswith(".mlp"):        # ModernGPT.blocks.i.mlp
            parts["SwiGLU"] += f_
        elif mod.count(".") == 3 and mod.endswith(".attention"):  # whole attention module
            parts["attention (QK^T, PV)"] += f_
    parts["attention (QK^T, PV)"] -= parts["q/k/v/o proj"]
    parts["LM head"] = sum(by_mod.get("ModernGPT.lm_head", {}).values())
    label = "prefill 512 tokens" if T_ > 1 else "decode 1 token on a 1024-token cache"
    print(f"  {label}: total {total / 1e9:.2f} GFLOPs")
    for k_, v_ in parts.items():
        print(f"    {k_:<22s} {100 * v_ / total:5.1f} %")
    assert abs(sum(parts.values()) - total) < 1e-6 * total
print("matmuls are ~all of the FLOPs; RMSNorm, RoPE, SiLU and residuals are elementwise / reductions")

# ============================================================
header("sec 8: integration tests")
torch.manual_seed(0)
model = ModernGPT(**cfg).eval()
prefill_ids = torch.randint(0, 100, (1, 4))
logits, cache = model(prefill_ids, use_cache=True)
for k, v in cache:
    print("prefill cache K", list(k.shape), " V", list(v.shape))
    assert list(k.shape) == [1, 1, 4, 4] and list(v.shape) == [1, 1, 4, 4]
next_token = torch.randint(0, 100, (1, 1))
logits, new_cache = model(next_token, past_key_values=cache, use_cache=True)
for k, v in new_cache:
    print("after decode   K", list(k.shape), " V", list(v.shape))
    assert list(k.shape) == [1, 1, 5, 4]
ids = torch.randint(0, 100, (1, 4))
with torch.no_grad():
    full_logits = model(ids)
    _, cache = model(ids[:, :3], use_cache=True)
    decode_logits, _ = model(ids[:, 3:], past_key_values=cache, use_cache=True)
diff = (full_logits[:, -1, :] - decode_logits[:, -1, :]).abs().max()
print("Test 3 Max difference:", diff.item())
assert diff < 1e-5
seq = torch.randint(0, 100, (1, 12))
with torch.no_grad():
    full = model(seq)
    worst = 0.0
    for split in range(1, 12):
        lg, c = model(seq[:, :split], use_cache=True)
        for t in range(split, 12):
            lg, c = model(seq[:, t:t + 1], past_key_values=c, use_cache=True)
            worst = max(worst, (lg[:, -1] - full[:, t]).abs().max().item())
print(f"every split point 1..11 of a 12-token sequence, decoding the rest token by token: worst diff {worst:.1e}")
assert worst < 1e-5

pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200)


@torch.no_grad()
def generate_with_cache(m, prompt, n):
    logits, past = m(prompt, use_cache=True)
    out = prompt
    for step in range(n):
        nt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nt], 1)
        if step < n - 1:
            logits, past = m(nt, past_key_values=past, use_cache=True)
    return out


results = {}
for steps in (300, 600):
    ok = 0
    for s in range(5):
        torch.manual_seed(s)
        m = ModernGPT(**cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for step in range(steps):
            ix = torch.randint(len(data) - 5, (8,)).tolist()
            xb = torch.stack([data[i:i + 4] for i in ix]); yb = torch.stack([data[i + 1:i + 5] for i in ix])
            loss = F.cross_entropy(m(xb).reshape(-1, 100), yb.reshape(-1))
            if step == 0:
                first = loss.item()
            opt.zero_grad(); loss.backward(); opt.step()
        gen = generate_with_cache(m.eval(), torch.tensor([[10, 20, 30]]), 20)[0].tolist()
        good = gen == (pattern * 5)[:23]
        ok += good
        bad_at = next((i for i, (a_, b_) in enumerate(zip(gen, (pattern * 5)[:23])) if a_ != b_), None)
        print(f"  {steps} steps, seed {s}: loss {first:.2f} -> {loss.item():.2f}, 23 tokens correct: {good}"
              + ("" if good else f" (first wrong token at index {bad_at}: {gen[bad_at]})"))
        if steps == 300 and s == 0:
            assert first > math.log(100) + 1
    results[steps] = ok
print(f"cached generation correct for 23 tokens: {results[300]}/5 seeds after 300 steps, {results[600]}/5 after 600")
assert results[300] >= 4 and results[600] == 5
print("the first loss (7-9) is above ln(100) = 4.6 because the tied LM head reuses the N(0,1) embedding init")
print("trained on 4-token windows, the modern model generates the cycle well past length 4 (RoPE, as in Phase 9)")

# ============================================================
header("exercises")
print("Q1 B: RoPE rotates only Q and K (sec 6 table: RoPE(Q), RoPE(K); V is not rotated)")
g8 = GroupedQueryAttention(8 * 128, 8, 2)
_, c8 = g8(torch.randn(1, 3, 1024), torch.arange(3), use_cache=True)
print("Q2 B: Hq 8, Hkv 2, D 128 -> K cache", list(c8[0].shape), "= [B, 2, T, 128]")
assert list(c8[0].shape) == [1, 2, 3, 128]
print("Q3 C: SiLU(gate) and up are multiplied elementwise, then down-projected (sec 3)")
print("Q4 B: the history K/V are not recomputed; attention still reads them (Phase 7)")

print("\nEXP10 PASS: RMSNorm, SwiGLU, GQA + RoPE block, ModernGPT, shape table and cached decode verified")
