"""Phase 9 (RoPE) / Experiment 09: Rotary Position Embedding as in the Phase 9 lesson.

Source: docs/english/phase09_rope.md (Chinese: docs/chinese/phase09_rope.md).

    sec 2    2D rotation R(theta); position m rotates by m*theta; length is preserved
    sec 3    R_m^T = R_-m, R_m^T R_n = R_(n-m): scores depend only on n - m
    sec 4    D/2 pairs with theta_i = base^(-2i/D); equals a block-diagonal rotation and complex multiplication;
             interleaved pairs (lesson) vs rotate_half (Llama/Qwen code) differ by a fixed permutation
    sec 5/6  the lesson's apply_rope(): shapes Q [2,4,8,4], K [2,2,8,4], cos/sin [1,1,8,2]; V untouched;
             precomputed cos/sin cache
    sec 7    RoPE + GQA + KV cache: rotate K before caching, positions from past_len;
             the two classic bugs (re-rotating cached K, decode positions from 0) both break it;
             a RoPE model is shift invariant and, trained on 4-token windows, generates past length 4
    sec 8    RoPE is elementwise: 6 FLOPs per pair, small next to the projections
    exercises
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


# ============================================================
# sec 6  lesson code: apply_rope
# ============================================================
def apply_rope(x, position_ids, base=10000):
    """
    x: [B, H, T, D]
    position_ids: [T]
    """
    B, H, T, D = x.shape
    # 1. Calculate inverse frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    # 2. Calculate position-dependent angles
    freqs = torch.outer(position_ids.float(), inv_freq)
    # [T, D/2]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    # 3. Split even and odd dimensions
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    # 4. Apply rotation
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    # 5. Interleave even and odd dimensions
    out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
    return out


def R(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float64)


# ============================================================
header("sec 2: 2D rotation")
x = torch.tensor([1.0, 0.0], dtype=torch.float64)
xr = R(math.pi / 2) @ x
print("R(90 deg) [1, 0] =", xr.tolist())
assert torch.allclose(xr, torch.tensor([0.0, 1.0], dtype=torch.float64), atol=1e-12)
v = torch.tensor([3.0, 4.0], dtype=torch.float64)
th = 0.3
vr = R(th) @ v
manual = torch.tensor([v[0] * math.cos(th) - v[1] * math.sin(th), v[0] * math.sin(th) + v[1] * math.cos(th)])
assert torch.allclose(vr, manual)
print(f"x0' = x0 cos - x1 sin, x1' = x0 sin + x1 cos  OK;  |v| = {v.norm():.4f} -> |R v| = {vr.norm():.4f}")
assert abs(vr.norm() - 5.0) < 1e-12
for m in range(4):
    print(f"  token {m}: angle {m}*theta = {m * th:.1f} rad -> {[round(t, 3) for t in (R(m * th) @ v).tolist()]}")

# ============================================================
header("sec 3: why RoPE encodes relative position")
torch.manual_seed(0)
q = torch.randn(2, dtype=torch.float64)
k = torch.randn(2, dtype=torch.float64)
for m, n in ((2, 7),):
    lhs = (R(m * th) @ q) @ (R(n * th) @ k)
    rhs = q @ (R((n - m) * th) @ k)
    print(f"(R_m q)^T (R_n k) = {lhs:.6f}   q^T R_(n-m) k = {rhs:.6f}")
    assert abs(lhs - rhs) < 1e-12
assert torch.allclose(R(0.7).T, R(-0.7)) and torch.allclose(R(0.7).T @ R(1.9), R(1.2))
print("R_m^T = R_-m and R_m^T R_n = R_(n-m)                                   OK")
scores = [float((R(m * th) @ q) @ (R(n * th) @ k)) for m, n in ((5, 8), (10, 13), (100, 103))]
print("score for (m, n) = (5,8), (10,13), (100,103):", [round(s_, 6) for s_ in scores])
assert max(scores) - min(scores) < 1e-9
print("all three have n - m = 3, so the score is the same")

# ============================================================
header("sec 4: high-dimensional RoPE")
D = 8
inv_freq = 1.0 / (10000 ** (torch.arange(0, D, 2).float() / D))
print("theta_i = 10000^(-2i/D) for D = 8:", inv_freq.tolist())
assert torch.allclose(inv_freq, torch.tensor([10000 ** (-2 * i / D) for i in range(D // 2)]))
print("pair 0 turns once per 6.3 positions, pair 3 once per", round(2 * math.pi / inv_freq[-1].item()), "positions")
torch.manual_seed(0)
xv = torch.randn(1, 1, 1, D)
for mpos in (0, 1, 5):
    blocks = [R(mpos * w.item()).float() for w in inv_freq]
    Rbig = torch.block_diag(*blocks)
    ref = (Rbig @ xv.view(D)).view(1, 1, 1, D)
    got = apply_rope(xv, torch.tensor([mpos]))
    assert torch.allclose(got, ref, atol=1e-6)
print("apply_rope == block-diagonal rotation of 4 independent 2D pairs (positions 0, 1, 5)")
z = torch.view_as_complex(xv.view(1, 1, 1, D // 2, 2).contiguous())
rot = torch.polar(torch.ones(D // 2), 5 * inv_freq)
cplx = torch.view_as_real(z * rot).flatten(-2)
assert torch.allclose(apply_rope(xv, torch.tensor([5])), cplx, atol=1e-6)
print("apply_rope == multiplying each pair (as a complex number) by e^(i m theta_j)")


def rotate_half_rope(x, position_ids, base=10000):
    """Llama / Qwen (HF) layout: pair dimension j with j + D/2 instead of 2j with 2j+1."""
    D_ = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, D_, 2).float() / D_))
    fr = torch.outer(position_ids.float(), inv)
    emb = torch.cat([fr, fr], -1)
    x1, x2 = x[..., : D_ // 2], x[..., D_ // 2:]
    return x * emb.cos() + torch.cat([-x2, x1], -1) * emb.sin()


perm = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])          # interleaved -> half-split layout
xs = torch.randn(1, 1, 6, D)
pos6 = torch.arange(6)
a = apply_rope(xs, pos6)[..., perm]
b = rotate_half_rope(xs[..., perm], pos6)
print(f"interleaved RoPE vs rotate_half RoPE with dims permuted: max diff {(a - b).abs().max():.1e}")
assert torch.allclose(a, b, atol=1e-6)
assert not torch.allclose(apply_rope(xs, pos6), rotate_half_rope(xs, pos6), atol=1e-3)
print("same math, different pairing: mixing the two layouts with the same weights gives wrong results")

# ============================================================
header("sec 5/6: apply_rope shapes")
B, Hq, Hkv, T = 2, 4, 2, 8
D = 4
torch.manual_seed(0)
q = torch.randn(B, Hq, T, D)
k = torch.randn(B, Hkv, T, D)
v = torch.randn(B, Hkv, T, D)
position_ids = torch.arange(T)
q_rope = apply_rope(q, position_ids)
k_rope = apply_rope(k, position_ids)
print(q_rope.shape)
print(k_rope.shape)
assert list(q_rope.shape) == [2, 4, 8, 4] and list(k_rope.shape) == [2, 2, 8, 4]
fr = torch.outer(position_ids.float(), 1.0 / (10000 ** (torch.arange(0, D, 2).float() / D)))
print("cos / sin shape:", list(fr.cos()[None, None].shape))
assert list(fr.cos()[None, None].shape) == [1, 1, 8, 2]
assert torch.equal(apply_rope(q, torch.zeros(T, dtype=torch.long)), q)
print("position 0 is the identity; V is never rotated; shapes are unchanged")
pair_norm = lambda t: t.view(*t.shape[:-1], -1, 2).norm(dim=-1)
assert torch.allclose(pair_norm(q_rope), pair_norm(q), atol=1e-5)
print("every 2D pair keeps its length (rotation only)")


class RopeCache:
    """Precompute cos / sin once for all positions up to max_len."""

    def __init__(self, head_dim, max_len, base=10000):
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        f = torch.outer(torch.arange(max_len).float(), inv)
        self.cos, self.sin = f.cos(), f.sin()

    def apply(self, x, position_ids):
        cos, sin = self.cos[position_ids][None, None], self.sin[position_ids][None, None]
        e, o = x[..., 0::2], x[..., 1::2]
        return torch.stack([e * cos - o * sin, e * sin + o * cos], -1).flatten(-2)


cache_tab = RopeCache(D, 64)
assert torch.allclose(cache_tab.apply(q, position_ids), q_rope, atol=1e-6)
assert torch.allclose(cache_tab.apply(q, torch.arange(20, 28)), apply_rope(q, torch.arange(20, 28)), atol=1e-5)
print("a precomputed cos/sin table gives the same result as recomputing")

# ============================================================
header("sec 7: RoPE inside GQA attention with a KV cache")


def repeat_kv(x, n_rep):
    B_, H_, T_, D_ = x.shape
    if n_rep == 1:
        return x
    return x.unsqueeze(2).expand(B_, H_, n_rep, T_, D_).reshape(B_, H_ * n_rep, T_, D_)


class RopeGQA(nn.Module):
    """Phase 8 GroupedQueryAttention + RoPE on Q and K."""

    def __init__(self, d_model, num_heads, num_kv_heads, bug=None):
        super().__init__()
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_dim = d_model // num_heads
        self.groups = num_heads // num_kv_heads
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.bug = bug

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        B_, T_, C = x.shape
        q = self.q_proj(x).view(B_, T_, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B_, T_, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B_, T_, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # RoPE on the NEW q and k only, at their absolute positions; V is not rotated
        q = apply_rope(q, position_ids)
        k = apply_rope(k, position_ids)
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(-2)
            if self.bug == "rerotate":                      # wrong: cached K is already rotated
                past_k = apply_rope(past_k, torch.arange(past_len))
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        present = (k, v) if use_cache else None             # the cache stores rotated K
        scores = q @ repeat_kv(k, self.groups).transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T_, k.size(-2), dtype=torch.bool), diagonal=past_len + 1)
        attn = torch.softmax(scores.masked_fill(mask, float("-inf")), -1)
        out = self.out_proj((attn @ repeat_kv(v, self.groups)).transpose(1, 2).contiguous().view(B_, T_, C))
        return (out, present) if use_cache else out


class Block(nn.Module):
    def __init__(self, d_model, n_heads, num_kv_heads, d_ff, bug=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = RopeGQA(d_model, n_heads, num_kv_heads, bug)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        if use_cache:
            a_, present = self.attention(self.ln1(x), position_ids, past_key_value, True)
        else:
            a_ = self.attention(self.ln1(x), position_ids)
        x = x + a_
        x = x + self.ffn(self.ln2(x))
        return (x, present) if use_cache else x


class RopeMiniGPT(nn.Module):
    """MiniGPT with RoPE: no position_embedding table at all."""

    def __init__(self, vocab_size=100, d_model=8, n_heads=2, num_kv_heads=1, d_ff=32, n_layers=2, max_seq_len=64,
                 bug=None):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, num_kv_heads, d_ff, bug) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len
        self.bug = bug

    def forward(self, input_ids, past_key_values=None, use_cache=False, offset=0):
        T_ = input_ids.shape[1]
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
        start = 0 if self.bug == "pos_from_zero" else past_len
        position_ids = torch.arange(start + offset, start + offset + T_)
        x = self.token_embedding(input_ids)
        presents = []
        for i, b in enumerate(self.blocks):
            if use_cache:
                x, p = b(x, position_ids, None if past_key_values is None else past_key_values[i], True)
                presents.append(p)
            else:
                x = b(x, position_ids)
        logits = self.lm_head(self.final_ln(x))
        return (logits, presents) if use_cache else logits


@torch.no_grad()
def generate_with_cache(model, ids, n):
    logits, past = model(ids, use_cache=True)
    out = ids
    for step in range(n):
        nt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nt], 1)
        if step < n - 1:
            logits, past = model(nt, past_key_values=past, use_cache=True)
    return out


torch.manual_seed(0)
model = RopeMiniGPT().eval()
n_params = sum(p.numel() for p in model.parameters())
print("RoPE MiniGPT has no position table:", not hasattr(model, "position_embedding"), f"({n_params} parameters)")
seq = torch.tensor([[10, 20, 30, 40, 50, 10, 20, 30, 40, 50]])
with torch.no_grad():
    full = model(seq)
    lg, c = model(seq[:, :4], use_cache=True)
    worst = 0.0
    for t in range(4, seq.shape[1]):
        lg, c = model(seq[:, t:t + 1], past_key_values=c, use_cache=True)
        worst = max(worst, (lg[:, -1] - full[:, t]).abs().max().item())
print(f"prefill 4 then decode 6 tokens one by one: worst diff vs full forward {worst:.1e}")
assert worst < 1e-5
k_cached = c[0][0]
with torch.no_grad():
    h = model.token_embedding(seq)
    k_raw = model.blocks[0].attention.k_proj(model.blocks[0].ln1(h)).view(1, 10, 1, 4).transpose(1, 2)
assert torch.allclose(k_cached, apply_rope(k_raw, torch.arange(10)), atol=1e-5)
print("the cache holds K already rotated at positions 0..9 (K cache", list(k_cached.shape), ")")

for bug, desc in (("rerotate", "re-rotating cached K every step"), ("pos_from_zero", "decode positions restart at 0")):
    bm = RopeMiniGPT(bug=bug).eval()
    bm.load_state_dict(model.state_dict())
    with torch.no_grad():
        lg, c = bm(seq[:, :4], use_cache=True)
        err = 0.0
        for t in range(4, seq.shape[1]):
            lg, c = bm(seq[:, t:t + 1], past_key_values=c, use_cache=True)
            err = max(err, (lg[:, -1] - full[:, t]).abs().max().item())
    print(f"  bug: {desc:<34s} -> worst diff vs full forward {err:.2f}")
    assert err > 1e-2

with torch.no_grad():
    shifted = model(seq, offset=100)
print(f"shift invariance: positions 0..9 vs 100..109 give the same logits: max diff {(shifted - full).abs().max():.1e}")
assert torch.allclose(shifted, full, atol=1e-4)
print("only relative positions enter attention, so a RoPE-only model ignores where the sequence starts")

pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200)


def train(seed, block=4, steps=300):
    torch.manual_seed(seed)
    m = RopeMiniGPT()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(steps):
        ix = torch.randint(len(data) - block - 1, (8,)).tolist()
        xb = torch.stack([data[i:i + block] for i in ix]); yb = torch.stack([data[i + 1:i + block + 1] for i in ix])
        opt.zero_grad(); F.cross_entropy(m(xb).reshape(-1, 100), yb.reshape(-1)).backward(); opt.step()
    return m.eval()


cycle = [10, 20, 30, 40, 50] * 5
ok = 0
print("trained on 4-token windows (the Phase 5 setting that broke learned position embeddings in Phase 6):")
for s in range(5):
    g = generate_with_cache(train(s), torch.tensor([[10, 20, 30]]), 20)[0].tolist()
    ok += g == cycle[:23]
    print(f"  seed {s}: {g[:12]} ... correct for all 23 tokens: {g == cycle[:23]}")
assert ok == 5

# ============================================================
header("sec 8: RoPE is an elementwise op")
d_model, Hq_, Hkv_, Dh, Tn = 4096, 32, 8, 128, 1
rope_flops = 6 * (Hq_ + Hkv_) * (Dh // 2) * Tn
proj_flops = 2 * Tn * d_model * (Hq_ + 2 * Hkv_) * Dh
print(f"per token, d_model 4096, Hq 32, Hkv 8, D 128: RoPE {rope_flops:,} FLOPs (4 mul + 2 add per pair)"
      f" vs Q/K/V projections {proj_flops:,} FLOPs ({proj_flops / rope_flops:.0f}x)")
assert rope_flops == 6 * 40 * 64
print("so RoPE is memory-bound elementwise work, a natural candidate for fusion into the projection or attention kernel")

# ============================================================
header("exercises")
print("Q1 B: RoPE rotates Q and K according to the token position (sec 2, sec 6)")
print("Q2 C: R_m^T R_n = R_(n-m), so the score depends on n - m (sec 3)")
print("Q3 B: keep cached K unchanged and rotate only the new token's K (sec 7: re-rotating breaks the output)")

print("\nEXP09 PASS: rotation math, relative-position property, apply_rope, RoPE + GQA + KV cache verified")
