"""Phase 8 (GQA) / Experiment 08: Grouped Query Attention as in the Phase 8 lesson.

Source: docs/english/phase08_gqa.md (Chinese: docs/chinese/phase08_gqa.md).

    sec 1/2  MHA / GQA / MQA head mapping g(i) = floor(i / G)
    sec 3/7  shapes: Q [1,2,4,4], K/V [1,1,4,4]; projections [1,4,8] / [1,4,4]; cache [1,1,4,4] -> [1,1,5,4]
    sec 4    KV-cache memory is proportional to Hkv (the lesson's table is off by 2x, see notes)
    sec 5    repeat_kv(); the lesson's GroupedQueryAttention; equals SDPA enable_gqa and a per-head loop;
             Hkv == Hq reproduces Phase 7 MHA exactly
    sec 6    GQA MiniGPT; MHA weights do not load (shape mismatch); a mean-pool conversion does
    sec 8    direct GQA (no K/V copy) == repeat_kv; bytes moved; CPU decode timing
    sec 9    full forward == prefill + cached decode; training and cached generation with GQA and MQA
    sec 10   the three exercises
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


# ============================================================
# sec 5.1  lesson code: repeat_kv
# ============================================================
def repeat_kv(x, n_rep):
    # x: [B, Hkv, T, D]
    B, Hkv, T, D = x.shape
    if n_rep == 1:
        return x
    x = x.unsqueeze(2)
    # [B, Hkv, 1, T, D]
    x = x.expand(B, Hkv, n_rep, T, D)
    # [B, Hq, T, D]
    return x.reshape(B, Hkv * n_rep, T, D)


# ============================================================
# sec 5.2  lesson code: GroupedQueryAttention (MHA / GQA / MQA, KV cache)
# ============================================================
class GroupedQueryAttention(nn.Module):

    def __init__(self, d_model, num_heads, num_kv_heads):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_kv_groups = num_heads // num_kv_heads
        # Q has Hq heads
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim)
        # K/V have Hkv heads
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.trace = None                                   # test hook

    def forward(self, x, past_key_value=None, use_cache=False):
        B, T, C = x.shape
        # 1. Q/K/V projection
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 2. Split query heads
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # 3. Split KV heads
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # 4. Append past KV cache
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(-2)
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        # Keep compact KV cache
        present = (k, v) if use_cache else None
        # 5. Expand KV heads for the educational implementation
        k_attn = repeat_kv(k, self.num_kv_groups)
        v_attn = repeat_kv(v, self.num_kv_groups)
        # 6. Attention scores
        scores = q @ k_attn.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        # 7. Causal mask
        key_len = k.size(-2)
        mask = torch.triu(torch.ones(T, key_len, device=x.device, dtype=torch.bool), diagonal=past_len + 1)
        scores = scores.masked_fill(mask, float("-inf"))
        # 8. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 9. Attention x V
        out = attn_weights @ v_attn
        if self.trace is not None:
            self.trace.update(q=q.shape, k=k.shape, v=v.shape, k_attn=k_attn.shape, scores=scores.shape, out=out.shape)
        # 10. Merge heads
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)
        # 11. Output projection
        out = self.out_proj(out)
        if use_cache:
            return out, present
        return out


class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))


# sec 6  lesson code
class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, num_kv_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = GroupedQueryAttention(d_model, n_heads, num_kv_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x, past_key_value=None, use_cache=False):
        if use_cache:
            attn_out, present = self.attention(self.ln1(x), past_key_value=past_key_value, use_cache=True)
        else:
            attn_out = self.attention(self.ln1(x))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        if use_cache:
            return x, present
        return x


class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, num_kv_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, num_kv_heads, d_ff) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        B, T = input_ids.shape
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
        assert past_len + T <= self.max_seq_len
        token_emb = self.token_embedding(input_ids)
        position_ids = torch.arange(past_len, past_len + T, device=input_ids.device)
        x = token_emb + self.position_embedding(position_ids)
        presents = []
        for i, block in enumerate(self.blocks):
            layer_past = None if past_key_values is None else past_key_values[i]
            if use_cache:
                x, present = block(x, past_key_value=layer_past, use_cache=True)
                presents.append(present)
            else:
                x = block(x)
        logits = self.lm_head(self.final_ln(x))
        if use_cache:
            return logits, presents
        return logits


# Phase 7 cached generation (unchanged)
@torch.no_grad()
def generate_with_cache(model, input_ids, max_new_tokens, temperature=1.0, do_sample=False):
    model.eval()
    assert input_ids.size(1) + max_new_tokens <= model.max_seq_len
    logits, past = model(input_ids, use_cache=True)
    generated = input_ids
    for step in range(max_new_tokens):
        nl = logits[:, -1, :] / temperature
        nt = torch.multinomial(torch.softmax(nl, -1), 1) if do_sample else nl.argmax(-1, keepdim=True)
        generated = torch.cat([generated, nt], 1)
        if step < max_new_tokens - 1:
            logits, past = model(nt, past_key_values=past, use_cache=True)
    return generated


# Phase 7 MHA (for the Hkv == Hq equivalence check)
class Phase7MHA(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.q_proj, self.k_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.v_proj, self.out_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape
        sp = lambda t: t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = sp(self.q_proj(x)), sp(self.k_proj(x)), sp(self.v_proj(x))
        s = (q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)).masked_fill(
            torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        return self.out_proj((torch.softmax(s, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


# ============================================================
header("sec 1/2: head mapping for MHA, GQA and MQA (Hq = 8)")
for name, hkv in (("MHA", 8), ("GQA", 2), ("MQA", 1)):
    G = 8 // hkv
    mapping = [i // G for i in range(8)]
    print(f"  {name}: Hkv = {hkv}, G = Hq/Hkv = {G}, query head -> KV head: {mapping}")
assert [i // 4 for i in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]
assert (0 // 4, 3 // 4, 4 // 4, 7 // 4) == (0, 0, 1, 1)
print("g(0) = g(3) = 0, g(4) = g(7) = 1: Q0..Q3 use KV0, Q4..Q7 use KV1")

# ============================================================
header("sec 5.1: repeat_kv")
torch.manual_seed(0)
K = torch.randn(1, 2, 4, 4)
Kr = repeat_kv(K, 4)
print("input", list(K.shape), "-> n_rep 4 ->", list(Kr.shape))
assert list(Kr.shape) == [1, 8, 4, 4]
order = [next(j for j in range(2) if torch.equal(Kr[0, h], K[0, j])) for h in range(8)]
print("which KV head each of the 8 output heads holds:", order)
assert order == [0, 0, 0, 0, 1, 1, 1, 1]
assert torch.equal(Kr, K.repeat_interleave(4, dim=1))
ex = K.unsqueeze(2).expand(1, 2, 4, 4, 4)
print(f"expand() is a view: shares storage {ex.data_ptr() == K.data_ptr()}, stride on the new dim {ex.stride(2)}")
assert ex.data_ptr() == K.data_ptr() and ex.stride(2) == 0
print(f"reshape() after expand copies: new storage {Kr.data_ptr() != K.data_ptr()},"
      f" {Kr.numel()} elements vs {K.numel()} in the compact K")
assert Kr.data_ptr() != K.data_ptr()
assert repeat_kv(K, 1) is K

# ============================================================
header("sec 3/7: shapes for d_model 8, Hq 2, Hkv 1, D 4")
torch.manual_seed(0)
x = torch.randn(1, 4, 8)
attn = GroupedQueryAttention(d_model=8, num_heads=2, num_kv_heads=1)
q, k, v = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
print("Q projection:", list(q.shape), " K projection:", list(k.shape), " V projection:", list(v.shape))
assert [list(t.shape) for t in (q, k, v)] == [[1, 4, 8], [1, 4, 4], [1, 4, 4]]
print("weights: q_proj", list(attn.q_proj.weight.shape), " k_proj", list(attn.k_proj.weight.shape),
      " v_proj", list(attn.v_proj.weight.shape))
assert list(attn.k_proj.weight.shape) == [4, 8]
attn.trace = {}
out = attn(x)
t = attn.trace
print("Q", list(t["q"]), " K", list(t["k"]), " V", list(t["v"]), " K for attention", list(t["k_attn"]),
      " scores", list(t["scores"]), " per-head out", list(t["out"]), " merged out", list(out.shape))
assert (list(t["q"]), list(t["k"]), list(t["scores"]), list(t["out"]), list(out.shape)) == \
    ([1, 2, 4, 4], [1, 1, 4, 4], [1, 2, 4, 4], [1, 2, 4, 4], [1, 4, 8])
attn.trace = None
out_p, cache = attn(x, use_cache=True)
print("K cache:", list(cache[0].shape), " V cache:", list(cache[1].shape))
assert list(cache[0].shape) == [1, 1, 4, 4] and list(cache[1].shape) == [1, 1, 4, 4]
new_token = torch.randn(1, 1, 8)
out_d, cache = attn(new_token, past_key_value=cache, use_cache=True)
print("after decoding 1 token -> K cache:", list(cache[0].shape), " V cache:", list(cache[1].shape))
assert list(cache[0].shape) == [1, 1, 5, 4]
print("attention uses 2 query heads, the cache stores only 1 KV head")

g8 = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=2)
g8.trace = {}
_, c8 = g8(torch.randn(1, 5, 64), use_cache=True)
print(f"Hq 8, Hkv 2: K cache {list(c8[0].shape)}, K for attention {list(g8.trace['k_attn'])}")
assert c8[0].shape[1] == 2 and g8.trace["k_attn"][1] == 8

# ============================================================
header("sec 5.2: correctness of GroupedQueryAttention")
torch.manual_seed(0)
g = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=2)
xx = torch.randn(2, 7, 64)
y = g(xx)
qh = g.q_proj(xx).view(2, 7, 8, 8).transpose(1, 2)
kh = g.k_proj(xx).view(2, 7, 2, 8).transpose(1, 2)
vh = g.v_proj(xx).view(2, 7, 2, 8).transpose(1, 2)
ref_sdpa = g.out_proj(F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True)
                      .transpose(1, 2).reshape(2, 7, 64))
heads = []
for i in range(8):
    gi = i // 4                                         # g(i) = floor(i / G)
    s = (qh[:, i] @ kh[:, gi].transpose(-2, -1) / math.sqrt(8)).masked_fill(
        torch.triu(torch.ones(7, 7, dtype=torch.bool), 1), float("-inf"))
    heads.append(torch.softmax(s, -1) @ vh[:, gi])
ref_loop = g.out_proj(torch.stack(heads, 1).transpose(1, 2).reshape(2, 7, 64))
print(f"vs SDPA(enable_gqa=True): {(y - ref_sdpa).abs().max():.1e}   vs per-head loop with g(i): {(y - ref_loop).abs().max():.1e}")
assert torch.allclose(y, ref_sdpa, atol=1e-5) and torch.allclose(y, ref_loop, atol=1e-5)

mha = Phase7MHA(64, 8)
g_mha = GroupedQueryAttention(64, 8, 8)
g_mha.load_state_dict(mha.state_dict())
print(f"Hkv = Hq = 8 loaded with Phase 7 MHA weights: max diff {(g_mha(xx) - mha(xx)).abs().max():.1e}")
assert torch.equal(g_mha(xx), mha(xx))
mqa = GroupedQueryAttention(64, 8, 1)
_, cm = mqa(xx, use_cache=True)
print("MQA (Hkv = 1): K cache", list(cm[0].shape))
assert cm[0].shape[1] == 1

for hkv in (8, 2, 1):
    n = sum(p.numel() for p in GroupedQueryAttention(64, 8, hkv).parameters())
    print(f"  attention params, d_model 64, Hq 8, Hkv {hkv}: {n}")
assert sum(p.numel() for p in GroupedQueryAttention(64, 8, 2).parameters()) == 2 * (64 * 64 + 64) + 2 * (64 * 16 + 16)

# ============================================================
header("sec 4: KV-cache memory is proportional to Hkv")
L, B_, T_, D, S = 32, 1, 8192, 128, 2
print(f"  {'arch':<5s} {'Hkv':>4s} {'2*L*B*T*Hkv*D*S':>16s}   lesson's table")
lesson = {8: 512, 2: 128, 1: 64}
for name, hkv in (("MHA", 8), ("GQA", 2), ("MQA", 1)):
    mib = 2 * L * B_ * T_ * hkv * D * S / 2**20
    print(f"  {name:<5s} {hkv:>4d} {mib:>12.0f} MiB   {lesson[hkv]} MiB")
    assert mib == 2 * lesson[hkv]
print("GQA / MHA = Hkv / Hq =", 2 / 8, "-> 75% less (the ratio in the lesson is right)")
print("note: the formula gives 1024 / 256 / 128 MiB; the lesson's 512 / 128 / 64 MiB drop the factor 2 for K and V")
print("      (Phase 7 computed 1 GiB for exactly this MHA configuration)")
with torch.no_grad():
    for hkv in (8, 2, 1):
        _, c = GroupedQueryAttention(64, 8, hkv)(torch.randn(1, 10, 64), use_cache=True)
        nb = c[0].nbytes + c[1].nbytes
        assert nb == 2 * 1 * 10 * hkv * 8 * 4
        print(f"  measured, one layer, 10 tokens, fp32, Hkv {hkv}: {nb} bytes")

# ============================================================
header("sec 6: GQA MiniGPT and loading MHA weights")
cfg = dict(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16)
mha_model = MiniGPT(**cfg, num_kv_heads=2)
gqa_model = MiniGPT(**cfg, num_kv_heads=1)
try:
    gqa_model.load_state_dict(mha_model.state_dict())
    raise SystemExit("expected a size mismatch")
except RuntimeError as e:
    lines = [l.strip() for l in str(e).split("\n") if "k_proj.weight" in l][:1]
    print("loading an MHA state_dict into the GQA model fails:", lines[0][:95])
sd = mha_model.state_dict()
conv = {}
for key, val in sd.items():
    if key.endswith(("k_proj.weight", "v_proj.weight", "k_proj.bias", "v_proj.bias")):
        conv[key] = val.view(1, 2, 4, *val.shape[1:]).mean(1).reshape(4, *val.shape[1:])   # mean-pool 2 KV heads
    else:
        conv[key] = val
gqa_model.load_state_dict(conv)
print("mean-pooling the 2 KV heads into 1 gives a loadable GQA checkpoint (outputs change; it needs uptraining)")

# ============================================================
header("sec 9: full forward vs cached decode, training and generation")
pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200)


def train(hkv, seed=0, steps=300, block=16):
    torch.manual_seed(seed)
    m = MiniGPT(**cfg, num_kv_heads=hkv)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(steps):
        ix = torch.randint(len(data) - block - 1, (8,)).tolist()
        xb = torch.stack([data[i:i + block] for i in ix]); yb = torch.stack([data[i + 1:i + block + 1] for i in ix])
        opt.zero_grad(); F.cross_entropy(m(xb).reshape(-1, 100), yb.reshape(-1)).backward(); opt.step()
    return m.eval()


model = train(1)
input_ids = torch.tensor([[10, 20, 30, 40]])
with torch.no_grad():
    full_logits = model(input_ids)
    prefill_logits, cache = model(input_ids[:, :3], use_cache=True)
    decode_logits, cache = model(input_ids[:, 3:4], past_key_values=cache, use_cache=True)
    diff = (full_logits[:, 3, :] - decode_logits[:, -1, :]).abs().max()
print("Max difference:", diff.item())
assert diff < 1e-5
print("per-layer cache of the GQA MiniGPT:", [list(c[0].shape) for c in cache])
assert all(c[0].shape[1] == 1 for c in cache)
seq = torch.tensor([[10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20]])
with torch.no_grad():
    full = model(seq)
    lg, c = model(seq[:, :2], use_cache=True)
    worst = 0.0
    for tt in range(2, seq.shape[1]):
        lg, c = model(seq[:, tt:tt + 1], past_key_values=c, use_cache=True)
        worst = max(worst, (lg[:, -1] - full[:, tt]).abs().max().item())
print(f"prefill 2 then decode 10 tokens: worst diff vs full forward {worst:.1e}")
assert worst < 1e-5

for name, hkv in (("MHA", 2), ("GQA/MQA", 1)):
    ok = 0
    for s in range(3):
        g_ = generate_with_cache(train(hkv, seed=s), torch.tensor([[10, 20, 30]]), 10)[0].tolist()
        ok += g_ == [10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30]
    print(f"  {name} (Hq 2, Hkv {hkv}): 3 seeds, cached generation follows the cycle in {ok}/3")
    assert ok == 3

# ============================================================
header("sec 8: direct GQA kernel idea (no K/V copy)")


def gqa_direct(q, k, v):
    """Decode (no mask). q [B,Hq,T,D], k/v [B,Hkv,S,D]: fold the G query heads of each KV head into the
    row dimension, so every KV head is one GEMM over its group and K/V are never copied."""
    B, Hq, T, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    qf = q.reshape(B, Hkv, G * T, D)                  # query head i -> kv head i // G
    p = torch.softmax(qf @ k.transpose(-2, -1) / math.sqrt(D), -1)
    return (p @ v).reshape(B, Hq, T, D)


def gqa_broadcast(q, k, v):
    """Same math via a broadcast batched matmul over a group axis (looks copy-free, but is slow in PyTorch)."""
    B, Hq, T, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    s = q.view(B, Hkv, G, T, D) @ k.unsqueeze(2).transpose(-2, -1) / math.sqrt(D)
    return (torch.softmax(s, -1) @ v.unsqueeze(2)).view(B, Hq, T, D)


torch.manual_seed(0)
Bq, Hq, Hkv, Dh, Tk = 1, 32, 8, 128, 8192
qd = torch.randn(Bq, Hq, 1, Dh)
kc = torch.randn(Bq, Hkv, Tk, Dh)
vc = torch.randn(Bq, Hkv, Tk, Dh)


def gqa_repeat(q, k, v):
    G = q.shape[1] // k.shape[1]
    ka, va = repeat_kv(k, G), repeat_kv(v, G)
    return torch.softmax(q @ ka.transpose(-2, -1) / math.sqrt(q.shape[-1]), -1) @ va


a_, b_, c_ = gqa_direct(qd, kc, vc), gqa_repeat(qd, kc, vc), gqa_broadcast(qd, kc, vc)
print(f"decode, Hq 32, Hkv 8, D 128, 8192 cached tokens: direct == repeat_kv == broadcast:"
      f" {torch.allclose(a_, b_, atol=1e-5) and torch.allclose(c_, b_, atol=1e-5)}")
assert torch.allclose(a_, b_, atol=1e-5) and torch.allclose(c_, b_, atol=1e-5)
compact = kc.nbytes + vc.nbytes
materialised = repeat_kv(kc, 4).nbytes + repeat_kv(vc, 4).nbytes
print(f"K/V bytes: compact cache {compact / 2**20:.0f} MiB, repeat_kv materialises an extra {materialised / 2**20:.0f} MiB per layer")
assert materialised == 4 * compact
torch.set_num_threads(8)
tm = {}
for name, f in (("direct (fold G into rows)", gqa_direct), ("repeat_kv", gqa_repeat), ("broadcast matmul", gqa_broadcast)):
    for _ in range(3):
        f(qd, kc, vc)
    t0 = time.perf_counter()
    for _ in range(20):
        f(qd, kc, vc)
    tm[name] = (time.perf_counter() - t0) / 20 * 1e3
print("CPU, 8 threads, one decode attention:")
for name, ms in tm.items():
    print(f"  {name:<26s} {ms:7.2f} ms")
assert tm["direct (fold G into rows)"] * 5 < tm["repeat_kv"]
print("folding each group's query heads into one GEMM reads every KV head once and avoids the 4x copy;")
print("the broadcast form has the same math but PyTorch's broadcast bmm is slow, so 'no copy' alone is not enough")

# ============================================================
header("sec 10: exercises")
print("Q1 B: G = Hq / Hkv = 8 / 2 = 4 query heads per KV head (sec 1/2 mapping)")
print("Q2 B: the K cache keeps Hkv heads (sec 3/7: [1,1,5,4] for Hq 2, Hkv 1; [1,2,5,8] for Hq 8, Hkv 2)")
print("Q3 B: a direct GQA kernel lets several query heads reuse one copy of K/V (sec 8: no 4x copy, much faster)")

print("\nEXP08 PASS: repeat_kv, GroupedQueryAttention (MHA/GQA/MQA), compact KV cache, cached decode and direct GQA verified")
