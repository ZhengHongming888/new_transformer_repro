"""Phase 6 (Autoregressive Inference) / Experiment 06: generate() as in the Phase 6 lesson.

Source: docs/english/phase06_autoregressive_inference.md (Chinese: docs/chinese/phase06_autoregressive_inference.md).

    sec 1   autoregressive loop [10,20,30] -> 40 -> 50 -> 10
    sec 2   logits[:, -1, :]; softmax([2,1,0.1]); argmax; multinomial frequencies; temperature
    sec 3   shapes [1,3] -> [1,3,100] -> [1,100] -> [1,1] -> cat -> [1,4]
    sec 4   the lesson's generate(): no_grad, context-window truncation, one token per step
    sec 5   run test on the Phase 5 model: [10,20,30] + 5 tokens
            finding: Phase 5 trains with block_size = 4, so position rows >= 4 are never
            trained and generation breaks after length 5; two fixes are verified
    sec 6   prefill vs decode, KV cache: cached decoding == full recompute, K/V work saved,
            per-layer caches, the GQA shape example, why decode is memory-bound
    sec 7   the three exercises
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


# ============================================================
# Phase 2-5 modules (identical to exp05) + the lesson's generate()
# ============================================================
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def split(self, t):
        B, T, C = t.shape
        return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.split(self.q_proj(x)), self.split(self.k_proj(x)), self.split(self.v_proj(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        attn = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        return self.out_proj((attn @ v).transpose(1, 2).contiguous().view(B, T, C))


class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids):
        B, T = input_ids.shape
        assert T <= self.max_seq_len
        x = self.token_embedding(input_ids) + self.position_embedding(torch.arange(T, device=input_ids.device))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_ln(x))

    # ---------------- sec 4: lesson code ----------------
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, temperature=1.0, do_sample=False):
        for _ in range(max_new_tokens):
            # Keep sequence within model context length
            input_cond = input_ids[:, -self.max_seq_len:]
            # Forward
            logits = self(input_cond)
            # Get last token logits
            logits = logits[:, -1, :]
            # Temperature
            logits = logits / temperature
            # Probability
            probs = torch.softmax(logits, dim=-1)
            # Select next token
            if do_sample:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            # Append next token
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids


cfg = dict(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16)
pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200, dtype=torch.long)
CYCLE = {10: 20, 20: 30, 30: 40, 40: 50, 50: 10}


def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


def train(seed, block_size=4, num_steps=300):
    """Phase 5 training loop (block_size = 4 is the Phase 5 setting)."""
    torch.manual_seed(seed)
    model = MiniGPT(**cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(num_steps):
        x, y = get_batch(data, 8, block_size)
        opt.zero_grad()
        logits = model(x)
        B, T, V = logits.shape
        F.cross_entropy(logits.reshape(B * T, V), y.reshape(B * T)).backward()
        opt.step()
    return model.eval()


def follows_cycle(seq):
    return all(CYCLE[a] == b for a, b in zip(seq, seq[1:]))


IDEAL = [10, 20, 30, 40, 50, 10, 20, 30]
prompt = torch.tensor([[10, 20, 30]])

# ============================================================
header("sec 5: run test on the Phase 5 model (block_size 4, 300 steps)")
model = train(0)
generated = model.generate(prompt, max_new_tokens=5, temperature=1.0, do_sample=False)
print("generated:", generated.tolist(), "  lesson's ideal:", [IDEAL])
assert generated[0, :5].tolist() == [10, 20, 30, 40, 50]
results = []
for s in range(3):
    g = train(s).generate(prompt, 5)[0].tolist()
    results.append(g)
    print(f"  seed {s}: {g}   {'OK' if g == IDEAL else 'wrong after length 5'}")
assert any(g != IDEAL for g in results)
assert all(g[:5] == [10, 20, 30, 40, 50] for g in results)

pos_rows_trained = []
m_probe = MiniGPT(**cfg)
x, y = get_batch(data, 8, 4)
F.cross_entropy(m_probe(x).reshape(-1, 100), y.reshape(-1)).backward()
pos_rows_trained = (m_probe.position_embedding.weight.grad.abs().sum(-1) > 0).nonzero().flatten().tolist()
print("position-embedding rows that receive gradient when training with block_size 4:", pos_rows_trained)
assert pos_rows_trained == [0, 1, 2, 3]
print("why: Phase 5 trains on length-4 windows, so position rows 4..15 stay at their random init.")
print("     the token at index 5 is predicted from position 4 -> the first untrained row -> breaks")

print("\nfix A: keep the context window at the trained length (input_ids[:, -4:])")


@torch.no_grad()
def generate_window(m, ids, n, window):
    for _ in range(n):
        nt = m(ids[:, -window:])[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nt], 1)
    return ids


for s in range(3):
    g = generate_window(train(s), prompt, 20, window=4)[0].tolist()
    print(f"  seed {s}: {g[:10]} ...  follows the cycle for all 23 tokens: {follows_cycle(g)}")
    assert g[:8] == IDEAL and follows_cycle(g)

print("fix B: train with block_size = max_seq_len = 16 so every position row is learned")
models16 = [train(s, block_size=16) for s in range(3)]
for s, m in enumerate(models16):
    g = m.generate(prompt, 5)[0].tolist()
    print(f"  seed {s}: {g}   {'OK' if g == IDEAL else 'wrong'}")
    assert g == IDEAL
model = models16[0]

# ============================================================
header("sec 1: the autoregressive loop, step by step")
ids = prompt.clone()
for _ in range(3):
    nxt = model(ids)[:, -1].argmax(-1).item()
    print(f"  {str(ids[0].tolist()):<22s} -> predict {nxt}")
    ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
assert ids[0].tolist() == [10, 20, 30, 40, 50, 10]

# ============================================================
header("sec 2: logits -> softmax -> argmax / sampling / temperature")
with torch.no_grad():
    full = model(prompt)
print("logits:", list(full.shape), " -> logits[:, -1, :]:", list(full[:, -1, :].shape))
assert list(full.shape) == [1, 3, 100] and list(full[:, -1, :].shape) == [1, 100]
with torch.no_grad():
    shorter = model(prompt[:, :2])
print("the last-position logits depend on the whole prompt; earlier positions ignore later tokens:")
print(f"  position 0/1 logits unchanged when token 30 is added: {torch.allclose(shorter, full[:, :2], atol=1e-6)}")
assert torch.allclose(shorter, full[:, :2], atol=1e-6)

z = torch.tensor([2.0, 1.0, 0.1])
p = torch.softmax(z, -1)
print("softmax([2,1,0.1]) =", p)
assert torch.allclose(p, torch.tensor([0.659, 0.242, 0.099]), atol=1e-3)
assert torch.argmax(p).item() == 0
torch.manual_seed(0)
draws = torch.multinomial(p, num_samples=200000, replacement=True)
freq = torch.bincount(draws, minlength=3).float() / draws.numel()
print("multinomial, 200k draws, frequencies:", freq)
assert torch.allclose(freq, p, atol=0.005)
print("sampling follows the probabilities; argmax always returns token 0")


def entropy(q):
    return -(q * q.clamp_min(1e-12).log()).sum().item()


print(f"{'tau':>5s}  {'probs':<28s} entropy  argmax")
prev = None
for tau in (0.1, 0.5, 0.7, 1.0, 2.0, 10.0):
    pt = torch.softmax(z / tau, -1)
    print(f"{tau:>5}  {str([round(v, 3) for v in pt.tolist()]):<28s} {entropy(pt):.3f}    {pt.argmax().item()}")
    assert pt.argmax().item() == 0
    if prev is not None:
        assert entropy(pt) > prev
    prev = entropy(pt)
assert torch.softmax(z / 0.1, -1)[0] > 0.99
assert torch.allclose(torch.softmax(z / 10.0, -1), torch.full((3,), 1 / 3), atol=0.05)
print("tau < 1 sharper, tau > 1 flatter; argmax never changes")

before = {k: v.clone() for k, v in model.state_dict().items()}
model.generate(prompt, 5, temperature=0.3, do_sample=True)
assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
g_t = [model.generate(prompt, 5, temperature=t)[0].tolist() for t in (0.3, 1.0, 3.0)]
assert g_t[0] == g_t[1] == g_t[2]
print("temperature leaves the parameters untouched, and with do_sample=False it has no effect")

torch.manual_seed(0)
low = [model.generate(prompt, 5, temperature=0.5, do_sample=True)[0].tolist() for _ in range(50)]
torch.manual_seed(0)
high = [model.generate(prompt, 5, temperature=5.0, do_sample=True)[0].tolist() for _ in range(50)]
n_low, n_high = len({tuple(g) for g in low}), len({tuple(g) for g in high})
print(f"50 sampled generations: distinct sequences at tau 0.5 = {n_low}, at tau 5.0 = {n_high}")
assert n_high > n_low

# ============================================================
header("sec 3: shapes during one generation step")
shapes = {}
x = prompt
logits = model(x)
last = logits[:, -1, :]
nt = torch.argmax(torch.softmax(last, -1), dim=-1, keepdim=True)
x2 = torch.cat([x, nt], dim=1)
for name, t, want in (("input_ids", x, [1, 3]), ("logits", logits, [1, 3, 100]), ("logits[:, -1, :]", last, [1, 100]),
                      ("next_token", nt, [1, 1]), ("after cat", x2, [1, 4]), ("next logits", model(x2), [1, 4, 100])):
    print(f"  {name:<17s} {list(t.shape)}")
    assert list(t.shape) == want
print("T -> T + 1 per step")

# ============================================================
header("sec 4: properties of generate()")
out = model.generate(prompt, 5)
print("output requires_grad:", out.requires_grad, "  (no_grad: no graph is built)")
assert not out.requires_grad
with torch.no_grad():
    assert model(prompt).grad_fn is None
long = model.generate(prompt, 30)
print(f"prompt 3 + 30 new tokens = length {long.shape[1]} > max_seq_len 16 -> the window slides, no error")
assert long.shape[1] == 33 and follows_cycle(long[0].tolist())
print("first 20 tokens:", long[0, :20].tolist())

calls = []
h = model.register_forward_pre_hook(lambda m, a: calls.append(a[0].shape[1]))
model.generate(prompt, 18)
h.remove()
print("sequence length fed to the model at each step:", calls)
assert calls == [min(L, 16) for L in range(3, 21)]

# ============================================================
header("sec 6: prefill / decode with a KV cache")


@torch.no_grad()
def forward_cached(m, ids, caches, start_pos):
    """Run new tokens `ids` [B, T_new] through the model, appending K/V to per-layer caches."""
    B, Tn = ids.shape
    pos = torch.arange(start_pos, start_pos + Tn)
    x = m.token_embedding(ids) + m.position_embedding(pos)
    for li, blk in enumerate(m.blocks):
        a = blk.attention
        h_ = blk.ln1(x)
        q, k, v = a.split(a.q_proj(h_)), a.split(a.k_proj(h_)), a.split(a.v_proj(h_))
        if caches[li] is not None:
            k = torch.cat([caches[li][0], k], dim=2)
            v = torch.cat([caches[li][1], v], dim=2)
        caches[li] = (k, v)
        Tk = k.shape[2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(a.head_dim)
        # query i (absolute position start_pos + i) may see keys 0 .. start_pos + i
        mask = torch.arange(Tk)[None, :] > (start_pos + torch.arange(Tn))[:, None]
        att = torch.softmax(scores.masked_fill(mask, float("-inf")), -1)
        x = x + a.out_proj((att @ v).transpose(1, 2).contiguous().view(B, Tn, -1))
        x = x + blk.ffn(blk.ln2(x))
    return m.lm_head(m.final_ln(x))


caches = [None] * len(model.blocks)
prefill_logits = forward_cached(model, prompt, caches, 0)
print("prefill: input", list(prompt.shape), "-> logits", list(prefill_logits.shape))
for li, (k, v) in enumerate(caches):
    print(f"  layer {li} cache K {list(k.shape)}  V {list(v.shape)}")
assert torch.allclose(prefill_logits, model(prompt), atol=1e-5)
assert len(caches) == len(model.blocks) and not torch.equal(caches[0][0], caches[1][0])
print("one cache per layer, and the layers hold different K/V")

seq = prompt.clone()
nxt = prefill_logits[:, -1:].argmax(-1)
max_diff = 0.0
decode_q_shapes = []
for step in range(5):
    seq = torch.cat([seq, nxt], 1)
    step_logits = forward_cached(model, nxt, caches, seq.shape[1] - 1)
    decode_q_shapes.append(list(step_logits.shape))
    ref = model(seq)[:, -1:]
    max_diff = max(max_diff, (step_logits - ref).abs().max().item())
    nxt = step_logits[:, -1:].argmax(-1)
print("decode step logits shapes:", decode_q_shapes[:2], "...  cache K after 5 steps:", list(caches[0][0].shape))
print(f"max |cached decode - full recompute| over 5 steps: {max_diff:.1e}")
assert max_diff < 1e-5 and list(caches[0][0].shape) == [1, 2, 8, 4]
cached_seq = torch.cat([seq, nxt], 1)[0, :8].tolist()
assert cached_seq == model.generate(prompt, 5)[0].tolist()
print("cached greedy decoding produces the same sequence as generate():", cached_seq)

T0, N = 3, 5
recompute = sum(range(T0, T0 + N))          # forwards on lengths 3,4,5,6,7
cached = T0 + (N - 1)                       # prefill 3 tokens, then 1 token per decode step
print(f"tokens through K/V projections per layer for {N} new tokens:"
      f" without cache {recompute}, with cache {cached}")
assert (recompute, cached) == (25, 7)

print("\nGQA shape example: B=1, T=4, Hq=8, Hkv=2, D=64")
torch.manual_seed(0)
Q = torch.randn(1, 8, 4, 64); K = torch.randn(1, 2, 4, 64); V = torch.randn(1, 2, 4, 64)
q_new = torch.randn(1, 8, 1, 64); k_new = torch.randn(1, 2, 1, 64); v_new = torch.randn(1, 2, 1, 64)
Kc, Vc = torch.cat([K, k_new], 2), torch.cat([V, v_new], 2)
for n, t in (("prefill Q", Q), ("prefill K/V", K), ("decode Q_new", q_new), ("decode K_new/V_new", k_new), ("K_cache/V_cache", Kc)):
    print(f"  {n:<19s} {list(t.shape)}")
assert list(Kc.shape) == [1, 2, 5, 64]
o_rep = F.scaled_dot_product_attention(q_new, Kc.repeat_interleave(4, 1), Vc.repeat_interleave(4, 1))
o_gqa = F.scaled_dot_product_attention(q_new, Kc, Vc, enable_gqa=True)
print("decode output", list(o_gqa.shape), "; enable_gqa == repeating each KV head for 4 query heads:",
      torch.allclose(o_rep, o_gqa, atol=1e-6))
assert list(o_gqa.shape) == [1, 8, 1, 64] and torch.allclose(o_rep, o_gqa, atol=1e-6)
print(f"KV cache size per token per layer: MHA (8 KV heads) {2 * 8 * 64} values, GQA (2 KV heads) {2 * 2 * 64}"
      f" -> {8 // 2}x smaller")

print("\nwhy decode is memory-bound: a Linear layer [T, C] x [C, C] in bf16")
C_ = 4096
print(f"  {'T (query len)':>14s} {'FLOPs':>14s} {'bytes moved':>13s} {'FLOPs/byte':>11s}")
for t in (1, 8, 128, 2048):
    flops = 2 * t * C_ * C_
    byts = 2 * (C_ * C_ + 2 * t * C_)       # weight + input + output, 2 bytes each
    print(f"  {t:>14d} {flops:>14,d} {byts:>13,d} {flops / byts:>11.1f}")
assert 2 * 1 * C_ * C_ / (2 * (C_ * C_ + 2 * C_)) < 1.1
print("  decode (T=1) does ~1 FLOP per byte of weights read: limited by memory bandwidth;")
print("  prefill (large T) reuses each weight T times: limited by compute")

# ============================================================
header("sec 7: exercises")
print("Q1 A: the last position predicts the next token (it has seen the whole context;")
print("      earlier positions' logits exist but predict tokens inside the prompt)")
print("Q2 B: tau 1.0 -> 0.5 makes the distribution sharper:",
      [round(v, 3) for v in torch.softmax(z / 0.5, -1).tolist()], "vs", [round(v, 3) for v in p.tolist()])
assert torch.softmax(z / 0.5, -1)[0] > p[0]
print("Q3 B: the KV cache avoids recomputing the history's K/V (25 -> 7 token projections above)")

print("\nEXP06 PASS: generate(), sampling, temperature, context window, KV-cache decode and GQA shapes verified")
