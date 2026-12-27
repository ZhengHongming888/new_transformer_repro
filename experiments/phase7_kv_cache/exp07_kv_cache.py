"""Phase 7 (KV Cache From Scratch) / Experiment 07: KV-cached MiniGPT as in the Phase 7 lesson.

Source: docs/english/phase07_kv_cache.md (Chinese: docs/chinese/phase07_kv_cache.md).

    sec 2/3  decode shapes: Q [1,2,1,4], K/V cache [1,2,5,4], scores [1,2,1,5], output [1,2,1,4]
    sec 4    MultiHeadAttention(past_key_value, use_cache) and the diagonal = past_len + 1 mask
    sec 5/6  TransformerBlock / MiniGPT pass one cache per layer; position ids start at past_len;
             use_cache=False is unchanged and reuses Phase 4-6 weights via load_state_dict
    sec 7    generate_with_cache() == Phase 6 generate() (greedy and sampled)
    sec 8    full forward == prefill + decode
    sec 9    projection work N*T + N(N-1)/2 vs T + N - 1, attention work unchanged, cache memory
             formula (1 GiB example), torch.cat re-allocation, a paged KV-cache gather, CPU timing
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
# sec 4  lesson code: MultiHeadAttention with KV cache
# ============================================================
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.trace = None                       # test hook: records shapes when set to a dict

    def forward(self, x, past_key_value=None, use_cache=False):
        B, T, C = x.shape
        # 1. Q/K/V projection
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 2. Split heads
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # 3. Read past KV cache
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(-2)
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        # 4. Save updated KV cache
        present = (k, v) if use_cache else None
        # 5. Attention scores
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        # 6. Causal mask (query positions begin at past_len)
        key_len = k.size(-2)
        mask = torch.triu(torch.ones(T, key_len, device=x.device, dtype=torch.bool), diagonal=past_len + 1)
        scores = scores.masked_fill(mask, float("-inf"))
        # 7. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 8. Attention x V
        out = attn_weights @ v
        if self.trace is not None:
            self.trace.update(q=q.shape, k=k.shape, v=v.shape, scores=scores.shape, out=out.shape, mask=mask.clone())
        # 9. Merge heads
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)
        if self.trace is not None:
            self.trace["merged"] = out.shape
        # 10. Output projection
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


# sec 5  lesson code
class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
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


# sec 6  lesson code
class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        B, T = input_ids.shape
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
        assert past_len + T <= self.max_seq_len
        # 1. Token embedding
        token_emb = self.token_embedding(input_ids)
        # 2. Position embedding
        position_ids = torch.arange(past_len, past_len + T, device=input_ids.device)
        position_emb = self.position_embedding(position_ids)
        x = token_emb + position_emb
        # 3. Transformer blocks
        presents = []
        for i, block in enumerate(self.blocks):
            layer_past = None if past_key_values is None else past_key_values[i]
            if use_cache:
                x, present = block(x, past_key_value=layer_past, use_cache=True)
                presents.append(present)
            else:
                x = block(x)
        # 4. Final LayerNorm
        x = self.final_ln(x)
        # 5. LM head
        logits = self.lm_head(x)
        if use_cache:
            return logits, presents
        return logits

    # Phase 6 generate(), kept for comparison (no cache)
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, temperature=1.0, do_sample=False):
        for _ in range(max_new_tokens):
            logits = self(input_ids[:, -self.max_seq_len:])[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            if do_sample:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids


# sec 7  lesson code
@torch.no_grad()
def generate_with_cache(model, input_ids, max_new_tokens, temperature=1.0, do_sample=False):
    assert temperature > 0
    model.eval()
    assert input_ids.size(1) + max_new_tokens <= model.max_seq_len
    # 1. Prefill: process the entire prompt once
    logits, past_key_values = model(input_ids, use_cache=True)
    generated = input_ids
    for step in range(max_new_tokens):
        # 2. Get next-token logits
        next_token_logits = logits[:, -1, :]
        # 3. Temperature
        next_token_logits = next_token_logits / temperature
        # 4. Sampling
        if do_sample:
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        # 5. Append generated token
        generated = torch.cat([generated, next_token], dim=1)
        # 6. Decode: only process the new token
        if step < max_new_tokens - 1:
            logits, past_key_values = model(next_token, past_key_values=past_key_values, use_cache=True)
    return generated


# ------------------------------------------------------------
# Phase 4-6 MiniGPT without cache support (same parameter names), to check weight reuse
# ------------------------------------------------------------
class OldMHA(nn.Module):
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
            torch.triu(torch.ones(T, T), 1).bool(), float("-inf"))
        return self.out_proj((torch.softmax(s, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class OldBlock(nn.Module):
    def __init__(self, d, h, f):
        super().__init__()
        self.ln1, self.attention, self.ln2, self.ffn = nn.LayerNorm(d), OldMHA(d, h), nn.LayerNorm(d), FeedForward(d, f)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class OldMiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([OldBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids):
        x = self.token_embedding(ids) + self.position_embedding(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.lm_head(self.final_ln(x))


cfg = dict(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16)
pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200, dtype=torch.long)


def get_batch(batch_size, block_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    return (torch.stack([data[i:i + block_size] for i in ix]),
            torch.stack([data[i + 1:i + block_size + 1] for i in ix]))


def train_old(seed, block_size=16, num_steps=300):
    """Train the Phase 4-6 model (block_size 16 = fix B from Phase 6)."""
    torch.manual_seed(seed)
    m = OldMiniGPT(**cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(num_steps):
        x, y = get_batch(8, block_size)
        opt.zero_grad()
        F.cross_entropy(m(x).reshape(-1, 100), y.reshape(-1)).backward()
        opt.step()
    return m.eval()


# ============================================================
header("sec 6: reuse trained Phase 4-6 weights in the cache-capable MiniGPT")
old = train_old(0)
model = MiniGPT(**cfg)
missing = model.load_state_dict(old.state_dict(), strict=True)
print("load_state_dict(strict=True):", missing)
model.eval()
probe = torch.tensor([[10, 20, 30, 40, 50, 10, 20]])
with torch.no_grad():
    d_old = (model(probe) - old(probe)).abs().max().item()
print(f"use_cache=False output vs the old model: max diff {d_old:.1e}")
assert d_old == 0.0
print("same parameter names and shapes, and the non-cache path is unchanged")

# ============================================================
header("sec 2/3: shapes, B=1 H=2 D=4 (d_model 8), prefill 4 tokens then decode 1")
attn = model.blocks[0].attention
attn.trace = {}
ids4 = torch.tensor([[10, 20, 30, 40]])
with torch.no_grad():
    logits_p, cache = model(ids4, use_cache=True)
pre = dict(attn.trace)
with torch.no_grad():
    logits_d, cache = model(torch.tensor([[50]]), past_key_values=cache, use_cache=True)
dec = dict(attn.trace)
attn.trace = None
rows = [("Q", "q", [1, 2, 4, 4], [1, 2, 1, 4]), ("K cache", "k", [1, 2, 4, 4], [1, 2, 5, 4]),
        ("V cache", "v", [1, 2, 4, 4], [1, 2, 5, 4]), ("Scores", "scores", [1, 2, 4, 4], [1, 2, 1, 5]),
        ("Output", "out", [1, 2, 4, 4], [1, 2, 1, 4]), ("Merged", "merged", [1, 4, 8], [1, 1, 8])]
print(f"  {'tensor':<9s} {'prefill':<15s} {'decode':<15s}")
for name, key, wp, wd in rows:
    print(f"  {name:<9s} {str(list(pre[key])):<15s} {str(list(dec[key])):<15s}")
    assert list(pre[key]) == wp and list(dec[key]) == wd, name
print("decode: query length 1, key/value length grows to 5")

# ============================================================
header("sec 4: the diagonal = past_len + 1 mask")
print("prefill (past_len 0, T 4, key_len 4):\n", pre["mask"].int())
assert torch.equal(pre["mask"], torch.triu(torch.ones(4, 4, dtype=torch.bool), 1))
print("decode (past_len 4, T 1, key_len 5):", dec["mask"].int().tolist(), " <- nothing masked")
assert not dec["mask"].any()
# chunked prefill: 3 new tokens on top of a 2-token cache
m3 = torch.triu(torch.ones(3, 5, dtype=torch.bool), diagonal=2 + 1)
print("chunk of 3 tokens after a 2-token cache (key_len 5):\n", m3.int())
assert m3.tolist() == [[False, False, False, True, True], [False, False, False, False, True], [False] * 5]
seq = torch.tensor([[10, 20, 30, 40, 50, 10, 20, 30]])
with torch.no_grad():
    full = model(seq)
    _, c = model(seq[:, :2], use_cache=True)
    lc, c = model(seq[:, 2:5], past_key_values=c, use_cache=True)
    ld, c = model(seq[:, 5:], past_key_values=c, use_cache=True)
chunked = torch.cat([lc, ld], 1)
print(f"chunked prefill 2 + 3 + 3 tokens vs one full forward: max diff {(chunked - full[:, 2:]).abs().max():.1e}")
assert torch.allclose(chunked, full[:, 2:], atol=1e-5)
print("the same mask rule handles prefill, decode and multi-token chunks")

# ============================================================
header("sec 5/6: one cache per layer, positions start at past_len")
print("cache entries:", len(cache), "(one per block)")
for i, (k, v) in enumerate(cache):
    print(f"  layer {i}: K {list(k.shape)}  V {list(v.shape)}")
assert len(cache) == cfg["n_layers"] and not torch.equal(cache[0][0], cache[1][0])
pos_seen = []
hook = model.position_embedding.register_forward_hook(lambda m, i, o: pos_seen.append(i[0].tolist()) and None)
with torch.no_grad():
    _, c = model(ids4, use_cache=True)
    model(torch.tensor([[50]]), past_key_values=c, use_cache=True)
hook.remove()
print("position ids: prefill", pos_seen[0], " decode", pos_seen[1])
assert pos_seen == [[0, 1, 2, 3], [4]]


class WrongPos(MiniGPT):                      # bug on purpose: always start positions at 0
    def forward(self, input_ids, past_key_values=None, use_cache=False):
        T = input_ids.shape[1]
        x = self.token_embedding(input_ids) + self.position_embedding(torch.arange(T))
        presents = []
        for i, b in enumerate(self.blocks):
            x, p = b(x, None if past_key_values is None else past_key_values[i], True)
            presents.append(p)
        return self.lm_head(self.final_ln(x)), presents


wrong = WrongPos(**cfg)
wrong.load_state_dict(model.state_dict())
with torch.no_grad():
    _, c = wrong(ids4, use_cache=True)
    lw, _ = wrong(torch.tensor([[50]]), past_key_values=c, use_cache=True)
    lf = model(torch.tensor([[10, 20, 30, 40, 50]]))[:, -1]
print(f"if decode used position 0 instead of 4: last-position logits differ by {(lw[:, -1] - lf).abs().max():.2f}")
assert (lw[:, -1] - lf).abs().max() > 0.1
wrong_gen = generate_with_cache(wrong, torch.tensor([[10, 20, 30]]), 10)[0].tolist()
right_gen = generate_with_cache(model, torch.tensor([[10, 20, 30]]), 10)[0].tolist()
print("  greedy generation, wrong positions:", wrong_gen)
print("  greedy generation, past_len offset:", right_gen)
assert wrong_gen != right_gen and right_gen == [10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30]

# ============================================================
header("sec 8: full forward == prefill + decode")
with torch.no_grad():
    full_logits = model(ids4)
    prefill_logits, cache = model(ids4[:, :3], use_cache=True)
    decode_logits, cache = model(ids4[:, 3:4], past_key_values=cache, use_cache=True)
diff = (full_logits[:, 3, :] - decode_logits[:, -1, :]).abs().max()
print("Max difference:", diff.item())
assert diff < 1e-5
assert torch.allclose(prefill_logits, full_logits[:, :3], atol=1e-6)
with torch.no_grad():
    full = model(seq)
    logits, c = model(seq[:, :3], use_cache=True)
    worst = 0.0
    for t in range(3, seq.shape[1]):
        logits, c = model(seq[:, t:t + 1], past_key_values=c, use_cache=True)
        worst = max(worst, (logits[:, -1] - full[:, t]).abs().max().item())
print(f"prefill 3 then decode 5 tokens one by one: worst diff vs full forward {worst:.1e}")
assert worst < 1e-5

# ============================================================
header("sec 7: generate_with_cache()")
prompt = torch.tensor([[10, 20, 30]])
generated = generate_with_cache(model, prompt, max_new_tokens=5, temperature=1.0, do_sample=False)
print(generated)
assert generated[0].tolist() == [10, 20, 30, 40, 50, 10, 20, 30]
for n in (1, 5, 13):
    assert generate_with_cache(model, prompt, n).tolist() == model.generate(prompt, n).tolist()
print("greedy: identical to the Phase 6 generate() for 1, 5 and 13 new tokens")
same = 0
for s in range(20):
    torch.manual_seed(s); a = generate_with_cache(model, prompt, 10, temperature=2.0, do_sample=True)
    torch.manual_seed(s); b = model.generate(prompt, 10, temperature=2.0, do_sample=True)
    same += a.tolist() == b.tolist()
print(f"sampling (tau 2.0, 20 seeds): same sequence as generate() in {same}/20 runs")
assert same == 20
try:
    generate_with_cache(model, prompt, 14)
    raise SystemExit("expected the max_seq_len assert")
except AssertionError:
    print("3 + 14 > max_seq_len 16 is rejected: this cache has no sliding window")

# ============================================================
header("sec 9: what the cache saves, and what it does not")
counts = {"k": 0, "attn": 0}
h1 = model.blocks[0].attention.k_proj.register_forward_hook(
    lambda m, i, o: counts.__setitem__("k", counts["k"] + i[0].shape[1]) and None)
h2 = model.blocks[0].attention.register_forward_hook(lambda m, i, o: None)
T0, N = 3, 10


def run(fn):
    counts["k"] = 0
    fn()
    return counts["k"]


no_cache = run(lambda: model.generate(prompt, N))
with_cache = run(lambda: generate_with_cache(model, prompt, N))
h1.remove(); h2.remove()
print(f"T = {T0}, N = {N}: tokens through k_proj in layer 0")
print(f"  without cache {no_cache} = N*T + N(N-1)/2 = {N * T0 + N * (N - 1) // 2}")
print(f"  with cache    {with_cache} = T + N - 1 = {T0 + N - 1}   (the lesson writes T + N;"
      " the last token is never fed back)")
assert no_cache == N * T0 + N * (N - 1) // 2 and with_cache == T0 + N - 1

key_reads = []
attn0 = model.blocks[0].attention
attn0.trace = {}
orig = attn0.forward


def counting_forward(*a, **k):
    r = orig(*a, **k)
    key_reads.append(attn0.trace["k"][2] * attn0.trace["q"][2])
    return r


attn0.forward = counting_forward
generate_with_cache(model, prompt, N)
attn0.forward = orig
attn0.trace = None
decode_reads = key_reads[1:]
print("query x key pairs per decode step:", decode_reads)
assert decode_reads == list(range(T0 + 1, T0 + N))
print("each decode step still reads every cached key: attention work keeps growing with T")

L, B_, Hkv, Tc, D, S = 32, 1, 8, 8192, 128, 2
mem = 2 * L * B_ * Hkv * Tc * D * S
print(f"\ncache memory 2*L*B*Hkv*T*D*S with L=32, Hkv=8, T=8192, D=128, bf16: {mem:,} bytes = {mem / 2**30:.0f} GiB")
assert mem == 1_073_741_824
with torch.no_grad():
    _, c = model(seq, use_cache=True)
actual = sum(k.nbytes + v.nbytes for k, v in c)
formula = 2 * cfg["n_layers"] * 1 * cfg["n_heads"] * seq.shape[1] * (cfg["d_model"] // cfg["n_heads"]) * 4
print(f"our model, 8 tokens, fp32: cache tensors {actual} bytes, formula {formula} bytes")
assert actual == formula
print(f"same model with GQA Hkv = 2 instead of 8 would need {mem // 4 / 2**30:.2f} GiB")

with torch.no_grad():
    _, c = model(prompt, use_cache=True)
    ptrs, copied = [c[0][0].data_ptr()], 0
    nt = torch.tensor([[40]])
    for _ in range(5):
        copied += c[0][0].numel()
        _, c = model(nt, past_key_values=c, use_cache=True)
        ptrs.append(c[0][0].data_ptr())
print(f"\ntorch.cat: the K-cache storage moved {len(set(ptrs)) - 1} times in 5 steps;"
      f" {copied} old elements copied for one layer's K")
assert len(set(ptrs)) == 6
print("every append allocates a new tensor and copies the history (O(N^2) copying in total)")

# paged KV cache: logical positions -> physical blocks via a block table
block_size, n_blocks = 4, 6
torch.manual_seed(0)
pool = torch.zeros(n_blocks, 2, block_size, 4)           # [physical block, heads, slot, head_dim]
block_table = [5, 2, 9 % n_blocks]                       # logical block i lives in physical block table[i]
logical = torch.randn(2, 10, 4)                          # 10 tokens of K for one layer
for pos in range(10):
    pool[block_table[pos // block_size], :, pos % block_size] = logical[:, pos]
gathered = torch.cat([pool[b] for b in block_table], dim=1)[:, :10]
print(f"\npaged cache: block table {block_table}, block size {block_size};"
      f" gathered K equals the contiguous K: {torch.equal(gathered, logical)}")
assert torch.equal(gathered, logical)

big = dict(vocab_size=1000, d_model=256, n_heads=8, d_ff=1024, n_layers=4, max_seq_len=1024)
torch.manual_seed(0)
bm = MiniGPT(**big).eval()
torch.set_num_threads(8)
bp = torch.randint(0, 1000, (1, 512))
times = {}
for name, fn in (("no cache", lambda: bm.generate(bp, 64)), ("KV cache", lambda: generate_with_cache(bm, bp, 64))):
    fn()
    t0 = time.perf_counter(); out_ = fn(); times[name] = (time.perf_counter() - t0, out_)
assert times["no cache"][1].tolist() == times["KV cache"][1].tolist()
print(f"\nCPU, 8 threads, d_model 256, 4 layers, prompt 512, 64 new tokens:"
      f" no cache {times['no cache'][0]:.2f} s, KV cache {times['KV cache'][0]:.2f} s"
      f" ({times['no cache'][0] / times['KV cache'][0]:.1f}x), same tokens")
assert times["KV cache"][0] < times["no cache"][0]

# ============================================================
header("sec 10: exercises")
print("Q1 B: Q = [1,2,1,4], K cache = [1,2,5,4] (sec 2/3 table)")
print("Q2 A: each layer has its own K/V projection weights and inputs, so its K/V differ (sec 5/6)")
print("Q3 B: yes, the new query still attends to every cached key/value (sec 9 key reads)")

print("\nEXP07 PASS: KV-cached attention, per-layer caches, cached generation == full recompute, cost model verified")
