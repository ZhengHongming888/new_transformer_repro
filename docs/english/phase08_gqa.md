**English** | [中文](../chinese/phase08_gqa.md)

# Phase 08 — Grouped Query Attention (GQA) From Scratch

> Experiment: [`exp08_gqa.py`](../../experiments/phase8_gqa/exp08_gqa.py), output: [`exp08_gqa.log`](../../result_logs/exp08_gqa.log).

This is a turning point from the basic Transformer towards modern LLM architectures. We have MHA and a KV cache; now the question is:

**why do modern LLMs no longer give every query head its own key and value heads, but let several query heads share one group of KV heads?**

That design is GQA. It directly affects KV-cache memory, decode memory bandwidth, the data layout of attention kernels, and head mapping and parallelism on GPU/XPU.

## 1. MHA, MQA and GQA

**MHA**: `num_attention_heads = 8`, `num_key_value_heads = 8`. Every query head has its own key and value head:

$$\mathrm{Attention}_i = \mathrm{Softmax}(Q_i K_i^T / \sqrt{D})\,V_i,\qquad H_q = H_k = H_v = 8$$

$H_q$ is the number of query heads, $H_k$ / $H_v$ the number of key / value heads; usually $H_k = H_v = H_{kv}$.

### 1.1 MQA: multi-query attention

`num_key_value_heads = 1`: all 8 query heads share one key head and one value head, $H_q = 8, H_{kv} = 1$. The KV cache is tiny, but sharing a single K/V may limit what the model can express.

### 1.2 GQA: grouped query attention

The compromise: `num_attention_heads = 8`, `num_key_value_heads = 2`, so $H_q = 8, H_{kv} = 2$ and every 4 query heads share one KV head.

| Query head | KV head |
|---|---|
| Q0, Q1, Q2, Q3 | KV0 |
| Q4, Q5, Q6, Q7 | KV1 |

$$\boxed{G = \frac{H_q}{H_{kv}}}$$

G is the number of query heads per group. This phase uses $H_q = 8, H_{kv} = 2, G = 4$.

## 2. The math

MHA: every query head uses its own K/V, $\mathrm{Attention}_i = \mathrm{Softmax}\left(\frac{Q_i K_i^T}{\sqrt D}\right) V_i$.

GQA:

$$\mathrm{Attention}_i = \mathrm{Softmax}\left(\frac{Q_i K_{g(i)}^T}{\sqrt D}\right) V_{g(i)},\qquad g(i) = \left\lfloor \frac{i}{G} \right\rfloor$$

e.g. $g(0) = g(3) = 0$ and $g(4) = g(7) = 1$: Q0–Q3 use KV0, Q4–Q7 use KV1.

**What is shared is K/V, not Q.** Every query head still has its own query projection and representation.

## 3. Shapes: from MHA to GQA

```python
B = 1
T = 4
d_model = 8
num_heads = 2
num_kv_heads = 1
head_dim = 4
```

$d_{model} = H_q \times D = 2 \times 4 = 8$.

| | MHA | GQA |
|---|---|---|
| Q | `[1, 2, 4, 4]` | `[1, 2, 4, 4]` |
| K | `[1, 2, 4, 4]` | `[1, 1, 4, 4]` |
| V | `[1, 2, 4, 4]` | `[1, 1, 4, 4]` |

The number of query heads is unchanged, the KV heads drop from 2 to 1, and each KV head serves two query heads. Matching by head group gives scores `[1, 2, 4, 4]`, output `[1, 2, 4, 4]` and, after merging heads, `[1, 4, 8]`. GQA does not change the Transformer's hidden dimension.

## 4. Why GQA cuts KV-cache memory

$$M_{KV} = 2\,L\,B\,T\,H_{kv}\,D\,S$$

L layers, B batch, T sequence length, $H_{kv}$ KV heads, D head dimension, S bytes per element. The KV cache is proportional to $H_{kv}$.

With 32 layers, batch 1, 8 query heads, head dimension 128, sequence 8192 and BF16 (2 bytes):

| Architecture | KV heads | KV cache |
|---|---:|---:|
| MHA | 8 | 1024 MiB |
| GQA | 2 | 256 MiB |
| MQA | 1 | 128 MiB |

$$\frac{M_{GQA}}{M_{MHA}} = \frac{H_{kv}}{H_q} = \frac{2}{8} = \frac{1}{4}$$

i.e. 75% less KV cache, assuming the same batch, sequence length, head dimension, layer count and dtype, and ignoring cache metadata. (The lesson's table shows 512 / 128 / 64 MiB; those values leave out the factor 2 for K and V, see the notes in section 11. The ratio is unaffected.)

**Why this matters for decode.** Decode has a query length of 1 but reads the whole history K/V at every step. A smaller cache means less data to read, less bandwidth pressure, more concurrent sequences in the same memory budget, and better long-context and continuous-batching behaviour.
GQA does not make every decode step 4× faster, though; the real speed also depends on the attention kernel, cache layout, batch size, memory bandwidth and compute utilisation.

## 5. From MHA code to GQA

Only the `MultiHeadAttention` changes. It gets one extra parameter, `num_kv_heads`. With `d_model = 8`, `num_heads = 2`, `num_kv_heads = 1`: $D = d_{model} / H_q = 4$, and the K/V projections output $H_{kv} \times D = 4$ instead of 8:

```python
q_proj = nn.Linear(8, 8)
k_proj = nn.Linear(8, 4)
v_proj = nn.Linear(8, 4)
```

This is the most direct difference between GQA and MHA in architecture and parameter shapes.

### 5.1 repeat_kv()

The simplest implementation copies every KV head G times:

```python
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
```

Input K `[1, 2, 4, 4]` with `n_rep = 4` gives `[1, 8, 4, 4]`: `KV0 → KV0, KV0, KV0, KV0` and `KV1 → KV1, KV1, KV1, KV1`.

Why? A plain batched matmul expects Q and K to have the same number of heads; expanding the KV heads to the query-head count lets us reuse the earlier attention code.

**This is a teaching implementation, not an optimal kernel.** `expand()` itself is a stride-0 view, but the following `reshape()` may have to copy data. High-performance GQA kernels do not copy K/V four times; they let several query heads read the same KV head.

### 5.2 Full GQA attention

Supports MHA (`num_kv_heads == num_heads`), GQA (`1 < num_kv_heads < num_heads`), MQA (`num_kv_heads == 1`), KV cache, prefill and incremental decode:

```python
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
        scores = q @ k_attn.transpose(-2, -1) / math.sqrt(self.head_dim)
        # 7. Causal mask
        key_len = k.size(-2)
        mask = torch.triu(torch.ones(T, key_len, device=x.device, dtype=torch.bool), diagonal=past_len + 1)
        scores = scores.masked_fill(mask, float("-inf"))
        # 8. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 9. Attention x V
        out = attn_weights @ v_attn
        # 10. Merge heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # 11. Output projection
        out = self.out_proj(out)
        if use_cache:
            return out, present
        return out
```

Two lines matter most: `k_attn = repeat_kv(k, self.num_kv_groups)` (and the same for V) only makes the plain attention easy to follow, while `present = (k, v)` still stores the compact KV heads. With $H_q = 8, H_{kv} = 2$ the K cache is `[1, 2, 5, 4]` but the K used in attention is `[1, 8, 5, 4]`: the cache keeps two KV heads, not eight.

## 6. Integrating GQA into MiniGPT

`TransformerBlock` only swaps the attention class:

```python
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
```

`MiniGPT` gains a `num_kv_heads` argument and passes it to every block; `forward()` is the same as in Phase 7 (positions from `past_len`, one cache entry per layer):

```python
class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, num_kv_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, num_kv_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        ...   # identical to the Phase 7 MiniGPT.forward()
```

A tiny GQA model with $H_q = 2, H_{kv} = 1, G = 2$:

```python
model = MiniGPT(vocab_size=100, d_model=8, n_heads=2, num_kv_heads=1, d_ff=32, n_layers=2, max_seq_len=16)
```

This is a new architecture: the K/V projection weights have different shapes, so a full MHA `state_dict` cannot be loaded directly. Retrain, or convert MHA weights to GQA with a dedicated method.

## 7. Checking the GQA shapes

```python
x = torch.randn(1, 4, 8)
attn = GroupedQueryAttention(d_model=8, num_heads=2, num_kv_heads=1)
print("Q projection:", attn.q_proj(x).shape)   # [1, 4, 8]
print("K projection:", attn.k_proj(x).shape)   # [1, 4, 4]
print("V projection:", attn.v_proj(x).shape)   # [1, 4, 4]
print(attn(x).shape)                           # [1, 4, 8]
```

The output is still `[1, 4, 8]` because there are still two query heads of dimension 4, $H_q \times D = 8$.

### 7.1 KV-cache shapes

```python
out, cache = attn(x, use_cache=True)                                     # prefill
print(cache[0].shape, cache[1].shape)                                    # [1, 1, 4, 4] [1, 1, 4, 4]
out, cache = attn(torch.randn(1, 1, 8), past_key_value=cache, use_cache=True)   # decode one token
print(cache[0].shape, cache[1].shape)                                    # [1, 1, 5, 4] [1, 1, 5, 4]
```

**Attention uses two query heads, but the KV cache stores only one KV head.**

## 8. GPU/XPU execution: what GQA means inside a kernel

`repeat_kv()` expands KV heads to query heads, but real GPU/XPU kernels need not do that. With $H_q = 8, H_{kv} = 2, G = 4$, Q0–Q3 share KV0 and Q4–Q7 share KV1.

**Option A: materialise the KV replication.** Expand K/V to 8 heads (`[B, 8, T, D]`).
Pros: reuses a plain MHA kernel, simple, good for learning and functional checks.
Cons: may add memory traffic and temporary memory, and loses part of GQA's data-reuse benefit.

**Option B: a direct GQA kernel.** Keep `Q: [B, 8, 1, D]`, `K, V: [B, 2, T, D]` and find the KV head through the head mapping:

```cpp
int kv_head = q_head / 4;
```

so the same KV data is reused by several query heads.

### 8.1 Intel Xe: mapping to workgroups and subgroups

For a GQA decode kernel with $H_q = 8$, $H_{kv} = 2$, $G = 4$, $D = 128$, Q_len = 1 and KV_len = 8192, one possible design:

- one workgroup handles one KV head and its group of query heads;
- subgroups inside the workgroup split the query heads or KV tiles;
- after loading a KV tile, all query heads in the group reuse it;
- GRF holds the local Q, scores and accumulators;
- SLM exchanges data between subgroups when needed;
- DPAS is used for the matrix-shaped parts.

This is only one possible mapping; not every Xe GPU or existing vLLM XPU kernel does it this way. The real design depends on the query-head and KV-head counts, head dimension, KV tile size, number of subgroups, GRF and SLM usage, and the number of workgroups.

**GQA shrinks the KV cache, but a kernel does not automatically get the same speed-up.** A kernel that expands K/V before computing can still burn a lot of bandwidth; the real goal is to let each KV tile be reused by as many query heads as possible and avoid reloading it. This is the core of XeFMHA, GQA decode policies, subgroup mapping and KV tiles.

## 9. Correctness: full forward vs cached decode

As in Phase 7, check the numbers, not only the shapes:

```python
model.eval()
input_ids = torch.tensor([[10, 20, 30, 40]], device=device)
with torch.no_grad():
    full_logits = model(input_ids)
    prefill_logits, cache = model(input_ids[:, :3], use_cache=True)
    decode_logits, cache = model(input_ids[:, 3:4], past_key_values=cache, use_cache=True)
    diff = (full_logits[:, 3, :] - decode_logits[:, -1, :]).abs().max()
    print("Max difference:", diff.item())    # approximately 0
```

If there is a clear difference, check:

1. whether `position_ids` start at `past_len`;
2. whether the KV cache stores the compact $H_{kv}$ heads;
3. whether the query-head → KV-head mapping is right;
4. whether the causal mask masks the right positions.

## 10. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | With Hq = 8 and Hkv = 2, how many query heads per KV head? | 4 | G = Hq / Hkv = 8 / 2 = 4 |
| 2 | In GQA, how many heads does the K cache have? | Hkv | the cache stores only the Hkv KV heads, not the expanded query-head count |
| 3 | Why does a direct GQA kernel usually leave more room for optimisation than an explicit repeat_kv? | several query heads reuse the same K/V data, so less data is moved | KV reuse without physically copying K/V is one of GQA's core benefits |

Completion checklist:
- [x] understand the difference between MHA, MQA and GQA
- [x] implement `repeat_kv()`
- [x] implement a KV-cache-capable `GroupedQueryAttention`
- [x] verify the K/V projection and cache shapes
- [x] verify that full forward and cached decode agree
- [x] understand GQA's impact on memory bandwidth and XPU kernels

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp08 turns every section into an `assert`; all pass:

| Section | Measured |
|---|---|
| §1/2 mapping | Hq = 8: MHA `[0..7]`, GQA `[0,0,0,0,1,1,1,1]`, MQA all 0; $g(i) = \lfloor i/G \rfloor$ |
| §5.1 repeat_kv | `[1,2,4,4] → [1,8,4,4]`, output heads hold KV heads `[0,0,0,0,1,1,1,1]`, equals `repeat_interleave`; `expand()` is a stride-0 view on the same storage, `reshape()` then copies (128 elements vs 32) |
| §3/7 shapes | projections Q `[1,4,8]`, K/V `[1,4,4]`; weights `k_proj [4,8]`; Q `[1,2,4,4]`, K/V `[1,1,4,4]`, scores `[1,2,4,4]`, output `[1,4,8]`; cache `[1,1,4,4] → [1,1,5,4]` after one decode step; with Hq 8, Hkv 2 the cache is `[1,2,5,8]` while attention uses `[1,8,5,8]` |
| §5.2 correctness | output equals `scaled_dot_product_attention(..., enable_gqa=True)` (1.2e-07) and a per-head loop using $g(i)$ (0); with Hkv = Hq = 8 and Phase 7 MHA weights the output is identical; MQA keeps a 1-head cache; attention parameters (d_model 64, Hq 8): 16640 / 10400 / 9360 for Hkv 8 / 2 / 1 |
| §4 memory | the formula gives 1024 / 256 / 128 MiB for MHA / GQA / MQA; measured fp32 caches for one layer and 10 tokens are 5120 / 1280 / 640 bytes, exactly proportional to Hkv |
| §6 | loading an MHA `state_dict` into the GQA model fails with a size mismatch on `k_proj.weight`; mean-pooling the two KV heads into one gives a loadable checkpoint |
| §9 | GQA MiniGPT: full vs prefill 3 + decode 1 max difference 7.2e-07; prefill 2 then 10 single-token decodes: worst 9.5e-07; per-layer caches `[1,1,4,4]`; trained on the toy cycle, cached generation is correct for 3/3 seeds with Hkv = 2 (MHA) and Hkv = 1 |
| §8 kernel | decode with Hq 32, Hkv 8, D 128, 8192 cached tokens: a direct form that folds each group's G query heads into the rows of one GEMM equals `repeat_kv`; `repeat_kv` materialises an extra 256 MiB of K/V per layer on top of the 64 MiB compact cache; CPU (8 threads): direct 1.44 ms, `repeat_kv` 47.85 ms, a broadcast batched matmul over a group axis 74.21 ms |
| §10 | all three questions verified in code |

Notes:
- **Memory table.** The lesson lists 512 / 128 / 64 MiB; plugging its own configuration into $2LBTH_{kv}DS$ gives 1024 / 256 / 128 MiB (Phase 7 computed 1 GiB for the same MHA setting). The table leaves out the factor 2 for K and V; the 1/4 ratio is correct.
- **Direct kernels.** Avoiding the copy is not enough on its own: the broadcast-matmul version is copy-free in appearance but even slower than `repeat_kv` in PyTorch. What makes the direct form fast is laying each group's query heads out as rows of a single GEMM against its KV head, so every KV head is read once per group, the same idea as letting one workgroup serve a KV head and its query heads.

## Next: [Phase 09 — RoPE (Rotary Position Embedding)](phase09_rope.md)

So far GPT learns positions through learned positional embeddings. Next is RoPE, which modern LLMs use more often:

$$Q' = R_m Q,\qquad K' = R_n K$$

We will start from the 2D rotation matrix, derive the math of RoPE, implement it in PyTorch and integrate it into GQA + KV cache, bringing MiniGPT closer to the attention architecture of Qwen, Llama and other modern decoder-only Transformers.
