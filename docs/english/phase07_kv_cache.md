**English** | [中文](../chinese/phase07_kv_cache.md)

# Phase 07 — KV Cache From Scratch

> Experiment: [`exp07_kv_cache.py`](../../experiments/phase7_kv_cache/exp07_kv_cache.py), output: [`exp07_kv_cache.log`](../../result_logs/exp07_kv_cache.log).

This phase connects the basic Transformer to real LLM inference. We already know:

- prefill: process the whole prompt;
- decode: generate one new token at a time;
- KV cache: keep the keys and values of past tokens to avoid recomputing them.

Now we modify the PyTorch attention ourselves so that **the same Transformer supports both a normal forward and incremental decode**.

## 1. Why a KV cache

Prompt `[10, 20, 30]`, generating `40 → 50 → 60`. Without a cache every step reprocesses the whole sequence:

| Step | Input | Recomputed |
|---|---|---|
| 1 | `[10, 20, 30]` | 3 tokens |
| 2 | `[10, 20, 30, 40]` | 4 tokens |
| 3 | `[10, 20, 30, 40, 50]` | 5 tokens |

With 32 layers, every layer recomputes K and V of tokens it has already processed. That is wasted work.

With a KV cache:

- **Prefill**: process `[10, 20, 30]` once and cache $K_1, K_2, K_3$ and $V_1, V_2, V_3$.
- **Decode 1**: compute only $Q_4, K_4, V_4$ for the new token 40 and append them: $K = [K_1, K_2, K_3, K_4]$, $V = [V_1, V_2, V_3, V_4]$.

So the history K/V are never projected again, the new token only computes its own Q/K/V, and the new query still attends to every past key and value. **The KV cache does not remove attention itself, only the repeated K/V computation.**

## 2. Deriving the cached attention

$$\mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

Prefill: $Q, K, V \in \mathbb{R}^{B \times H \times T \times D}$ (B batch, H heads, T sequence length, D head dimension).
Decode processes one new token: $Q_{new}, K_{new}, V_{new} \in \mathbb{R}^{B \times H \times 1 \times D}$.

With 3 cached tokens, $K_{cache}, V_{cache} \in \mathbb{R}^{B \times H \times 3 \times D}$; append the new ones:

$$K_{updated} = \mathrm{Concat}(K_{cache}, K_{new}),\qquad V_{updated} = \mathrm{Concat}(V_{cache}, V_{new}) \in \mathbb{R}^{B \times H \times 4 \times D}$$

$$\mathrm{Attention}_{new} = \mathrm{Softmax}\left(\frac{Q_{new} K_{updated}^T}{\sqrt{D}}\right) V_{updated}$$

Shapes: $[B,H,1,D] \times [B,H,D,T+1] = [B,H,1,T+1]$, then $\times [B,H,T+1,D]$ gives $\boxed{[B,H,1,D]}$.

## 3. Concrete shapes

B = 1, H = 2, T = 4, D = 4, so $d_{model} = 8$ and $X: [1, 4, 8]$. After prefill the cache holds K `[1,2,4,4]` and V `[1,2,4,4]`. The fifth token enters as $X_{new}: [1, 1, 8]$:

| Tensor | Prefill | Decode |
|---|---|---|
| Q | `[1,2,4,4]` | `[1,2,1,4]` |
| K cache | `[1,2,4,4]` | `[1,2,5,4]` |
| V cache | `[1,2,4,4]` | `[1,2,5,4]` |
| Scores | `[1,2,4,4]` | `[1,2,1,5]` |
| Output | `[1,2,4,4]` | `[1,2,1,4]` |

Merging heads gives `[1, 1, 8]`. In decode the query length is 1 while the key/value length grows.

**Decode usually needs no causal mask over the cache**: the cache only holds the current and past tokens, never future ones. Prefill processes many tokens at once and does need the causal mask.

## 4. MultiHeadAttention with a cache

```python
# normal forward / prefill
out = attention(x)
# incremental decode
out, present_kv = attention(x, past_key_value=past_kv, use_cache=True)
```

`past_key_value` is the K/V saved last time, `present_kv` the updated K/V, and `use_cache=True` asks the attention to return the updated cache.

```python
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
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        # 6. Causal mask (query positions begin at past_len)
        key_len = k.size(-2)
        mask = torch.triu(torch.ones(T, key_len, device=x.device, dtype=torch.bool), diagonal=past_len + 1)
        scores = scores.masked_fill(mask, float("-inf"))
        # 7. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 8. Attention x V
        out = attn_weights @ v
        # 9. Merge heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # 10. Output projection
        out = self.out_proj(out)
        if use_cache:
            return out, present
        return out
```

Why `diagonal = past_len + 1`?

- Decode, `past_len = 4`, `T = 1`, `key_len = 5`: the mask is `[1, 5]` with `diagonal = 5`, so nothing is masked; the new token sees the four past tokens and itself.
- Prefill, `past_len = 0`, `T = 4`, `key_len = 4`: `diagonal = 1` masks the upper triangle, the usual causal mask.

## 5. TransformerBlock: pass the cache through every layer

**Every Transformer layer has its own K/V**: block 1 owns KV cache layer 1, block 2 owns KV cache layer 2.

```python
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
```

The FFN needs no cache; the KV cache only stores attention keys and values.

## 6. MiniGPT: manage the caches of all layers

```python
past_key_values = [(layer_0_k, layer_0_v), (layer_1_k, layer_1_v), ...]   # one entry per block
```

```python
def forward(self, input_ids, past_key_values=None, use_cache=False):
    B, T = input_ids.shape
    past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
    assert past_len + T <= self.max_seq_len
    token_emb = self.token_embedding(input_ids)
    position_ids = torch.arange(past_len, past_len + T, device=input_ids.device)
    position_emb = self.position_embedding(position_ids)
    x = token_emb + position_emb
    presents = []
    for i, block in enumerate(self.blocks):
        layer_past = None if past_key_values is None else past_key_values[i]
        if use_cache:
            x, present = block(x, past_key_value=layer_past, use_cache=True)
            presents.append(present)
        else:
            x = block(x)
    x = self.final_ln(x)
    logits = self.lm_head(x)
    if use_cache:
        return logits, presents
    return logits
```

Why do the position ids start at `past_len` instead of 0? In decode we may feed a single token whose real position is 4, 5 or 6:

```text
Prefill:  Token IDs [10, 20, 30, 40]   Position IDs [0, 1, 2, 3]
Decode:   Token ID  [50]               Position ID  [4]
```

With learned positional embeddings the position id must be right, otherwise the new token would use the embedding of position 0. RoPE in real models has the same offset issue, applied as a position-dependent rotation of Q and K.

## 7. Cached generation

```python
@torch.no_grad()
def generate_with_cache(model, input_ids, max_new_tokens, temperature=1.0, do_sample=False):
    assert temperature > 0
    model.eval()
    assert input_ids.size(1) + max_new_tokens <= model.max_seq_len
    # 1. Prefill: process the entire prompt once
    logits, past_key_values = model(input_ids, use_cache=True)
    generated = input_ids
    for step in range(max_new_tokens):
        next_token_logits = logits[:, -1, :] / temperature
        if do_sample:
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        # 6. Decode: only process the new token
        if step < max_new_tokens - 1:
            logits, past_key_values = model(next_token, past_key_values=past_key_values, use_cache=True)
    return generated
```

The difference from the old `generate()`: before, `logits = model(input_ids)` fed the whole sequence every step; now `model(next_token, past_key_values=..., use_cache=True)` feeds only the new token. That is incremental decode.

The cache here is built with `torch.cat()`, which is fine for learning but allocates a new tensor and copies the history on every append. vLLM preallocates KV-cache blocks and uses a block table to avoid this.

## 8. Verifying the cache

Do not only look at the generated tokens; check that **cached and uncached paths produce the same model output**:

```python
input_ids = torch.tensor([[10, 20, 30, 40]], device=device)
model.eval()
with torch.no_grad():
    full_logits = model(input_ids)                                         # A. full forward
    prefill_logits, cache = model(input_ids[:, :3], use_cache=True)        # B. prefill 3 tokens
    decode_logits, cache = model(input_ids[:, 3:4], past_key_values=cache, use_cache=True)   # C. decode token 4
    diff = (full_logits[:, 3, :] - decode_logits[:, -1, :]).abs().max()
    print("Max difference:", diff.item())    # approximately 0
```

Floating-point ordering may leave a tiny difference. They agree because the full forward at position 4 reads the first three tokens, the cached decode reads their saved K/V plus the fourth token's K/V, and both use the same parameters, position embeddings and causal rule.

Then generation:

```python
generated = generate_with_cache(model, torch.tensor([[10, 20, 30]], device=device), max_new_tokens=5)
print(generated)    # e.g. [10, 20, 30, 40, 50, 10, 20, 30]
```

If you switch to the new class definitions, build `model` from the new `MiniGPT` and load the trained weights; since the parameter names and shapes are unchanged, `load_state_dict()` reuses them.

## 9. GPU/XPU view: what the cache really saves

Prompt length T, generating N tokens.

**Without cache**, the sequence lengths processed add up to

$$T + (T+1) + \cdots + (T+N-1) = NT + \frac{N(N-1)}{2}$$

so the repeated Q/K/V projection work grows like $O(NT + N^2)$.

**With cache**, the prompt is prefilled once and each step computes Q/K/V of one token: about $T + N$, i.e. $O(T + N)$.

But **the cache does not make decode attention constant-time**: every new query still reads all past K/V, so total attention work stays of order $O(NT + N^2)$. The cache removes the repeated projections and forward passes of past tokens, not the cost of reading the past KV.

### KV-cache memory

$$\mathrm{Memory} = 2 \times L \times B \times H_{kv} \times T \times D \times S$$

2 for K and V, L layers, B batch, $H_{kv}$ KV heads, T cached length, D head dimension, S bytes per element. With L = 32, B = 1, $H_{kv}$ = 8, T = 8192, D = 128 and BF16 (2 bytes):

$$2 \times 32 \times 1 \times 8 \times 8192 \times 128 \times 2 = 1{,}073{,}741{,}824\ \text{bytes} = 1\ \text{GiB}$$

One sequence alone needs about 1 GiB, which is why GQA and MQA matter: they reduce $H_{kv}$ and therefore the cache size.

### Intel XPU: why decode cares about memory bandwidth

Decode has $Q: [B, H, 1, D]$ but must read $K, V: [B, H, T, D]$; the reads grow with the context, so decode is often memory-bandwidth-bound rather than compute-bound. On Intel Xe a decode kernel has to consider:

- **GRF**: holds the Q, K, V, scores and accumulators in use;
- **SLM**: shares data within a workgroup when subgroups cooperate;
- **Subgroup**: splits work by head, query or KV tile;
- **DPAS**: block multiply-accumulate for matrix-shaped work;
- **Memory coalescing**: keep KV-cache reads contiguous and efficient.

vLLM does not keep calling `torch.cat()` on the cache; it uses a **paged KV cache**:

```text
Logical sequence:   token 0 1 2 3 4 5 6 7 ...
Physical KV blocks: block 5 → block 2 → block 9 → ...
```

A block table maps logical token positions to physical KV blocks, reducing fragmentation and letting sequences of different lengths share one GPU/XPU memory pool. This is the basis for vLLM PagedAttention, KV-cache offloading and XPU decode kernels.

## 10. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | After prefilling 4 tokens (B=1, H=2, D=4), what are the shapes of Q and the K cache when decoding a new token? | Q = `[1,2,1,4]`, K cache = `[1,2,5,4]` | the query is one token; the cache holds the 4 earlier tokens plus the new one |
| 2 | Why does every Transformer layer need its own KV cache? | each layer's K/V projection weights differ, so its K/V differ | different layers have different parameters and hidden states |
| 3 | With a KV cache, does decode still read the past K/V? | yes, the new query still attends to all past keys and values | the cache removes recomputation, not the need for context |

Completion checklist:
- [x] cache-capable MultiHeadAttention
- [x] updated TransformerBlock and MiniGPT
- [x] `generate_with_cache()`
- [x] full forward and cached decode give the same output
- [x] understand KV-cache memory and the compute profile of decode

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp07 turns every section into an `assert`; all pass:

| Section | Measured |
|---|---|
| §6 weight reuse | a model trained with the Phase 4–6 classes loads into the new `MiniGPT` with `load_state_dict(strict=True)`; with `use_cache=False` the outputs are identical (difference 0) |
| §3 shapes | all six rows of the prefill/decode table match, e.g. decode Q `[1,2,1,4]`, K cache `[1,2,5,4]`, scores `[1,2,1,5]`, merged `[1,1,8]` |
| §4 mask | prefill gives the usual upper-triangular mask, decode masks nothing; a 3-token chunk on a 2-token cache gets the right staircase mask, and prefill 2 + chunk 3 + chunk 3 matches one full forward (9.5e-07) |
| §5/6 | 2 caches for 2 layers with different contents; position ids are `[0,1,2,3]` in prefill and `[4]` in decode; starting decode positions at 0 instead changes the logits by 0.35 and breaks greedy generation (`[…,40,40,40,50,…]` instead of the cycle) |
| §8 | full forward vs prefill 3 + decode 1: max difference 7.2e-07; prefill 3 then 5 single-token decodes: worst 1.4e-06 |
| §7 | `generate_with_cache` gives `[10,20,30,40,50,10,20,30]`; identical to Phase 6 `generate()` for 1, 5 and 13 new tokens, and for sampling with the same seed (τ = 2.0, 20/20 seeds); prompt 3 + 14 tokens > 16 is rejected (no sliding window) |
| §9 projections | T = 3, N = 10: tokens through `k_proj` per layer 75 without cache (= NT + N(N−1)/2) and 12 with cache |
| §9 attention | query × key pairs per decode step 4, 5, …, 12: each step still reads every cached key |
| §9 memory | the formula gives 1,073,741,824 bytes = 1 GiB for the example, 0.25 GiB with $H_{kv}$ = 2; our 8-token fp32 cache measures 1024 bytes, equal to the formula |
| §9 torch.cat | the K-cache storage is reallocated on all 5 decode steps, copying the history each time |
| §9 paged cache | writing 10 tokens into a block pool through a block table `[5, 2, 3]` and gathering them back gives exactly the contiguous K |
| §9 timing | CPU, 8 threads, d_model 256, 4 layers, prompt 512, 64 new tokens: 1.44 s without cache, 0.11 s with cache (12.8×), identical tokens |
| §10 | all three questions verified in code |

Notes:
- The lesson counts the projection work with a cache as $T + N$; with `generate_with_cache` it is exactly $T + N - 1$, because the last generated token is never fed back (the loop skips the final decode).
- This cache cannot grow past `max_seq_len` (no sliding window, unlike Phase 6's `generate()`), so the prompt plus new tokens must fit in 16 positions.

## Next: [Phase 08 — GQA (Grouped Query Attention)](phase08_gqa.md)

With basic MHA and a KV cache in place, move from $H_q = 8, H_{kv} = 8$ to $H_q = 8, H_{kv} = 2$:

1. Why can several query heads share one group of KV heads?
2. How does GQA reduce KV-cache memory?
3. How do tensor shapes go from `[B,8,T,D]` to `[B,2,T,D]`?
4. How does an attention kernel map query heads to KV heads?
5. Why is GQA so important for Qwen, Llama and modern LLM decode?
