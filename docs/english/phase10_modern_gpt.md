**English** | [中文](../chinese/phase10_modern_gpt.md)

# Phase 10 — Modern GPT Architecture Integration

> Experiment: [`exp10_modern_gpt.py`](../../experiments/phase10_modern_gpt/exp10_modern_gpt.py), output: [`exp10_modern_gpt.log`](../../result_logs/exp10_modern_gpt.log).

A milestone of MiniGPT From Scratch: the **Transformer, GQA, RoPE, KV cache and autoregressive decoding** learned separately are now combined into one model, to see how they work together in a real LLM.

## 1. The full architecture

```text
Input Token IDs
      |
Token Embedding
      |
Transformer Block × N
      +-- RMSNorm
      +-- GQA
      |     +-- Q / K / V Projection
      |     +-- RoPE(Q, K)
      |     +-- Attention(Q, K, V)
      |     +-- Output Projection
      +-- Residual Connection
      +-- RMSNorm
      +-- SwiGLU FFN
      +-- Residual Connection
      |
Final RMSNorm
      |
LM Head
      |
Logits
```

Compared with the first MiniGPT there are four main changes:

| Component | Earlier teaching version | Common modern design |
|---|---|---|
| Normalization | LayerNorm | RMSNorm |
| Attention | MHA | GQA |
| Position | learned position embedding | RoPE |
| FFN | GELU FFN | SwiGLU FFN |

This is a common modern combination, not the exact structure of every GPT model.

## 2. RMSNorm

LayerNorm:

$$\mathrm{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}\gamma + \beta$$

RMSNorm does not subtract the mean; it only rescales by the root mean square:

$$\mathrm{RMS}(x) = \sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon},\qquad \boxed{\mathrm{RMSNorm}(x) = \frac{x}{\mathrm{RMS}(x)} \odot \gamma}$$

Differences: LayerNorm computes mean and variance, RMSNorm only the mean square; RMSNorm usually has no bias; its reduction is simpler.

```python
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
```

For `x.shape = [2, 4, 8]` RMSNorm works on the last dimension only: $[2,4,8] \rightarrow [2,4,1] \rightarrow [2,4,8]$; the output shape is unchanged.

## 3. SwiGLU FFN

The earlier FFN, $\mathrm{FFN}(x) = W_2 \cdot \mathrm{GELU}(W_1 x)$, has a single feature path. SwiGLU (Swish-Gated Linear Unit) uses two parallel paths:

$$\boxed{\mathrm{SwiGLU}(x) = \left(\mathrm{SiLU}(xW_g) \odot (xW_u)\right) W_d},\qquad \mathrm{SiLU}(x) = x \cdot \mathrm{sigmoid}(x)$$

- $W_g$: gate projection, produces the gate;
- $W_u$: up projection, produces the features to be modulated;
- $W_d$: down projection, maps the expanded dimension back to `d_model`.

```text
Input x [B,T,C] ──┬── Gate path: Linear(C → F) → SiLU ──┐
                  └── Up path:   Linear(C → F) ─────────┴─ elementwise × [B,T,F] → Down: Linear(F → C) → [B,T,C]
```

Why a gate? Think of it as dynamic feature selection: from the current token's input, the gate decides which features of the up path to amplify or suppress.

```python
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
```

With B = 2, T = 4, d_model = 8, d_ff = 32:

| Operation | Shape |
|---|---|
| Input | `[2,4,8]` |
| Gate projection | `[2,4,32]` |
| Up projection | `[2,4,32]` |
| Elementwise multiply | `[2,4,32]` |
| Down projection | `[2,4,8]` |

A performance note: the classic FFN has two linear projections, SwiGLU three. SwiGLU is more expressive, but its cost depends on `d_ff`, so real models adjust `d_ff` instead of copying the GELU FFN width.

## 4. The modern Transformer block

Pre-norm structure:

$$x_1 = x + \mathrm{Attention}(\mathrm{RMSNorm}(x)),\qquad \boxed{y = x_1 + \mathrm{SwiGLU}(\mathrm{RMSNorm}(x_1))}$$

```python
class ModernTransformerBlock(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, n_kv_heads):
        super().__init__()
        self.input_norm = RMSNorm(d_model)
        self.attention = GroupedQueryAttention(d_model=d_model, num_heads=n_heads, num_kv_heads=n_kv_heads)
        self.post_attention_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        attn_out, present = self.attention(
            self.input_norm(x), position_ids=position_ids,
            past_key_value=past_key_value, use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.post_attention_norm(x))
        if use_cache:
            return x, present
        return x
```

The `GroupedQueryAttention` here extends Phase 8 with RoPE:

1. compute Q, K, V;
2. apply RoPE to Q and K;
3. write the rotated K and V to the cache;
4. run GQA attention;
5. merge heads and apply the output projection;
6. return the attention output and the optional `present = (K_cache, V_cache)`.

**Note:** this composition requires the GQA implementation to accept `position_ids`, `past_key_value` and `use_cache` and to **return `(attn_out, present)`**; keep the interface consistent with Phases 7 and 8.

## 5. The complete modern GPT

```text
input_ids → Token Embedding → Modern Block 0 → Modern Block 1 → … → Modern Block N-1 → Final RMSNorm → LM Head → Logits
```

```python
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
```

This shows the model's interface. Before running it, make sure the GQA attention correctly implements the causal mask, RoPE, cache append, and both prefill and decode inputs.

## 6. Walking a small model through

```python
model = ModernGPT(vocab_size=100, d_model=8, d_ff=32, n_heads=2, n_kv_heads=1, n_layers=2, max_seq_len=16)
input_ids = torch.randint(0, 100, (2, 4))
logits = model(input_ids)
print(logits.shape)    # torch.Size([2, 4, 100])
```

| Operation | Tensor shape |
|---|---|
| Input IDs | `[2,4]` |
| Token embedding | `[2,4,8]` |
| RMSNorm | `[2,4,8]` |
| Q projection | `[2,4,8]` |
| K projection | `[2,4,4]` |
| V projection | `[2,4,4]` |
| RoPE(Q) | `[2,2,4,4]` |
| RoPE(K) | `[2,1,4,4]` |
| Attention output | `[2,4,8]` |
| SwiGLU gate / up | `[2,4,32]` |
| SwiGLU down | `[2,4,8]` |
| Final RMSNorm | `[2,4,8]` |
| LM head | `[2,4,100]` |

**GQA reduces the number of K/V heads, but not the model's hidden dimension, and the final logits shape is unchanged.**

## 7. GPU/XPU execution: mapping the operations to hardware

| Operation | Main compute | Hardware focus |
|---|---|---|
| Embedding | gather | memory access |
| RMSNorm | reduction + elementwise | memory bandwidth |
| Q/K/V projection | GEMM | DPAS, GRF, tiling |
| RoPE | elementwise | memory coalescing |
| QKᵀ | matrix multiply | DPAS, GRF |
| Softmax | reduction | subgroup, SLM |
| PV | matrix multiply | DPAS, memory reuse |
| SwiGLU | GEMM + elementwise | DPAS, fusion |
| Residual | elementwise | memory bandwidth |
| LM head | GEMM | compute throughput |

Key takeaways:

- **Prefill**: many tokens; the QKV projections, attention and FFN are large matrix computations with good GEMM utilisation.
- **Decode**: often one new token per step; the matrices become thin, reading the history KV cache dominates, and the step tends to be bandwidth-bound.
- **GQA**: reduces KV-cache capacity and reads, but the kernel must really reuse KV tiles to turn that into speed.
- **RoPE**: mostly elementwise; a good candidate for fusion with the projection or attention to save launches and intermediate memory traffic.

On Intel Xe in particular:

1. **DPAS** serves the matrix multiplies, not the core of RoPE or RMSNorm;
2. **GRF** is consumed by Q, K tiles, attention accumulators and FFN intermediates;
3. **SLM** can cache and share data within a workgroup, e.g. KV tiles in some attention kernels;
4. **Subgroups** run the parallel work and reductions; softmax across subgroups may need extra cooperation.

These are directions for kernel analysis; the actual mapping depends on the specific Xe GPU and kernel implementation.

## 8. Integration tests

**Test 1: tensor shape**

```python
input_ids = torch.randint(0, 100, (2, 4))
logits = model(input_ids)
assert logits.shape == (2, 4, 100)
```

**Test 2: KV-cache shape**

```python
prefill_ids = torch.randint(0, 100, (1, 4))
logits, cache = model(prefill_ids, use_cache=True)
for k, v in cache:
    print(k.shape, v.shape)          # each layer: K [1, 1, 4, 4], V [1, 1, 4, 4]

next_token = torch.randint(0, 100, (1, 1))
logits, new_cache = model(next_token, past_key_values=cache, use_cache=True)
for k, v in new_cache:
    print(k.shape, v.shape)          # K [1, 1, 5, 4], V [1, 1, 5, 4]
```

**Test 3: full forward vs cached decode** (the most important one). Path A runs the whole input at once; path B prefills the first three tokens and decodes the last one; compare the last token's logits:

```python
model.eval()
ids = torch.randint(0, 100, (1, 4))
with torch.no_grad():
    full_logits = model(ids)
    _, cache = model(ids[:, :3], use_cache=True)
    decode_logits, _ = model(ids[:, 3:], past_key_values=cache, use_cache=True)
diff = (full_logits[:, -1, :] - decode_logits[:, -1, :]).abs().max()
print("Max difference:", diff.item())    # very small
```

If the difference is large, check first: whether the decode position id starts at 3; whether K is rotated twice; the causal mask; the cache append; the query-head → KV-head mapping.

## 9. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | In a GQA + RoPE model, which tensors does RoPE act on? | only Q and K | Q and K need the positional rotation; V is not rotated |
| 2 | With Hq = 8, Hkv = 2, D = 128, what is the K-cache shape? | `[B, 2, T, 128]` | the cache stores the actual KV heads, Hkv = 2 |
| 3 | How are SwiGLU's gate and up paths combined? | elementwise multiply | SiLU(gate) × up, then the down projection |
| 4 | Why does the KV cache reduce repeated work in decode? | the history tokens' K/V are not recomputed | the projections of past tokens are kept; attention still reads the past K/V |

Completion checklist:
- [x] implement RMSNorm
- [x] implement SwiGLU
- [x] integrate GQA + RoPE into the Transformer block
- [x] build ModernGPT
- [x] verify the prefill / decode KV cache
- [x] full forward and cached decode give the same logits

## 10. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp10 turns every section into an `assert`; all pass:

| Section | Measured |
|---|---|
| §2 RMSNorm | `[2,4,8] → [2,4,1] → [2,4,8]`; identical to `torch.nn.RMSNorm` (difference 0); output RMS is 1 per token while the mean is not forced to 0; for zero-mean input it equals LayerNorm without bias; RMSNorm(5x) = RMSNorm(x); 8 parameters vs 16 for LayerNorm; bf16 input is normalised in fp32 and returned as bf16 |
| §3 SwiGLU | all five shapes match; SiLU = x·sigmoid(x); a zero gate row switches the matching feature off; with d_ff = 32 SwiGLU has 768 parameters vs 512 for the GELU FFN (1.5×), and 504 with d_ff ≈ 2/3 × 32 |
| §4 interface | see the finding below |
| §5/6 shapes | all 13 rows of the shape table match; LM head and embedding share one tensor; 2760 parameters = 800 (tied) + 2 × 976 + 8; no position table and no biases |
| §7 FLOPs | d_model 512, d_ff 1376, Hq 8, Hkv 2, 4 layers: prefill of 512 tokens is 14.01 GFLOPs, 61.8% SwiGLU, 19.2% Q/K/V/O projections, 15.3% QKᵀ/PV, 3.7% LM head; one decode step on a 1024-token cache: 53.6% / 16.6% / 26.6% / 3.2%; elementwise ops are negligible |
| §8 tests | test 1 `[2,4,100]`; test 2 every layer K/V `[1,1,4,4] → [1,1,5,4]`; test 3 max difference 1.4e-06; splitting a 12-token sequence at every point 1–11 and decoding the rest token by token: worst 1.9e-06 |
| §8 training | trained on 4-token windows, cached generation follows the cycle for 23 tokens in 4/5 seeds after 300 steps (seed 2 drifts at index 15) and 5/5 after 600 steps |
| §9 | all four questions verified in code |

**Finding: the attention interface.** `ModernTransformerBlock` always does `attn_out, present = self.attention(...)`. If the attention keeps the Phase 7/8 convention (returning only `out` when `use_cache=False`), this line does not always crash: with a batch of 2, Python unpacks the batch dimension of `out [2,4,8]`, so `attn_out` silently becomes sequence 0 and is broadcast-added to both sequences (output off by 0.74, no error); only batch sizes other than 2 raise a `ValueError`. exp10's attention therefore always returns `(out, present)` with `present = None` when the cache is off, as the lesson requires.

Notes:
- With weight tying the LM head reuses the `nn.Embedding` initialisation (N(0, 1)), so the first training loss is 7–9 instead of about ln 100 = 4.6. Training still converges; real models use a smaller embedding init.
- Because positions come only from RoPE, the model trained on length 4 again generates well past length 4, as in Phase 9.

## Next: Phase 11 — Modern LLM Inference & Performance

Starting from this complete model: prefill vs decode, KV-cache memory, the real performance gain of GQA, memory bandwidth, FLOPs and arithmetic intensity, and why Flash Attention and Flash Decoding matter so much for modern LLM inference.
