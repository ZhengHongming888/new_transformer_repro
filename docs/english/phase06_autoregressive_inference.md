**English** | [中文](../chinese/phase06_autoregressive_inference.md)

# Phase 06 — Autoregressive Inference

> Experiment: [`exp06_generate.py`](../../experiments/phase6_autoregressive_inference/exp06_generate.py), output: [`exp06_generate.log`](../../result_logs/exp06_generate.log).

This is where GPT actually starts generating. Phase 5 taught the model

$$P(x_{t+1} \mid x_1, x_2, \ldots, x_t)$$

and now we use that distribution to produce one token after another. It leads straight into **prefill, decode, KV cache, continuous batching and vLLM**.

## 1. How GPT generates tokens

```text
Prompt [10, 20, 30]
      │
MiniGPT forward (Embedding → Transformer → LM Head)
      │
Next-token logits [1, 100]
      │
Sampling / argmax → 40
      │
New sequence [10, 20, 30, 40]
```

Then repeat:

```text
[10, 20, 30]         → predict 40
[10, 20, 30, 40]     → predict 50
[10, 20, 30, 40, 50] → predict 10
```

This is **autoregressive generation**: every generated token is fed back as input for the next step.

$$P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

The model predicts one new token at a time, while the probability of the whole sequence factorises into this product of conditionals.

## 2. Logits → softmax → sampling

The LM head outputs $\mathrm{Logits} \in \mathbb{R}^{B \times T \times V}$, e.g. `logits.shape = [1, 3, 100]`. For the next token only the last position is needed:

```python
next_token_logits = logits[:, -1, :]    # [1, 100]
```

Causal attention lets each position see only itself and earlier tokens, so the last position is the one that holds the context of the whole prompt.

### 2.1 Softmax: logits to probabilities

$$P_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\qquad z = [2.0, 1.0, 0.1] \;\Rightarrow\; P = [0.659, 0.242, 0.099]$$

| Token | Probability |
|---|---:|
| Token 0 | 65.9% |
| Token 1 | 24.2% |
| Token 2 | 9.9% |

### 2.2 Argmax: take the most likely token

```python
next_token = torch.argmax(probs, dim=-1)
```

Deterministic, but the output tends to lack diversity.

### 2.3 Sampling: draw according to the probabilities

```python
next_token = torch.multinomial(probs, num_samples=1)
```

Token 0 is drawn 65.9% of the time, token 1 24.2%, token 2 9.9%. That is why the same prompt can produce different outputs.

### 2.4 Temperature: control the randomness

$$P_i = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)}$$

- $\tau = 1$: the original distribution
- $\tau < 1$: sharper, favours high-probability tokens
- $\tau > 1$: flatter, low-probability tokens are picked more often

```python
temperature = 0.7
probs = torch.softmax(next_token_logits / temperature, dim=-1)
```

Temperature does not change the model's parameters, only the sampling distribution.

## 3. How shapes change per generated token

B = 1, T = 3, C = 8, V = 100:

```text
input_ids [1, 3] → GPT → logits [1, 3, 100] → logits[:, -1, :] [1, 100] → next_token [1, 1]
```

Append the new token:

```python
input_ids = torch.cat([input_ids, next_token], dim=1)    # [1, 4]
```

The next forward is `[1, 4] → GPT → [1, 4, 100]`; the sequence length grows by one each step, $T \rightarrow T + 1$.

## 4. The generate() method

Add this method inside the `MiniGPT` class:

```python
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
```

Three design points:

1. **`@torch.no_grad()`**: inference needs no gradients, so no graph is kept for backward, which saves memory.
2. **`input_ids[:, -self.max_seq_len:]`**: once the sequence is longer than the context length, keep only the last part. This is a simple context-window truncation, not the long-context extension of real large models.
3. **One token per step**: `torch.cat([input_ids, next_token], dim=1)` makes the new token part of the next forward's input.

## 5. Run test

With the model trained in Phase 5:

```python
model.eval()
prompt = torch.tensor([[10, 20, 30]], device=device)
generated = model.generate(prompt, max_new_tokens=5, temperature=1.0, do_sample=False)
print(generated)    # ideally tensor([[10, 20, 30, 40, 50, 10, 20, 30]])
```

The toy dataset is `10 → 20 → 30 → 40 → 50 → 10 → ...`. If the prediction is wrong, first check that the Phase 5 loss went down and the model is trained enough.

## 6. Prefill and decode

Real GPT inference has two phases; this is the basis for vLLM and Intel XPU kernels later on.

- **Prefill**: process the whole prompt (e.g. `[10, 20, 30, 40]`) at once, `[B, T, C]`, computing the hidden states of every prompt token and building the KV cache.
- **Decode**: generate the next token (e.g. `50`), processing only the new token, `[B, 1, C]`, and reusing the KV cache.

| | Prefill | Decode |
|---|---|---|
| Input | the whole prompt | the new token |
| Query length | usually T | usually 1 |
| KV | builds the prompt KV | reads the history KV and appends new KV |
| Character | massive parallel compute | frequent access to the history KV |
| Typical bottleneck | compute / attention | memory bandwidth |

### 6.1 Why decode does not recompute the history

For the prompt `[10, 20, 30]`, prefill computes in every Transformer layer

$$K_{cache} = [K_1, K_2, K_3],\qquad V_{cache} = [V_1, V_2, V_3]$$

To generate token 40, only the new token's $Q_4, K_4, V_4$ are computed, and

$$K_{cache} = [K_1, K_2, K_3, K_4],\qquad V_{cache} = [V_1, V_2, V_3, V_4],\qquad \mathrm{Attention}(Q_4, K_{cache}, V_{cache})$$

The K/V projections of tokens 10, 20 and 30 are never recomputed. Note that **each Transformer layer keeps its own KV cache**; the layers do not share one.

### 6.2 Shapes in a real model (GQA)

B = 1, T = 4, Hq = 8, Hkv = 2, D = 64 (grouped query attention):

| | Shape |
|---|---|
| Prefill Q | `[1, 8, 4, 64]` |
| Prefill K, V | `[1, 2, 4, 64]` |
| Decode Q_new | `[1, 8, 1, 64]` |
| Decode K_new, V_new | `[1, 2, 1, 64]` |
| K_cache, V_cache | `[1, 2, 5, 64]` |

Decode still has 8 query heads but only 2 KV heads; this is how GQA reduces KV-cache memory. KV cache will be implemented properly in the next phase.

## 7. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | Why does autoregressive generation only need `logits[:, -1, :]`? | the last position predicts the next token | it holds the information of the whole context so far |
| 2 | Lowering the temperature from 1.0 to 0.5 usually... | makes the distribution sharper, favouring high-probability tokens | dividing by a smaller τ widens the gaps between logits |
| 3 | Main purpose of the KV cache? | avoid recomputing the history tokens' K/V at every decode step | their K/V are already known; only the new token's Q/K/V are computed |

Completion checklist:
- [x] implement `generate()`
- [x] generate several new tokens
- [x] understand argmax, sampling and temperature
- [x] understand the difference between prefill and decode
- [x] understand why the KV cache removes repeated computation

## 8. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp06 turns every section into an `assert`; all pass:

| Section | Measured |
|---|---|
| §5 run test (Phase 5 model) | seed 0 gives `[10,20,30,40,50,40,30,40]`, seed 1 `[…,50,38,20,30]`, only seed 2 matches the ideal; the first 5 tokens are always right (see the finding below) |
| §5 fix A | generating with a window of 4 tokens (`input_ids[:, -4:]`): all 3 seeds follow the cycle for 23 tokens |
| §5 fix B | training with `block_size = 16`: all 3 seeds give exactly `[10,20,30,40,50,10,20,30]` |
| §1 | step by step `[10,20,30] → 40`, `[10,20,30,40] → 50`, `[10,20,30,40,50] → 10` |
| §2 | `logits [1,3,100] → [1,100]`; adding token 30 leaves the logits of positions 0/1 unchanged; `softmax([2,1,0.1]) = [0.659, 0.242, 0.099]`; 200k `multinomial` draws give frequencies [0.659, 0.242, 0.099] |
| §2.4 temperature | τ = 0.1 / 0.5 / 0.7 / 1 / 2 / 10 → entropy 0.000 / 0.454 / 0.667 / 0.847 / 1.026 / 1.096, argmax always token 0; parameters unchanged; with `do_sample=False` temperature has no effect; 50 sampled generations give 8 distinct sequences at τ = 0.5 and 50 at τ = 5 |
| §3 | `[1,3] → [1,3,100] → [1,100] → [1,1] → [1,4] → [1,4,100]` |
| §4 | output has no gradient graph; 3 + 30 tokens (longer than 16) work, the window slides; input lengths fed to the model are 3, 4, …, 16, 16, 16 |
| §6 KV cache | per-layer caches (2 layers, different contents), prefill K `[1,2,3,4]`; 5 cached decode steps vs full recompute differ by at most 7.2e-07 and give the same sequence as `generate()`; tokens through the K/V projections per layer for 5 new tokens: 25 without cache, 7 with cache |
| §6.2 GQA | all five shapes match the table; `scaled_dot_product_attention(..., enable_gqa=True)` equals repeating each KV head for 4 query heads; KV cache per token per layer is 1024 values for MHA vs 256 for GQA (4× smaller) |
| §6 bottleneck | a `[T,4096]×[4096,4096]` bf16 Linear does 1.0 FLOP per byte at T = 1 (decode, memory-bound) and 1024 FLOPs per byte at T = 2048 (prefill, compute-bound) |
| §7 | all three questions verified in code |

**Finding (§5).** The lesson's run test only gives `[10,20,30,40,50,10,20,30]` for some seeds. The reason is the Phase 5 setting `block_size = 4`: training only ever uses positions 0–3, so position-embedding rows 4–15 never receive gradient and stay random. The 6th token is predicted from position 4, the first untrained row, and generation goes wrong from there. Two verified fixes:

- **A**: at inference, keep the context window at the trained length (`input_ids[:, -4:]`);
- **B**: train with `block_size` equal to `max_seq_len` (16) so every position row is learned.

In general, a model with learned absolute position embeddings should not be run on sequences longer than the ones it was trained on.

## Next: [Phase 07 — KV Cache From Scratch](phase07_kv_cache.md)

Modify the multi-head attention to support incremental decoding, observe

$$Q: [B, H, 1, D],\qquad K_{cache}, V_{cache}: [B, H, T, D]$$

and compare the compute paths with and without a KV cache. This is the step from a basic Transformer to the core mechanism of modern LLM inference.
