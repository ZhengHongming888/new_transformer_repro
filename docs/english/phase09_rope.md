**English** | [中文](../chinese/phase09_rope.md)

# Phase 09 — RoPE (Rotary Position Embedding)

> Experiment: [`exp09_rope.py`](../../experiments/phase9_rope/exp09_rope.py), output: [`exp09_rope.log`](../../result_logs/exp09_rope.log).

With self-attention, KV cache and GQA in place, RoPE ties them together. It is a key building block of Qwen, Llama, DeepSeek and other modern LLMs.

## 1. Why RoPE

Phase 4 used a **learned positional embedding**:

$$X = \mathrm{TokenEmbedding} + \mathrm{PositionEmbedding}$$

```python
token_emb = self.token_embedding(input_ids)
pos_emb = self.position_embedding(position_ids)
x = token_emb + pos_emb
```

With B = 1, T = 4, d_model = 8 the token embedding is `[1, 4, 8]`, the position embedding `[4, 8]` (broadcast over the batch) and the sum `[1, 4, 8]`. Position information is added to the hidden states before the Transformer blocks.

RoPE works differently: **it adds nothing to X; inside attention it rotates Q and K by an angle that depends on the token position.**

| | Where position enters |
|---|---|
| Learned positional embedding | $X = \mathrm{TokenEmbedding} + \mathrm{PositionEmbedding}$, before the blocks |
| RoPE | $Q'_m = R_m Q_m,\ K'_n = R_n K_n$, inside attention |

## 2. What RoPE does

Start with a 2D vector $x = [x_0, x_1]^T$ and a rotation matrix

$$R(\theta) = \begin{bmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{bmatrix},\qquad x' = R(\theta)\,x$$

$$x'_0 = x_0\cos\theta - x_1\sin\theta,\qquad x'_1 = x_0\sin\theta + x_1\cos\theta$$

Now let the angle depend on the position: token 0 is rotated by 0, token 1 by θ, token 2 by 2θ, token 3 by 3θ, i.e.

$$x'_m = R(m\theta)\,x_m$$

Every token is rotated by an angle set by its own position. That is the core operation of RoPE.

## 3. Why RoPE encodes relative position

Attention is built on the dot product $\mathrm{Score}(m, n) = Q_m^T K_n$. Rotate Q and K:

$$Q'_m = R_m Q_m,\qquad K'_n = R_n K_n$$

$$(Q'_m)^T K'_n = (R_m Q_m)^T (R_n K_n) = Q_m^T R_m^T R_n K_n$$

Rotation matrices satisfy $R_m^T = R_{-m}$, so $R_m^T R_n = R_{n-m}$ and

$$\boxed{(Q'_m)^T K'_n = Q_m^T R_{n-m} K_n}$$

**The attention score now contains the relative distance $n - m$ between the query and the key.** A query at position 5 and a key at 8 are 3 apart, exactly like (10, 13) or (100, 103); RoPE makes attention aware of that relative offset through the properties of rotations.

## 4. Rotating high-dimensional vectors

Real head dimensions are 64, 128, 256 rather than 2. RoPE **splits a D-dimensional vector into D/2 2D pairs and rotates each independently**:

$$x = [x_0, x_1, x_2, x_3, x_4, x_5, x_6, x_7] \;\rightarrow\; (x_0, x_1), (x_2, x_3), (x_4, x_5), (x_6, x_7)$$

Each pair uses its own frequency

$$\theta_i = \mathrm{base}^{-2i/D}$$

D is the head dimension, i the pair index, and `base` is usually 10000 (models can configure other values). At position m pair i is rotated by $\phi_{m,i} = m\theta_i$:

$$x'_{2i} = x_{2i}\cos\phi_{m,i} - x_{2i+1}\sin\phi_{m,i},\qquad x'_{2i+1} = x_{2i}\sin\phi_{m,i} + x_{2i+1}\cos\phi_{m,i}$$

Different pairs turn at different speeds, so the model sees positional relations at several scales at once.

## 5. Tensor shapes

```python
B = 2
Hq = 4
Hkv = 2
T = 8
D = 4
```

| Tensor | Shape |
|---|---|
| Q | `[2, 4, 8, 4]` |
| K | `[2, 2, 8, 4]` |
| V | `[2, 2, 8, 4]` |

Q has 4 heads, K/V only 2 (GQA). RoPE rotates only Q and K; V stays as it is. With D = 4 there are D/2 = 2 pairs per head, and the cosine/sine tensors can be

| Tensor | Shape |
|---|---|
| cos | `[1, 1, 8, 2]` |
| sin | `[1, 1, 8, 2]` |

broadcast over batch and heads. The results are $Q': [2, 4, 8, 4]$ and $K': [2, 2, 8, 4]$: **RoPE does not change the shapes of Q and K.**

## 6. Implementing RoPE in PyTorch

```python
import torch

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
```

A quick test:

```python
B, H, T, D = 2, 4, 8, 4
q = torch.randn(B, H, T, D)
k = torch.randn(B, 2, T, D)
position_ids = torch.arange(T)
print(apply_rope(q, position_ids).shape)    # torch.Size([2, 4, 8, 4])
print(apply_rope(k, position_ids).shape)    # torch.Size([2, 2, 8, 4])
```

Real models usually precompute a cosine/sine cache so that `sin()` and `cos()` are not recomputed in every attention call.

## 7. RoPE with the KV cache

For a prompt of length 4 (positions 0, 1, 2, 3), prefill:

- Q uses positions 0–3;
- K uses positions 0–3;
- K is rotated, then written to the KV cache;
- V is not rotated.

Decoding the next token (position 4):

- the new Q uses position 4;
- the new K uses position 4, is rotated, and is appended to the cache;
- the K already in the cache was rotated before and **must not be rotated again**.

```text
1. Prefill:          K[0:4] → RoPE → KV cache
2. Decode token 4:   Q[4] → RoPE;   K[4] → RoPE → append to cache
3. Attention:        Q[4] with the already rotated K[0:5] in the cache
```

The most common bug is computing `position_ids = torch.arange(T)` during decode, restarting positions from 0. The correct logic:

```python
past_len = past_key.shape[-2]
position_ids = torch.arange(past_len, past_len + new_token_length, device=x.device)
```

With `past_len = 4` and `new_token_length = 1` the new token is at position 4, not 0.

## 8. GPU/XPU execution

Unlike GEMMs, RoPE is mostly elementwise:

1. load Q/K;
2. load cosine/sine;
3. rotate each pair of adjacent dimensions;
4. store the output.

Per pair:

$$y_0 = x_0 c - x_1 s,\qquad y_1 = x_0 s + x_1 c$$

so RoPE is usually not a DPAS-dominated kernel. On Intel Xe consider:

- **Subgroup**: process many vector elements in parallel;
- **GRF**: hold the input pairs, cos/sin and intermediates;
- **Memory coalescing**: keep Q/K reads and writes as contiguous as possible;
- **Fusion**: fuse RoPE into the Q/K projection or the attention kernel to save intermediate reads/writes and kernel launches.

With GQA, Q and K have different head counts, so the kernel must handle the different $H_q$ and $H_{kv}$ layouts correctly. These are reasonable design directions; actual performance depends on the Xe GPU model, tensor layout and implementation.

## 9. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | What does RoPE do to Q and K? | rotates them according to the token position | a position-dependent rotation matrix is applied to Q/K |
| 2 | Why can RoPE express relative position? | because $R_m^T R_n = R_{n-m}$ | multiplying the two rotations leaves only the offset n − m |
| 3 | During decode, what happens to the already rotated K in the cache? | keep it unchanged; rotate only the new token's K | the cached K was rotated at its own position and must not be rotated twice |

Completion: understand the rotation formula, implement `apply_rope()`, and use the right position ids with GQA + KV cache.

## 10. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp09 turns every section into an `assert`; all pass:

| Section | Measured |
|---|---|
| §2 | $R(90°)[1,0] = [0,1]$; the expanded formula matches the matrix; $\lvert[3,4]\rvert = 5$ is preserved; positions 0–3 rotate by 0, θ, 2θ, 3θ |
| §3 | $(R_m q)^T(R_n k) = q^T R_{n-m} k$ (both −0.485337); $R_m^T = R_{-m}$ and $R_m^T R_n = R_{n-m}$; the score is −2.376099 for (5, 8), (10, 13) and (100, 103) alike |
| §4 | D = 8: θ = 1, 0.1, 0.01, 0.001 (pair 0 turns every 6.3 positions, pair 3 every 6283); `apply_rope` equals a block-diagonal rotation of 4 independent pairs and complex multiplication by $e^{im\theta_j}$ |
| §5/6 | Q `[2,4,8,4]`, K `[2,2,8,4]`, cos/sin `[1,1,8,2]`; position 0 is the identity; every pair keeps its length; a precomputed cos/sin table gives the same result |
| §7 KV cache | a RoPE + GQA MiniGPT (no position table): prefill 4 then 6 single-token decodes differ from the full forward by at most 2.4e-07; the cache holds K already rotated at positions 0–9 |
| §7 bugs | re-rotating the cached K every step: off by 0.08; decode positions restarting at 0: off by 0.05 |
| §7 shift | positions 0–9 vs 100–109 give the same logits (2.4e-07): only relative positions matter |
| §7 length | trained on 4-token windows (the Phase 5 setting), cached generation follows the cycle for all 23 tokens in 5/5 seeds; in Phase 6 the learned positional embedding failed after length 5 in 2/3 seeds |
| §8 | per token (d_model 4096, Hq 32, Hkv 8, D 128): RoPE 15,360 FLOPs vs 50,331,648 for the Q/K/V projections (3277×) |
| §9 | all three questions verified in code |

Notes:
- **Two RoPE layouts.** The lesson pairs dimensions `(2i, 2i+1)` (interleaved, as in the original RoFormer / GPT-J). Llama and Qwen code in Hugging Face pairs `(j, j + D/2)` with `rotate_half`. exp09 shows they are the same rotation with the dimensions permuted (difference 0), but applying one layout to weights trained with the other gives wrong results, so check the layout when loading real checkpoints.
- **Length generalisation.** Because RoPE has no position table and attention only sees offsets, the toy model trained on length 4 keeps working at length 23; in the toy task each token depends only on the previous one, so only small offsets matter. Real models still degrade when run far beyond their training context, which is why techniques such as RoPE scaling exist.
- Minor: the lesson's opening table gives the position embedding as `[1, 4, 8]`; in the Phase 4 code it is `[4, 8]` and broadcast over the batch.

## Next: [Phase 10 — Modern GPT Architecture Integration](phase10_modern_gpt.md)

Combine the Transformer, GQA, RoPE and KV cache into one GPT model that is much closer to a real Qwen / Llama.
