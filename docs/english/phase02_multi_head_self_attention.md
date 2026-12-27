**English** | [中文](../chinese/phase02_multi_head_self_attention.md)

# Phase 02 — Multi-Head Self-Attention (MHA)

> Adapted from Phase 2 of the ChatGPT conversation "How to write a Transformer". Experiment: [`exp02_mha_chatgpt_phase2.py`](../../experiments/phase2_multi_head_self_attention/exp02_mha_chatgpt_phase2.py), output: [`exp02_mha_chatgpt_phase2.log`](../../result_logs/exp02_mha_chatgpt_phase2.log).

This is the most important phase of the project. Qwen, DeepSeek, GQA, Flash Attention and KV cache all keep coming back to it.

The question for this phase: **why does every token gain information from the other tokens after self-attention?**

## 1. What problem self-attention solves

```text
The animal didn't cross the street because it was tired.
```

`it` refers to `animal`, and the model has to work that out from context.
After the embedding, however, every token only has its own vector $X = [x_1, x_2, x_3, x_4]$, independent of the others. We want:

$$\mathrm{Output}_i = f(x_1, x_2, \ldots, x_T)$$

The core idea: **each token decides how much information to take from every other token, based on how related they are.**

## 2. What Q, K and V are

Think of a search system:

| Name | Full name | Intuition |
|---|---|---|
| Q | Query | what am I looking for? |
| K | Key | what can I offer? |
| V | Value | what content do I actually provide? |

- Query and Key compute how well they match;
- the match scores go through softmax and become attention weights;
- the weights decide how much of each Value to take.

$$Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V$$

Why three different projections? The model learns three representations: the query learns how to ask, the key learns how to signal a match, the value learns what to pass on.
Q, K and V have no hand-defined meaning; they are three learned linear projections.

## 3. Tensor shapes for this phase

| Parameter | Value |
|---|---:|
| Batch size (B) | 2 |
| Sequence length (T) | 4 |
| d_model | 8 |
| n_heads | 2 |
| head_dim | 4 |

Input $X: [2, 4, 8]$; projection weights $W_Q, W_K, W_V \in \mathbb{R}^{8 \times 8}$:

```text
X [2,4,8] ── Wq [8,8] ──> Q [2,4,8]
          ── Wk [8,8] ──> K [2,4,8]
          ── Wv [8,8] ──> V [2,4,8]
```

No attention has been computed yet.

## 4. Attention scores: why Q × Kᵀ

Start with a single head, four tokens, 2-dimensional Q and K:

$$Q = \begin{bmatrix}1&0\\0&1\\1&1\\1&0\end{bmatrix},\qquad K = \begin{bmatrix}1&0\\0&1\\1&1\\0&1\end{bmatrix}$$

K is transposed so that every query takes a dot product with **every** key:

$$S = QK^T,\qquad S_{ij} = Q_i \cdot K_j$$

$$S = \begin{bmatrix}1&0&1&0\\0&1&1&1\\1&1&2&1\\1&0&1&0\end{bmatrix}$$

For example $S_{1,3} = [1,0]\cdot[1,1] = 1$ and $S_{3,3} = [1,1]\cdot[1,1] = 2$.
**An attention score is a dot product measuring how similar a query and a key are.**

Shapes: $Q: [B, T, D]$, $K^T: [B, D, T]$, so $QK^T: [B, T, T]$. The last two dims `[4, 4]` mean four queries matched against four keys.

## 5. Why divide by √dₖ

$$S = \frac{QK^T}{\sqrt{d_k}}$$

If every element of Q and K is independent with mean 0 and variance 1, then

$$Q \cdot K = \sum_{i=1}^{d_k} Q_i K_i,\qquad \mathrm{Var}(Q \cdot K) \approx d_k$$

The larger the dimension, the wider the scores. A raw `Softmax([10, 20, 30, 40])` is extremely peaked and pushes softmax into a region with tiny gradients.
Dividing by $\sqrt{d_k}$ brings the variance back to about 1; e.g. $d_k = 64$ gives $\sqrt{d_k} = 8$. This is where the "scaled" in scaled dot-product attention comes from.

## 6. Softmax: from scores to attention weights

Ignoring the mask for now, take

$$S = \begin{bmatrix}2&1&0\\1&3&2\\0&1&2\end{bmatrix},\qquad P_{ij} = \frac{e^{S_{ij}}}{\sum_{j=1}^{T} e^{S_{ij}}}$$

Softmax normalises each **row** (all key scores of one query). The first row gives $\mathrm{Softmax}([2,1,0]) \approx [0.665, 0.245, 0.090]$:
about 66.5% of the information comes from token 1, 24.5% from token 2 and 9% from token 3. Each row sums to 1.

## 7. Last step: attention weights × V

$$P = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right),\qquad \mathrm{Output} = PV$$

With $P = [0.7, 0.2, 0.1]$ and $V = \begin{bmatrix}10&0\\0&10\\10&10\end{bmatrix}$:

$$\mathrm{Output} = 0.7[10,0] + 0.2[0,10] + 0.1[10,10] = [8, 3]$$

This query token now holds a weighted mix from three tokens. The full flow:

```text
Input X → Q, K, V → Q × Kᵀ (scores) → scale + mask + softmax (weights) → weights × V → attention output
```

$$\boxed{\mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V}$$

## 8. Causal mask: why GPT cannot see the future

GPT is autoregressive: **each position may only read itself and earlier tokens.** For `I love deep learning`:

| | I | love | deep | learning |
|---|:-:|:-:|:-:|:-:|
| **I** | ✓ | ✗ | ✗ | ✗ |
| **love** | ✓ | ✓ | ✗ | ✗ |
| **deep** | ✓ | ✓ | ✓ | ✗ |
| **learning** | ✓ | ✓ | ✓ | ✓ |

$$M = \begin{bmatrix}0&-\infty&-\infty&-\infty\\0&0&-\infty&-\infty\\0&0&0&-\infty\\0&0&0&0\end{bmatrix}$$

$-\infty$ is used because $e^{-\infty} = 0$: masked positions get probability 0 after softmax, e.g. $\mathrm{Softmax}([2, -\infty, -\infty]) = [1, 0, 0]$.

### 8.1 PyTorch implementation

```python
T = 4
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
# tensor([[False,  True,  True,  True],
#         [False, False,  True,  True],
#         [False, False, False,  True],
#         [False, False, False, False]])
scores = scores.masked_fill(mask, float("-inf"))
```

`True` = blocked, `False` = allowed.

## 9. Writing multi-head attention ourselves

Why several heads? Different heads can learn different attention patterns (neighbouring tokens, semantic links, syntax). These are only intuitions; what each head learns is decided by training.

### 9.1 From single head to multi-head

$d_{model} = 8$, $n_{heads} = 2$, so $d_k = 8 / 2 = 4$. $Q: [B, T, 8]$ is split into $[B, 2, T, 4]$; same for K and V.

$$O_h = \mathrm{Attention}(Q_h, K_h, V_h),\qquad O = \mathrm{Concat}(O_1, O_2),\qquad Y = OW_O$$

### 9.2 Full shape flow

| Operation | Tensor shape |
|---|---|
| Input X | `[2, 4, 8]` |
| Q / K / V projection | `[2, 4, 8]` |
| Split heads | `[2, 2, 4, 4]` |
| QKᵀ | `[2, 2, 4, 4]` |
| Softmax | `[2, 2, 4, 4]` |
| Attention × V | `[2, 2, 4, 4]` |
| Merge heads | `[2, 4, 8]` |
| Output projection | `[2, 4, 8]` |

The easiest step to get wrong is `[B, T, H, D] → [B, H, T, D]`:

```python
q = q.view(B, T, n_heads, head_dim).transpose(1, 2)
```

Only then does the matrix multiply run independently inside each head.

### 9.3 Code (without `F.scaled_dot_product_attention`)

```python
import math
import torch
import torch.nn as nn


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

    def forward(self, x):
        B, T, C = x.shape
        # 1. Q, K, V projection
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 2. Split heads: [B, T, C] -> [B, H, T, D]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # 3. QK^T
        scores = q @ k.transpose(-2, -1)
        # 4. Scaling
        scores = scores / math.sqrt(self.head_dim)
        # 5. Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
        # 6. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 7. Attention @ V
        out = attn_weights @ v
        # 8. Merge heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # 9. Output projection
        return self.out_proj(out)
```

### 9.4 Run test

```python
torch.manual_seed(42)
x = torch.randn(2, 4, 8)
attention = MultiHeadAttention(8, 2)
output = attention(x)
print("Input:", x.shape)        # torch.Size([2, 4, 8])
print("Output:", output.shape)  # torch.Size([2, 4, 8])
```

Input and output have the same shape but different values: every token's output now mixes in the tokens it is allowed to see.

## 10. GPU execution view

| PyTorch operation | Underlying compute |
|---|---|
| `q_proj(x)` / `k_proj(x)` / `v_proj(x)` | GEMM |
| `q @ k.transpose()` | batched GEMM |
| `softmax()` | reduction + elementwise |
| `attn_weights @ v` | batched GEMM |
| `out_proj()` | GEMM |

With B = 2, H = 2, T = 4, D = 4, QKᵀ is `[2,2,4,4] × [2,2,4,4]`: an independent matrix multiply for every batch and head. On Intel XPU these GEMMs can map onto matrix hardware such as DPAS; softmax is a reduction over the last dimension.

Flash Attention does not change the math; it changes the data flow and memory access:

- the full attention matrix is never written to global memory;
- Q/K/V are processed in tiles;
- online softmax is used;
- intermediates stay in registers or on-chip memory as much as possible.

That is why the plain attention has to be understood first.

## 11. Experiments for this phase

- **Experiment A: change the number of heads.** With `d_model = 8`, try `n_heads = 1 / 2 / 4 / 8`: $d_k = d_{model}/n_{heads}$ and the output stays `[2, 4, 8]`.
- **Experiment B: print the attention weights.** Return `attn_weights` from forward; `weights.shape` should be `[2, 2, 4, 4]`, row 1 is `[1, 0, 0, 0]` (token 1 only sees itself) and row 2 is `[p, p, 0, 0]`.
- **Experiment C: row sums.** `weights.sum(dim=-1)` should be all ones, a quick check that softmax and the mask are correct.

## 12. Completion checklist

- [x] understand the roles of Q, K and V
- [x] derive the shape of $QK^T$
- [x] understand why we divide by $\sqrt{d_k}$
- [x] understand how softmax produces attention weights
- [x] understand why the causal mask uses $-\infty$
- [x] implement multi-head attention independently
- [x] explain `[B,T,C] → [B,H,T,D] → [B,T,C]`

## 13. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp02 turns every worked example and experiment of sections 4–11 into an `assert`; all pass:

| Section | Measured |
|---|---|
| §4 QKᵀ | identical to the lesson's matrix |
| §5 √dₖ | for d_k = 4/16/64/256, Var(q·k) = 4.01 / 15.99 / 64.06 / 256.59, ≈ 1.00 after scaling; `softmax([10,20,30,40])` ≈ [0, 0, 0, 1] |
| §6 Softmax | `softmax([2,1,0])` = [0.6652, 0.2447, 0.0900] |
| §7 PV | [8, 3] |
| §8 Mask | `softmax([2,-inf,-inf])` = [1, 0, 0]; the `triu(diagonal=1)` mask matches the lesson |
| §9.2 / 9.4 | all 10 shape rows match; input and output are both `[2, 4, 8]` |
| Experiment A | n_heads = 1/2/4/8 → d_k = 8/4/2/1, output always `[2, 4, 8]` |
| Experiment B | `weights[0,0]` row 1 [1, 0, 0, 0], row 2 [0.4959, 0.5041, 0, 0], upper triangle all 0 |
| Experiment C | every row sums to 1 |
| Extra | hand-written MHA vs `F.scaled_dot_product_attention`: max difference 1.19e-7 |

## Next: [Phase 03 — Transformer Block](phase03_transformer_block.md)

Put attention into a real Transformer block. Key questions:

1. Residual connection: why $x + \mathrm{Attention}(x)$?
2. LayerNorm: why normalise?
3. Pre-LN vs Post-LN
4. FFN: why an MLP after attention?
5. GELU: what does the non-linearity do here?
6. Backpropagation: how does the residual help gradients flow?
