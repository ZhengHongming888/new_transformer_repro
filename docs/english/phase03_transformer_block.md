**English** | [中文](../chinese/phase03_transformer_block.md)

# Phase 03 — Transformer Block

> Adapted from Phase 3 of the ChatGPT conversation "How to write a Transformer". Experiment: [`exp03_transformer_block.py`](../../experiments/phase3_transformer_block/exp03_transformer_block.py), output: [`exp03_transformer_block.log`](../../result_logs/exp03_transformer_block.log).

Phase 2 implemented multi-head self-attention. This phase answers: **why does attention need residual connections, LayerNorm and an FFN after it?**
Together with attention, these three make up a complete Transformer layer.

## 1. Overall structure (Pre-LN)

```text
x ──┬──> LayerNorm ──> Multi-Head Attention ──> (+) ──> x₁ ──┬──> LayerNorm ──> FFN ──> (+) ──> y
    └───────────────── residual ───────────────────┘        └──────── residual ─────────┘
```

$$x_1 = x + \mathrm{Attention}(\mathrm{LN}(x)),\qquad y = x_1 + \mathrm{FFN}(\mathrm{LN}(x_1))$$

- LN: layer normalization
- Attention: the multi-head attention from Phase 2
- FFN: feed forward network
- Residual: add the original input back to the result

In one line:

$$\boxed{y = x + \mathrm{Attention}(\mathrm{LN}(x)) + \mathrm{FFN}\big(\mathrm{LN}(x + \mathrm{Attention}(\mathrm{LN}(x)))\big)}$$

The FFN's input is $x_1$, already updated by the attention residual.

## 2. Residual connection

A plain network $y = F(x)$ maps input to output directly. As depth grows, training may suffer from vanishing or exploding gradients and hard optimisation.
The residual idea: **do not rebuild the output from scratch; only learn what needs to change.**

$$\boxed{y = x + F(x)}$$

x is the original input, F(x) the learned change, y the updated output.

### 2.1 Example

$x = [1, 2, 3, 4]$ and attention gives $F(x) = [0.1, 0.2, -0.1, 0.3]$, so $y = [1.1, 2.2, 2.9, 4.3]$.
The original information is kept, with the new information from other tokens added on top.

### 2.2 Why it matters for backpropagation

$$\frac{\partial y}{\partial x} = 1 + \frac{\partial F(x)}{\partial x}$$

That **1** is a direct gradient path. Without the residual, $\frac{\partial y}{\partial x} = \frac{\partial F(x)}{\partial x}$ and the gradient must pass entirely through F; in a deep network many Jacobians are multiplied together and the gradient can shrink or become unstable. The residual provides an identity path, which is why modern deep Transformers use it everywhere.

### 2.3 PyTorch

```python
x = x + attention_output
```

That simple, yet essential for training deep networks stably.

## 3. LayerNorm

Attention and the FFN keep changing a token's feature values (a hidden state might become $[10, 20, 30, 40]$), and the distribution can drift over many layers.
LayerNorm normalises **each token's own hidden dimension**, **not across different tokens**.

### 3.1 Formula

For $x = [x_1, \ldots, x_C]$:

$$\mu = \frac{1}{C}\sum_{i=1}^{C} x_i,\qquad \sigma^2 = \frac{1}{C}\sum_{i=1}^{C}(x_i - \mu)^2,\qquad \hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$$

$$\boxed{y_i = \gamma_i \hat{x}_i + \beta_i}$$

γ is a learnable scale, β a learnable bias, ε avoids division by zero. Why γ and β? The normalised distribution is not necessarily the best one for the network, so it learns its own scale and shift.

### 3.2 By hand

$x = [1, 2, 3, 4]$:

$$\mu = 2.5,\qquad \sigma^2 = \frac{(-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2}{4} = 1.25$$

$$\hat{x} = \frac{x - 2.5}{\sqrt{1.25 + \epsilon}} \approx [-1.342, -0.447, 0.447, 1.342]$$

With $\gamma = [1,1,1,1]$ and $\beta = [0,0,0,0]$ (the initial values in `nn.LayerNorm`) the output is exactly this vector.

### 3.3 PyTorch

```python
x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
ln = nn.LayerNorm(4)      # normalise the 4 features of the last dimension
y = ln(x)
```

For input `[2, 4, 8]`, `nn.LayerNorm(8)` normalises the 8 features of every batch and token separately; the shape is unchanged: `[2, 4, 8] → [2, 4, 8]`.

## 4. Pre-LN vs Post-LN

You will meet both when reading Qwen, DeepSeek and other model code.

**Post-LN** (original Transformer): attention, then residual, then LayerNorm.

$$x_1 = \mathrm{LN}(x + \mathrm{Attention}(x)),\qquad y = \mathrm{LN}(x_1 + \mathrm{FFN}(x_1))$$

**Pre-LN** (used here): LayerNorm, then attention, then residual.

$$x_1 = x + \mathrm{Attention}(\mathrm{LN}(x)),\qquad y = x_1 + \mathrm{FFN}(\mathrm{LN}(x_1))$$

| | Pre-LN | Post-LN |
|---|---|---|
| LayerNorm position | before the sublayer | after the sublayer |
| Gradient path | more direct (no LN on the residual stream) | passes through LayerNorm at every layer |
| Deep-network training | usually easier to keep stable | usually more sensitive to initialisation and training settings (e.g. warm-up) |
| Modern GPT | common | less common |

Pre-LN keeps a direct residual gradient path, which makes a GPT-style decoder easier to train. Pre-LN is not better than Post-LN in every setting, though.

## 5. FFN: why an MLP after attention

| Module | Main role |
|---|---|
| Attention | token mixing (exchange information between tokens) |
| FFN | feature transformation (non-linear transform of each token's features) |

### 5.1 Formula

$$\boxed{\mathrm{FFN}(x) = W_2 \cdot \mathrm{ReLU}(W_1 x + b_1) + b_2}$$

With $d_{model} = 8$ and $d_{ff} = 4 \times d_{model} = 32$ the flow is $8 \rightarrow 32 \rightarrow 8$:

```text
Input 8 ──Linear 1──> 32 ──GELU / ReLU──> 32 ──Linear 2──> Output 8
```

Why expand and then shrink? Each token's representation is mapped into a higher-dimensional space, the activation adds non-linearity, and the result is projected back, so the model can learn richer feature transformations.

### 5.2 Tensor shapes

| Step | Shape |
|---|---|
| Input | `[2, 4, 8]` |
| `nn.Linear(8, 32)` | `[2, 4, 32]` |
| GELU | `[2, 4, 32]` |
| `nn.Linear(32, 8)` | `[2, 4, 8]` |

The FFN does not change the tensor shape.

### 5.3 ReLU vs GELU

$$\mathrm{ReLU}(x) = \max(0, x),\qquad \mathrm{GELU}(x) = x\,\Phi(x)$$

$\Phi(x)$ is the CDF of the standard normal distribution. GELU is a smooth non-linearity and common in GPT-family models.

## 6. Putting it together

### 6.1 Code (reusing Phase 2's `MultiHeadAttention`)

```python
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        # Attention
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
        # Feed forward
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        # 1. Pre-LN attention + residual
        x = x + self.attention(self.ln1(x))
        # 2. Pre-LN FFN + residual
        x = x + self.ffn(self.ln2(x))
        return x
```

### 6.2 Run test

```python
x = torch.randn(2, 4, 8)
block = TransformerBlock(d_model=8, n_heads=2, d_ff=32)
y = block(x)
print("Input:", x.shape)    # torch.Size([2, 4, 8])
print("Output:", y.shape)   # torch.Size([2, 4, 8])
```

## 7. GPU/XPU execution view

For $X: [B, T, C] = [2, 4, 8]$ one block runs:

1. **LayerNorm 1**: mean / variance reduction over each token's 8 features
2. **QKV projection**: three Linear layers, GEMM
3. **Attention**: QKᵀ → scaling → mask → softmax → PV
4. **Output projection**: GEMM, project the heads back to the hidden dimension
5. **Residual add**: elementwise addition
6. **LayerNorm 2**: another reduction
7. **FFN**: GEMM → GELU → GEMM
8. **Residual add**: the new hidden states

| Operation | Compute type | Intel XPU focus |
|---|---|---|
| LayerNorm | reduction | subgroup, GRF |
| QKV projection | GEMM | DPAS, memory bandwidth |
| QKᵀ | GEMM | DPAS, tiling |
| Softmax | reduction | GRF, SLM |
| PV | GEMM | DPAS, tiling |
| FFN | GEMM | DPAS, GRF |
| Residual | elementwise | memory bandwidth |

For a tiny model, GPU/XPU kernel-launch overhead can outweigh the compute itself; only large models really show the differences in GEMM, memory traffic and kernel fusion.

## 8. Which costs more: attention or FFN?

With sequence length T, hidden size C and FFN size 4C, ignoring batch, heads, bias and activations:

| Part | Main matmuls | Relative cost |
|---|---|---|
| Attention | QKV projection $3TC^2$ + output projection $TC^2$ + QKᵀ $T^2C$ + PV $T^2C$ | $\propto 4TC^2 + 2T^2C$ |
| FFN | $TC(4C) + (4TC)C$ | $\propto 8TC^2$ |

- short sequences: the FFN can cost more than attention;
- long sequences: the $T^2C$ attention terms grow in importance. They are equal at $T = 2C$.

So kernel optimisation for modern LLMs must care about the FFN as well as attention.

## 9. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | Order of the attention part in Pre-LN? | LayerNorm → attention → residual | normalise the input, run attention, then add the original input |
| 2 | Input `[2,4,8]`, FFN Linear(8,32) → GELU → Linear(32,8): output shape? | `[2, 4, 8]` | expands to 32 in the middle and projects back to 8 |
| 3 | One key advantage of the residual connection? | a more direct gradient path | the gradient of $y = x + F(x)$ contains an identity term |

## 10. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp03 turns every worked example and claim into an `assert`; all pass:

| Section | Measured |
|---|---|
| §1 | `block(x)` equals both the two-step and the one-line formula exactly (difference 0) |
| §2.1 | $[1,2,3,4] + [0.1,0.2,-0.1,0.3] = [1.1, 2.2, 2.9, 4.3]$ |
| §2.2 | autograd gives $\frac{\partial y}{\partial x} - \frac{\partial F}{\partial x} = I$; in a 50-layer Linear+Tanh stack the input gradient is 1.5e-14 without residuals (vanished) and 2.8e+02 with them |
| §3 | μ = 2.5, σ² = 1.25, x̂ = [-1.3416, -0.4472, 0.4472, 1.3416], same as `nn.LayerNorm`; with γ=2, β=[1,0,0,-1] $y = \gamma\hat{x} + \beta$ holds; `LN([10,20,30,40])` equals `LN([1,2,3,4])` (scale removed); on `[2,4,8]` every token has mean 0 and variance 1, no normalisation across tokens |
| §4 | with both sublayers outputting 0, the Pre-LN block is the identity (Jacobian = I) while Post-LN outputs LN(LN(x)) with a Jacobian of rank 6/8; a random Pre-LN block always has Jacobian I + sublayer Jacobian |
| §5 | shapes `[2,4,8] → [2,4,32] → [2,4,32] → [2,4,8]`, 552 parameters; changing only token 3 changes only token 3's FFN output; GELU matches $x\Phi(x)$ |
| §6.2 | input and output both `[2,4,8]`; 872 parameters = attention 288 + FFN 552 + 2 × LayerNorm 32; changing the last token leaves the first three outputs unchanged (still causal) |
| §7 | execution order recorded by forward hooks: ln1 → q/k/v_proj → out_proj → ln2 → fc1 → gelu → fc2 |
| §8 | with C = 256, matmul FLOPs measured by `FlopCounterMode` equal $2(4TC^2 + 2T^2C)$ and $2 \cdot 8TC^2$ exactly; FFN is larger at T = 64/256, equal at T = 512, attention is larger at T = 1024/2048 |
| §9 | all three questions verified in code |

Note on §4 ("Pre-LN is easier to keep stable"): measuring per-layer gradient norms at initialisation in 24–48 layer stacks, Pre-LN and Post-LN differ by less than about 2×, which on its own proves little. The stability gap mainly shows up during training (learning rate, warm-up), so exp03 checks the part that holds exactly: the Pre-LN Jacobian contains an identity term and the Post-LN one does not.

## Next: [Phase 04 — Build a Complete GPT](phase04_complete_gpt.md)

Stack Transformer blocks into a complete GPT:

1. Token embedding: how does a token ID become a hidden state?
2. Positional embedding: how does the model know positions?
3. Transformer layers: why stack many?
4. Final LayerNorm: why one more normalisation at the end?
5. LM head: how does a hidden state become vocabulary logits?
6. Weight tying: why do the embedding and the LM head sometimes share weights?

$$\mathrm{Input\ IDs} \rightarrow \mathrm{Embedding} \rightarrow N \times \mathrm{TransformerBlock} \rightarrow \mathrm{LM\ Head} \rightarrow \mathrm{Logits}$$
