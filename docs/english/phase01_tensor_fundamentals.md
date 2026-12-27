**English** | [中文](../chinese/phase01_tensor_fundamentals.md)

# Phase 01 — PyTorch & Tensor Fundamentals

> Adapted from Phase 1 of the ChatGPT conversation "How to write a Transformer". Experiment: [`exp01_embedding_linear.py`](../../experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py), output: [`exp01_embedding_linear.log`](../../result_logs/exp01_embedding_linear.log).

When you later study GQA, MoE, KV cache, Flash Attention and XPU kernels, most questions trace back to **tensor shapes**. So we start by fully understanding the two most basic modules, `nn.Embedding` and `nn.Linear`.

## 1. Three symbols

| Symbol | Meaning | Value here |
|---|---|---:|
| B | batch size | 2 |
| T | sequence length | 4 |
| C | hidden dimension | 8 |

The model is deliberately tiny so we can compute by hand. Input:

```python
tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
])
```

$$X = [B, T] = [2, 4]$$

Two sentences in the batch, four tokens each, every number is a token ID. **A token ID is just an integer and carries no meaning by itself.**

## 2. Token embedding: from token ID to vector

A Transformer cannot compute meaning from raw IDs, so each ID is mapped to a vector. With vocab_size = 100 and d_model = 8 the embedding matrix is:

$$E \in \mathbb{R}^{100 \times 8}$$

```python
embedding = nn.Embedding(num_embeddings=100, embedding_dim=8)
x = embedding(tokens)
print(x.shape)          # torch.Size([2, 4, 8])
```

$$X = \mathrm{Embedding}(\mathrm{TokenIDs}),\qquad [2, 4] \rightarrow [2, 4, 8]$$

Why one more dimension? Each token ID is replaced by an 8-dimensional vector: 2 batches × 4 tokens × 8 features per token.

## 3. nn.Linear: matrix multiplication

This is the basis of the later Q, K, V projections.

```python
linear = nn.Linear(8, 16)
y = linear(x)
print(y.shape)          # torch.Size([2, 4, 16])
```

A PyTorch Linear layer computes:

$$Y = XW^T + b,\qquad X: [B, T, C_{in}],\quad W: [C_{out}, C_{in}]$$

$$[2, 4, 8] \times [8, 16] = [2, 4, 16]$$

Note that the weight of `nn.Linear(8, 16)` is **stored as `[16, 8]`** (`[out_features, in_features]`) and transposed during the computation. Later,

```python
q = self.q_proj(x)
k = self.k_proj(x)
v = self.v_proj(x)
```

are simply three Linear layers transforming X.

## 4. The first PyTorch experiment

No attention yet; first confirm that Embedding and Linear are really understood. The lesson's code:

```python
import torch
import torch.nn as nn

B, T, C = 2, 4, 8
vocab_size = 100

tokens = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]])
print("Input:", tokens.shape)

embedding = nn.Embedding(vocab_size, C)
x = embedding(tokens)
print("Embedding:", x.shape)

linear = nn.Linear(C, 16)
y = linear(x)
print("Linear:", y.shape)

print("Embedding Weight:", embedding.weight.shape)
print("Linear Weight:", linear.weight.shape)

print("Input X:", x[0, 0])
print("Output Y:", y[0, 0])
```

Expected output:

```text
Input: torch.Size([2, 4])
Embedding: torch.Size([2, 4, 8])
Linear: torch.Size([2, 4, 16])
Embedding Weight: torch.Size([100, 8])
Linear Weight: torch.Size([16, 8])
```

exp01 in this repo adds `assert` self-checks on top:

- Embedding is a lookup: `x == embedding.weight[tokens]`, `x[0,0] == embedding.weight[10]`
- Linear is `y == x @ linear.weight.T + linear.bias`
- Parameter counts: Embedding 800 = 100 × 8; Linear 144 = 8 × 16 + 16; Linear FLOPs 2048 = 2 × B·T × C_in × C_out

## 5. GPU execution view

**Embedding** is a lookup that reads the matching rows of the embedding matrix; it is not a large matrix multiply:

$$X_{b,t,:} = E_{\mathrm{TokenID}_{b,t},\,:}$$

**Linear** is a GEMM (general matrix multiplication), $Y = XW^T + b$. On Intel XPU:

1. read input X and the weight from global memory
2. run the matrix multiply, possibly with DPAS matrix instructions depending on dtype and hardware
3. write the result back to memory

This pattern keeps coming back when we study attention kernels.

## 6. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | Batch size 2 → 4: embedding output shape? | `[4, 4, 8]` | only the batch dimension changes; T and C stay |
| 2 | `nn.Linear(8, 32)` on `[2, 4, 8]`: output? | `[2, 4, 32]` | Linear only changes the last dimension: 8 → 32 |
| 3 | Weight shape of `nn.Linear(8, 16)`? | `[16, 8]` | PyTorch stores `[out_features, in_features]`, not `[8, 16]` |

All three are verified in code by exp01.

## 7. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

```text
Input: torch.Size([2, 4])
Embedding: torch.Size([2, 4, 8])
Linear: torch.Size([2, 4, 16])
Embedding Weight: torch.Size([100, 8])
Linear Weight: torch.Size([16, 8])
Q1 [4, 4, 8]   Q2 [2, 4, 32]   Q3 [16, 8]
EXP01 PASS: embedding lookup and y = xW^T + b verified
```

## Next

[Phase 02 — Multi-Head Self-Attention (MHA)](phase02_multi_head_self_attention.md): write multi-head self-attention from scratch without calling `F.scaled_dot_product_attention()`.
