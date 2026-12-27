[English](../english/phase01_tensor_fundamentals.md) | **中文**

# Phase 01 — PyTorch & Tensor 基础

> 整理自 ChatGPT 对话「如何编写 Transformer」Phase 1。对应实验：[`exp01_embedding_linear.py`](../../experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py)，运行结果：[`exp01_embedding_linear.log`](../../result_logs/exp01_embedding_linear.log)。

后面学 GQA、MoE、KV Cache、Flash Attention 和 XPU Kernel 时，绝大部分问题都能追溯到 **Tensor Shape**。所以先把最基础的两个模块 `nn.Embedding` 和 `nn.Linear` 吃透。

## 1. 三个符号

| 符号 | 含义 | 本阶段取值 |
|---|---|---:|
| B | Batch Size | 2 |
| T | Sequence Length | 4 |
| C | Hidden Dimension | 8 |

模型故意做得很小，方便手算。输入：

```python
tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
])
```

$$X = [B, T] = [2, 4]$$

Batch 里有 2 条句子，每条 4 个 Token，每个数字是一个 Token ID。**Token ID 只是整数，本身不含语义。**

## 2. Token Embedding：从 Token ID 到 Vector

Transformer 不能直接用 Token ID 做语义计算，需要把每个 ID 映射成一个向量。设 vocab_size = 100、d_model = 8，Embedding 矩阵为：

$$E \in \mathbb{R}^{100 \times 8}$$

```python
embedding = nn.Embedding(num_embeddings=100, embedding_dim=8)
x = embedding(tokens)
print(x.shape)          # torch.Size([2, 4, 8])
```

$$X = \mathrm{Embedding}(\mathrm{TokenIDs}),\qquad [2, 4] \rightarrow [2, 4, 8]$$

为什么多了一维？每个 Token ID 被换成一个 8 维向量：2 个 Batch × 4 个 Token × 每个 Token 8 个 Feature。

## 3. nn.Linear：理解矩阵乘法

这是后面 Q、K、V Projection 的基础。

```python
linear = nn.Linear(8, 16)
y = linear(x)
print(y.shape)          # torch.Size([2, 4, 16])
```

PyTorch 的 Linear 本质是：

$$Y = XW^T + b,\qquad X: [B, T, C_{in}],\quad W: [C_{out}, C_{in}]$$

$$[2, 4, 8] \times [8, 16] = [2, 4, 16]$$

注意 `nn.Linear(8, 16)` 的 Weight **存储形状是 `[16, 8]`**（`[out_features, in_features]`），计算时用它的转置。之后的

```python
q = self.q_proj(x)
k = self.k_proj(x)
v = self.v_proj(x)
```

就是三个 Linear 分别对 X 做矩阵变换。

## 4. 第一个 PyTorch 实验

先不写 Attention，先验证自己真正理解了 Embedding 和 Linear。课程给出的代码：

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

预期输出：

```text
Input: torch.Size([2, 4])
Embedding: torch.Size([2, 4, 8])
Linear: torch.Size([2, 4, 16])
Embedding Weight: torch.Size([100, 8])
Linear Weight: torch.Size([16, 8])
```

repo 里的 exp01 在此基础上增加了 `assert` 自检：

- Embedding 就是查表：`x == embedding.weight[tokens]`，`x[0,0] == embedding.weight[10]`
- Linear 就是 `y == x @ linear.weight.T + linear.bias`
- 参数量：Embedding 800 = 100 × 8；Linear 144 = 8 × 16 + 16；Linear FLOPs 2048 = 2 × B·T × C_in × C_out

## 5. GPU 执行视角

**Embedding** 本质是一次 Lookup，从 Embedding 矩阵里读出对应的行，不是大型矩阵乘法：

$$X_{b,t,:} = E_{\mathrm{TokenID}_{b,t},\,:}$$

**Linear** 本质是 GEMM（General Matrix Multiplication）：$Y = XW^T + b$。在 Intel XPU 上：

1. 从 Global Memory 读取 Input X 和 Weight
2. 执行矩阵乘法，视数据类型和硬件能力可能使用 DPAS 矩阵指令
3. 把结果写回 Memory

后面研究 Attention Kernel 时会反复遇到这种计算模式。

## 6. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | Batch Size 从 2 改成 4，Embedding 输出 Shape？ | `[4, 4, 8]` | 只有 Batch 维变化，T 和 C 不变 |
| 2 | `nn.Linear(8, 32)` 作用在 `[2, 4, 8]` 上，输出？ | `[2, 4, 32]` | Linear 只改变最后一维：8 → 32 |
| 3 | `nn.Linear(8, 16)` 的 Weight Shape？ | `[16, 8]` | PyTorch Linear Weight 是 `[out_features, in_features]`，不是 `[8, 16]` |

三题都在 exp01 里用代码验证通过。

## 7. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

```text
Input: torch.Size([2, 4])
Embedding: torch.Size([2, 4, 8])
Linear: torch.Size([2, 4, 16])
Embedding Weight: torch.Size([100, 8])
Linear Weight: torch.Size([16, 8])
Q1 [4, 4, 8]   Q2 [2, 4, 32]   Q3 [16, 8]
EXP01 PASS: embedding lookup and y = xW^T + b verified
```

## 下一步

[Phase 02 — Multi-Head Self-Attention (MHA)](phase02_multi_head_self_attention.md)：不调用 `F.scaled_dot_product_attention()`，自己从零写 Multi-Head Self-Attention。
