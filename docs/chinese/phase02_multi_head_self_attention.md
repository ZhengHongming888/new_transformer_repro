[English](../english/phase02_multi_head_self_attention.md) | **中文**

# Phase 02 — Multi-Head Self-Attention (MHA)

> 整理自 ChatGPT 对话「如何编写 Transformer」Phase 2。对应实验：[`exp02_mha_chatgpt_phase2.py`](../../experiments/phase2_multi_head_self_attention/exp02_mha_chatgpt_phase2.py)，运行结果：[`exp02_mha_chatgpt_phase2.log`](../../result_logs/exp02_mha_chatgpt_phase2.log)。

这是整个项目最重要的阶段。之后研究 Qwen、DeepSeek、GQA、Flash Attention、KV Cache，都会不断回到这里。

本阶段要回答一个问题：**为什么一组 Token 经过 Self-Attention，每个 Token 就能获得其他 Token 的信息？**

## 1. Self-Attention 要解决什么问题

```text
The animal didn't cross the street because it was tired.
```

`it` 指的是 `animal`，模型需要根据上下文判断 `it` 和哪个 Token 相关。
但 Embedding 之后，每个 Token 只有自己的向量 $X = [x_1, x_2, x_3, x_4]$，彼此独立。我们希望：

$$\mathrm{Output}_i = f(x_1, x_2, \ldots, x_T)$$

Self-Attention 的核心思想：**每个 Token 根据自己与其他 Token 的相关程度，决定从其他 Token 获取多少信息。**

## 2. Q、K、V 是什么

可以用搜索系统类比：

| 名称 | 全称 | 直观理解 |
|---|---|---|
| Q | Query | 我现在想找什么信息？ |
| K | Key | 我能提供什么信息？ |
| V | Value | 我实际提供的内容是什么？ |

- Query 和 Key 计算匹配程度；
- 匹配程度经 Softmax 变成 Attention Weights；
- Attention Weights 决定从各个 Value 取多少信息。

$$Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V$$

为什么要三个不同的 Projection？模型要学三种表示：Query 学如何提出需求，Key 学如何表达自己是否匹配，Value 学真正该传递什么。
注意：Q、K、V 不是人为规定的语义，而是训练出来的三个不同 Linear Projection。

## 3. 本阶段的 Tensor Shape

| Parameter | Value |
|---|---:|
| Batch Size (B) | 2 |
| Sequence Length (T) | 4 |
| d_model | 8 |
| n_heads | 2 |
| head_dim | 4 |

输入 $X: [2, 4, 8]$，三个 Projection 的权重 $W_Q, W_K, W_V \in \mathbb{R}^{8 \times 8}$：

```text
X [2,4,8] ── Wq [8,8] ──> Q [2,4,8]
          ── Wk [8,8] ──> K [2,4,8]
          ── Wv [8,8] ──> V [2,4,8]
```

到这里还没有真正计算 Attention。

## 4. Attention Score：为什么要算 Q × Kᵀ

先简化为单个 Head，4 个 Token，每个 Q、K 是 2 维向量：

$$Q = \begin{bmatrix}1&0\\0&1\\1&1\\1&0\end{bmatrix},\qquad K = \begin{bmatrix}1&0\\0&1\\1&1\\0&1\end{bmatrix}$$

转置 K 是为了让每个 Query 和**所有** Key 做点积：

$$S = QK^T,\qquad S_{ij} = Q_i \cdot K_j$$

$$S = \begin{bmatrix}1&0&1&0\\0&1&1&1\\1&1&2&1\\1&0&1&0\end{bmatrix}$$

例如 $S_{1,3} = [1,0]\cdot[1,1] = 1$，$S_{3,3} = [1,1]\cdot[1,1] = 2$。
**Attention Score 就是用点积衡量 Query 与 Key 的相似程度。**

Shape：$Q: [B, T, D]$，$K^T: [B, D, T]$，所以 $QK^T: [B, T, T]$。最后两维 `[4, 4]` 表示 4 个 Query 分别与 4 个 Key 匹配。

## 5. 为什么要除以 √dₖ

$$S = \frac{QK^T}{\sqrt{d_k}}$$

设 Q、K 每个元素独立、均值 0、方差 1，则

$$Q \cdot K = \sum_{i=1}^{d_k} Q_i K_i,\qquad \mathrm{Var}(Q \cdot K) \approx d_k$$

维度越大，Score 波动越大。直接做 `Softmax([10, 20, 30, 40])`，概率会极度集中，Softmax 进入梯度很小的区域。
除以 $\sqrt{d_k}$ 让 Score 方差大致回到 1。例如 $d_k = 64$ 时 $\sqrt{d_k} = 8$。这就是 Scaled Dot-Product Attention 中 Scaling 的来源。

## 6. Softmax：从 Score 到 Attention Weights

暂时忽略 Mask，设

$$S = \begin{bmatrix}2&1&0\\1&3&2\\0&1&2\end{bmatrix},\qquad P_{ij} = \frac{e^{S_{ij}}}{\sum_{j=1}^{T} e^{S_{ij}}}$$

Softmax 按**行**归一化（每个 Query 对应的一整行 Key Score）。第一行 $\mathrm{Softmax}([2,1,0]) \approx [0.665, 0.245, 0.090]$：
从第 1 个 Token 取约 66.5% 的信息，第 2 个约 24.5%，第 3 个约 9%。每行概率和为 1。

## 7. 最后一步：Attention Weights × V

$$P = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right),\qquad \mathrm{Output} = PV$$

设 $P = [0.7, 0.2, 0.1]$，$V = \begin{bmatrix}10&0\\0&10\\10&10\end{bmatrix}$：

$$\mathrm{Output} = 0.7[10,0] + 0.2[0,10] + 0.1[10,10] = [8, 3]$$

这个 Query Token 获得了来自三个 Token 的加权信息。完整流程：

```text
Input X → Q, K, V → Q × Kᵀ（Scores）→ Scale + Mask + Softmax（Weights）→ Weights × V → Attention Output
```

$$\boxed{\mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V}$$

## 8. Causal Mask：为什么 GPT 不能看到未来

GPT 是自回归模型：**当前位置只能读取自己和之前的 Token。** 对 `I love deep learning`：

| | I | love | deep | learning |
|---|:-:|:-:|:-:|:-:|
| **I** | ✓ | ✗ | ✗ | ✗ |
| **love** | ✓ | ✓ | ✗ | ✗ |
| **deep** | ✓ | ✓ | ✓ | ✗ |
| **learning** | ✓ | ✓ | ✓ | ✓ |

$$M = \begin{bmatrix}0&-\infty&-\infty&-\infty\\0&0&-\infty&-\infty\\0&0&0&-\infty\\0&0&0&0\end{bmatrix}$$

用 $-\infty$ 是因为 $e^{-\infty} = 0$，Softmax 后被遮住的位置概率为 0，例如 $\mathrm{Softmax}([2, -\infty, -\infty]) = [1, 0, 0]$。

### 8.1 PyTorch 实现

```python
T = 4
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
# tensor([[False,  True,  True,  True],
#         [False, False,  True,  True],
#         [False, False, False,  True],
#         [False, False, False, False]])
scores = scores.masked_fill(mask, float("-inf"))
```

`True` = 禁止 Attention，`False` = 允许。

## 9. 自己实现 Multi-Head Attention

为什么要多个 Head？不同 Head 可以学到不同的 Attention Pattern（如关注相邻 Token、语义关联、句法关系）——这只是直观例子，实际学到什么由训练决定。

### 9.1 从 Single Head 到 Multi-Head

$d_{model} = 8$，$n_{heads} = 2$，所以 $d_k = 8 / 2 = 4$。$Q: [B, T, 8]$ 拆成 $[B, 2, T, 4]$，K、V 同理。

$$O_h = \mathrm{Attention}(Q_h, K_h, V_h),\qquad O = \mathrm{Concat}(O_1, O_2),\qquad Y = OW_O$$

### 9.2 完整 Shape 变化

| Operation | Tensor Shape |
|---|---|
| Input X | `[2, 4, 8]` |
| Q / K / V Projection | `[2, 4, 8]` |
| Split Heads | `[2, 2, 4, 4]` |
| QKᵀ | `[2, 2, 4, 4]` |
| Softmax | `[2, 2, 4, 4]` |
| Attention × V | `[2, 2, 4, 4]` |
| Merge Heads | `[2, 4, 8]` |
| Output Projection | `[2, 4, 8]` |

最容易错的是 `[B, T, H, D] → [B, H, T, D]`：

```python
q = q.view(B, T, n_heads, head_dim).transpose(1, 2)
```

这样矩阵乘法才会在每个 Head 内部独立进行。

### 9.3 代码（不使用 `F.scaled_dot_product_attention`）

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
        # 1. Q, K, V Projection
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 2. Split Heads: [B, T, C] -> [B, H, T, D]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # 3. QK^T
        scores = q @ k.transpose(-2, -1)
        # 4. Scaling
        scores = scores / math.sqrt(self.head_dim)
        # 5. Causal Mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
        # 6. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 7. Attention @ V
        out = attn_weights @ v
        # 8. Merge Heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # 9. Output Projection
        return self.out_proj(out)
```

### 9.4 运行测试

```python
torch.manual_seed(42)
x = torch.randn(2, 4, 8)
attention = MultiHeadAttention(8, 2)
output = attention(x)
print("Input:", x.shape)        # torch.Size([2, 4, 8])
print("Output:", output.shape)  # torch.Size([2, 4, 8])
```

输入输出 Shape 相同，但数值不同：每个 Token 的输出已经融合了它允许访问的其他 Token 的信息。

## 10. GPU 执行视角

| PyTorch Operation | 底层计算 |
|---|---|
| `q_proj(x)` / `k_proj(x)` / `v_proj(x)` | GEMM |
| `q @ k.transpose()` | Batched GEMM |
| `softmax()` | Reduction + Elementwise |
| `attn_weights @ v` | Batched GEMM |
| `out_proj()` | GEMM |

B = 2、H = 2、T = 4、D = 4 时，QKᵀ 是 `[2,2,4,4] × [2,2,4,4]`，每个 Batch、每个 Head 各有一组独立的矩阵乘。在 Intel XPU 上这些 GEMM 可映射到 DPAS 等矩阵硬件；Softmax 则是对最后一维的 Reduction。

Flash Attention 的核心不是改变数学结果，而是改变数据流和访存：

- 不把完整 Attention Matrix 写入 Global Memory；
- 使用 Q/K/V Tiles；
- 使用 Online Softmax；
- 尽量让中间数据留在寄存器或片上存储。

所以必须先理解原始 Attention。

## 11. 本阶段实验

- **实验 A：改变 Head 数**。`d_model = 8`，分别取 `n_heads = 1 / 2 / 4 / 8`：$d_k = d_{model}/n_{heads}$，输出始终是 `[2, 4, 8]`。
- **实验 B：打印 Attention Weights**。让 forward 同时返回 `attn_weights`，`weights.shape` 应为 `[2, 2, 4, 4]`；第 1 行是 `[1, 0, 0, 0]`（第 1 个 Token 只能看到自己），第 2 行是 `[p, p, 0, 0]`。
- **实验 C：每行概率和**。`weights.sum(dim=-1)` 应全部接近 1，用来检验 Softmax 和 Mask 是否正确。

## 12. 完成标准

- [x] 理解 Q、K、V 的作用
- [x] 能推导 $QK^T$ 的 Shape
- [x] 理解为什么要除以 $\sqrt{d_k}$
- [x] 理解 Softmax 如何生成 Attention Weights
- [x] 理解 Causal Mask 为什么用 $-\infty$
- [x] 独立实现 Multi-Head Attention
- [x] 能解释 `[B,T,C] → [B,H,T,D] → [B,T,C]`

## 13. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp02 把第 4–11 节的每个算例和实验都写成了 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §4 QKᵀ | 与课程矩阵完全一致 |
| §5 √dₖ | d_k = 4/16/64/256 时 Var(q·k) = 4.01 / 15.99 / 64.06 / 256.59，缩放后 ≈ 1.00；`softmax([10,20,30,40])` ≈ [0, 0, 0, 1] |
| §6 Softmax | `softmax([2,1,0])` = [0.6652, 0.2447, 0.0900] |
| §7 PV | [8, 3] |
| §8 Mask | `softmax([2,-inf,-inf])` = [1, 0, 0]，`triu(diagonal=1)` 掩码与课程一致 |
| §9.2 / 9.4 | 10 行 Shape 全部一致，输入输出均为 `[2, 4, 8]` |
| 实验 A | n_heads = 1/2/4/8 → d_k = 8/4/2/1，输出恒为 `[2, 4, 8]` |
| 实验 B | `weights[0,0]` 第 1 行 [1, 0, 0, 0]，第 2 行 [0.4959, 0.5041, 0, 0]，上三角全 0 |
| 实验 C | 每行和全为 1 |
| 额外 | 手写 MHA 与 `F.scaled_dot_product_attention` 最大误差 1.19e-7 |

## 下一步：[Phase 03 — Transformer Block](phase03_transformer_block.md)

把 Attention 放进真正的 Transformer Block，重点：

1. Residual Connection：为什么需要 $x + \mathrm{Attention}(x)$？
2. LayerNorm：为什么需要 Normalization？
3. Pre-LN vs Post-LN 的区别
4. FFN：为什么 Attention 后面还要一个 MLP？
5. GELU：非线性激活在这里做什么？
6. Backpropagation：Residual 如何帮助梯度传播？
