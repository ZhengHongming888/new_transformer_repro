[English](../english/phase03_transformer_block.md) | **中文**

# Phase 03 — Transformer Block

> 整理自 ChatGPT 对话「如何编写 Transformer」Phase 3。对应实验：[`exp03_transformer_block.py`](../../experiments/phase3_transformer_block/exp03_transformer_block.py)，运行结果：[`exp03_transformer_block.log`](../../result_logs/exp03_transformer_block.log)。

Phase 2 已经实现了 Multi-Head Self-Attention。本阶段回答：**为什么 Attention 后面还需要 Residual Connection、LayerNorm 和 FFN？**
这三个组件加上 Attention，就是一个完整的 Transformer Layer。

## 1. Transformer Block 的整体结构（Pre-LN）

```text
x ──┬──> LayerNorm ──> Multi-Head Attention ──> (+) ──> x₁ ──┬──> LayerNorm ──> FFN ──> (+) ──> y
    └───────────────── residual ───────────────────┘        └──────── residual ─────────┘
```

$$x_1 = x + \mathrm{Attention}(\mathrm{LN}(x)),\qquad y = x_1 + \mathrm{FFN}(\mathrm{LN}(x_1))$$

- LN：Layer Normalization
- Attention：Phase 2 的 Multi-Head Attention
- FFN：Feed Forward Network
- Residual：把原始输入加回计算结果

写成一行：

$$\boxed{y = x + \mathrm{Attention}(\mathrm{LN}(x)) + \mathrm{FFN}\big(\mathrm{LN}(x + \mathrm{Attention}(\mathrm{LN}(x)))\big)}$$

FFN 的输入是经过 Attention Residual 更新后的 $x_1$。

## 2. Residual Connection：为什么需要残差连接

普通网络 $y = F(x)$ 直接把输入变成输出。层数加深后，训练可能出现梯度消失、梯度爆炸和优化困难。
Residual 的想法：**不让网络重新构造输出，只学需要修改的部分。**

$$\boxed{y = x + F(x)}$$

x 是原始输入，F(x) 是网络学到的变化量，y 是更新后的输出。

### 2.1 例子

$x = [1, 2, 3, 4]$，Attention 算出 $F(x) = [0.1, 0.2, -0.1, 0.3]$，则 $y = [1.1, 2.2, 2.9, 4.3]$。
原来的信息没有丢，只是叠加了 Attention 从其他 Token 拿到的新信息。

### 2.2 为什么对 Backpropagation 很重要

$$\frac{\partial y}{\partial x} = 1 + \frac{\partial F(x)}{\partial x}$$

这个 **1** 是一条直接的梯度通路。没有 Residual 时 $\frac{\partial y}{\partial x} = \frac{\partial F(x)}{\partial x}$，梯度必须完全穿过 F；网络很深时连乘许多 Jacobian，梯度可能越来越小或不稳定。Residual 提供 Identity Path，所以现代深层 Transformer 普遍使用它。

### 2.3 PyTorch 实现

```python
x = x + attention_output
```

就这么简单，但对深层网络的训练稳定性非常重要。

## 3. LayerNorm：为什么需要归一化

Attention 和 FFN 会不断改变 Token 的 Feature 数值（例如某个 Hidden State 变成 $[10, 20, 30, 40]$），多层之后分布可能漂移。
LayerNorm 对**每个 Token 自己的 Hidden Dimension** 做归一化，而**不是在不同 Token 之间**归一化。

### 3.1 公式

对 $x = [x_1, \ldots, x_C]$：

$$\mu = \frac{1}{C}\sum_{i=1}^{C} x_i,\qquad \sigma^2 = \frac{1}{C}\sum_{i=1}^{C}(x_i - \mu)^2,\qquad \hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$$

$$\boxed{y_i = \gamma_i \hat{x}_i + \beta_i}$$

γ 是可学习的 Scale，β 是可学习的 Bias，ε 防止除零。为什么还要 γ 和 β？归一化后的分布不一定最适合网络，模型可以自己学合适的缩放和平移。

### 3.2 手算

$x = [1, 2, 3, 4]$：

$$\mu = 2.5,\qquad \sigma^2 = \frac{(-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2}{4} = 1.25$$

$$\hat{x} = \frac{x - 2.5}{\sqrt{1.25 + \epsilon}} \approx [-1.342, -0.447, 0.447, 1.342]$$

若 $\gamma = [1,1,1,1]$、$\beta = [0,0,0,0]$（`nn.LayerNorm` 的初始值），输出就是这个归一化向量。

### 3.3 PyTorch 实现

```python
x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
ln = nn.LayerNorm(4)      # 对最后一维的 4 个 Feature 做 LayerNorm
y = ln(x)
```

输入 `[2, 4, 8]` 时，`nn.LayerNorm(8)` 分别对每个 Batch、每个 Token 的 8 个 Feature 归一化，输出 Shape 不变：`[2, 4, 8] → [2, 4, 8]`。

## 4. Pre-LN vs Post-LN

读 Qwen、DeepSeek 等模型代码时经常会遇到这两种结构。

**Post-LN**（原始 Transformer）：先 Attention，再加 Residual，最后 LayerNorm。

$$x_1 = \mathrm{LN}(x + \mathrm{Attention}(x)),\qquad y = \mathrm{LN}(x_1 + \mathrm{FFN}(x_1))$$

**Pre-LN**（本项目使用）：先 LayerNorm，再 Attention，然后 Residual。

$$x_1 = x + \mathrm{Attention}(\mathrm{LN}(x)),\qquad y = x_1 + \mathrm{FFN}(\mathrm{LN}(x_1))$$

| 对比 | Pre-LN | Post-LN |
|---|---|---|
| LayerNorm 位置 | Sublayer 前 | Sublayer 后 |
| Gradient Path | 更直接（残差流上没有 LN） | 每层都要经过 LayerNorm |
| 深层网络训练 | 通常更容易稳定 | 通常对初始化和训练设置（如 warm-up）更敏感 |
| 现代 GPT | 常见 | 较少见 |

选 Pre-LN 是因为它保留了直接的 Residual Gradient Path，更容易训练 GPT-style Decoder。但 Pre-LN 并不是在所有设置下都绝对优于 Post-LN。

## 5. FFN：为什么 Attention 后面还需要 MLP

| Module | 主要作用 |
|---|---|
| Attention | Token Mixing（Token 之间交换信息） |
| FFN | Feature Transformation（对每个 Token 的 Feature 做非线性变换） |

### 5.1 公式

$$\boxed{\mathrm{FFN}(x) = W_2 \cdot \mathrm{ReLU}(W_1 x + b_1) + b_2}$$

$d_{model} = 8$，$d_{ff} = 4 \times d_{model} = 32$，计算过程 $8 \rightarrow 32 \rightarrow 8$：

```text
Input 8 ──Linear 1──> 32 ──GELU / ReLU──> 32 ──Linear 2──> Output 8
```

为什么先升维再降维？先把每个 Token 的表示映射到更高维空间，用激活函数引入非线性，再投影回原维度，从而能学到更复杂的 Feature 变换。

### 5.2 Tensor Shape

| 步骤 | Shape |
|---|---|
| Input | `[2, 4, 8]` |
| `nn.Linear(8, 32)` | `[2, 4, 32]` |
| GELU | `[2, 4, 32]` |
| `nn.Linear(32, 8)` | `[2, 4, 8]` |

FFN 不改变 Tensor Shape。

### 5.3 ReLU vs GELU

$$\mathrm{ReLU}(x) = \max(0, x),\qquad \mathrm{GELU}(x) = x\,\Phi(x)$$

$\Phi(x)$ 是标准正态分布的 CDF。GELU 是平滑的非线性激活，在 GPT 系列模型里很常见。

## 6. 组合成完整的 Transformer Block

### 6.1 代码（直接复用 Phase 2 的 `MultiHeadAttention`）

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
        # Feed Forward
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        # 1. Pre-LN Attention + Residual
        x = x + self.attention(self.ln1(x))
        # 2. Pre-LN FFN + Residual
        x = x + self.ffn(self.ln2(x))
        return x
```

### 6.2 运行测试

```python
x = torch.randn(2, 4, 8)
block = TransformerBlock(d_model=8, n_heads=2, d_ff=32)
y = block(x)
print("Input:", x.shape)    # torch.Size([2, 4, 8])
print("Output:", y.shape)   # torch.Size([2, 4, 8])
```

## 7. GPU/XPU 执行视角

$X: [B, T, C] = [2, 4, 8]$ 时，一个 Block 的执行顺序：

1. **LayerNorm 1**：对每个 Token 的 8 个 Feature 做 Mean / Variance Reduction
2. **QKV Projection**：三个 Linear，GEMM
3. **Attention**：QKᵀ → Scaling → Mask → Softmax → PV
4. **Output Projection**：GEMM，把多头结果投影回 Hidden Dimension
5. **Residual Add**：Elementwise Addition
6. **LayerNorm 2**：再次 Reduction
7. **FFN**：GEMM → GELU → GEMM
8. **Residual Add**：输出新的 Hidden States

| Operation | 计算类型 | Intel XPU 关注点 |
|---|---|---|
| LayerNorm | Reduction | Subgroup、GRF |
| QKV Projection | GEMM | DPAS、Memory Bandwidth |
| QKᵀ | GEMM | DPAS、Tiling |
| Softmax | Reduction | GRF、SLM |
| PV | GEMM | DPAS、Tiling |
| FFN | GEMM | DPAS、GRF |
| Residual | Elementwise | Memory Bandwidth |

注意：模型很小时，GPU/XPU 的 Kernel Launch Overhead 可能比计算本身还明显；大模型才更能体现 GEMM、访存和 Kernel Fusion 的差异。

## 8. Attention 和 FFN 谁更耗计算

设序列长度 T、Hidden Dimension C、FFN 维度 4C，忽略 Batch、Head、Bias 和激活开销：

| 部分 | 主要矩阵乘 | 相对计算量 |
|---|---|---|
| Attention | QKV Projection $3TC^2$ + Output Projection $TC^2$ + QKᵀ $T^2C$ + PV $T^2C$ | $\propto 4TC^2 + 2T^2C$ |
| FFN | $TC(4C) + (4TC)C$ | $\propto 8TC^2$ |

- 短序列：FFN 的计算量可能比 Attention 更大；
- 长序列：Attention 的 $T^2C$ 项越来越重要。两者相等的点是 $T = 2C$。

所以现代 LLM 的 Kernel 优化不只关注 Attention，也必须关注 FFN。

## 9. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | Pre-LN 中 Attention 部分的计算顺序？ | LayerNorm → Attention → Residual | 先对输入做 LN，再做 Attention，最后加回原始输入 |
| 2 | 输入 `[2,4,8]`，FFN 为 Linear(8,32) → GELU → Linear(32,8)，输出 Shape？ | `[2, 4, 8]` | 中间扩到 32，最后投影回 8 |
| 3 | Residual Connection 的一个重要优势？ | 提供更直接的 Gradient Path | $y = x + F(x)$ 的梯度里有 Identity 项 |

## 10. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp03 把每一节的算例和结论写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §1 | `block(x)` 与两步公式、一行公式完全一致（差 0） |
| §2.1 | $[1,2,3,4] + [0.1,0.2,-0.1,0.3] = [1.1, 2.2, 2.9, 4.3]$ |
| §2.2 | autograd 得到 $\frac{\partial y}{\partial x} - \frac{\partial F}{\partial x} = I$；50 层 Linear+Tanh 堆叠，输入梯度：无残差 1.5e-14（消失），有残差 2.8e+02 |
| §3 | μ = 2.5，σ² = 1.25，x̂ = [-1.3416, -0.4472, 0.4472, 1.3416]，与 `nn.LayerNorm` 一致；γ=2、β=[1,0,0,-1] 时 $y = \gamma\hat{x} + \beta$ 成立；`LN([10,20,30,40])` 与 `LN([1,2,3,4])` 相同（尺度被消掉）；`[2,4,8]` 上每个 Token 均值 0、方差 1，跨 Token 不归一化 |
| §4 | 两个 Sublayer 输出都置 0 时：Pre-LN Block 恒等（Jacobian = I），Post-LN 输出 LN(LN(x))，Jacobian 秩只有 6/8；随机 Pre-LN Block 的 Jacobian 恒为 I + Sublayer Jacobian |
| §5 | Shape `[2,4,8] → [2,4,32] → [2,4,32] → [2,4,8]`，参数 552；只改第 3 个 Token，FFN 只有第 3 个 Token 的输出变化；GELU 与 $x\Phi(x)$ 一致 |
| §6.2 | 输入输出均为 `[2,4,8]`；参数 872 = Attention 288 + FFN 552 + 2×LayerNorm 32；改最后一个 Token，前 3 个 Token 输出不变（Block 仍然因果） |
| §7 | forward hook 记录的执行顺序：ln1 → q/k/v_proj → out_proj → ln2 → fc1 → gelu → fc2 |
| §8 | C = 256 时用 `FlopCounterMode` 实测矩阵乘 FLOPs，与 $2(4TC^2 + 2T^2C)$、$2 \cdot 8TC^2$ 完全相等；T = 64/256 时 FFN 更大，T = 512 相等，T = 1024/2048 时 Attention 更大 |
| §9 | 三道题都用代码验证 |

补充说明（课程 §4 的「Pre-LN 更容易稳定」）：在初始化时对 24–48 层的堆叠测每层梯度范数，Pre-LN 与 Post-LN 只差约 2 倍以内，不足以单独说明问题。两者稳定性的差别主要在训练过程中（学习率、warm-up）才显现，所以 exp03 验证的是可以严格成立的部分：Pre-LN 的 Jacobian 含 Identity 项，Post-LN 没有。

## 下一步：[Phase 04 — Build a Complete GPT](phase04_complete_gpt.md)

把多个 Transformer Block 组合成完整的 GPT：

1. Token Embedding：Token ID 如何变成 Hidden State？
2. Positional Embedding：模型如何知道 Token 的位置？
3. Transformer Layers：为什么要堆叠多层？
4. Final LayerNorm：为什么最后还要一次 Normalization？
5. LM Head：Hidden State 如何变成 Vocabulary Logits？
6. Weight Tying：为什么 Embedding 和 LM Head 有时共享 Weight？

$$\mathrm{Input\ IDs} \rightarrow \mathrm{Embedding} \rightarrow N \times \mathrm{TransformerBlock} \rightarrow \mathrm{LM\ Head} \rightarrow \mathrm{Logits}$$
