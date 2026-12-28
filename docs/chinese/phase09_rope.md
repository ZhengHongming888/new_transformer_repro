[English](../english/phase09_rope.md) | **中文**

# Phase 09 — RoPE（Rotary Position Embedding）

> 对应实验：[`exp09_rope.py`](../../experiments/phase9_rope/exp09_rope.py)，运行结果：[`exp09_rope.log`](../../result_logs/exp09_rope.log)。

我们已经掌握了 Self-Attention、KV Cache 和 GQA，RoPE 会把这几部分连接起来，它也是理解 Qwen、Llama、DeepSeek 等现代 LLM 的重要基础。

## 1. 为什么需要 RoPE

Phase 4 用的是 **Learned Positional Embedding**：

$$X = \mathrm{TokenEmbedding} + \mathrm{PositionEmbedding}$$

```python
token_emb = self.token_embedding(input_ids)
pos_emb = self.position_embedding(position_ids)
x = token_emb + pos_emb
```

B = 1、T = 4、d_model = 8 时，Token Embedding 是 `[1, 4, 8]`，Position Embedding 是 `[4, 8]`（沿 Batch 广播），相加后是 `[1, 4, 8]`。这种方式在进入 Transformer Block 之前，就把位置信息直接加到 Hidden States 上。

RoPE 的思路不同：**它不给 X 加任何东西，而是在 Attention 内部，按 Token 的位置旋转 Q 和 K。**

| | 位置信息在哪里加入 |
|---|---|
| Learned Positional Embedding | $X = \mathrm{TokenEmbedding} + \mathrm{PositionEmbedding}$，在 Block 之前 |
| RoPE | $Q'_m = R_m Q_m,\ K'_n = R_n K_n$，在 Attention 内部 |

## 2. RoPE 到底做了什么

先看二维向量 $x = [x_0, x_1]^T$ 和旋转矩阵：

$$R(\theta) = \begin{bmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{bmatrix},\qquad x' = R(\theta)\,x$$

$$x'_0 = x_0\cos\theta - x_1\sin\theta,\qquad x'_1 = x_0\sin\theta + x_1\cos\theta$$

再引入 Token 位置：Token 0 旋转 0，Token 1 旋转 θ，Token 2 旋转 2θ，Token 3 旋转 3θ，即

$$x'_m = R(m\theta)\,x_m$$

每个 Token 按自己的位置用不同的角度旋转，这就是 RoPE 最核心的操作。

## 3. 为什么 RoPE 能表达相对位置

Attention 的核心是 Q 和 K 的点积 $\mathrm{Score}(m, n) = Q_m^T K_n$。对 Q 和 K 分别旋转：

$$Q'_m = R_m Q_m,\qquad K'_n = R_n K_n$$

$$(Q'_m)^T K'_n = (R_m Q_m)^T (R_n K_n) = Q_m^T R_m^T R_n K_n$$

旋转矩阵有一个重要性质 $R_m^T = R_{-m}$，所以 $R_m^T R_n = R_{n-m}$，最终

$$\boxed{(Q'_m)^T K'_n = Q_m^T R_{n-m} K_n}$$

**Attention Score 里包含了 Query 和 Key 之间的相对位置差 $n - m$。** Query 在位置 5、Key 在位置 8，相差 3；不管绝对位置是 (5, 8)、(10, 13) 还是 (100, 103)，相对位置差都是 3。RoPE 借助旋转矩阵的性质，让 Attention 能感知这种相对位置关系。

## 4. 高维向量如何旋转

实际的 Head Dimension 通常是 64、128、256，而不是 2。RoPE 的做法是**把 D 维向量拆成 D/2 组二维向量，每组独立旋转**：

$$x = [x_0, x_1, x_2, x_3, x_4, x_5, x_6, x_7] \;\rightarrow\; (x_0, x_1), (x_2, x_3), (x_4, x_5), (x_6, x_7)$$

每组使用不同的频率

$$\theta_i = \mathrm{base}^{-2i/D}$$

D 是 Head Dimension，i 是二维 Pair 的索引，`base` 通常默认 10000（具体模型可以配置其他值）。位置为 m 时，第 i 组的旋转角度是 $\phi_{m,i} = m\theta_i$：

$$x'_{2i} = x_{2i}\cos\phi_{m,i} - x_{2i+1}\sin\phi_{m,i},\qquad x'_{2i+1} = x_{2i}\sin\phi_{m,i} + x_{2i+1}\cos\phi_{m,i}$$

不同 Pair 的旋转速度不同，模型因此能同时捕获不同尺度的位置关系。

## 5. Tensor Shape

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

Q 有 4 个 Head，K/V 只有 2 个（GQA）。RoPE 只旋转 Q 和 K，V 保持不变。D = 4 时每个 Head 有 D/2 = 2 组 Pair，对应的 Cosine / Sine Tensor 可以是

| Tensor | Shape |
|---|---|
| cos | `[1, 1, 8, 2]` |
| sin | `[1, 1, 8, 2]` |

通过 Broadcasting 应用到不同的 Batch 和 Head。最终 $Q': [2, 4, 8, 4]$、$K': [2, 2, 8, 4]$：**RoPE 不改变 Q/K 的 Shape。**

## 6. 用 PyTorch 实现 RoPE

```python
import torch

def apply_rope(x, position_ids, base=10000):
    """
    x: [B, H, T, D]
    position_ids: [T]
    """
    B, H, T, D = x.shape
    # 1. 计算 Inverse Frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    # 2. 计算与位置相关的角度
    freqs = torch.outer(position_ids.float(), inv_freq)
    # [T, D/2]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    # 3. 拆分偶数维和奇数维
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    # 4. 旋转
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    # 5. 把偶数维和奇数维交错合并回去
    out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
    return out
```

简单测试：

```python
B, H, T, D = 2, 4, 8, 4
q = torch.randn(B, H, T, D)
k = torch.randn(B, 2, T, D)
position_ids = torch.arange(T)
print(apply_rope(q, position_ids).shape)    # torch.Size([2, 4, 8, 4])
print(apply_rope(k, position_ids).shape)    # torch.Size([2, 2, 8, 4])
```

实际模型通常会预先计算 Cosine / Sine Cache，避免每次 Attention 都重复计算 `sin()` 和 `cos()`。

## 7. KV Cache：RoPE 与 Decode 如何配合

Prompt 长度为 4（位置 0、1、2、3），Prefill 时：

- Q 使用位置 0–3；
- K 使用位置 0–3；
- K 旋转之后再写入 KV Cache；
- V 不旋转。

接着 Decode 新 Token（位置 4）：

- 新 Q 使用位置 4；
- 新 K 使用位置 4，旋转后追加到 Cache；
- Cache 里之前的 K 已经旋转过，**不能再旋转一次**。

```text
1. Prefill：       K[0:4] → RoPE → KV Cache
2. Decode Token 4：Q[4] → RoPE；  K[4] → RoPE → 追加到 Cache
3. Attention：     Q[4] 与 Cache 中已经旋转过的 K[0:5] 计算 Attention
```

最常见的 Bug 是 Decode 时仍用 `position_ids = torch.arange(T)`，让位置又从 0 开始。正确的逻辑是：

```python
past_len = past_key.shape[-2]
position_ids = torch.arange(past_len, past_len + new_token_length, device=x.device)
```

`past_len = 4`、`new_token_length = 1` 时，新 Token 的位置是 4，而不是 0。

## 8. GPU/XPU 执行视角

和 GEMM 不同，RoPE 主要是 Elementwise 运算：

1. 读取 Q/K；
2. 读取 Cosine / Sine；
3. 对相邻两个维度做旋转；
4. 写回输出。

每组 Pair 的计算：

$$y_0 = x_0 c - x_1 s,\qquad y_1 = x_0 s + x_1 c$$

因此 RoPE 通常不是 DPAS 主导的 Kernel。在 Intel Xe 架构上可以考虑：

- **Subgroup**：并行处理多个向量元素；
- **GRF**：保存输入 Pair、Cos / Sin 和中间结果；
- **Memory Coalescing**：让 Q/K 的读写尽量连续；
- **Fusion**：把 RoPE 融合进 Q/K Projection 或 Attention Kernel，减少中间 Tensor 的读写和 Kernel Launch。

对 GQA 来说，Q 和 K 的 Head 数不同，Kernel 必须正确处理 $H_q$ 和 $H_{kv}$ 的不同布局。这些是合理的 Kernel 设计方向，具体性能仍取决于 Xe GPU 型号、Tensor 布局和实际实现。

## 9. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | RoPE 对 Q 和 K 做了什么？ | 按 Token 位置旋转 Q/K | 用与位置相关的旋转矩阵作用在 Q/K 上 |
| 2 | 为什么 RoPE 能表达相对位置？ | 因为 $R_m^T R_n = R_{n-m}$ | 两个旋转矩阵相乘后只留下位置差 n − m |
| 3 | Decode 时，KV Cache 里已经旋转过的 K 应该怎么处理？ | 保持不变，只旋转新 Token 的 K | Cache 里的 K 已经按各自的位置旋转过，不能重复旋转 |

完成标准：理解 RoPE 的旋转公式，能实现 `apply_rope()`，并在 GQA + KV Cache 中正确使用 Position ID。

## 10. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp09 把每一节写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §2 | $R(90°)[1,0] = [0,1]$；展开公式与矩阵结果一致；$\lvert[3,4]\rvert = 5$ 旋转后不变；位置 0–3 依次旋转 0、θ、2θ、3θ |
| §3 | $(R_m q)^T(R_n k) = q^T R_{n-m} k$（都是 −0.485337）；$R_m^T = R_{-m}$、$R_m^T R_n = R_{n-m}$ 成立；(5, 8)、(10, 13)、(100, 103) 三组的 Score 都是 −2.376099 |
| §4 | D = 8：θ = 1、0.1、0.01、0.001（第 0 组每 6.3 个位置转一圈，第 3 组每 6283 个位置转一圈）；`apply_rope` 等价于 4 组独立二维旋转组成的分块对角矩阵，也等价于把每组看成复数乘以 $e^{im\theta_j}$ |
| §5/6 | Q `[2,4,8,4]`、K `[2,2,8,4]`、cos/sin `[1,1,8,2]`；位置 0 时是恒等变换；每组 Pair 的长度不变；预先计算的 cos/sin 表与每次重算结果相同 |
| §7 KV Cache | RoPE + GQA 的 MiniGPT（没有位置编码表）：Prefill 4 个再逐个 Decode 6 个，与完整 Forward 最大差 2.4e-07；Cache 里保存的是已按位置 0–9 旋转好的 K |
| §7 Bug | 每步都把 Cache 里的 K 再旋转一次：差 0.08；Decode 位置从 0 重新开始：差 0.05 |
| §7 平移 | 位置 0–9 与 100–109 得到相同的 logits（2.4e-07）：只有相对位置起作用 |
| §7 长度 | 用 4 个 Token 的窗口训练（Phase 5 的设置），缓存生成在 5/5 个种子上 23 个 Token 都正确；Phase 6 里可学习位置编码在 2/3 个种子上长度超过 5 就出错 |
| §8 | 每个 Token（d_model 4096、Hq 32、Hkv 8、D 128）：RoPE 15,360 FLOPs，Q/K/V Projection 50,331,648 FLOPs（3277 倍） |
| §9 | 三道题都用代码验证 |

补充说明：
- **两种 RoPE 布局**：课程把维度 `(2i, 2i+1)` 配成一组（交错式，原始 RoFormer / GPT-J 的做法）；Hugging Face 里 Llama、Qwen 的代码用 `rotate_half`，把 `(j, j + D/2)` 配成一组。exp09 证明两者是同一个旋转、只是维度顺序不同（差 0），但用一种布局去跑按另一种布局训练的权重会出错，加载真实模型时要注意。
- **长度泛化**：RoPE 没有位置编码表，Attention 只看相对偏移，所以 Toy 模型用长度 4 训练、在长度 23 仍然正确；Toy 任务里每个 Token 只依赖前一个，只需要很小的偏移。真实模型在远超训练长度的上下文上仍会退化，所以才有 RoPE Scaling 等方法。
- 小问题：课程开头的表格把 Position Embedding 写成 `[1, 4, 8]`；在 Phase 4 的代码里它是 `[4, 8]`，沿 Batch 广播。

## 下一步：[Phase 10 — Modern GPT Architecture Integration](phase10_modern_gpt.md)

把 Transformer、GQA、RoPE、KV Cache 整合进一个更接近真实 Qwen / Llama 的 GPT 模型。
