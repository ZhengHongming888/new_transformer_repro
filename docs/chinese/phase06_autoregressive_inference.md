[English](../english/phase06_autoregressive_inference.md) | **中文**

# Phase 06 — Autoregressive Inference（自回归生成）

> 对应实验：[`exp06_generate.py`](../../experiments/phase6_autoregressive_inference/exp06_generate.py)，运行结果：[`exp06_generate.log`](../../result_logs/exp06_generate.log)。

这是 GPT 真正开始生成内容的阶段。Phase 5 让模型学会了

$$P(x_{t+1} \mid x_1, x_2, \ldots, x_t)$$

现在用这个概率分布，一个 Token 接一个 Token 地生成。这一阶段直接连到之后要学的 **Prefill、Decode、KV Cache、Continuous Batching 和 vLLM**。

## 1. GPT 如何生成 Token

```text
Prompt [10, 20, 30]
      │
MiniGPT Forward（Embedding → Transformer → LM Head）
      │
Next Token Logits [1, 100]
      │
Sampling / Argmax → 40
      │
New Sequence [10, 20, 30, 40]
```

然后重复：

```text
[10, 20, 30]         → Predict 40
[10, 20, 30, 40]     → Predict 50
[10, 20, 30, 40, 50] → Predict 10
```

这就是 **Autoregressive Generation（自回归生成）**：生成下一个 Token 时，会把之前生成的 Token 作为新的输入。

$$P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

模型每次只预测一个新 Token，整个序列的概率则分解成一串条件概率的乘积。

## 2. Logits → Softmax → Sampling

LM Head 输出 $\mathrm{Logits} \in \mathbb{R}^{B \times T \times V}$，例如 `logits.shape = [1, 3, 100]`。生成下一个 Token 只需要最后一个位置：

```python
next_token_logits = logits[:, -1, :]    # [1, 100]
```

Causal Attention 保证每个位置只能看到自己和之前的 Token，所以最后一个位置包含了整个 Prompt 的上下文。

### 2.1 Softmax：把 Logits 变成概率

$$P_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\qquad z = [2.0, 1.0, 0.1] \;\Rightarrow\; P = [0.659, 0.242, 0.099]$$

| Token | Probability |
|---|---:|
| Token 0 | 65.9% |
| Token 1 | 24.2% |
| Token 2 | 9.9% |

### 2.2 Argmax：选概率最高的 Token

```python
next_token = torch.argmax(probs, dim=-1)
```

确定性强，但生成结果容易缺乏多样性。

### 2.3 Sampling：按概率随机选

```python
next_token = torch.multinomial(probs, num_samples=1)
```

Token 0 有 65.9% 的机会被抽中，Token 1 是 24.2%，Token 2 是 9.9%。这就是同一个 Prompt 有时会生成不同内容的原因。

### 2.4 Temperature：控制随机性

$$P_i = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)}$$

- $\tau = 1$：原始分布
- $\tau < 1$：分布更尖锐，更偏向高概率 Token
- $\tau > 1$：分布更平滑，低概率 Token 更容易被选中

```python
temperature = 0.7
probs = torch.softmax(next_token_logits / temperature, dim=-1)
```

Temperature 不改变模型参数，只改变 Sampling 的分布。

## 3. 每生成一个 Token，Shape 如何变化

B = 1、T = 3、C = 8、V = 100：

```text
input_ids [1, 3] → GPT → logits [1, 3, 100] → logits[:, -1, :] [1, 100] → next_token [1, 1]
```

把新 Token 拼到输入后面：

```python
input_ids = torch.cat([input_ids, next_token], dim=1)    # [1, 4]
```

下一次 Forward 是 `[1, 4] → GPT → [1, 4, 100]`，序列长度每次加 1：$T \rightarrow T + 1$。

## 4. 实现 generate()

把下面的方法放进 `MiniGPT` class：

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

三个重要设计：

1. **`@torch.no_grad()`**：推理不需要梯度，不用为 Backward 保存计算图，可以省内存。
2. **`input_ids[:, -self.max_seq_len:]`**：序列超过模型的 Context Length 时只保留最后一段。这只是简单的 Context Window 截断，不等同于真实大模型的长上下文扩展。
3. **每次生成一个 Token**：`torch.cat([input_ids, next_token], dim=1)` 让新 Token 成为下一轮 Forward 的输入。

## 5. 运行测试

用 Phase 5 训练好的模型：

```python
model.eval()
prompt = torch.tensor([[10, 20, 30]], device=device)
generated = model.generate(prompt, max_new_tokens=5, temperature=1.0, do_sample=False)
print(generated)    # 理想情况：tensor([[10, 20, 30, 40, 50, 10, 20, 30]])
```

Toy Dataset 是 `10 → 20 → 30 → 40 → 50 → 10 → ...`。如果预测不准，先检查 Phase 5 的 Loss 是否已经下降、模型是否训练充分。

## 6. Prefill 和 Decode

真实 GPT 推理一般分两个阶段，这是之后学习 vLLM 和 Intel XPU Kernel 的基础。

- **Prefill**：一次性处理整个 Prompt（如 `[10, 20, 30, 40]`），形状 `[B, T, C]`，计算所有 Prompt Token 的 Hidden States 并建立 KV Cache。
- **Decode**：生成下一个 Token（如 `50`），每次只处理新生成的 Token，形状 `[B, 1, C]`，并复用之前的 KV Cache。

| 特性 | Prefill | Decode |
|---|---|---|
| 输入 | 整个 Prompt | 新 Token |
| Query 长度 | 通常 T | 通常 1 |
| KV | 建立 Prompt 的 KV | 读取历史 KV，并追加新 KV |
| 主要特点 | 大量并行计算 | 频繁访问历史 KV |
| 常见瓶颈 | Compute / Attention | Memory Bandwidth |

### 6.1 为什么 Decode 不需要重算历史 Token

Prompt 是 `[10, 20, 30]` 时，Prefill 在每个 Transformer Layer 里计算

$$K_{cache} = [K_1, K_2, K_3],\qquad V_{cache} = [V_1, V_2, V_3]$$

生成 Token 40 时，只需要计算新 Token 的 $Q_4, K_4, V_4$，然后

$$K_{cache} = [K_1, K_2, K_3, K_4],\qquad V_{cache} = [V_1, V_2, V_3, V_4],\qquad \mathrm{Attention}(Q_4, K_{cache}, V_{cache})$$

这样就不用重算 Token 10、20、30 的 K/V Projection。注意：**KV Cache 是每个 Transformer Layer 各自维护的**，不是所有 Layer 共享一份。

### 6.2 真实模型的 Shape 例子（GQA）

B = 1、T = 4、Hq = 8、Hkv = 2、D = 64（Grouped Query Attention）：

| | Shape |
|---|---|
| Prefill Q | `[1, 8, 4, 64]` |
| Prefill K、V | `[1, 2, 4, 64]` |
| Decode Q_new | `[1, 8, 1, 64]` |
| Decode K_new、V_new | `[1, 2, 1, 64]` |
| K_cache、V_cache | `[1, 2, 5, 64]` |

Decode 时 Query Head 仍然是 8 个，KV Head 只有 2 个，这正是 GQA 能降低 KV Cache 显存的关键。KV Cache 会在下一阶段专门实现。

## 7. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | 为什么自回归生成每次只需要 `logits[:, -1, :]`？ | 最后一个位置负责预测下一个 Token | 它包含了已输入的全部上下文信息 |
| 2 | Temperature 从 1.0 降到 0.5，通常会怎样？ | 分布更尖锐，更偏向高概率 Token | 除以更小的 τ 会放大 Logits 之间的差距 |
| 3 | KV Cache 的主要作用？ | 避免每次 Decode 都重算历史 Token 的 K/V | 历史 K/V 已经算过，只需计算新 Token 的 Q/K/V |

完成标准：
- [x] 实现 `generate()`
- [x] 能生成多个新 Token
- [x] 理解 Argmax、Sampling 和 Temperature
- [x] 理解 Prefill 与 Decode 的区别
- [x] 理解 KV Cache 为什么能减少重复计算

## 8. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp06 把每一节写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §5 运行测试（Phase 5 模型） | 种子 0 得到 `[10,20,30,40,50,40,30,40]`，种子 1 得到 `[…,50,38,20,30]`，只有种子 2 与理想结果一致；前 5 个 Token 总是对的（原因见下面的发现） |
| §5 解法 A | 生成时把窗口限制在 4 个 Token（`input_ids[:, -4:]`）：3 个种子都能连续 23 个 Token 按循环生成 |
| §5 解法 B | 训练时用 `block_size = 16`：3 个种子都精确得到 `[10,20,30,40,50,10,20,30]` |
| §1 | 逐步：`[10,20,30] → 40`、`[10,20,30,40] → 50`、`[10,20,30,40,50] → 10` |
| §2 | `logits [1,3,100] → [1,100]`；加入 Token 30 后位置 0/1 的 logits 不变；`softmax([2,1,0.1]) = [0.659, 0.242, 0.099]`；`multinomial` 抽 20 万次，频率为 [0.659, 0.242, 0.099] |
| §2.4 Temperature | τ = 0.1 / 0.5 / 0.7 / 1 / 2 / 10 时熵为 0.000 / 0.454 / 0.667 / 0.847 / 1.026 / 1.096，argmax 始终是 Token 0；参数不变；`do_sample=False` 时 Temperature 不起作用；采样生成 50 次，τ = 0.5 时只有 8 种不同序列，τ = 5 时 50 种 |
| §3 | `[1,3] → [1,3,100] → [1,100] → [1,1] → [1,4] → [1,4,100]` |
| §4 | 输出没有梯度计算图；生成 3 + 30 个 Token（超过 16）不报错，窗口会滑动；每步送入模型的长度为 3, 4, …, 16, 16, 16 |
| §6 KV Cache | 每层一份 Cache（2 层，内容不同），Prefill 后 K 为 `[1,2,3,4]`；5 步缓存 Decode 与完整重算最大差 7.2e-07，生成序列与 `generate()` 相同；生成 5 个新 Token 时每层 K/V Projection 处理的 Token 数：无缓存 25 个，有缓存 7 个 |
| §6.2 GQA | 五个 Shape 与表格一致；`scaled_dot_product_attention(..., enable_gqa=True)` 等价于每个 KV Head 复制给 4 个 Query Head；每 Token 每层的 KV Cache：MHA 1024 个数，GQA 256 个（小 4 倍） |
| §6 瓶颈 | bf16 的 `[T,4096]×[4096,4096]` Linear：T = 1（Decode）每字节 1.0 FLOP，受带宽限制；T = 2048（Prefill）每字节 1024 FLOPs，受算力限制 |
| §7 | 三道题都用代码验证 |

**发现（§5）**：课程的运行测试只有部分随机种子能得到 `[10,20,30,40,50,10,20,30]`。原因是 Phase 5 用的 `block_size = 4`：训练只用到位置 0–3，位置编码第 4–15 行从来没拿到梯度，一直是随机值。第 6 个 Token 要由位置 4 来预测，这正是第一行没训练过的位置编码，于是从这里开始出错。验证过两种解法：

- **A**：推理时把 Context Window 限制在训练长度（`input_ids[:, -4:]`）；
- **B**：训练时让 `block_size` 等于 `max_seq_len`（16），让每一行位置编码都被训练到。

一般来说，用可学习的绝对位置编码的模型，不应该在比训练时更长的序列上运行。

## 下一步：[Phase 07 — KV Cache From Scratch](phase07_kv_cache.md)

修改 Multi-Head Attention 让它支持增量 Decode，实际观察

$$Q: [B, H, 1, D],\qquad K_{cache}, V_{cache}: [B, H, T, D]$$

并比较有无 KV Cache 的计算路径。完成后，就从 Basic Transformer 走到了现代 LLM 推理的核心机制。
