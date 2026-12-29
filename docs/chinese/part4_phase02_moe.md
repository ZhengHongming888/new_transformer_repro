[English](../english/part4_phase02_moe.md) | **中文**

# Part 4 / Phase 02 — MoE：Mixture of Experts

> 对应实验：[`part4_exp02_moe.py`](../../experiments/part4_phase2_moe/part4_exp02_moe.py)，运行结果：[`part4_exp02_moe.log`](../../result_logs/part4_exp02_moe.log)。
> 共享代码：[`minigpt/moe.py`](../../minigpt/moe.py)（`MoEFFN`：SwiGLU Expert、按 Expert 排序的 Token Dispatch、辅助负载均衡 Loss；`make_moe_gpt` 把它换进 ModernGPT）。数据：Part 2 的预训练子集。

这一阶段直接联系 MiniMind 的 `MOEFeedForward`，以及 Qwen、DeepSeek 等模型中的 MoE 架构。先从最基础的 Dense FFN 出发，再逐步理解 Router、Top-k、Expert Parallelism 和 GPU / XPU Kernel 执行。

## 1. 为什么需要 MoE？

普通 Transformer Block 是 Self Attention 加 Feed Forward Network：

$$\mathrm{FFN}(x) = W_2\,\mathrm{GELU}(W_1 x + b_1) + b_2$$

`d_model = 256, d_ff = 1024` 时 $W_1: [1024, 256]$，$W_2: [256, 1024]$。每个 Token（`"What"`、`"is"`、`"Transformer"`、`"?"`）都经过同一套 FFN 参数，这就是 **Dense Model**。

想让模型表达能力更强，可以把 FFN 扩大，例如 `d_model = 4096, d_ff = 16384`：

$$N = 4096 \times 16384 + 16384 \times 4096 = 134{,}217{,}728$$

一层约 134 M 参数（不含 Bias），32 层就是 $32 \times 134\text{M} \approx 4.3\text{B}$。问题是每个 Token 都要经过整个 FFN。能不能让模型拥有更多 FFN 参数，但每个 Token 只用其中一部分？这就是 MoE 的核心思想。

## 2. MoE 架构：多个 Expert + Router

MoE 把一个大 FFN 替换成多个独立的 FFN，称为 **Expert**：

```text
Input token → Router / Gate → select top-k experts → Expert 1 | Expert 2 | Expert 3 ... → weighted sum → output
```

`num_experts = 8, top_k = 2`：共 8 个 Expert，每个 Token 只选 2 个，每个 Expert 都有独立的 FFN 参数，Router 决定每个 Token 用哪些 Expert。这就是 **Sparse Activation**。Dense：Token → 一个 FFN，始终激活；MoE：Token → Router → 例如 4 个 Expert 中的 2 个。

Expert 不是人工预先指定的「数学 Expert」「编程 Expert」，它们的参数和分工都是训练中自动学到的。是否形成清晰的语义专长需要额外分析，不能仅凭 Expert ID 推断。

## 3. Router：如何决定使用哪个 Expert

`d_model = 256, num_experts = 8` 时，Router 是一个 Linear Layer $W_{\text{router}} \in \mathbb{R}^{8\times256}$。对一个 Token 的 Hidden State $x \in \mathbb{R}^{256}$：

$$z = xW_{\text{router}}^T \in \mathbb{R}^8,\qquad p_i = \frac{e^{z_i}}{\sum_{j=1}^8 e^{z_j}}$$

| Expert | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Router 概率 | 0.05 | 0.30 | 0.08 | 0.25 | 0.10 | 0.07 | 0.10 | 0.05 |

`top_k = 2` 时选择 Expert 1（0.30）和 Expert 3（0.25），其他 Expert 不执行这个 Token。对选中的权重重新归一化：

$$\tilde p_i = \frac{p_i}{\sum_{j\in\text{TopK}} p_j},\qquad \tilde p_1 = \frac{0.30}{0.55} \approx 0.545,\qquad \tilde p_3 = \frac{0.25}{0.55} \approx 0.455$$

$$\boxed{y = 0.545\,E_1(x) + 0.455\,E_3(x)}$$

$E_i(x)$ 是第 $i$ 个 Expert 对这个 Token 的 FFN 输出。

## 4. Expert 内部做什么

一个 Expert 本质上就是一个独立的 Feed Forward Network：

```python
class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = F.gelu(self.up_proj(x))
        return self.down_proj(x)
```

`d_model = 256, d_ff = 1024, num_experts = 8, top_k = 2` 时：

$$N_{\text{expert}} = 256\times1024 + 1024\times256 = 524{,}288,\qquad N_{\text{total}} = 8 \times 524{,}288 = 4{,}194{,}304,\qquad N_{\text{active}} = 2 \times 524{,}288 = 1{,}048{,}576$$

Expert 总参数 4.19 M，每个 Token 激活 1.05 M，占 25%（8 个中的 2 个）。**模型可以拥有更多 Expert 参数，但每个 Token 只执行其中一部分 FFN。**不要误解为只需要存储激活的 Expert：推理时通常仍要存储全部 Expert Weight，只是每个 Token 不需要执行全部 Expert。

## 5. Tensor Shape：从一个 Token 到整个 Batch

`B = 2, T = 4, d_model = 256, num_experts = 8, top_k = 2, d_ff = 1024`：$X: [2, 4, 256]$；`router_logits = self.gate(x)` 为 $[2, 4, 8]$，Softmax 概率 $[2, 4, 8]$，然后

```python
topk_weights, topk_indices = torch.topk(router_probs, k=2, dim=-1)   # 各为 [2, 4, 2]
```

```text
Token 0 -> Expert 1, Expert 3
Token 1 -> Expert 0, Expert 5
Token 2 -> Expert 1, Expert 7
Token 3 -> Expert 2, Expert 3
```

8 个 Token（2 × 4），每个选 2 个 Expert：$N_{\text{assignments}} = 8 \times 2 = 16$。**Token 到 Expert 的 Routing 是一个动态分配过程**：不同 Token 可以选择相同的 Expert，Expert 1 可能收到 100 个 Token，而 Expert 7 只收到 3 个，这就引出了 Load Balancing 问题。

## 6. PyTorch 实现：MoEFeedForward

一个教学版本，帮助理解 MiniMind `MOEFeedForward` 的核心结构：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class MoEFeedForward(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)                       # Router
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x):
        B, T, C = x.shape                                    # x: [B, T, d_model]
        logits = self.gate(x)                                # 1. Router
        probs = F.softmax(logits, dim=-1)                    # [B, T, num_experts]
        weights, indices = torch.topk(probs, self.top_k, dim=-1)       # 2. Top-k
        weights = weights / weights.sum(dim=-1, keepdim=True)          # 归一化选中的权重
        output = torch.zeros_like(x)                         # 3. Expert 计算
        for expert_id, expert in enumerate(self.experts):
            token_mask = (indices == expert_id)              # 找到分给这个 Expert 的 Token
            token_positions = token_mask.any(dim=-1)
            if not token_positions.any():
                continue
            selected_x = x[token_positions]                  # 取出 Token
            expert_output = expert(selected_x)               # Expert Forward
            selected_weights = (weights[token_mask])         # 这个 Expert 的 Routing Weight
            weighted_output = (expert_output * selected_weights.unsqueeze(-1))
            output[token_positions] += weighted_output       # 加回原来的位置
        return output
```

重点不是性能，而是完整的数据流。

1. **Router**：`logits = self.gate(x)`，`probs = F.softmax(logits, dim=-1)`；Shape `x [2, 4, 256]`、`logits [2, 4, 8]`、`probs [2, 4, 8]`，每个 Token 有 8 个 Expert Score。
2. **Top-k**：`weights, indices = torch.topk(probs, self.top_k, dim=-1)`；`weights [2, 4, 2]`、`indices [2, 4, 2]`。
3. **Expert 执行**：`selected_x = x[token_positions]`，`expert_output = expert(selected_x)`；如果 Expert 1 被 5 个 Token 选中，则 `selected_x [5, 256]`、`expert_output [5, 256]`。每个 Expert 收到的 Token 数量不同。
4. **加权求和**：`output[token_positions] += weighted_output`，把各 Expert 的输出乘以 Routing Weight，累加到对应 Token 的位置；最终 `Output: [2, 4, 256]`，接着传给 Residual Connection。

这是教学实现，不是生产级 MoE Kernel：逐个 Expert 的 Python Loop 和 Boolean Indexing 会带来动态 Shape、额外内存分配和大量 Kernel Launch。高性能 MoE 通常会：（1）统计每个 Expert 收到的 Token；（2）按 Expert 分组 Token（Token Dispatch / Permutation）；（3）用 Batched GEMM 或 Grouped GEMM 计算 Expert；（4）按原始 Token Index 还原结果（Token Combine）。这是 MoE Kernel 优化的重要方向。

## 7. Load Balancing：为什么不能只靠 Router 自由选择

理想情况下每个 Expert 收到的 Token 数量相近。但训练中可能出现：Expert 0 90%、Expert 1 5%、Expert 2 2%、Expert 3–5 各 1%、Expert 6–7 0%。这叫 **Expert Load Imbalance**：少数 Expert 负载很高，大量 Expert 没有被充分利用，GPU / XPU 计算资源分配不均，高负载 Expert 成为整个 MoE Layer 的瓶颈，某些 Expert 难以得到足够的训练。

**Auxiliary Load Balancing Loss**。设参与统计的 Token 数为 $T$：

$$f_i = \frac{1}{T}\sum_{t=1}^T \mathbf{1}(\text{Expert}_i \in \mathrm{TopK}(t)),\qquad P_i = \frac{1}{T}\sum_{t=1}^T p_{t,i}$$

$f_i$ 是选中 Expert $i$ 的 Token 比例，$P_i$ 是所有 Token 对 Expert $i$ 的平均 Router 概率。一种常见的 Switch Transformer 风格 Loss（$E$ 为 Expert 数量）：

$$\boxed{L_{\text{aux}} = E\sum_{i=1}^E f_i P_i},\qquad L_{\text{total}} = L_{\text{LM}} + \lambda L_{\text{aux}}$$

它鼓励 Router 不要把所有 Token 都集中到少数 Expert。这只是经典设计之一，不同模型可能使用不同的 Balancing Loss、Router Z-Loss、Expert Capacity，或完全不同的 Routing 策略。

## 8. Expert Capacity：为什么有时会丢弃 Token

`num_experts = 8, top_k = 2, num_tokens = 1024` 共有 $1024 \times 2 = 2048$ 个 Token-to-Expert Assignment，平均每个 Expert $2048 / 8 = 256$。Capacity Factor 为 1.25 时 $\text{Capacity} = 256 \times 1.25 = 320$；某个 Expert 收到 400 个就会溢出。溢出部分的处理取决于实现：**Drop**（丢弃超出 Capacity 的 Assignment）、**Overflow**（重新分配到其他 Expert），或者不设固定上限（**Dropless MoE**），处理全部 Assignment，但要应对不规则的 Expert Workload 和动态 Shape。MoE 不只是 Router 的问题，也是 Scheduling 的问题。

## 9. GPU / XPU 上 MoE 如何运行

```text
input tokens [B, T, d_model] → router GEMM + top-k (each token picks experts)
→ token dispatch / permutation (group tokens by expert id) → Expert 0 | Expert 1 | ... grouped GEMM
→ token combine (routing weight × expert output) → output [B, T, d_model]
```

### 9.1 Token Dispatch

上面的例子重新排列后是：Expert 0：Token 1；Expert 1：Token 0、2；Expert 2：Token 3；Expert 3：Token 0、3；Expert 5：Token 1；Expert 7：Token 2。这通常涉及计数（Histogram）、Prefix Sum、Scatter / Gather、Token Permutation 和 Index Mapping。Expert Token 计数 `[1, 2, 1, 2, 0, 1, 0, 1]` 的 Prefix Sum `[0, 1, 3, 4, 6, 6, 7, 7]` 就是每个 Expert 在 Packed Token Buffer 中的起始 Offset；还要保存原始 Token Index 和 Routing Slot 以便恢复输出。

### 9.2 Grouped GEMM

每个 Expert 有独立的 $W_{1,i}: [d_{ff}, d_{\text{model}}]$、$W_{2,i}: [d_{\text{model}}, d_{ff}]$。若 Expert 0、1、2 分别收到 128、256、64 个 Token，GEMM 的 M 维度各不相同：`[128, 256] @ [256, 1024]`、`[256, 256] @ [256, 1024]`、`[64, 256] @ [256, 1024]`。每个 Expert 单独启动 Kernel 会产生大量 Kernel Launch；Grouped GEMM 把多个不同 Shape 的 GEMM 一起调度，但不规则的 M 也可能导致 Tile 利用率不足。

### 9.3 Intel Xe 架构对应关系

| 硬件 | 在 MoE 中的用途 |
|---|---|
| DPAS | Expert FFN 的矩阵乘法 |
| GRF | GEMM Tile、Accumulator 和中间结果 |
| SLM | Workgroup 内共享 Dispatch / 中间数据 |
| Subgroup | 协作执行矩阵运算、Reduction |
| Workgroup | 执行 Expert Tile 或一组 Expert 任务 |
| Global Memory | Expert Weight、Token Buffer 和 Routing Metadata |

**Expert 不一定等于一个 Workgroup**：一个 Expert 可能需要多个 Workgroup 执行不同的 GEMM Tile，一个 Kernel 也可能同时处理多个 Expert。具体映射取决于 Kernel 设计、Expert 大小、Token 数量和硬件资源。

## 10. Expert Parallelism：MoE 如何扩展到多 GPU / XPU

Expert 很多时一个 Device 可能放不下所有 Expert Weight，就需要 **Expert Parallelism（EP）**。例如 8 个 Expert、2 块 XPU：Expert 0–3 在 XPU 0，4–7 在 XPU 1。一个在 XPU 0 上完成 Routing 的 Token 选择了 Expert 1 和 6：Expert 1 在本地执行，Expert 6 在 XPU 1 远程执行：

```text
XPU 0: router → dispatch token for expert 6 → communication → XPU 1: expert 6 GEMM → communication → XPU 0: combine → output
```

这里的通信通常是 All-to-All Collective。所以 MoE 的性能不只取决于 Expert GEMM，还取决于 All-to-All 延迟、网络带宽、Token 分布、Expert 放置、Load Balancing 以及 Dispatch / Combine 开销。这也是为什么某些 MoE 模型虽然 Active Parameters 很少，实际推理却不一定特别快。

## 11. MoE 和 Dense：一个容易混淆的地方

Dense FFN `d_model = 256, d_ff = 1024`，对比 8 个 Expert、Top-2、每个 Expert `d_ff = 1024` 的 MoE：

| 项目 | Dense | MoE |
|---|---:|---:|
| FFN 参数 | 0.52 M | 4.19 M |
| 每个 Token 激活的 FFN 参数 | 0.52 M | 1.05 M |
| Expert 数量 | 1 | 8 |
| 激活的 Expert | 1 | 2 |

这个例子里 MoE 激活的 FFN 参数反而是 Dense 的两倍，所以 MoE 不意味着计算量一定更小。**它的主要价值是：在给定的激活计算预算下，让模型拥有更大的总参数容量。**另外，Router、Dispatch、Combine 和通信本身也有开销。

## 12. 联系 MiniMind 的 MOEFeedForward

```python
self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
self.experts = nn.ModuleList([
    FeedForward(config, intermediate_size=config.moe_intermediate_size)
    for _ in range(config.num_experts)
])
```

`gate` 是 Router，`experts` 是独立的 Expert FFN。`topk_idx = torch.topk(scores, self.num_experts_per_tok, dim=-1)` 决定每个 Token 选哪些 Expert，`norm_topk_prob` 决定是否对选中的概率重新归一化。MiniMind 的不同版本在 Router Score、归一化和 Auxiliary Loss 上可能有不同实现，教学代码不是某个版本的逐行源码。

## 13. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | 16 个 Expert、Top-k = 2 意味着什么？ | 每个 Token 最多选 2 个 Expert 执行（16 个仍然都要存储） |
| 2 | 输入 `[B, T, 256]`、8 个 Expert，Router 输出的 Shape？ | `[B, T, 8]`；Top-k 之后是 `[B, T, 2]` |
| 3 | 为什么 MoE 需要 Load Balancing？ | 防止 Token 集中到少数 Expert |
| 4 | Expert Parallelism 中最重要的通信？ | All-to-All Token Dispatch / Combine |
| 5 | Total Parameters 和 Active Parameters 的区别？ | Total 是所有 Expert 的参数，Active 是当前 Token 实际用到的参数 |

## 14. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

§7/8 的设置：所有模型都是 ModernGPT（d_model 256，4 层，GQA，RoPE），从 N(0, 0.02) 开始在 Part 2 的 Packed 预训练数据上训练 1500 步 × batch 8 × 512（610 万 Token），AdamW 3e-4，Warmup 5% + Cosine，裁剪 1.0，bf16。MoE 把每个 Block 的 SwiGLU FFN 换成 `MoEFFN`；「aux」是 $L_{\text{LM}} + \lambda L_{\text{aux}}$ 中的 λ。留出 Loss 在 300 篇未见过的文档上计算；Routing 统计在 32 个留出 Chunk 上（每批 4,096 个 Token）。

| 训练配置 | FFN 参数 | 每 Token 激活 | 留出 Loss | 最大 Expert 占比 | 占比 < 2% 的 Expert | CF 1.0 / 1.25 / 2.0 丢弃率 | 用时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense SwiGLU d_ff 1024 | 3.15 M | 3.15 M | 4.481 | — | — | — | 7.9 分钟 |
| MoE 8 × d_ff 512，top-2，aux 0.01 | 12.6 M | 3.15 M | **4.305** | 15.0% | 0 / 32 | 4.7% / 0.2% / 0.0% | 15.0 分钟 |
| MoE 8 × d_ff 512，top-2，无 aux | 12.6 M | 3.15 M | 4.355 | 36.0% | 5 / 32 | 37.8% / 29.8% / 12.7% | 14.9 分钟 |
| MoE 8 × d_ff 1024，top-1，Router 无梯度 | 25.2 M | 3.15 M | 4.512 | 30.6% | 0 / 32 | 17.5% / 8.2% / 1.4% | 15.5 分钟 |
| MoE 8 × d_ff 1024，top-1，straight-through + aux 0.01 | 25.2 M | 3.15 M | 4.495 | 18.7% | 0 / 32 | 7.5% / 1.7% / 0.0% | 14.7 分钟 |

![part4 exp02 moe](../figures/part4_exp02_moe.png)

| 章节 | 实测 |
|---|---|
| §1 | 4096 × 16384 × 2 = 134,217,728 / 层，× 32 = 4.29 B |
| §3 | 课程的 Router 例子：top-2 = Expert [1, 3]，归一化后 [0.545, 0.455] |
| §4 | 课程的 `Expert` 用带 Bias 的 `nn.Linear`：**525,568** 个参数，不是 524,288；8 个 Expert 4,204,544，top-2 激活 1,051,136，Router 2,048 |
| §5/6 | `[2, 4, 256] → [2, 4, 8] → [2, 4, 2]`，16 个 Assignment；课程的循环与「每个 Expert 都算全部 Token」的参考实现一致（6.0e-08）；课程的 Dispatch 例子：计数 `[1, 2, 1, 2, 0, 1, 0, 1]`，Prefix Sum `[0, 1, 3, 4, 6, 6, 7, 7]`；`minigpt/moe.py` 的排序 Dispatch 输出完全相同（差 0） |
| Router 梯度 | 只来自输出：top-2 归一化 75.8，**top-1 归一化 3e-05**（课程代码 `top_k=1` 时 $w / w = 1$，只剩舍入误差），MiniMind 的 top-1 straight-through 166 |
| 速度（CPU，[8, 512, 256]，8 个 Expert） | 课程的逐 Expert Boolean Mask 11.9 ms，排序 Dispatch 14.2 ms，所有 Expert 算全部 Token 20.9 ms |
| §9 Grouped GEMM | 第 0 层一个 batch：各 Expert 的 M 为 `[976, 991, 976, 1246, 987, 1030, 1093, 893]`；按 16 / 32 / 128 行补齐 Tile 后有效计算 99.6% / 98.8% / 95.5% |
| §10 EP，2 卡 | 53.4% 的 Assignment 跨卡，59.5% 的 Token 两个 Expert 在不同卡上；bf16 下 Dispatch + Combine 每层每 batch 4.3 MiB |
| §12 MiniMind | 同样的 Routing 下，MiniMind 的辅助 Loss 正好是 Switch 写法的 **top_k 倍**（2.0006 vs 1.0003）：它的 `load` 是形状 [N, k, E] 的 one-hot 只对 N 求平均；默认 4 个 Expert、top-1 加 straight-through、系数 5e-4 |

发现：
- **相同激活计算量下 MoE 更好**：每个 Token 激活的 FFN 参数同为 315 万，8 个 Expert × top-2 达到 4.305，Dense 为 4.481（−0.18），FFN 参数是 4 倍。8 个全宽 Expert 的 top-1（8 倍参数）没有收益（4.495–4.512）：每个 Token 只看到一个 Expert，每个 Expert 也只分到 1/8 的数据。
- **没有辅助 Loss，负载会塌缩**：无 aux 的 top-2 一层里单个 Expert 最多拿到 36% 的 Assignment（理想 12.5%），32 个 Expert 槽中有 5 个低于 2%，Capacity Factor 1.25 时会丢掉 30%；λ = 0.01 时最大占比 15.0%，丢弃率 0.2%，训练效果也更好（4.305 vs 4.355）。
- **top-1 + 归一化让 Router 没有梯度**：课程代码 `top_k = 1` 时乘的是 $p/p = 1$，1500 步里 Router 权重只变了 0.38%（来自 Weight Decay），Routing 一直是随机初始化的 Routing（这里恰好比较均衡）。MiniMind 用 `w - w.detach() + 1.0` 绕过；加上 aux 后 Router 能学习，丢弃率降到 1.7%。
- **Expert 不是主题**：第 0 层的 Routing 几乎只由 Token ID 决定（高频 Token 100% 去同一个 Expert），是按 Token 分工，不是按主题。
- **在 CPU 上 MoE 更慢**：激活参数相同，训练时间是 Dense 的 1.9 倍（Router、Dispatch、8 个小 GEMM 代替一个大 GEMM）。这个规模下排序 Dispatch 并不比课程的 Mask 快，它的价值在于给 Grouped GEMM Kernel 提供每个 Expert 连续的 Token 切片。
- `minigpt/moe.py`（`MoEFFN`、`make_moe_gpt`）是后续阶段共用的实现。

## 下一步：[Part 4 / Phase 03 — Knowledge Distillation](part4_phase03_distillation.md)

用 Teacher 的 Soft Probability 作为更小 Student 的训练信号：Temperature、KL Divergence、τ² 系数、`F.kl_div`、Hidden-State Distillation，以及两个模型同时运行的显存开销。
