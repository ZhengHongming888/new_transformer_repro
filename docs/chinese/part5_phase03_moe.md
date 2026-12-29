[English](../english/part5_phase03_moe.md) | **中文**

# Part 5 / Phase 03 — MiniGPT + MoE

> 对应实验：[`part5_exp03_moe.py`](../../experiments/part5_phase3_moe/part5_exp03_moe.py)，运行结果：[`part5_exp03_moe.log`](../../result_logs/part5_exp03_moe.log)。
> 使用 [`minigpt/moe.py`](../../minigpt/moe.py) 中的 `MoEFFN`、`upcycle_dense_to_moe`，以及 [`minigpt/sft_runner.py`](../../minigpt/sft_runner.py) 的 Part 3 SFT 设置。为 [Phase 05](part5_phase05_evaluation.md) 写出 `outputs/part5_moe_sft.pth`。MoE 的概念在 [Part 4 / Phase 02](part4_phase02_moe.md)；这一阶段把 `MoEFeedForward` 集成进 MiniGPT 的 Transformer Block 并做微调，完整理解从 Token Routing 到 Expert Computation 的过程。

## 1. Dense FFN vs MoE FFN

```text
input X → LayerNorm → self-attention → residual add → LayerNorm → dense FFN (Linear → GELU → Linear) → residual add → output
```

只替换 FFN，Attention、Embedding、LM Head 都不变。Dense FFN $\mathrm{FFN}(X) = W_2\,\mathrm{GELU}(W_1X + b_1) + b_2$ 让所有 Token 经过同一个 FFN。MoE 变成：

```text
input X [B, T, 256] → router (each token's preference for each expert) → top-k selection (e.g. experts 0 and 2 of 4)
→ weighted expert outputs → output [B, T, 256]
```

**MoE 不会让一个 Token 经过所有 Expert，而是让每个 Token 选择 Top-k 个 Expert。**

## 2. Router 怎么工作

`d_model = 256, num_experts = 8, top_k = 2`，Token $x \in \mathbb{R}^{256}$，$W_r \in \mathbb{R}^{8\times256}$：$z = xW_r^T \in \mathbb{R}^8$，$p_i = \frac{e^{z_i}}{\sum_{j=1}^8 e^{z_j}}$。

| Expert | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 概率 | 0.05 | 0.10 | 0.35 | 0.08 | 0.20 | 0.07 | 0.10 | 0.05 |

Top-2 选择 Expert 2（0.35）和 Expert 4（0.20）；重新归一化 $\tilde p_2 = \frac{0.35}{0.35 + 0.20} = 0.636$，$\tilde p_4 = 0.364$，所以

$$y = 0.636\,E_2(x) + 0.364\,E_4(x)$$

这就是一个 Token 完整的 MoE Forward。

## 3. Tensor Shape：从 Batch 到 Expert

`B = 8, T = 512, d_model = 256, num_experts = 8, top_k = 2, d_ff = 1024`，$N = B \times T = 4096$：

| 操作 | Shape |
|---|---|
| Input X | `[8, 512, 256]` |
| Flatten Tokens | `[4096, 256]` |
| Router Logits | `[4096, 8]` |
| Router Top-k / 选中的 Expert ID | `[4096, 2]` |
| Expert Input | `[N_i, 256]` |
| Expert Hidden | `[N_i, 1024]` |
| Expert Output | `[N_i, 256]` |
| Final Output / Reshape | `[4096, 256]` / `[8, 512, 256]` |

每个 Token 选 2 个 Expert，共 $4096 \times 2 = 8192$ 个 Token-Expert Assignment；Routing 均匀时 $N_i = 8192 / 8 = 1024$。真实 Routing 不保证均匀，$N_i$ 随 Router 的选择变化。

## 4. 实现 MoEFeedForward

教学版本，用 Python Loop 逐个处理 Expert，方便理解数据流，但不是高性能 MoE Kernel。

```python
class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MoEFeedForward(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)                                            # Flatten Tokens
        logits = self.router(x_flat)                                         # Router
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, self.top_k, dim=-1)     # Top-k
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)       # 归一化选中的概率
        output = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):                    # Dispatch 到各 Expert
            token_idx, slot_idx = torch.where(topk_indices == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_input = x_flat[token_idx]
            expert_output = expert(expert_input)
            weights = topk_probs[token_idx, slot_idx].unsqueeze(-1)
            output.index_add_(0, token_idx, expert_output * weights)
        return output.reshape(B, T, C)
```

最关键的是 `token_idx, slot_idx = torch.where(topk_indices == expert_id)`：找出哪些 Token 选择了当前 Expert。Token 0 → Expert 2、4，Token 1 → 1、2，Token 2 → 4、7 时：Expert 1：Token 1；Expert 2：Token 0、1；Expert 4：Token 0、2；Expert 7：Token 2。每个 Expert 只计算分给自己的 Token，最后 `index_add_` 把 Expert 输出乘上 Router Weight，累加回原始 Token 位置。这就是 Token Dispatch 和 Combine 的基本思想。

## 5. 把 MoE 集成进 Transformer Block

```python
self.ffn = FeedForward(d_model, d_ff)                                        # 原来
self.ffn = MoEFeedForward(d_model=256, d_ff=1024, num_experts=8, top_k=2)    # 替换为

def forward(self, x):
    x = x + self.attention(self.ln1(x))
    x = x + self.ffn(self.ln2(x))
    return x
```

Attention、Residual Connection、LayerNorm、LM Head 都不变，只有 FFN 变成 MoE。实际训练时还要把 Router 的 Auxiliary Loss 加进总 Loss。

## 6. Load Balancing Loss：为什么需要

理想情况下每个 Expert 处理的 Token 数量相近，但 Router 可能出现：Expert 0：3000、1：2000、2：1000、3：100、4：50、5：20、6：10、7：0。这就是 Expert Load Imbalance：某些 Expert 过载、其他 Expert 没有被充分利用；不同 Expert 工作量差别太大，GPU / XPU 执行效率降低。一种经典的 Auxiliary Loss：

$$f_i = \frac{1}{N}\sum_{t=1}^N \mathbf{1}(\text{Expert}_i \in \mathrm{TopK}(t)),\qquad P_i = \frac{1}{N}\sum_{t=1}^N p_{t,i},\qquad L_{\text{aux}} = E\sum_{i=1}^E f_iP_i,\qquad L_{\text{total}} = L_{\text{LM}} + \lambda L_{\text{aux}}$$

这是经典 Switch 风格 Balancing Objective 的一种形式；不同 MoE 架构可能用不同的 Balancing Objective。

## 7. GPU / Intel XPU 执行：真正的性能挑战

```text
dense:  input tokens → one GEMM → one GEMM → output
MoE:    input tokens → router GEMM → top-k → token dispatch → expert 0 GEMM | expert 1 GEMM | ... → token combine → output
```

| 硬件 | 在 MoE 中的作用 |
|---|---|
| DPAS | Expert FFN 的矩阵乘法 |
| GRF | GEMM Tile、Accumulator 和中间数据 |
| SLM | Workgroup 内共享数据，适用于特定的协作设计 |
| Subgroup | 协作计算、Reduction |
| Global Memory | Expert Weight、Token Buffer、Routing Metadata |

**MoE 的瓶颈不一定是 GEMM**：还可能是 Token Dispatch 的 Scatter / Gather、Expert 负载不均、小规模 GEMM 利用率不足、Kernel Launch 开销，以及 Expert Parallelism 下的 All-to-All 通信。在 XPU 上优化 MoE Kernel，不只是优化 DPAS，也要优化 Routing 和 Token Reordering。

## 8. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | 4096 个 Token、Top-2、8 个 Expert，共多少个 Token-Expert Assignment？ | 8192 |
| 2 | MoE 替换 Dense FFN 后，Block 的哪个部分必须改变？ | FFN |
| 3 | 为什么 MoE 需要 Token Dispatch？ | 把每个 Token 分配给它选中的 Expert |
| 4 | MoE 是否保证比 Dense FFN 更快？ | 不一定：Routing 和 Dispatch 也有开销 |

## 9. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

设置：从 Part 2 的 Base Model 开始，用 `sft_runner.train_sft`，与 Part 3 Full Fine-Tuning 的设置完全相同（17,823 条对话、相同顺序、1500 步 × batch 8 × 512、lr 3e-4、Warmup 5% + Cosine、裁剪 1.0、bf16）。MoE 模型是 `build_model(ffn="moe", d_ff_expert=1024, top_k=2)`：每个 Block 有 8 个与 Dense FFN 同样大小的 SwiGLU Expert，每层 aux 系数 0.01（由 Runner 加进 Loss）。「最大占比」是 64 条验证对话上任一层中最大的 Expert 负载；「差异度」是每个 Expert 与平均 Expert 的距离相对其范数的均值（0 = 完全相同）。

| 训练配置 | 总参数 | 激活 FFN | SFT val | Pretrain val | 最大占比 | 差异度 | 秒 / 步 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Model，未做 SFT | 5.44 M | — | 5.078 | 3.822 | — | — | — |
| Dense Full Fine-Tuning（Part 3） | 5.44 M | 3.15 M | 1.975 | 4.803 | — | — | 0.28 |
| **MoE Upcycling + 1% 噪声** | 27.47 M | 6.29 M | **1.848** | **4.790** | 17.8% | 0.251 | 0.78 |
| MoE Upcycling，Expert 完全相同 | 27.47 M | 6.29 M | 1.850 | 4.792 | 15.6% | 0.250 | 0.79 |
| MoE，预训练 Attention + 随机 Expert | 27.47 M | 6.29 M | 1.870 | 5.467 | 16.4% | 2.644 | 0.80 |

| 章节 | 实测 |
|---|---|
| §1 | Dense 39 个 Key，MoE 127 个，共享 27 个（Embedding、Attention、Norm、LM Head）；所有不同的 Key 都在 `.mlp` 下（Dense 12 个，MoE 100 个） |
| §2 | 课程的 Router 例子：top-2 = Expert [2, 4]，归一化后 [0.636, 0.364] |
| §3 | `[8, 512, 256] → [4096, 256] → Router [4096, 8] → top-k [4096, 2]`，8,192 个 Assignment；随机 Router、随机输入时 N_i = 967–1,078（理想 1,024）；Expert 0：`[978, 256] → [978, 1024] → [978, 256]` |
| §4 | 课程的 `MoEFeedForward`（torch.where + index_add_）与「每个 Expert 都算全部 Token」的参考实现一致（6.0e-08）；`minigpt.moe.MoEFFN` 用同样的 Router 和 Expert 输出完全相同（0.0）；课程的 Dispatch 例子：Expert 1 → Token 1；Expert 2 → Token 0、1；Expert 4 → Token 0、2；Expert 7 → Token 2 |
| §5 | Block 中只有 FFN 类型改变（`GroupedQueryAttention`、`RMSNorm`、`MoEFFN`）；4 层的 aux Loss 初始为 0.0408 |
| §6 | 课程的不均衡例子：最大占比 48.5%，$E\sum f_iP_i$ = 2.935（取 P = f），均衡时为 1.000 |
| §8 | SFT 之后第 0 层各 Expert 的 M 为 `[1367, 916, 970, 629, 1022, 1010, 922, 1356]`；[8, 512] 上一个 MoE 层 11.5 ms = Router 0.41 + 排序 / 计数 0.22 + Gather 0.10 + Experts 8.3 + Combine 0.29 ms，Dense SwiGLU 2.8 ms（top-2 时 FLOPs 是 2 倍）。在同一个 Buffer 的切片上做 8 个 GEMM（1.77 ms）比一个 [8192, 256] GEMM（5.93 ms）还快：在这台 CPU 上切片留在 Cache 里，GPU / XPU 上小 GEMM 的劣势在这里看不出来 |

发现：
- **Upcycling 得到的 MoE 胜过 Dense Full Fine-Tuning**：同样的数据、步数和 lr：SFT val 1.848 vs 1.975，预训练 Loss 相同（4.790 vs 4.803）。它的参数是 5 倍，激活的 FFN 计算量是 2 倍，所以收益来自容量，代价是显存和时间（每步 0.78 vs 0.28 秒）。
- **Upcycling 保住了 Base Model 的知识**：把 Dense FFN 复制进 Expert，预训练 Loss 保持在 4.79；随机 Expert 的 SFT Loss 也差不多（1.870），但预训练 Loss 变成 5.47：Base Model 的 FFN 知识丢了，只能从 SFT 数据里重新学。
- **噪声不是必需的**：完全相同的 Expert 会自己分化，因为每个 Expert 收到的 Token 不同（1500 步后差异度 0.250 vs 0.251；1.850 vs 1.848）。
- **有 aux Loss 时负载保持均衡**（最大占比 15.6–17.8%，理想 12.5%）。
- **这里 MoE 更慢**：top-2、Expert 与 Dense FFN 同样大时，光 Expert 就是 Dense FFN 的 3 倍时间；Routing、排序和 Combine 在 11.5 ms 中只占约 1 ms。Expert 比 Dense FFN 小时 MoE 才划算（Part 4 Phase 02：8 × d_ff 512，激活 FLOPs 相同）。
- 保存的 `outputs/part5_moe_sft.pth` 是「Upcycling + 1% 噪声」那一组。

## 下一步：[Part 5 / Phase 04 — Teacher-Student 知识蒸馏实现](part5_phase04_distillation.md)

两个 MiniGPT：冻结的 Teacher 和更小的 Student；带 Shift 的蒸馏 Loss、`eval()` 与 `no_grad()`、蒸馏一步的显存，以及 Hidden-State Distillation。
