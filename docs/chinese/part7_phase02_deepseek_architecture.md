[English](../english/part7_phase02_deepseek_architecture.md) | **中文**

# Part 7 / Phase 02 — 深入 DeepSeek 架构：DeepSeekMoE 与 MLA

> 对应实验：[`part7_exp02_deepseek.py`](../../experiments/part7_phase2_deepseek/part7_exp02_deepseek.py)，运行结果：[`part7_exp02_deepseek.log`](../../result_logs/part7_exp02_deepseek.log)。
> 对应课程的 **Part 7 Phase 2**，是 Track A（MiniDeepSeek）的第一个阶段。新增共享代码：[`minigpt/deepseek.py`](../../minigpt/deepseek.py)：`MLA`（Latent KV Cache、Decoupled RoPE、`absorb` 开关）、`DeepSeekMoE`（细粒度路由 Expert、共享 Expert、Softmax + 辅助 Loss 或 DeepSeek-V3 的 Sigmoid + Bias 路由），以及 `make_minideepseek`：用与 GQA、SwiGLU 相同的接口把它们换进 ModernGPT 的 Block。

本阶段目标：从 MiniGPT 的 Dense Transformer 出发，逐步演进到 DeepSeek-style 架构。[Phase 01](part7_phase01_architecture_evolution.md) 确定了两条路线：MiniDeepSeek（MLA + DeepSeekMoE + Reasoning RL）和 MiniQwen（GDN + Hybrid Attention + MoE + Reasoning Training）。这一阶段专注 MiniDeepSeek：DeepSeek 为什么要改变标准 Transformer，每项改变解决什么问题。**当模型从几亿参数扩大到几千亿参数时，标准 Transformer 的哪些设计会成为瓶颈？DeepSeek 又是如何解决的？**

## 1. 从 MiniGPT 到 DeepSeek：标准 Transformer 的限制

MiniGPT：Token Embedding（+ 位置）→ 4 × [Norm → Attention → 残差；Norm → Dense FFN → 残差] → Final Norm → LM Head，配置 `vocab_size 6400, d_model 256, n_layers 4, n_heads 8, d_ff 1024, max_seq_len 512`。非常适合学习，但扩展到大规模时会遇到三个问题。

**A. Dense FFN 的参数和计算成本。** $\text{FFN}(x) = W_2\,\text{GELU}(W_1 x + b_1) + b_2$ 忽略 Bias 约有 $P_\text{FFN} = 2 d_\text{model} d_\text{ff}$ 个参数；$d_\text{model} = 4096$、$d_\text{ff} = 14336$ 时每层 $2 \times 4096 \times 14336 = 117.4$ M，每个 Token 都要经过全部权重。

**B. MHA 的 KV Cache。** $M_{KV} = 2 L B T H_{kv} D S$（$L$ 层数、$B$ Batch、$T$ 序列长度、$H_{kv}$ KV Head 数、$D$ Head 维度、$S$ 每元素字节数）随上下文长度和 Batch 增长。

**C. 模型容量与计算量绑定。** Dense Transformer 中所有 FFN 参数都参与每个 Token 的计算，增加容量就要增加每个 Token 的计算量。

DeepSeek 的两个关键设计：**DeepSeekMoE** 增加总容量，但每个 Token 只激活部分 Expert；**MLA** 改变 Attention 的 KV 表示方式，减少 KV Cache。

## 2. DeepSeekMoE：把一个巨大的 Dense FFN 拆成可选择的 Expert

**Dense 与 MoE。** Dense FFN $y = W_2\,\text{SwiGLU}(W_1 x)$ 在 $d_\text{model} = 256, d_\text{ff} = 1024$ 时有 $2 \times 256 \times 1024 = 524{,}288$ 个参数（不计 Bias），每个 Token 都执行同一套权重。MoE 有 $E_1, \dots, E_8$ 个 Expert，各自有 FFN 参数，Router 决定用哪些：$p(x) = \text{softmax}(x W_r^\top)$，$I(x) = \text{TopK}(p(x), k)$，$y = \sum_{i \in I(x)} \tilde p_i(x) E_i(x)$。每个 Token 只执行被选中的 Expert，所以总参数可以增加，而每个 Token 的激活计算不按同样比例增加。

**为什么不满足于普通 Top-k MoE？** DeepSeekMoE 提出两个设计：

1. **Fine-Grained Expert Segmentation**：把 Expert 切得更细，让 Router 有更多组合。
2. **Shared Experts**：一部分 Expert 不参与路由，所有 Token 都经过它们，负责学习通用知识。

细粒度：与其从 8 个大 Expert 中选 2 个，不如切成更多小 Expert、激活更多个，保持总的 Expert 计算预算大致不变：

| 设计 | Expert 数 | 激活数 | 每个 Expert 的 FFN 宽度 |
|---|---:|---:|---:|
| 普通 MoE | 8 | 2 | 1024 |
| 细粒度 MoE | 32 | 8 | 256 |

$d_\text{model} = 256$ 时：普通 MoE 激活 $2 \times (2 \times 256 \times 1024) = 1{,}048{,}576$ 个 FFN 参数，细粒度 $8 \times (2 \times 256 \times 256) = 1{,}048{,}576$：一样多，但可以从更多、更细的 Expert 中组合信息（教学配置，不是 DeepSeek-V3 的真实配置）。

**Shared Experts。** 像 "Explain how matrix multiplication works." 这样的 Token 既包含通用语言知识也包含数学知识；如果全部交给路由 Expert，多个 Expert 会重复学习通用能力。DeepSeekMoE 引入共享 Expert：

$$y = \underbrace{\sum_{i \in \text{Shared}} E_i(x)}_{\text{共享 Expert}} + \underbrace{\sum_{j \in \text{Routed}} \tilde p_j E_j(x)}_{\text{路由 Expert}}$$

共享 Expert 学习通用表示，路由 Expert 学习更细粒度、可选择的知识，减轻路由 Expert 重复学习通用知识的压力。目标是提升 Expert Specialization，而不是保证每个 Expert 都形成人类可解释的领域。**DeepSeek-V3**：1 个共享 Expert、256 个路由 Expert、每个 Token 激活 8 个路由 Expert，所以每个 Token 经过 9 条 Expert FFN 路径，与教学版 `num_experts=8, top_k=2` 差别很大。

## 3. MLA：为什么 DeepSeek 不直接用 GQA？

MHA 每个 Query Head 有自己的 K / V Head，GQA 让多个 Query Head 共享 K / V Head，MQA 所有 Query Head 共享一个；GQA 的目标是减少 KV Cache。DeepSeek 走得更远：**不只是减少 KV Head，而是把 K / V 信息压缩到一个低维 Latent 表示中**，这就是 Multi-head Latent Attention。

**MHA 的 KV Cache。** $B = 2, T = 512, H = 8, D = 32$ 时：$K, V$ 是 `[2, 8, 512, 32]`；每个 Token 存 $2 \times H \times D = 512$ 个元素，BF16 下每层 1,024 字节，4 层 4,096 字节（只是示例模型）。

**先压缩，再恢复。** 不再是 $K = XW_K$、$V = XW_V$，而是 $c_t^{KV} = W^{DKV} h_t$（Down Projection 到 KV Latent），$k_t^C = W^{UK} c_t^{KV}$、$v_t^C = W^{UV} c_t^{KV}$（Key / Value Up Projection）。**推理时缓存的是 $c_t^{KV}$，而不是每个 Head 完整展开的 K 和 V。** 两条路径：Cache Path（Hidden State → KV Down Projection → Latent Cache）和 Attention Path（Latent Cache → K / V Up Projection → Attention）。缓存宽度从 $2HD$ 变为约 $d_c^{KV} + d_\text{rope}$，$d_\text{rope}$ 是单独保存的 RoPE Key 维度。

**为什么 RoPE 要单独处理。** 标准 Attention 对 Q 和 K 做旋转：$Q' = \text{RoPE}(Q)$、$K' = \text{RoPE}(K)$。如果把带位置旋转的 K 一起压缩进 Latent，位置编码和低秩压缩之间的关系会变复杂。DeepSeek 使用 **Decoupled RoPE**：$q_i = [q_i^C; q_i^R]$、$k_i = [k_i^C; k^R]$，分成 Content 部分和 RoPE 部分：

$$s_{ij} = \frac{(q_i^C)^\top k_j^C + (q_i^R)^\top k_j^R}{\sqrt{d_h + d_h^R}}$$

每个 Head 有自己的 Content Query / Key，而 RoPE Key 可以在所有 Head 之间共享。这样既保留了 Latent 压缩带来的 KV Cache 优势，也保留了 RoPE 的相对位置信息。

**用 Tensor Shape 理解 MLA。** 教学版 MiniDeepSeek（我们自选的参数，不是 DeepSeek-V3 的）：`d_model 256, n_heads 8, head_dim 32, kv_lora_rank 64, q_lora_rank 64, rope_dim 8`，$X$ `[2, 512, 256]`：

| 步骤 | 计算 | Shape |
|---|---|---|
| 1 KV Down Projection | $c^{KV} = XW^{DKV}$，`[2, 512, 256] × [256, 64]` | `[2, 512, 64]`，**放进 KV Cache** |
| 2 KV Up Projection | $K^C = c^{KV}W^{UK}$，$V^C = c^{KV}W^{UV}$ | 各 `[2, 512, 8, 32]`，计算时恢复，不缓存 |
| 3 RoPE Key | $K^R = \text{RoPE}(XW^{KR})$ | `[2, 512, 8]`，所有 Head 共享 |
| 4 Query | $c^Q = XW^{DQ}$ `[2, 512, 64]` → $Q^C$ `[2, 512, 8, 32]`、$Q^R$ `[2, 512, 8, 8]` | $Q = [Q^C; Q^R]$、$K = [K^C; K^R]$：`[2, 512, 8, 40]` |
| 5 Attention | 把 Head 维提前：$Q, K$ `[2, 8, 512, 40]` | Scores `[2, 8, 512, 512]`，$O$ `[2, 8, 512, 32]` → `[2, 512, 256]` → Output Projection |

**能减少多少？** MHA 每个 Token 缓存 $2 \times 8 \times 32 = 512$ 个元素，MLA 是 $64 + 8 = 72$：$72 / 512 = 14.06\%$，少 7.11 倍，节省 85.9%。这是缓存元素数的比较，不代表 Decode 延迟也会快 7.11 倍。

**Absorption。** 如果每次 Decode 都把整个 Latent Cache 展开成 K / V，MLA 会增加很多计算。DeepSeek 的关键优化是利用矩阵乘法结合律改变计算顺序。由 $K^C = c^{KV} W^{UK}$：

$$Q^C (K^C)^\top = Q^C (W^{UK})^\top (c^{KV})^\top = \underbrace{Q^C (W^{UK})^\top}_{\widetilde Q} (c^{KV})^\top, \qquad A V^C = A (c^{KV} W^{UV}) = (A c^{KV}) W^{UV}$$

先把 Query 投影到 Latent 空间，直接与 Latent Cache 计算 Score，加权求和之后再乘 $W^{UV}$：K 和 V 都不必展开。实际 Kernel 的计算顺序、融合方式和性能取决于 Tensor Layout、Batch、序列长度和硬件；数学上可以重排，不代表每种执行形态都更快。

## 4. 把 MLA 和 DeepSeekMoE 放进同一个 Block

```text
输入 Hidden State X
  → RMSNorm → Multi-head Latent Attention（KV 压缩 + Decoupled RoPE + Absorption）→ 残差相加
  → RMSNorm → DeepSeekMoE（共享 Expert + 细粒度路由 Expert）                     → 残差相加
  → 输出 Hidden State
```

**MLA 解决 Attention 的记忆表示问题；MoE 解决 FFN 的参数 / 计算分配问题。** 它们不是互相替代的技术，可以在同一个 Block 中组合。

## 5. GPU / XPU 执行

**DeepSeekMoE。** $B = 8, T = 512, d = 256$ 时：$X$ `[8, 512, 256]` → `[4096, 256]`，Router `[4096, E]`，Top-k Indices `[4096, k]`，然后是 Router GEMM → Top-k 选择 → Token Dispatch → Expert 分组 → Grouped GEMM → Token Combine。

| 硬件资源 | MoE Kernel 关注点 |
|---|---|
| DPAS | Expert FFN GEMM |
| GRF | Expert Tile 和 Accumulator |
| SLM | Workgroup 内部数据共享 |
| Subgroup | Router、Reduction、Index 协作 |
| Global Memory | Expert 权重、Token Buffer |
| Memory Bandwidth | Dispatch 和 Gather / Combine |

Expert 不等于 Workgroup：一个 Expert 可以由多个 Workgroup 共同计算，一个 Kernel 也可以同时处理多个 Expert。

**MLA** 改变的不只是 Cache 大小，还有 Decode Kernel 的工作负载。MHA Decode：$Q_\text{new}$ `[B, H, 1, D]`，$K_\text{cache}, V_\text{cache}$ `[B, H, T, D]`。MLA Decode：$c^{KV}_\text{new}$ `[B, d_c]`，$C^{KV}_\text{cache}$ `[B, T, d_c]`，$K^R_\text{cache}$ `[B, T, d_rope]`；新 Token 的 Latent 追加进 Cache，Query 对 Latent Cache 做 Attention。可能的 Kernel 优化方向：连续读取 Latent Cache、融合 Query Projection 与 Absorption、单独处理 RoPE 分支、Score 用 Online Softmax、减少解压的中间 Tensor、控制 GRF Pressure。这些是可以研究的方向，并不是所有 Xe MLA Kernel 都这样实现。

## 6. 如何实现 MiniDeepSeek

不要一开始就同时加入 MLA 和 DeepSeekMoE；按三个版本演进，每次回答一个问题：

| 版本 | Attention | FFN | 研究目标 |
|---|---|---|---|
| MiniDeepSeek-v0 | MHA | Dense | Baseline |
| MiniDeepSeek-v1 | MHA | DeepSeekMoE | Expert Specialization |
| MiniDeepSeek-v2 | MLA | DeepSeekMoE | KV 压缩 + MoE |

课程给出的第一版配置：`vocab_size 6400, max_seq_len 1024, d_model 256, n_layers 4, n_heads 8, d_ff 1024`，DeepSeekMoE `num_routed_experts 8, num_shared_experts 1, top_k 2`，MLA `kv_lora_rank 64, q_lora_rank 64, rope_dim 8`：这是研究设计原理的 Mini Model，不是缩小版的 DeepSeek-V3。建议的代码结构 `models/minideepseek/{config, model, transformer_block, attention/{mha, mla, rope}, moe/{router, expert, shared_expert, deepseek_moe}, cache/mla_cache}.py`（本仓库合并为一个模块 [`minigpt/deepseek.py`](../../minigpt/deepseek.py)）。三个验证指标：**正确性**（MLA 与展开 K / V 的参考实现一致）、**显存**（MHA、GQA、MLA 每个 Token 的 KV Cache）、**性能**（分别测 Prefill 和 Decode，不能只比较理论 FLOPs）。

## 7. 总结

**DeepSeekMoE，参数容量优化**：细粒度 Expert + 共享 Expert + Top-k 路由：怎样增加总参数量，同时控制每个 Token 的激活计算量。**MLA，KV Cache 优化**：低秩 KV 压缩 + Decoupled RoPE + Absorption：怎样在保留多头 Attention 表达能力的同时，降低 Decode 阶段的 KV Cache 显存。

## 8. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

预训练沿用 Part 4 Phase 2 的设置（12,093 段 512 Token 的 MiniMind 文本，1,500 步 × Batch 8，AdamW 3e-4，Warm-up + Cosine，bf16 Autocast，辅助 Loss 系数 0.01，在 300 篇未见过的文档上算 Held-out Loss）。所有运行都保留 MiniGPT 的 Embedding、Norm 和 4 层；MHA 即 8 个 KV Head。各 MoE 设计的 Expert 总宽度和激活宽度相同：总宽度 8 × 1024 = 32 × 256 = (1 + 31) × 256，激活宽度 2 × 1024 = 8 × 256 = (1 + 7) × 256。

| 运行 | 参数 | 激活 | KV 字节 / Token | Held-out Loss | Expert 负载 最大 / 最小（均匀） | 用时 |
|---|---:|---:|---:|---:|---|---:|
| v0：MHA + Dense SwiGLU 1024 | 5.84 M | 5.84 M | 4,096 | 4.455 | — | 9.4 分钟 |
| MHA + Dense 2048（与 MoE 激活 FFN 相同） | 8.98 M | 8.98 M | 4,096 | 4.346 | — | 7.0 分钟 |
| MHA + MoE 8 × 1024，top-2 | 27.86 M | 8.99 M | 4,096 | 4.229 | 14.9% / 10.5%（12.5%） | 19.2 分钟 |
| MHA + 细粒度 32 × 256，top-8 | 27.89 M | 9.01 M | 4,096 | **4.221** | 4.7% / 2.0%（3.1%） | 29.4 分钟 |
| **v1**：MHA + DeepSeekMoE，1 共享 + 31 × 256，top-7 | 27.89 M | 9.01 M | 4,096 | 4.282 | 5.2% / 2.1%（3.2%） | 29.0 分钟 |
| v1 + V3 路由：Sigmoid + Bias，无辅助 Loss | 27.89 M | 9.01 M | 4,096 | 4.298 | **3.8% / 2.7%**（3.2%） | 25.7 分钟 |
| MLA + Dense 1024 | 5.40 M | 5.40 M | **576** | 4.544 | — | 12.6 分钟 |
| **v2**：MLA + DeepSeekMoE | 27.45 M | 8.58 M | **576** | 4.281 | 4.7% / 2.3%（3.2%） | 32.9 分钟 |

在训练好的模型上做消融（Held-out Loss 的增量）：

| 模型 | 关掉最忙的 1/8 路由 Expert | 关掉最忙的 1/4 | 去掉共享 Expert | 去掉最忙的一个路由 Expert |
|---|---:|---:|---:|---:|
| MoE 8 × 1024，top-2 | +0.332 | +0.499 | — | — |
| 细粒度 32 × 256，top-8 | +0.062 | +0.192 | — | — |
| v1 DeepSeekMoE | +0.050 | +0.145 | **+0.177** | +0.007 |

![part7 exp02 DeepSeek](../figures/part7_exp02_deepseek.png)

| 小节 | 实测 |
|---|---|
| §1 | 课程的 2 × 4096 × 14336 = 117,440,512 = 117.4 M（SwiGLU 为 176.2 M）；MiniGPT 的 KV Cache：MHA 每 Token 4,096 字节，GQA 2 为 1,024 |
| §2 | 2 × (2 × 256 × 1024) = 8 × (2 × 256 × 256) = 1,048,576 激活参数；换成 SwiGLU Expert 后三种设计每层都是 6.29 M Expert 参数、激活 1.58 M，但可能的 Expert 组合分别是 28、10,518,300 和 2,629,575。两个共享 Expert 相加等于一个两倍宽的 SwiGLU（3.0e-8），所以多个共享 Expert 就是一个宽 MLP。课程的配置（1 共享 + 8 × 1024，top-2）激活 2.36 M，比其他设计多 50%。DeepSeek-V3：256 个 Expert 中 1 + 8，Sigmoid 打分，8 组选 4 组，`noaux_tc`，路由缩放 2.5 |
| §3 | 课程推演的每个 Shape 都实测一致：c_KV `[2, 512, 64]`、K^C / V^C `[2, 8, 512, 32]`、K^R `[2, 512, 8]`、c^Q `[2, 512, 64]`、Q^C `[2, 8, 512, 32]`、Q^R `[2, 8, 512, 8]`、Scores `[2, 8, 512, 512]`、O `[2, 8, 512, 32]` → `[2, 512, 256]`；Cache Tensor `[2, 512, 64]` + `[2, 512, 8]`，每个 Token 72 个元素（14.06%，7.11 倍）。float64 下 Absorbed 形式、以及 24 Token Prefill + 16 步基于 Latent Cache 的 Decode，与展开的参考实现相差 **5.6e-16**。如果改为旋转 Content Key（Coupled RoPE），Absorbed Score 错 **88.8%**；不旋转时一致到 5.3e-15。单层单步 Decode：Absorption 把 FLOPs 减少 28–31 倍（8,192 Token 时 547 → 18 MFLOP），但在这台 CPU 上时间只快 1.05–1.32 倍。MLA 每层 Attention 参数 153,728，MHA 262,144，GQA 2 为 163,840 |
| §4 | MiniDeepSeek-v2（教学配置）：27.45 M 参数，每个 Token 激活 8.58 M（31%） |
| §5 | DeepSeekMoE 对 `[4096, 256]` 的 Dispatch：Router `[4096, 31]`，Indices `[4096, 7]`，28,672 个分配，每个 Expert 的 GEMM M 在 852 到 1,015 之间（随机初始化）；共享 Expert 是一个 M = 4,096 的 GEMM |
| §7 | Batch 1、fp32、Dense FFN 的 Decode：2,048 个缓存 Token 时 TPOT 为 MHA 3.13 ms、GQA 4.11 ms、MLA 展开 4.58 ms、MLA Absorbed 4.08 ms；2,048 Token 的 TTFT 为 MHA 288 ms、MLA 516–564 ms |

结论：
- **激活计算相同时，MoE 换来更低的 Loss。** 每层激活 FFN 参数都是 1.57 M 时，所有 MoE 都优于 Dense 2048（4.221–4.298 vs 4.346）和 v0 Baseline（4.455），代价是 3 倍的存储参数，以及这个 Python Dispatch 循环 2–5 倍的 CPU 时间。
- **细粒度 Expert 让知识更分散。** 关掉最忙的 1/8 路由 Expert，8 个大 Expert 的模型 Loss 增加 +0.332，32 个小 Expert 只增加 +0.062（带共享 Expert 为 +0.050）：没有哪个 Expert 是关键的，正如 DeepSeekMoE 所论证的。但在这个规模和训练长度下，细粒度在 Loss 上只略好一点（4.221 vs 4.229）。
- **共享 Expert 承载通用知识**：去掉它（只占 Expert 权重的 1/32）Loss 增加 +0.177，去掉最忙的路由 Expert 只增加 +0.007。但在 5 M 级模型上训练 1,500 步，1 共享 + 31 路由（4.282）反而略差于 32 个路由 Expert（4.221）：DeepSeekMoE 报告的收益在这个规模上看不到。
- **DeepSeek-V3 的无辅助 Loss 路由负载最均衡**：Sigmoid 打分加每步 ±1e-3 调整的 Expert Bias，在没有任何辅助 Loss 的情况下让 31 个 Expert 都保持在 2.7%–3.8%（均匀为 3.2%），Loss 相当（4.298 vs 4.282）。
- **MLA 用一点质量换来 7.1 倍更小的 Cache。** 配 Dense FFN 时 MLA 的 Loss 高 +0.089（4.544 vs 4.455），每 Token 的 Cache 从 4,096 字节降到 576；配 DeepSeekMoE 时差距消失（v2 4.281 vs v1 4.282）。
- **Absorption 精确，但在这里并不免费。** 它去掉了 97% 的 Decode FLOPs，但在矩阵很小的 CPU 上单步时间几乎不变，而且两种 MLA 形式在 Prefill 和 Decode 上都比 MHA 慢：Cache 节省的收益出现在 Decode 受带宽限制的场景（大 Cache、大 Batch、GPU / XPU），而不是这个玩具设置。
- **Decoupled RoPE 是必需的，不是细节**：Content Key 被旋转时，重排 $Q^C (W^{UK})^\top (c^{KV})^\top$ 会错 89%，因为旋转依赖 Key 的位置，夹在 $W^{UK}$ 与缓存的 Latent 之间。

## 下一步：[Part 7 / Phase 03 — DeepSeek 推理训练](part7_phase03_deepseek_reasoning.md)

Phase 03：DeepSeek 推理训练：为什么 DeepSeek-R1-Zero 可以从 Base Model 直接做 RL，Cold-start SFT 解决什么问题，GRPO 如何改善推理轨迹，Verifiable Reward（数学和代码 Verifier），用 Rejection Sampling 把 RL 生成的轨迹重新变成 SFT 数据，以及把 Part 6 的 GRPO / CISPO 接入 MiniDeepSeek。
