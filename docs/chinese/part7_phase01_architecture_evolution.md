[English](../english/part7_phase01_architecture_evolution.md) | **中文**

# Part 7 / Phase 01 — 架构演进：MiniGPT vs DeepSeek-R1 vs Qwen3.6

> 对应实验：[`part7_exp01_architecture.py`](../../experiments/part7_phase1_architecture/part7_exp01_architecture.py)，运行结果：[`part7_exp01_architecture.log`](../../result_logs/part7_exp01_architecture.log)。
> 对应课程的 **Part 7 Phase 1**。真实模型的数据来自它们公开的 `config.json`，以及 safetensors 文件头里的 Tensor Shape（由 [`scripts/fetch_part7_model_shapes.py`](../../scripts/fetch_part7_model_shapes.py) 读取，不下载权重），保存在 [`configs/`](../../experiments/part7_phase1_architecture/configs/)。

Part 7 把 MiniGPT 作为**两条独立的 Advanced Reasoning Model 演进路线**的起点：

- **Track A — DeepSeek-style Reasoning Model**：研究 DeepSeek-R1 的推理训练方法：Long Chain-of-Thought、强化学习、GRPO，以及 RL 如何让模型逐渐学会复杂推理。
- **Track B — Qwen-style Advanced Model**：研究 Qwen3.6 的模型架构：Hybrid Attention、Gated DeltaNet（GDN）、GQA、MoE、长上下文和高效推理，再结合推理训练。

要回答三个问题：DeepSeek-R1 和 Qwen3.6 相比我们的 MiniGPT 增加了什么、改变了什么？哪些改变属于模型架构，哪些属于训练算法，哪些属于推理系统？能不能从 MiniGPT 出发，真的演进出 `MiniDeepSeek` 和 `MiniQwen` 两个模型？答案是可以，在教学和研究规模上可以实现，而且非常值得做；但不能把 256 维、4 层的 MiniGPT 简单放大，就认为它成了 DeepSeek-R1 或 Qwen3.6。真正的演进同时涉及模型结构、训练数据、训练目标、RL 算法和推理系统。

## 1. Reasoning Model 不等于一种新的 Transformer

Part 1–5 研究了模型的构建、训练和部署；Part 6 加入了偏好对齐和强化学习。Part 7 要理解：一个普通的自回归语言模型，如何通过架构演进和训练演进，成为能做复杂推理的模型。这里有两个相互独立、但可以组合的维度：

| 维度 A：模型架构 | 维度 B：推理能力 |
|---|---|
| 模型如何表示、存储和处理上下文，每个 Token 用多少计算 | 模型学会什么行为，推理能力如何提升 |
| Dense Transformer、GQA / MLA、Gated DeltaNet、MoE、Multi-Token Prediction | Reasoning SFT、Long CoT、Verifiable Reward、GRPO / PPO / CISPO、Rejection Sampling / Distillation |

**不改变 Transformer 架构，也能把 MiniGPT 训练成一个初级的 Reasoning Model**：MiniGPT → Reasoning SFT → GRPO → Reasoning MiniGPT（这正是 Part 6 Phase 05 做的）。但要学习 Qwen3.6 的 GDN、Hybrid Attention 和 MoE，就必须改架构；所以分成两条路线。

## 2. DeepSeek-R1：重点是如何训练出推理能力

DeepSeek-R1 并不是从零设计的一种"Reasoning Transformer"。它的基础是 **DeepSeek-V3**：V3 提供强大的 MoE Backbone，R1 通过专门的多阶段训练让这个 Backbone 获得更强的推理能力。

| 组件 | DeepSeek-V3 / R1 Backbone |
|---|---|
| 模型类型 | Decoder-only Transformer |
| 架构 | MoE |
| 总参数 | 671 B |
| 激活参数 | 每个 Token 37 B |
| Attention | Multi-head Latent Attention（MLA） |
| FFN | DeepSeekMoE |
| Experts | 256 个路由 Expert + 共享 Expert |
| 上下文 | 最长 128 K |
| 额外目标 | Multi-Token Prediction |

**MLA。** 标准 MHA / GQA 缓存由 $Q = XW_Q$、$K = XW_K$、$V = XW_V$ 算出的 K / V。MLA 把 K / V 信息压缩到一个较小的 Latent 表示里，计算 Attention 时再恢复所需的表示，从而减少 KV Cache 的存储：目标与 GQA 相同，数学实现不同（Phase 02）。

**DeepSeekMoE。** Part 4 的 MoE 是 $y = \sum_{i \in \text{TopK}} \tilde p_i E_i(x)$。DeepSeekMoE 进一步引入细粒度 Expert、更细的路由和共享 Expert，不只是把一个 FFN 换成几个独立 Expert。

**训练。** 有两个版本：**DeepSeek-R1-Zero** 从 DeepSeek-V3-Base 出发，直接做大规模 RL，没有常规的 SFT 冷启动。**DeepSeek-R1** 增加了 Cold-start 数据、Reasoning RL、Rejection Sampling、SFT 和进一步的 RL，以改善推理能力和输出质量：

```text
DeepSeek-V3 Base Model（预训练 MoE Backbone）
  → Cold-start Reasoning SFT（学习可读、连贯的推理格式）
  → Reasoning RL：GRPO（数学 / 代码 / 可验证 Reward）
  → Rejection Sampling + SFT（筛选高质量推理轨迹）
  → Final RL（推理质量 + Helpfulness + Alignment）
  → DeepSeek-R1-style Reasoning Model
```

GRPO 逐渐教会模型的是：不急于给答案，而是尝试不同推理路径；发现当前推理中的错误；重新检查计算或代码；得到正确答案后，学会哪些推理轨迹更有价值。这不是说模型有了自我意识，而是训练目标让生成策略偏向更有效的推理行为。R1 论文展示了 RL 过程中逐渐出现的反思和验证行为。

## 3. Qwen3.6：重点是如何演进模型架构

Qwen3.6 是另一条路线：在保持模型能力的同时，降低长上下文和推理阶段的计算成本。研究对象是 **Qwen3.6-35B-A3B**，一个 35 B 总参数、约 3 B 激活参数的 MoE 模型。

| 组件 | MiniGPT（课程） | Qwen3.6-35B-A3B |
|---|---|---|
| Backbone | Dense Transformer | Hybrid Transformer |
| Hidden Size | 256 | 2048 |
| 层数 | 4 | 40 |
| Attention | 标准 MHA | GDN + Gated Attention |
| KV 策略 | 完整 KV Cache | Hybrid State + KV Cache |
| Attention Heads | 8 个 Q Head | Full Attention 中 16 Q / 2 KV |
| FFN | Dense FFN | MoE |
| Experts | 无 | 256 路由 + 1 共享 |
| 激活 Experts | — | 8 路由 + 1 共享 |
| 上下文 | 512 | 原生 262,144 |
| MTP | 无 | 有 |

布局：$10 \times [\,3 \times (\text{GDN} \to \text{MoE}) + 1 \times (\text{GatedAttention} \to \text{MoE})\,]$：每 4 个 Block 中 3 个用 Gated DeltaNet、1 个用 Gated Attention，每个 Block 后面都有 MoE FFN。Gated Attention 使用 GQA，16 个 Query Head、2 个 KV Head，Head Dimension 256；GDN 使用另一套 Q/K 和 V Head 配置。

**为什么需要 GDN + Gated Attention？** 标准 Attention $O = \text{softmax}(QK^\top/\sqrt{d_k})V$ 对长度 $T$ 的序列计算量约为 $O(T^2 D)$，T 从 512 增长到 128 K 时成本急剧上升。Gated DeltaNet 属于 Linear Attention / 递归序列建模路线：维护一个随 Token 更新的状态，而不是每次对完整历史 K / V 做 Attention，可以粗略写成 $S_t = f(S_{t-1}, k_t, v_t, \text{gate}_t)$、$o_t = g(S_t, q_t)$（准确的 Delta Rule、Gate 和多头形式在 Phase 04 推导）。GDN 高效地处理长历史；Gated Attention 保留显式的 Token 间交互；Hybrid 兼顾两者。**GDN 不等于 Softmax Attention，它的 State 也不只是一个更小的 KV Cache**：它有自己的 State Layout、更新公式和 Kernel 实现。

**执行。** 处理长度 8,192 的序列时，Full Attention Block 要对历史 K / V 做 Attention、需要 KV Cache；GDN Block 主要是更新和读取递归状态：

| | Full Attention | GDN |
|---|---|---|
| 历史信息 | KV Cache | Recurrent State |
| 主要计算 | $QK^\top$ + $PV$ | State Update + Read |
| 长序列 | 二次方 Attention 工作量 | 线性递归工作量 |
| Decode | 读取历史 KV | 更新 / 读取 State |
| Kernel 难点 | Attention Tiling、Online Softmax | State Update、Memory Layout |

在 Intel Xe 上：DPAS 做 Attention 和 Expert 的 GEMM；GRF 存放 Q / K / V、State 和 Accumulator；SLM 用于 Workgroup 内的数据共享和局部 Reduction；Subgroup 协作完成 Attention、State Update 和 Reduction；Global Memory 存放 KV Cache、GDN State、Expert 权重和 Token Dispatch 数据。某个 Kernel 是否真的用了 DPAS、SLM，要看具体实现和数据类型，不能只凭模型架构推断。

## 4. 三个模型放在一起

| | 我们的 MiniGPT | DeepSeek-R1 | Qwen3.6-35B-A3B |
|---|---|---|---|
| 核心目标 | 学习基本 LLM | 强化复杂推理 | 高效通用模型 + 推理 |
| Backbone | Dense Transformer | DeepSeek-V3 MoE | Hybrid Transformer |
| Attention | MHA | MLA | GDN + GQA |
| FFN | Dense FFN | DeepSeekMoE | MoE |
| 路由 | 无 | 细粒度 MoE 路由 | Top-k MoE |
| 位置编码 | 视实现为 Learned / RoPE | 配合 MLA 的 RoPE 变体 | Gated Attention 中的 RoPE |
| KV Cache | 标准 | MLA 压缩的 KV 表示 | Full Attention KV + GDN State |
| 训练 | 预训练 | 预训练 + 多阶段 SFT / RL | 预训练 + Post-training |
| 推理 RL | DPO / PPO / GRPO / CISPO 练习 | GRPO | Post-training 流程 |
| MTP | 无 | 有 | 有 |
| 上下文 | 512 | 128 K | 原生 262 K |

DeepSeek 和 Qwen 的区别不只是 Attention 不同，而是在整个模型架构、记忆表示和计算分配上采用了不同设计：DeepSeek 的重点是 MLA + DeepSeekMoE + Reasoning RL，Qwen3.6 的重点是 GDN + Gated Attention + MoE + Multi-Token Prediction。

## 5. 我们的 MiniGPT 可以演进成这两个模型吗？

可以，前提是把它当作一个可演进的 Research Backbone，而不是直接放大。当前 MiniGPT：`vocab_size 6400, max_seq_len 512, d_model 256, n_layers 4, n_heads 8, d_ff 1024`。目标不是复制 35 B 或 671 B 参数，而是实现它们的核心设计原理：保留一个共同的 Base Model，在同一个仓库里建立两个独立分支，共享数据、Tokenizer 和训练基础设施，架构和权重各自独立。

```text
                      MiniGPT Base（Dense Transformer，PyTorch）
               ┌────────────────────────┴────────────────────────┐
  Track A：MiniDeepSeek（DeepSeek-style）           Track B：MiniQwen（Qwen-style）
  Dense → MLA → MoE                                 MHA → GDN + GQA
  Reasoning SFT → GRPO、Rejection Sampling          Dense FFN → MoE、MTP + Reasoning RL
```

**Track A — MiniDeepSeek：强化学习如何教会语言模型推理？**

| 阶段 | 演进 | 要实现的内容 |
|---|---|---|
| A0 | MiniGPT Base | 当前 4 层 Dense Transformer |
| A1 | Reasoning SFT | 数学、代码、逐步推理 |
| A2 | GRPO | Group Sampling + Reward + Advantage |
| A3 | Reasoning RL | 多轮 RL、Long CoT、Verifier |
| A4 | Rejection Sampling | 生成大量答案，筛选正确的推理轨迹 |
| A5 | Reasoning SFT v2 | 用筛选后的数据再训练 |
| A6 | Advanced RL | GRPO 与 CISPO 对比 |
| A7 | DeepSeek 架构 | DeepSeekMoE + MLA |

A1–A6 先用当前的 Dense MiniGPT，把架构和训练算法分开：如果一开始同时引入 MLA、MoE、GRPO 和 Long CoT，出现 Loss 不收敛、Reward 不增长或输出异常时，很难知道问题出在哪里。**A1** 把 `{"instruction": "What is 17 * 23?", "response": "17 * 23 = 391."}` 扩展为 `{"prompt": ..., "reasoning": "17 * 20 = 340. 17 * 3 = 51. 340 + 51 = 391.", "answer": "391"}`，目标仍是 $L_\text{SFT} = -\sum_t \log P_\theta(y_t \mid x, y_{<t})$，但 $y$ 现在包含推理轨迹。**A2**：`What is 17 × 23?` 的四个回答（391、381、391、371），只看最终答案的 Verifier 给出 Reward $[1, 0, 1, 0]$：$\mu = 0.5$、$\sigma = 0.5$、$A = [1, -1, 1, -1]$；GRPO 提高正确回答的概率。只检查最终答案的 Verifier 可能奖励碰巧猜对的回答，所以 Verifier、Reward 设计和推理轨迹质量都很重要。

**Track B — MiniQwen：如何重新设计 Transformer，提升长上下文效率和模型容量？**

| 阶段 | 演进 | 要实现的内容 |
|---|---|---|
| B0 | MiniGPT Base | Dense MHA + Dense FFN |
| B1 | GQA | 减少 KV Head 和 KV Cache |
| B2 | RoPE | 位置编码 |
| B3 | GDN | Gated DeltaNet 的 State Update |
| B4 | Hybrid Attention | 3 GDN : 1 Gated Attention |
| B5 | MoE | Router + Experts + Top-k |
| B6 | MTP | Multi-Token Prediction |
| B7 | Reasoning Post-training | SFT + GRPO / 偏好对齐 |
| B8 | XPU 优化 | Prefill / Decode / State Update / MoE Kernel |

B3–B4 是核心。**B1**：从 $H_q = 8, H_{kv} = 8$ 改为 $H_q = 8, H_{kv} = 2$，$G = H_q / H_{kv} = 4$：Q0–Q3 共享 KV0，Q4–Q7 共享 KV1。**B3**：Q / K / V 投影、Head 分组、Gate、Delta Rule、递归 State Update、Prefill 的并行路径、Decode 的增量路径；在 $B = 2, T = 128, H = 4, D = 32$、每个 Head 一个 $D_k \times D_v$ 矩阵时，State 是 $S \in \mathbb{R}^{B \times H \times D_k \times D_v}$ = `[2, 4, 32, 32]`，每生成一个 Token 更新一次，不需要重新读取历史。**B5**：`d_model 256, d_ff 1024, 8 个 Expert, top-2`：$X$ `[8, 512, 256]` → `[4096, 256]` → Router `[4096, 8]` → Indices `[4096, 2]` → 4,096 × 2 = 8,192 个 Token-Expert 分配；之后是 Grouped GEMM、Token Dispatch、Scatter / Gather、Load Balancing 和 Expert Parallelism。

## 6. 两条路线的目标

**MiniDeepSeek，Reasoning-first Model**：DeepSeek-R1 训练流程、Long CoT、GRPO / CISPO、Reward Verifier、Rejection Sampling、DeepSeekMoE / MLA。核心问题：如何通过 RL 产生更好的推理行为？**MiniQwen，Architecture + Reasoning Model**：Gated DeltaNet、Hybrid Attention、GQA、MoE、MTP、长上下文推理、Reasoning Post-training。核心问题：如何通过新的架构和训练，同时提升能力和效率？两者最终都支持 Reasoning SFT、GRPO 和 CISPO；一个优先研究训练，另一个优先研究架构。

## 7. 项目结构

```text
models/{minigpt, minideepseek (mla, moe), miniqwen (gqa, gdn, hybrid_attention, moe, mtp)}
datasets/{pretrain, sft, reasoning, preference}   trainers/{pretrain, sft, dpo, ppo, grpo, cispo}
verifiers/{math, code}   evaluation/{reasoning_eval, performance_eval}   experiments/{deepseek_track, qwen_track}
```

最重要的工程原则：**模型架构与训练算法分离。** GRPO Trainer 不应该写死只能训练 MiniDeepSeek；只要模型提供 `logits = model(input_ids)` 并能正确计算生成 Token 的 Log-probability，就能复用训练算法；之后还可以统一 Generation、KV Cache、GDN State 和 Reward 的接口。（本仓库保留扁平的 `minigpt/` 包，新的架构作为其中的模块加入。）

## 8. Part 7 路线图

| Phase | 内容 | 路线 |
|---|---|---|
| 1 | 架构演进：MiniGPT vs DeepSeek-V3 / R1 vs Qwen3.6，演进历史、架构差异、参数量和计算量 | 共同基础 |
| 2 | DeepSeek 架构：DeepSeekMoE、MLA、Expert 路由、KV 压缩、MTP | MiniDeepSeek |
| 3 | DeepSeek 推理训练：Cold Start、Reasoning SFT、GRPO、Verifier、Rejection Sampling、多阶段 RL | MiniDeepSeek |
| 4 | Qwen GDN 架构：Gated DeltaNet 推导、Delta Rule、Gate、State Update、Prefill / Decode | MiniQwen |
| 5 | Qwen Hybrid Attention：GDN + Gated Attention + GQA、3:1 布局、Hybrid KV Cache / State | MiniQwen |
| 6 | Advanced MoE + MTP：路由、Grouped GEMM、Load Balancing、Multi-Token Prediction | MiniQwen |
| 7 | Reasoning Post-training：把 Part 6 的 DPO / PPO / GRPO / CISPO 用到两个模型上 | 双模型 |
| 8 | GPU / XPU 执行与 Benchmark：Prefill / Decode、KV Cache、GDN State、DPAS、GRF、SLM、Subgroup、MoE Kernel | 双模型 |

计划的成果：两个模型都有 MoE、Reasoning SFT、GRPO、CISPO 和 XPU Kernel 分析；MLA 只属于 MiniDeepSeek；GDN 和 Hybrid Attention 只属于 MiniQwen。要把两种演进分开：架构 MiniGPT → Dense → GQA / RoPE → MoE → MLA（DeepSeek）或 GDN + Hybrid Attention（Qwen）；训练 Pretraining → SFT → 偏好对齐 → Reasoning SFT → GRPO / CISPO。

## 9. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

下面 DeepSeek-V3、DeepSeek-R1 和 Qwen3.6-35B-A3B 的数字，都是用逐个 Tensor 的公式从 `config.json` 算出来的，再与 Checkpoint 中每个 Tensor 的参数量（来自 safetensors 文件头；不计 DeepSeek 的 FP8 Scale Tensor）**精确**核对。

| | MiniGPT（本仓库） | DeepSeek-V3 / R1 | Qwen3.6-35B-A3B（文本部分） |
|---|---:|---:|---:|
| 总参数 | 5.44 M | **671.03 B**（+ 11.61 B MTP） | **34.66 B**（+ 0.84 B MTP，+ 0.45 B 视觉） |
| 每 Token 激活（含输入 Embedding） | 5.44 M | **37.55 B**（5.6%） | **3.45 B**（10.0%） |
| 激活，仅权重矩阵乘 | 5.44 M | 36.63 B | 2.95 B |
| Hidden × 层数 | 256 × 4 | 7168 × 61（3 Dense + 58 MoE） | 2048 × 40（`GGGA` × 10） |
| Attention | GQA 8 / 2，Head 32，RoPE | MLA：128 Head，q-rank 1536，kv-rank 512，nope 128 + rope 64，v 128 | 30 层 GDN（16 个 K Head、32 个 V Head × 128）+ 10 层 Gated GQA 16 / 2 × 256，RoPE 只作用于 256 维中的 64 维 |
| FFN | Dense SwiGLU 1024 | 256 路由 + 1 共享 × 2048，top-8，Sigmoid 打分，8 组选 4 组，无辅助 Loss | 256 + 1 共享 × 512，top-8 |
| 词表 / 上下文 | 6,400 / 512 | 129,280 / 163,840（4,096 × YaRN 40） | 248,320 / 262,144 |
| 每 Token KV Cache（bf16） | 1.00 KiB | 68.62 KiB（MLA） | 20.00 KiB + 每条序列 61.4 MiB GDN State |
| 128 K Token 时的 KV Cache | 0.12 GiB | 8.58 GiB（若缓存逐 Head 的 K / V 则为 610 GiB） | 2.56 GiB + 0.06 GiB |
| 每 Token 矩阵乘 FLOPs | 0.011 G | 73.25 G（6,730 倍） | 5.89 G（541 倍） |

![part7 exp01 architecture](../figures/part7_exp01_architecture.png)

| 小节 | 实测 |
|---|---|
| §1 | DeepSeek-R1 的 `config.json` 与 DeepSeek-V3 的 43 个键中只有 `transformers_version` 不同；两个 Checkpoint 都有 91,991 个 Tensor，所有 (名称, Shape, dtype) 的 md5 完全相同：**R1 就是 V3 的架构，只是权重不同**，区别全在训练 |
| §2 | 每层 MLA 187.1 M，Dense FFN 396.4 M，一个 Expert 44.04 M，一个 MoE 层 11.32 B；主模型 671,026,419,200 个参数；加上 MTP 模块（11.61 B）和它单独保存的 Embedding 与 Head 副本（1.85 B），公式给出 684,489,845,504，与 Checkpoint 完全相等 |
| §3 | `layer_types` 是 `GGGA` × 10（30 层 GDN + 10 层 Gated Attention）；Gated Attention 每层 27.3 M（`q_proj` 宽 8,192：Query + Output Gate）；GDN 每层 33.7 M，每层 State 32 × 128 × 128 = 524,288 个值；MoE 每层 809 M；公式与 Checkpoint 一致，文本部分 35,505,251,456 个参数 |
| §4 | 我们的 MiniGPT 已经是 GQA 8 / 2 + RoPE + RMSNorm + SwiGLU，Embedding 与 LM Head 共享（课程表格写的是"标准 MHA、Learned Position"）；MLA 只缓存 DeepSeek-V3 展开后 K / V 的 1.41%（少 71 倍）；Qwen 的 GDN 层每条序列保存 61.4 MiB 的 State，不随 T 增长 |
| §5 | 玩具版 Gated Delta Rule，`S [2, 4, 32, 32]` 为 128 个 Token 只存 8,192 个值，KV Cache 要 65,536 个。Linear Attention 的递归形式等于因果的 $(QK^\top \odot M)V$（1.9e-5）；在同一个 Key 下先写 v1 再写 v2，Delta Rule 读出 v2（2.4e-7），普通 Linear Attention 读出 v1 + v2；Gate 0.9 连续 10 步保留 0.349 = 0.9¹⁰。单步 Decode：T 从 512 到 32,768，Attention 从 28 µs 涨到 765 µs，GDN 恒为 66 µs（约 3 K Token 以下 Attention 更快） |
| §6 | GRPO 在 `[1, 0, 1, 0]` 上 → `[0.9998, −0.9998, 0.9998, −0.9998]`（ε 1e-4）；GQA 的 Query → KV Head 映射 `[0, 0, 0, 0, 1, 1, 1, 1]`；MoE `[8, 512, 256]` → `[4096, 256]` → Router `[4096, 8]` → Indices `[4096, 2]`，共 8,192 个分配 |
| §7 | Part 6 的 RL Pipeline 不做任何修改就能训练 MHA 8 / 8、GQA 8 / 2 和 MoE 模型：Rollout `[16, 16]`，Reward `[4, 4]`，GRPO 梯度 2.5 / 2.8 / 2.3；MoE 模型 126 个 Tensor 中 117 个被更新（没有分到 Token 的 Expert 没有梯度） |

结论：
- **R1 和 V3 是同一个网络。** 配置（除库版本外）和两个 Checkpoint 的 Tensor Shape 完全一致：让 R1 成为推理模型的一切都在权重里，也就是在训练里。这是 Track A 先在不变的架构上学推理的最有力理由。
- **课程的主要数字都成立。** DeepSeek-V3：总参数 671.03 B，激活 37.55 B（"37 B"把输入 Embedding 也算进去了）；Qwen3.6-35B-A3B：含 MTP 和视觉编码器 35.95 B，激活 3.45 B。每个 Token 只用到 5.6% 和 10.0% 的权重。
- **对 KV Cache 的两种回答。** MLA 每层缓存一个 576 维的 Latent（逐 Head K / V 的 1.41%），128 K Token 时是 8.58 GiB 而不是 610 GiB；Qwen 只在 40 层中的 10 层保留完整 KV Cache（GQA 2 × 256），其余 30 层保存恒定的 61.4 MiB 递归 State。我们的 MiniGPT（GQA）每个 Token 只要 1 KiB。
- **递归 State 只在长上下文时占优。** 在这台 CPU 上，玩具 Attention 的单步 Decode 随 T 线性增长，GDN 一步恒为 66 µs；约 3 K Token 以下 Attention 更快。整条序列的 FLOPs：Attention / GDN 在 512 时约 11 倍，128 K 时 2,731 倍。
- **课程表格漏掉了几个细节**：DeepSeek-V3 的路由用 Sigmoid 打分、分组限制的 Top-k（8 组选 4 组）和无辅助 Loss 的 Bias；上下文是 4,096 × YaRN 40 = 163,840；Qwen 的 Gated Attention 只旋转 256 维中的 64 维，并带 Output Gate；我们的 MiniGPT 已经有 GQA 和 RoPE。

## 下一步：[Part 7 / Phase 02 — DeepSeek 架构](part7_phase02_deepseek_architecture.md)

Phase 02：深入 DeepSeek 架构：DeepSeekMoE（细粒度 Expert 与共享 Expert）、MLA（Latent KV Cache、Decoupled RoPE、Absorption），在 MiniDeepSeek 中实现，并与展开 K / V 的参考实现做数值核对。
