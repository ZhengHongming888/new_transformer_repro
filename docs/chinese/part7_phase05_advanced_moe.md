[English](../english/part7_phase05_advanced_moe.md) | **中文**

# Part 7 / Phase 05 — Advanced MoE：Router、Dispatch、Grouped GEMM、Expert Parallelism

> 对应实验：[`part7_exp05_advanced_moe.py`](../../experiments/part7_phase5_advanced_moe/part7_exp05_advanced_moe.py)，运行结果：[`part7_exp05_advanced_moe.log`](../../result_logs/part7_exp05_advanced_moe.log)。
> 课程的"Part 7 Phase 6：Advanced MoE + MTP Architecture"在本仓库拆成两个阶段：本阶段是 **MoE** 部分（课程第 1–4 节），Phase 06 是 **MTP** 部分。测量使用 Part 5 的 MoE 模型（`outputs/part5_moe_sft.pth`：8 个 Expert × 1024，top-2，由 SFT 模型 Upcycle 而来），以及 [Part 4](part4_phase02_moe.md) 和 [Phase 02](part7_phase02_deepseek_architecture.md) 的 MoE 模块。

这一阶段把 MiniDeepSeek 和 MiniQwen 从 Hybrid Attention 模型升级为真正的 **Sparse MoE + Multi-Token Prediction（MTP）模型**。两个不同的问题：**MoE 解决计算分配**：模型可以有很多参数，但每个 Token 只激活其中一小部分。**MTP 解决预测效率**：训练时学习预测后面多个 Token，推理时可以用它做 Speculative Decoding，减少逐 Token Decode 的开销。两者解决不同问题，可以组合在同一个模型中。两条路线：MiniDeepSeek = MLA + DeepSeekMoE（细粒度 Expert 与共享 Expert）+ MTP；MiniQwen = GDN + Gated Attention（Hybrid）+ Sparse MoE + MTP。

## 1. 为什么需要 MoE？

MiniGPT 的 Dense FFN：$X$ `[B, T, d_model]`，$\text{FFN}(x) = W_2\sigma(W_1x)$，$d_\text{model} = 256, d_\text{ff} = 1024$：每个 Token 都执行同一个 $256 \to 1024 \to 256$，参数量 $P_\text{FFN} = 2 d_\text{model} d_\text{ff} = 2 \times 256 \times 1024 = 524{,}288$（不计 Bias），所有 Token 用同一套参数。但不同 Token 可能需要不同的计算能力：数学 Token、代码 Token、自然语言 Token。MoE 的思路是准备多个 FFN Expert，**由 Router 决定当前 Token 使用哪些 Expert。**

## 2. Router 如何选择 Expert？

8 个 Expert $E_0, \dots, E_7$，每个都是独立的 FFN $E_i(x) = W_{2,i}\sigma(W_{1,i}x)$。

**Router 的公式。** 对 $x \in \mathbb{R}^{d_\text{model}}$ 先计算每个 Expert 的 Score：$s = xW_r^\top$，$W_r \in \mathbb{R}^{N \times d_\text{model}}$（这里 `[8, 256]`，$s$ `[8]`），再做 Softmax：$p_i = e^{s_i}/\sum_j e^{s_j}$。若 $p = [0.05, 0.10, 0.30, 0.08, 0.20, 0.12, 0.10, 0.05]$、top-2，Router 选择 $E_2$ 和 $E_4$，重新归一化后的权重 $\tilde p_2 = 0.30/(0.30 + 0.20) = 0.6$、$\tilde p_4 = 0.4$：$y = 0.6E_2(x) + 0.4E_4(x)$。这就是 Sparse MoE 的核心。

**从 Batch 到 Expert 的 Shape。** $B = 2, T = 4$：$X$ `[2, 4, 256]` → $X_\text{flat}$ `[8, 256]`；每个 Token 独立计算 Score $S = X_\text{flat}W_r^\top$ `[8, 8]`；top-2 得到 $I$ `[8, 2]`；共 $8 \times 2 = 16$ 个 Token-to-Expert 分配：不是 16 个 Token，而是 8 个 Token 各分给 2 个 Expert。接下来三件事：**Dispatch**（把 Token 发给对应 Expert）、**Expert Compute**（各 Expert 执行 FFN）、**Combine**（按 Router 权重加权合并）：Input `[8, 256]` → Router top-2 `[8, 2]` → Dispatch / Permute → Experts → Combine → Output `[8, 256]`。不同 Expert 收到的 Token 数通常不同（Expert 2 可能收到 1,000 个，Expert 4 只有 200 个），所以 MoE 的性能不只取决于 FFN GEMM，还取决于 Routing、Dispatch、Load Balance 和 Grouped GEMM。

## 3. DeepSeekMoE：共享 Expert 与细粒度 Expert

普通 MoE 只有路由 Expert；DeepSeekMoE 提出 **Fine-Grained Expert Segmentation** 和 **Shared Experts**；DeepSeek-V3 有 256 个路由 Expert，每个 Token 选 8 个，并有共享 Expert 路径。

**细粒度 Expert。** 8 个宽 1024 的 Expert（总宽度 $8 \times 1024 = 8192$，top-2 激活 $2 \times 1024 = 2048$）拆成 32 个宽 256 的 Expert、top-8：激活仍是 $8 \times 256 = 2048$，计算量大致不变，但组合多得多：$\binom{8}{2} = 28$ 对 $\binom{32}{8} = 10{,}518{,}300$。组合数增加不代表模型性能按比例提高，训练质量和路由行为仍然关键。

**共享 Expert。**

| 共享 Expert | 路由 Expert |
|---|---|
| 每个 Token 都执行 | 由 Router 选择 |
| 处理共享的通用特征 | 学习不同的专门化特征 |
| 不需要 Top-k 路由 | 需要 Top-k 路由 |

$y = E_\text{shared}(x) + \sum_{i \in \text{TopK}} \tilde p_i E_i(x)$；"共享"指它不依赖每个 Token 的动态 Top-k 选择，并不代表它只学习通用知识。

**Qwen3.5 的实际 MoE 配置。** 课程检索到的是 **Qwen3.5-35B-A3B** 的公开 Model Card，并提醒不能未经核实就当成 Qwen3.6 的参数：总参数 35 B、激活 3 B、256 个路由 Expert、激活 8 个、1 个共享 Expert、Expert 宽度 512、Hidden Size 2048；每个 Token 激活 8 个路由 + 1 个共享 Expert，所以 35 B 的总参数中每个 Token 只用约 3 B。

## 4. GPU / XPU：MoE 真正的瓶颈在哪里？

一个 MoE Layer 不是 `output = expert[router(x)](x)`，而是 Router GEMM → Top-k 选择 → Token Dispatch → Expert 分组 → Grouped GEMM → Token Combine。

**Grouped GEMM。** 每个 Expert 收到的 Token 数为 E0 128、E1 64、E2 256、E3 32、E4 192、E5 64、E6 128、E7 160，Expert $i$ 的输入 $X_i$ `[N_i, 256]`、权重 $W_{1,i}$ `[256, 1024]`，$H_i = X_iW_{1,i}$。逐个 Expert 调用 GEMM（`for expert in experts: output = expert(tokens[expert])`）会产生很多小 GEMM：Kernel Launch 开销、计算单元利用率不足、不同尺寸效率不均、数据重排和访存成本。Grouped GEMM 把 $\{X_0W_{1,0}, \dots, X_7W_{1,7}\}$ 合并调度：不是数学上的一个大 GEMM，而是一个 Kernel（或调度体系）处理多个不同的 GEMM 问题。

**Expert Parallelism（EP）。** 多张 GPU 时可以把 Expert 分散到不同设备，例如 EP = 4：XPU 0 负责 E0–E1，XPU 1 E2–E3，XPU 2 E4–E5，XPU 3 E6–E7。Token 被分给其他设备上的 Expert 时就需要跨设备通信：Router 生成分配；Dispatch 把 Token 发到持有目标 Expert 的设备；各设备执行本地 Expert GEMM；Combine 把输出送回原 Token 所在位置；按 Router 权重合并。通常用 All-to-All：Input → All-to-All → Expert Compute → All-to-All → Combine。**MoE 的计算量可能减少，但通信可能成为新的瓶颈**；EP 设计必须同时考虑计算和网络拓扑。

**Intel Xe。**

| 部件 | 在 MoE 中的作用 |
|---|---|
| DPAS | Expert FFN 的矩阵乘法 |
| GRF | GEMM Tile、Accumulator、临时数据 |
| SLM | Workgroup 内共享 Token / Expert Tile |
| Subgroup | Reduction、路由辅助操作、数据交换 |
| Global Memory | Expert 权重、Token Buffer、Dispatch Buffer |
| XPU Interconnect | 多设备 EP 通信 |

Expert FFN 的矩阵乘法足够大，适合研究 DPAS Tile；Router 的 Top-k、Token 重排和 Dispatch 不是 DPAS 计算，需要单独设计 SIMD、Reduction 和访存路径。

**应该看哪些指标。** 不能只看 Tokens/s：Router 延迟、Top-k 延迟、Dispatch / Combine 延迟、Grouped GEMM 吞吐、Expert 负载均衡、All-to-All 时间、Expert Padding / Capacity 浪费、端到端 Decode 延迟。某个 Expert 收到特别多 Token 时会成为 Hot Expert，造成负载不均。DeepSeek-V3 提出了**无辅助 Loss 的负载均衡策略**，以减少传统辅助 Loss 对训练目标的干扰。

## 5. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

**Router 与 Dispatch。** 课程的 $p$ 选出 Expert `[2, 4]`，权重 `[0.6, 0.4]`；把 Router 强制设为这组 Score 后，MoE 模块输出 $0.6E_2(x) + 0.4E_4(x)$，误差 1.5e-8。对 `[2, 4, 256]`：`[8, 256]` → $S$ `[8, 8]` → $I$ `[8, 2]` → 16 个分配（每个 Expert 的数量 `[2, 3, 1, 2, 2, 2, 3, 1]`）；手写的 Dispatch（按 Expert 排序、Gather 成 `[16, 256]` 的 Buffer）→ 逐 Expert FFN → Combine（加权 `index_add`）与模块完全一致（0.0）。

**Qwen3.5 vs Qwen3.6。** 两者的 `config.json` 只在 `bos_token_id`、`mlp_only_layers`、`output_router_logits`、重复出现的 `partial_rotary_factor` 和 `tie_word_embeddings` 上不同；15 个架构相关的键（布局、Expert、宽度、Head、词表、上下文、MTP）完全相同：Qwen3.5 的 Model Card 同样描述了 Qwen3.6 的架构。每个 Token 每层激活 9 × 3 × 2048 × 512 = 28.3 M 的 Expert 权重，总共 808 M。

**Grouped GEMM**（Expert 上投影 256 → 1024，CPU，中位数）：

| 每个 Expert 的 Token 数 | 8 次单独 GEMM | 带 Padding 的 Batched GEMM（Padding） | 所有 Token 一次 Dense GEMM |
|---|---:|---:|---:|
| 类似 Decode `[4, 2, 8, 1, 6, 2, 4, 5]` | 88 µs | 15 µs（50%） | 15 µs |
| 课程的 `[128, 64, 256, 32, 192, 64, 128, 160]` | 401 µs | 301 µs（50%） | 167 µs |
| 类似 Prefill（× 16） | **7,086 µs** | 20,323 µs（50%） | 10,240 µs |

**一个 MoE Layer 的分阶段耗时**（Part 5 模型第 0 层，插桩后的前向与模块一致）：

| Token 数 | 总计 | Router GEMM | Softmax + Top-k | Dispatch | Expert FFN | Combine |
|---:|---:|---:|---:|---:|---:|---:|
| 1（Decode，B 1） | 206 µs | 2% | 3% | 10% | 50% | 34% |
| 8 | 862 µs | 1% | 3% | 5% | 46% | 45% |
| 512 | 3,946 µs | 1% | 2% | 4% | 65% | 28% |
| 4,096（Prefill） | 9,636 µs | 0% | 4% | 5% | 73% | 16% |

**真实路由与 EP = 4**（300 篇留出文档，59,501 个 Token，每层 119,002 个分配）：

| 层 | Expert 负载（均匀 12.5%） | 最热 / 平均 | 远程分配 | 设备负载 | Capacity 1.0 / 1.25 / 2.0 时丢弃 |
|---:|---|---:|---:|---|---|
| 0 | 20.3 13.6 18.7 4.7 7.9 12.4 7.2 15.1 | 1.63 倍 | 75.1% | 34 / 23 / 20 / 22% | 18.4 / 8.1 / 0.0% |
| 1 | 9.6 12.0 10.7 7.5 15.8 16.0 13.0 15.5 | 1.28 倍 | 74.8% | 22 / 18 / 32 / 28% | 11.0 / 1.8 / 0.0% |
| 2 | 7.9 18.2 13.2 12.5 10.7 7.9 10.7 19.0 | 1.52 倍 | 75.1% | 26 / 26 / 19 / 30% | 13.6 / 6.1 / 0.0% |
| 3 | 15.1 11.6 12.0 10.1 7.2 12.8 16.2 14.8 | 1.30 倍 | 75.0% | 27 / 22 / 20 / 31% | 10.3 / 2.0 / 0.0% |

每个 Token 每个 MoE 层的 All-to-All：2 个分配 × 75% 远程 × 256 × 2 字节 × 2（Dispatch + Combine）= 1,536 字节；换成 Qwen3.6、EP 4（top-8、d 2048、bf16）：每层每 Token 48 KiB，40 层共 1.88 MiB。

**无辅助 Loss 的负载均衡**，用在训练好的第 0 层 Router 上（对其 Score 取 Sigmoid，每次更新 Bias += 1e-3 · sign(平均负载 − 负载)，Bias 只用于选择）：负载最大 / 最小从 20.3% / 4.7% → 50 次更新后 15.0% / 9.6% → 100 次后 **12.6% / 12.4%**；Bias 在 ±0.073 以内；40.5% 的 Token 换了两个 Expert 中的一个；Gating 权重仍来自不带 Bias 的 Score。

![part7 exp05 advanced MoE](../figures/part7_exp05_advanced_moe.png)

结论：
- **Dispatch → Compute → Combine 就是 MoE 的全部**，手写实现与模块完全一致；课程的 Router 例子（Expert 2 和 4 上 0.6 / 0.4）在 1e-8 内成立。
- **Decode 时瓶颈不在 Expert。** 1–8 个 Token 时 Combine 和 Dispatch 占该层 44–50% 的时间，Expert FFN 只占一半左右；4,096 个 Token 时 FFN 占 73%。小 Batch 的 MoE Decode 受数据搬运和 Kernel Launch 限制，与课程的判断一致。
- **Grouped GEMM 没有单一赢家。** Decode 规模的分组下，一次带 Padding 的 Batched GEMM 比 8 次单独调用快 6 倍，尽管有 50% 的 Padding；Prefill 规模下 8 次单独 GEMM 更快（7.1 vs 20.3 ms），因为 Padding 让工作量翻倍。真正的 Grouped GEMM Kernel 要同时避免 Launch 和 Padding。
- **真实路由并不均匀**：最热的 Expert 是平均的 1.3–1.6 倍，EP 4 下某个设备最多承担 34% 的工作而不是 25%，Capacity Factor 1.0 会丢弃 10–18% 的分配（1.25 仍丢 2–8%，2.0 不丢）。
- **EP 会把大部分 Token 发走**：4 个设备时 75% 的分配是远程的，与均匀放置一致；对 Qwen3.6 规模的模型，40 层一共每个 Token 约 1.9 MiB 的 All-to-All 流量，这就是课程说的"新瓶颈"。
- **基于 Bias 的均衡约 100 次更新就生效**，不需要 Loss 项，但它是通过重新路由实现的：40% 的 Token 换了 Expert，所以真实训练中模型会随时间适应 Bias。
- **Qwen3.5 和 Qwen3.6 是同一个架构**：课程的谨慎是对的，配置文件给出了答案。

## 下一步：[Part 7 / Phase 06 — MTP 与 Speculative Decoding](part7_phase06_mtp_speculative.md)

[Phase 06](part7_phase06_mtp_speculative.md)：MTP 部分：顺序与并行的 Multi-Token Prediction、MTP Loss 及其错位、联合训练，以及把 MTP 作为 Speculative Decoding 的 Draft Model。
