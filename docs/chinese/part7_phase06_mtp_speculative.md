[English](../english/part7_phase06_mtp_speculative.md) | **中文**

# Part 7 / Phase 06 — Multi-Token Prediction 与 Speculative Decoding

> 对应实验：[`part7_exp06_mtp.py`](../../experiments/part7_phase6_mtp/part7_exp06_mtp.py)，运行结果：[`part7_exp06_mtp.log`](../../result_logs/part7_exp06_mtp.log)。
> 课程"Part 7 Phase 6：Advanced MoE + MTP Architecture"的 **MTP** 部分（第 5–10 节）；MoE 部分见 [Phase 05](part7_phase05_advanced_moe.md)。新增共享代码：[`minigpt/mtp.py`](../../minigpt/mtp.py)：`MTPModule`（DeepSeek-V3 式的顺序模块，对 `[h; Emb]` 做投影，也可以是并行 Head）、`mtp_forward`、`mtp_loss`；主模型的 Embedding 和 LM Head 共享。按 DeepSeek-V3 和 Qwen3.6 的尺寸构建时，投影矩阵与它们 Checkpoint 中 `eh_proj` / `mtp.fc` 的形状完全相同。

MoE 解决计算分配；**MTP** 提高预测效率：训练时学习预测后面多个 Token，推理时可以用这种能力做 Speculative Decoding。

## 5. MTP 到底是什么？

自回归模型每一步预测一个 Token，$P(x_{t+1} \mid x_1, \dots, x_t)$：`I love` → `machine` → `learning` → `very` → `much`，每个 Token 都要跑一次主模型的 Decode；模型很大时会有大量重复计算和访存。MTP 的思路：**预测下一个 Token 的同时，也学习预测更远的 Token**，$P(x_{t+2} \mid x_{\le t})$、$P(x_{t+3} \mid x_{\le t})$。有两种设计必须区分。

**Parallel Multi-Token Prediction。** 在同一个 Hidden State $h_t$ 上接多个独立的 Head：Head 1 → $x_{t+1}$，Head 2 → $x_{t+2}$，Head 3 → $x_{t+3}$。可以并行计算，但不同深度之间的因果依赖没有通过连续的预测链显式建模。

**DeepSeek 的 Sequential MTP。** DeepSeek-V3 把多个 MTP Module 串起来，保留各深度之间的因果关系；每个 Module 使用共享的 Embedding、共享的输出 Head、独立的 Transformer Block 和投影矩阵：主模型 Hidden State $h_t^0$ → MTP Module 1（Hidden State + 下一个真实 Token 的 Embedding）→ 预测 $x_{t+2}$ → MTP Module 2（上一个 MTP 表示 + 再下一个真实 Token 的 Embedding）→ 预测 $x_{t+3}$。**训练时使用真实的未来 Token Embedding，不代表推理时模型提前知道未来**：训练时有完整文本；推理时没有标准答案，必须使用模型自己生成的 Token，或者把 MTP Module 当作 Draft Model。

**数学形式。** $u_t^1 = M_1[h_t^0; \text{Emb}(x_{t+1})]$，$M_1 \in \mathbb{R}^{d \times 2d}$；$h_t^1 = \text{TRM}_1(u_t^1)$；$P_1(x_{t+2}) = \text{softmax}(W_\text{out} h_t^1)$；然后 $u_t^2 = M_2[h_t^1; \text{Emb}(x_{t+2})]$，$h_t^2 = \text{TRM}_2(u_t^2)$，$P_2(x_{t+3}) = \text{softmax}(W_\text{out} h_t^2)$。

**Loss。** $L_\text{main} = -\sum_t \log P(x_{t+1} \mid x_{\le t})$，$L_\text{MTP} = -\sum_t \sum_{k=1}^{D} \log P_k(x_{t+k+1})$，$L = L_\text{main} + \lambda L_\text{MTP}$（$D$ 是额外的预测深度，$\lambda$ 是权重）。$D$ 不等于推理时一定能被接受的 Draft Token 数。DeepSeek-V3 认为 MTP 增加了训练监督信号，也可能让模型更好地规划未来的表示。

## 6. Tensor Shape 与 PyTorch 实现

$B = 2, T = 4, d = 256, V = 6400$，深度 2：$H$ `[2, 4, 256]`，$X$ `[2, 4]`，$\text{Emb}(X)$ `[2, 4, 256]`。Module 1：$H$ 和 $\text{Emb}(X_{t+1})$ → 拼接 $U^1$ `[2, 4, 512]` → $M_1$ `[512, 256]` → `[2, 4, 256]` → Transformer → $H^1$ `[2, 4, 256]` → LM Head `[2, 4, 6400]`，目标 $X_{t+2}$。Module 2 类似，$H^2$ `[2, 4, 256]`，Logits `[2, 4, 6400]`，目标 $X_{t+3}$。

```python
class MTPModule(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.proj = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.transformer = TransformerBlock(d_model)
        self.lm_head = None            # 注入主模型共享的 LM Head

    def forward(self, hidden, future_embedding):
        x = torch.cat([hidden, future_embedding], dim=-1)
        return self.transformer(self.norm(self.proj(x)))
```

训练时的未来 Token Embedding 必须经过正确的错位得到，不能把当前 Token 的 Embedding 当作未来 Token 的。

## 7. MTP 如何加速 Decode：Speculative Decoding

MTP 本身是一个训练目标；要加速推理，需要用在 **Speculative Decoding** 上。普通 Decode 每个 Token 都要跑一次完整主模型。Speculative Decoding 把工作分成两部分：**Draft** 快速提出多个候选 Token，**Target** 一次验证它们（上下文 `I love`，Draft 给出 `machine learning very much`，Target 一次检查四个；全部通过就用一次 Target 调用接受多个 Token）。MTP Module 可以当 Draft：从 `I love` 提出 $\hat x_{t+1}, \hat x_{t+2}, \hat x_{t+3}$，Target 验证，接受的 Token 被提交，被拒绝的被纠正后继续。

**为什么 Target 能并行验证？** 对 Draft $[\hat x_1, \hat x_2, \hat x_3]$，一次因果前向就能得到 $P(x_1 \mid \text{context})$、$P(x_2 \mid \text{context}, x_1)$、$P(x_3 \mid \text{context}, x_1, x_2)$：Causal Mask 保证每个位置只看到之前的 Token。并行验证不代表所有候选都会被接受；必须用正确的 Speculative Sampling / Verification 算法才能保持 Target 的生成分布。MTP 让模型学会预测更远的 Token；Speculative Decoding 负责验证和接受。Qwen3.5 的 Model Card 写明其 MTP 是多步训练的，但仅凭这一点无法推断它的 Draft / Verification 实现和可接受的 Token 数。

## 8. GPU / XPU：MTP 和 MoE 对 Kernel 的影响

MTP 增加预测深度，MoE 又要对每个 Token 路由，所以 MTP 的额外计算不只是多几个 LM Head。$B = 8, T = 128, d = 256, V = 6400$ 时：$H$ `[8, 128, 256]`，Logits `[8, 128, 6400]`；两个 MTP Module 再加 $H^1, H^2$ 和两个 Logits Tensor：$3 \times 8 \times 128 \times 6400 = 19{,}660{,}800$ 个元素，BF16 约 37.5 MiB，还没算 Backward、Activation 和 Optimizer 显存。

| Kernel | XPU 优化重点 |
|---|---|
| MTP Projection | DPAS GEMM |
| MTP Transformer | Attention / FFN Kernel |
| 共享 LM Head | GEMM |
| Router | GEMM + Top-k |
| Token Dispatch | Gather / Scatter |
| Grouped Expert GEMM | DPAS |
| Combine | 加权 Reduction |

MTP Module 之间共享 LM Head（每个 Module 复制一份会增加参数和显存；共享后仍要计算额外的预测）。MTP 与 MoE 的 Dispatch 要联合考虑：验证多个 Draft 会让更多位置进入每个 Router，产生更多 Expert 分配：Router Batch Size、Expert Token 数、Grouped GEMM Tile、Token Buffer 容量、Dispatch / Combine 流量。

| | Prefill / 训练 | Decode |
|---|---|---|
| MoE 路由 | 大量 Token 批量路由 | 每步少量新 Token |
| Expert GEMM | 大矩阵，效率高 | 可能是很小的矩阵 |
| MTP | 多个深度计算 Loss | 生成 Draft 候选 |
| Attention | 大量 Token 并行 | 读取历史 Cache |
| XPU 重点 | 吞吐 | 延迟、访存 |

小 Batch Decode 下 Expert GEMM 可能太小，无法充分利用 DPAS，MoE 的瓶颈会从计算转移到 Dispatch、访存和 Kernel Launch。

## 9. MiniDeepSeek 与 MiniQwen 的最终设计

**MiniDeepSeek**：Token Embedding → MLA → DeepSeekMoE（共享 + 细粒度路由 Expert）→ 重复的 Block → MTP Module → LM Head。**MiniQwen**：Token Embedding → GDN 与 Gated Attention 的 3 : 1 Hybrid → Sparse MoE（共享 + 路由）→ 重复的 Block → 多步预测 → LM Head。两者的训练：Pretraining → Reasoning SFT → GRPO → MTP Training。

## 10. 开发顺序

| 版本 | 主要修改 | 验证目标 |
|---|---|---|
| v0 | Dense MiniGPT | Baseline |
| v1 | 标准 MoE | Router / Top-k |
| v2 | 共享 + 细粒度 Expert | DeepSeekMoE |
| v3 | MLA + DeepSeekMoE | MiniDeepSeek |
| v4 | GDN + Gated Attention | MiniQwen |
| v5 | Hybrid + Sparse MoE | 完整的 Qwen 式 Backbone |
| v6 | MTP 训练 | 多步预测 |
| v7 | Speculative Decoding | 推理加速 |
| v8 | Reasoning SFT + GRPO | Advanced Reasoning Model |

最优先的三个实验：**MiniMoE**（8 个 Expert、top-2、1 个共享 Expert：Router、Dispatch、Combine；见 [Phase 05](part7_phase05_advanced_moe.md)）、**MiniMTP**（深度 2：顺序 MTP Loss 和错位）、**MiniSpeculative**（MTP 提出候选，Target 验证）；先在 CPU 上验证数学正确性，再移植到 XPU。

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

联合预训练沿用 Part 4 Phase 2 / Part 7 的设置（MiniMind 文本，打包成 512 Token，1,500 步 × Batch 8，AdamW 3e-4），模型是 Dense MiniGPT（GQA，4 层）加上每个由一个 ModernGPT Block 组成的 MTP Module，$\lambda = 0.3$（Loss = 主 Loss + λ × 各深度平均），在 300 篇文档上评估。Speculative Decoding：Greedy，40 个 32 Token 的留出 Prompt，每个生成 64 个 Token，使用 KV Cache，被拒绝的位置从 Cache 中截掉。

| 运行 | 参数 | 主 Head CE | 各深度 CE | 主 Head Top-1 | 各深度 Top-1 | 训练时间 |
|---|---:|---:|---|---:|---|---:|
| 不用 MTP | 5.44 M | **4.455** | — | 26.3% | — | 7.8 分钟 |
| 顺序 MTP，深度 1 | 6.52 M | 4.468 | 4.649 | 26.0% | 24.1% | 9.2 分钟 |
| 顺序 MTP，深度 2 | 7.61 M | 4.473 | 4.747 / 4.671 | 25.8% | 22.7% / 23.9% | 12.9 分钟 |
| 并行 Head，深度 2 | 7.34 M | 4.486 | 5.846 / 6.238 | 25.9% | 11.8% / 8.4% | 13.0 分钟 |

| Draft | 与 Greedy 相同 | 主模型前向次数（40 × 64 Token） | 深度 1 / 2 的接受率 | 每次验证的 Token 数 | CPU 时间（Greedy → Speculative） |
|---|---:|---:|---|---:|---:|
| 顺序，深度 1 | 40 / 40 | 2,600 → 1,523（少 **1.71 倍**） | 73.7% | 1.73 | 3.7 → 4.4 秒 |
| 顺序，深度 2 | 40 / 40 | 2,600 → 1,203（**2.16 倍**） | 73.0% / 49.7% | 2.20 | 3.7 → 4.9 秒 |
| 并行，深度 2 | 40 / 40 | 2,600 → 1,771（1.47 倍） | 40.6% / 7.7% | 1.48 | 3.8 → 6.9 秒 |

![part7 exp06 MTP](../figures/part7_exp06_mtp.png)

| 小节 | 实测 |
|---|---|
| §5 | 我们的 $M_k$ = `Linear(2d, d)` 在 DeepSeek-V3 尺寸下权重为 `[7168, 14336]`（Checkpoint 的 `eh_proj` 为 `[7168, 14336]`），Qwen3.6 尺寸下为 `[2048, 4096]`（`mtp.fc` 为 `[2048, 4096]`）；DeepSeek 还保存 `enorm` / `hnorm` `[7168]`、一个 MoE Block 和 `shared_head.norm`；Qwen 保存 `pre_fc_norm_embedding` / `pre_fc_norm_hidden` `[2048]` 以及一层 Full Attention + MoE |
| §6 | B 2、T 4 时：H `[2, 4, 256]`，Emb(X_t+1) `[2, 3, 256]`，U¹ `[2, 3, 512]`，M₁ 把 512 映射到 256，Logits¹ `[2, 3, 6400]`，Logits² `[2, 2, 6400]`：深度 k 只有 T − k 个位置（最后 k 个位置没有可嵌入的未来 Token），而不是课程写的 `[2, 4, …]`；课程的 3 × `[8, 128, 6400]` Logits = 19,660,800 个元素 = 37.5 MiB bf16 |
| §6 错位 | 在冻结的 Part 2 模型上训练深度 1 的 Module，300 步，预测 $x_{t+2}$ 的留出 CE：正确输入 Emb($x_{t+1}$) **4.592**；当前 Token Emb($x_t$) 5.710（没有 $h_t$ 之外的信息）；目标本身 Emb($x_{t+2}$) **0.155**：信息泄漏，看起来像一个极好的 MTP Module |
| §7 | 10 个 Token 的玩具 Speculative Sampling：以 $\min(1, p/q)$ 接受 $x \sim q$，否则从 $(p - q)^+$ 重新采样：输出与目标的 TV 为 0.0024（蒙特卡洛噪声），而 Draft 与目标的 TV 为 0.641；接受率 0.360 = $\sum \min(p, q)$ = 0.359 |
| §8 | 一个 MoE 层（Part 5 模型）上的验证：1 / 2 / 3 / 8 / 24 个 Token 分别 225 / 339 / 456 / 985 / 1,313 µs，触及的 Expert 为 2 / 3 / 4 / 8 / 8：每多验证一个 Draft Token 就会路由到新的 Expert，所以少量 Token 时验证成本几乎线性增长 |
| §9 | MiniDeepSeek（MLA + DeepSeekMoE + 深度 1 的 MTP，MTP Block 为 MLA + MoE）：27.45 M + 6.59 M MTP 参数；MiniQwen（`GGGAGGGA` + MoE + 深度 1 的 MTP，MTP Block 为 Gated Attention + MoE）：28.30 M + 3.51 M；两者都能运行 `mtp_loss`，初始 Loss 8.8 ≈ ln 6400 |

结论：
- **顺序 MTP 是好的 Draft，并行 Head 不是。** 深度 1 的 Module 在留出文本上 24.1% 的时候预测正确，几乎和主 Head（26.3%）一样，因为它看得到 $x_{t+1}$；并行 Head 只能从 $h_t$ 猜 $x_{t+2}$，只有 11.8% 和 8.4%。作为 Draft，顺序深度 2 的接受率为 73% / 50%，主模型前向减少 2.16 倍；并行 Head 只减少 1.47 倍。
- **Speculative Decoding 是精确的。** 全部 40 × 3 个 Greedy Speculative 输出与普通 Greedy Decoding 逐 Token 相同；Speculative Sampling 从一个与目标相差很大的 Draft（TV 0.64）还原出目标分布（TV 0.002）：接受与否不改变模型生成什么，只改变主模型跑多少次。
- **这里 MTP 会轻微损害主 Head**：主 CE 从 4.455 变为 4.468 / 4.473 / 4.486（深度 1 / 深度 2 / 并行）。在 5 M 参数、1,500 步的规模上，额外目标与下一个 Token 的预测相互竞争；DeepSeek 在大模型上报告的收益在这个规模看不到。
- **在这台 CPU 上，前向次数少不等于时间少。** 主模型只有 4 层，每个 MTP Module 又是一个 Block，所以每个深度的 Draft 成本约为主模型前向的四分之一，验证 2–3 个 Token 也比 1 个贵；在 61 层、Decode 受带宽限制的模型上情况正好相反，这正是 MTP 投机解码发挥作用的地方。
- **错位是唯一必须做对的事。** 输入目标 Token 本身会得到 0.155 的留出 CE，看起来近乎完美、推理时却毫无用处；输入当前 Token 则丢掉了额外信息（5.710 vs 4.592）。
- **MoE 让验证成本按比例上升**：每多验证一个 Token 就会触及新的 Expert（1 → 3 个 Token 时 2 → 4 个 Expert），一个 MoE 层上验证 3 个 Token 的成本是 1 个的 2 倍。

## 下一步：[Part 7 / Phase 07 — Reasoning Post-training](part7_phase07_reasoning_posttraining.md)

Part 7 的下一步是 Reasoning Post-training：在推理数据上做 SFT、用 DPO 学习更优的推理轨迹、把 PPO、GRPO 和 CISPO 用到 MiniDeepSeek 和 MiniQwen 上、DeepSeek-R1 式的推理 RL，以及比较两条 Backbone 哪个更适合推理 RL。
