[English](../english/part7_phase07_reasoning_posttraining.md) | **中文**

# Part 7 / Phase 07 — Reasoning Post-training：MiniGPT vs MiniDeepSeek vs MiniQwen

> 对应实验：[`part7_exp07_reasoning_posttraining.py`](../../experiments/part7_phase7_reasoning_posttraining/part7_exp07_reasoning_posttraining.py)，运行结果：[`part7_exp07_reasoning_posttraining.log`](../../result_logs/part7_exp07_reasoning_posttraining.log)。
> 对应课程的 **Part 7 Phase 7**。用本仓库的模块搭出三个 Backbone：Dense MiniGPT、MiniDeepSeek（[`deepseek.py`](../../minigpt/deepseek.py)：MLA + DeepSeekMoE）和 MiniQwen（[`qwen.py`](../../minigpt/qwen.py)：Gated DeltaNet + Gated Attention + MoE），都在相同数据上从零预训练，再通过 [Phase 06](part6_phase06_integrate_benchmark.md) 的 Pipeline 在 [Phase 03](part7_phase03_deepseek_reasoning.md) 的可验证任务上做 SFT、DPO、PPO、GRPO 和 CISPO。`rl_pipeline.rollout` 新增了 `sampler` 参数和 `sample_group_batched`，可以对 Cache 不是 (K, V) 列表的模型（MLA Latent、GDN State）采样。

**如何把 MiniDeepSeek 和 MiniQwen 从普通语言模型训练成 Advanced Reasoning Model？** Phase 1–6 研究的是模型架构（MiniDeepSeek：MLA + DeepSeekMoE + MTP；MiniQwen：GDN + Gated Attention + MoE + MTP）。现在进入另一个维度：**Training Architecture**。Advanced Reasoning Model 的能力不只由 Transformer、MoE 或 Attention 决定；模型还需要通过 Reasoning SFT、Preference Optimization 和强化学习，学会生成更可靠、更长、更有效的推理。要做的不是给 MiniGPT 加一个 `<think>` 标签，而是设计一整套 Post-training Pipeline。

## 1. Model Architecture vs Training Architecture

**Model Architecture：模型如何计算**：Attention（如何处理上下文）、MLA / GDN（如何管理历史）、MoE（如何分配计算）、MTP（如何预测未来 Token）。**Training Architecture：模型如何学习**：SFT（学习正确回答和推理轨迹）、DPO（学习偏好的回答）、PPO / GRPO（通过 Reward 优化生成策略）、CISPO（用 Clipped Importance Sampling 优化 Policy）。同一个 Backbone 可以走不同的训练流程（MiniDeepSeek Backbone → Reasoning SFT → GRPO → Reasoning Model A；MiniQwen Backbone → 同样流程 → Model B），从而回答一个有价值的研究问题：**在相同的训练数据、Reward 和 RL 预算下，MLA + DeepSeekMoE 和 GDN + Hybrid Attention 哪种架构更适合推理？**

## 2. Reasoning Post-training 的完整流程

```text
预训练 Base Model（Next-token Prediction）
→ Stage 1 Reasoning SFT（学会推理和回答）
→ Stage 2 Preference Optimization（DPO / 偏好学习，可选）
→ Stage 3 Reasoning RL（GRPO / PPO / CISPO）
→ Stage 4 Evaluation & Iteration（Verifier + Benchmark + 数据收集）
→ Advanced Reasoning Model
```

不是所有推理模型都必须经过 DPO；PPO、GRPO、CISPO 是不同的 Policy 优化方法，不需要全部串行执行；DeepSeek-R1 的路线也不是 SFT → DPO → PPO → GRPO → CISPO。应该把它们当作不同的实验方案。

## 3. Stage 1：Reasoning SFT

普通 SFT 数据 `{"prompt": "What is 12 * 13?", "response": "156"}` 变为 `{"prompt": ..., "response": "<think>12 * 13 = 12 * (10 + 3) = 120 + 36 = 156.</think>\n<answer>156</answer>"}`。`<think>` 和 `<answer>` 只是格式标记，本身不会赋予推理能力；真正重要的是模型是否学会有效的中间步骤、正确的计算过程和可靠的最终答案。

**数学目标。** $x$ 为 Prompt，$y = (y_1, \dots, y_T)$ 为推理回答，$P_\theta(y \mid x) = \prod_t P_\theta(y_t \mid x, y_{<t})$，$L_\text{SFT} = -\sum_t \log P_\theta(y_t \mid x, y_{<t})$：就是普通的 Cross Entropy，区别在于数据里有高质量的推理轨迹。

**Tensor Shape。** `B = 8, T = 512, V = 6400, d_model = 256`：`input_ids [8, 512]`、`logits [8, 512, 6400]`、`labels [8, 512]`、标量 Loss；Prompt 部分通常不算 Loss，`labels[~assistant_mask] = -100`。

**为什么重要。** 直接对 Base Model 做 GRPO，模型可能不知道如何组织推理、不会输出最终答案、格式不符合 Verifier、推理太短难以探索；SFT 给 RL 一个初始 Policy。但 SFT 不一定必须先做：DeepSeek-R1-Zero 表明，基础能力足够强的 Base Model 可以直接通过 RL 学到有用的推理行为。

## 4. Stage 2：DPO，学习哪种推理更好

SFT 的数据是 (prompt, chosen)；DPO 需要 (prompt, chosen, rejected)，例如 `Solve 25 * 16.`，Chosen `25 * (10 + 6) = 250 + 150 = 400`，Rejected `25 + 16 = 41`：提高 Chosen 的概率、降低 Rejected 的概率。冻结的 Reference $\pi_\text{ref}$ 与训练中的 $\pi_\theta$：$r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\text{ref}(y \mid x)}$，$L_\text{DPO} = -\log\sigma(r_\theta(x, y_w) - r_\theta(x, y_l))$（$y_w$ Chosen，$y_l$ Rejected，$\beta$ 控制偏离程度）。DPO 不检查答案，只学习数据中的相对偏好，所以**如果 Chosen 本身是错的，DPO 会学会偏好错误的推理**（把很长但错误的回答标成 Chosen、简洁正确的标成 Rejected）。这就是为什么要重视 Verifier：**Preference Model 告诉模型什么更受偏好；Verifier 告诉模型答案是否满足可验证的正确性条件。** 两种信号不能混为一谈。

## 5. Stage 3：GRPO，通过尝试和验证学习推理

数学和代码有一个优势：很多结果可以自动验证。`What is 25 * 16?`，四个样本（400、425、400、410），`reward = math_verifier(response, ground_truth)` → $R = [1, 0, 1, 0]$：不需要人工构造偏好对，用同一 Prompt 下多个回答的相对 Reward 来更新。$G = 4$ 时：$\mu = 0.5$，$\sigma = 0.5$，$A_i = (R_i - \mu)/(\sigma + \epsilon) \approx [1, -1, 1, -1]$：高于组均值为正 Advantage，低于为负。

**目标函数。** $r_{i,t}(\theta) = \pi_\theta(y_{i,t} \mid x, y_{i,<t}) / \pi_\text{old}(y_{i,t} \mid x, y_{i,<t})$；$L_\text{policy} = -\mathbb{E}[\min(r_{i,t}A_i, \text{clip}(r_{i,t}, 1 - \epsilon, 1 + \epsilon)A_i)]$；通常再加对 Reference 的 KL，$L = L_\text{policy} + \beta D_\text{KL}$（KL 的估计方式和符号约定要与代码一致）。

| Tensor | Shape（B 8，G 4，T_prompt 128，T_response 384） |
|---|---|
| Prompt | `[8, 128]` |
| 重复后的 Prompt | `[32, 128]` |
| Response | `[32, 384]` |
| 完整输入 | `[32, 512]` |
| Logits | `[32, 512, 6400]` |
| Response Log-prob | `[32, 384]` |
| Reward、Advantage | `[8, 4]` |
| Token 级 Advantage | `[32, 384]` |

**GRPO 的 Group 维度是同一个 Prompt 的多个回答，而不是多个不同的 Prompt。** 数学上 MiniDeepSeek 和 MiniQwen 使用完全相同的 GRPO 目标，但执行成本不同：

| | MiniDeepSeek | MiniQwen |
|---|---|---|
| Attention Prefill | MLA | GDN + Full Attention |
| Decode Cache | 压缩 KV | 递归 State + KV Cache |
| Expert 计算 | DeepSeekMoE | Qwen 式 MoE |
| Rollout | 自回归 | 自回归 |
| GRPO 目标 | 相同 | 相同 |

算法不一定要改，但 Rollout 引擎、Cache 管理和 Expert 执行要适配各自的架构。

## 6. Stage 4：PPO，为什么还需要 Critic？

PPO 通常有一个 Critic $V_\psi(s_t)$ 预测期望回报，$A_t = R_t - V_\psi(s_t)$，其中 $s_t = (\text{prompt}, y_{<t})$、$a_t = y_t$：Critic 要学习每个 Token 位置的 Value。Prompt + Response → Policy（Token Log-prob）和 Value Model（State Value）→ Reward Model / Verifier → Advantage 估计 → Policy + Value 更新。它能估计不同 State 的价值，代价是多训练一个 Value Model、多一次 Value Forward / Backward、Value 可能不准、训练和显存管理更复杂；GRPO 用组内相对 Advantage 省掉了 Critic。$N = B \times G = 32$ 时的 Shape：Policy Log-prob `[32, 384]`、Value `[32, 384]`、Reward `[32]`、Advantage `[32, 384]`。

## 7. Stage 5：CISPO 与 GRPO / PPO 的差异

记 $\rho_t = \pi_\theta(a_t \mid s_t)/\pi_\text{old}(a_t \mid s_t)$，PPO 对 Ratio 做 Clip，$\text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)$；CISPO 截断用于梯度的 Importance Weight，同时保留 Log-prob 的梯度形式：$L_\text{CISPO} = -\mathbb{E}[\text{stopgrad}(\text{clip}(\rho_t, 0, c))\,A_t \log\pi_\theta(a_t \mid s_t)]$，$c$ 是权重上限（不同论文和代码的 Clip 范围、Token Mask、序列归一化和 KL 各不相同）。推理轨迹很长时 Ratio 可能剧烈波动、训练不稳定；CISPO 限制权重对更新的影响。应比较 PPO Clip Fraction、GRPO Ratio 分布、CISPO 截断权重分布、KL、Reward 提升和稳定性；**不要先假设 CISPO 一定比 GRPO 好**，对 MiniGPT 这样的小模型，先验证它能否带来稳定可复现的改进。

## 8. Reward 设计

两个模型都先用 Verifiable Reward。**数学**：取出最终答案，等于标准答案得 1.0，否则 0.0。**代码**：取出代码，编译不过得 0.0，测试通过得 1.0；必须在 Sandbox 中运行，设置超时和资源限制。**格式**：think / answer 结构合法得 1.0。可以组合为 $R = R_\text{accuracy} + \lambda R_\text{format}$，但初期实验建议用严格 Reward：答案正确且格式合法为 1，否则为 0，避免模型只学会漂亮的格式而没学会正确推理。**Reward Hacking**：如果输出 `<answer>400</answer>` 就能拿到格式分，模型可能优先学格式而不是解题；要同时监控精确匹配准确率、格式合规率、推理长度、Verifier 通过率和留出集准确率。Reward 上升不代表推理能力一定提升。

## 9. GPU / XPU：为什么 Reasoning RL 比普通 SFT 贵？

SFT：数据 → Forward → Cross Entropy → Backward → Optimizer。GRPO：Prompt → Policy Rollout → 每个 Prompt 生成 G 个回答 → Verifier → Reward / Advantage → Policy Forward → Backward → Optimizer：多了一个昂贵的 **Rollout 生成**。$B = 8, G = 8, T = 2048$ 时 $N = 64$，要生成 $64 \times 2048 = 131{,}072$ 个 Token。完整 Logits `[64, 2048, 6400]` 有 838,860,800 个元素，BF16 约 1.56 GiB，仅这一个 Tensor；再保存 Policy、Reference、Old Policy 的 Logits 显存会迅速膨胀。应只保存被采样 Token 的 Log-prob `LogProb [64, 2048]`，训练时再 Forward 重新计算当前 Policy 的 Log-prob。

| RL 阶段 | XPU 关注点 |
|---|---|
| Rollout Prefill | Attention / GDN Prefill |
| Rollout Decode | KV Cache / 递归 State |
| MoE 路由 | Top-k / Dispatch |
| Expert 计算 | DPAS / Grouped GEMM |
| Verifier | CPU / Sandbox |
| Log-prob | 选中 Token 的 Gather |
| GRPO Reduction | Subgroup / 向量 Reduction |
| Backward | GEMM / Activation 显存 |
| Optimizer | 内存带宽 |

MiniDeepSeek 的重点是 MLA Cache 和 MoE Expert 计算；MiniQwen 的重点是 GDN State 管理、Full Attention 的 KV Cache 和 MoE。即使用相同的 GRPO 算法，两者的训练吞吐也可能差别很大。

## 10. 最终实验：MiniDeepSeek vs MiniQwen

**实验 A：SFT Baseline**：两个 Backbone 用相同的 Reasoning SFT 数据；比较数学（和代码）准确率、回答长度、训练吞吐、推理延迟。**实验 B：GRPO**：从各自的 SFT Checkpoint 出发，使用相同设置 `group_size 4, learning_rate 1e-6, beta 0.01, clip_eps 0.2, max_new_tokens 256`（初始参数，未对任一架构调优；还要控制 Batch、有效 Token 数、训练预算和 Verifier）。**实验 C：不同 RL 算法**：每个 Backbone 都做 A 只做 SFT、B SFT + DPO、C SFT + PPO、D SFT + GRPO、E SFT + CISPO，把"哪个 Backbone 更适合推理"和"哪个算法更适合这个 Backbone"分开。指标：数学准确率、代码通过率、平均 Reward、回答长度、KL、Entropy、Clip Fraction、Tokens/s、峰值显存，以及**混合 Reward Group 比例**：组内同时有对有错的 Prompt 所占比例；全对或全错的组 $A_i = 0$、没有学习信号，所以这个比例能说明模型是否还有探索空间。

## 11. 总结

| 算法 | 需要的数据 | 是否需要 Critic | 核心思想 |
|---|---|---|---|
| SFT | Prompt + 答案 | 否 | 模仿高质量回答 |
| DPO | Chosen + Rejected | 否 | 学习相对偏好 |
| PPO | Reward + Value | 是 | Policy + Value 优化 |
| GRPO | 组内回答 + Reward | 否 | 组内相对的 Policy 优化 |
| CISPO | 采样动作 + Advantage | 否 | Clipped Importance Sampling |

SFT 让模型学会推理的基本行为；DPO 让模型学习哪些回答更受偏好；PPO / GRPO / CISPO 根据 Reward 优化生成策略；Verifier 提供可验证的正确性信号；架构决定这些训练需要多少计算、显存和通信。

## 12. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

**设置。** 预训练：三个模型都用相同的 1,500 步 × 8 × 512 Token 的 MiniMind 文本（沿用 Phase 02 / 04 的方法）。Reasoning SFT：在 40,000 道 R1 格式的题上训练 400 步 × 16（lr 3e-4）。DPO：从 250 道题 × 8 个样本构造 On-policy 偏好对（Chosen 为正确样本，Rejected 为错误样本），200 步 × 8 对，β 0.5，lr 1e-6（Part 6 Phase 06 中稳定的设置）。PPO / GRPO / CISPO：课程实验 B 的设置，G 4 × 8 道题，lr 1e-6，β 0.01，clip 0.2，T 0.7，150 轮，Verifier Reward（PPO：Critic 是 Backbone 的副本，GAE λ 0.95）；最多生成 90 个 Token（回答有 57 个）。评测：在 300 道留出的三位数加法上 Greedy；Pass@k 在 50 道题上、T 0.7 采样 8 次。

| Backbone | 参数（激活） | 层数 | 预训练 Loss | SFT 第 100 / 200 / 300 / 400 步的准确率 |
|---|---:|---:|---:|---|
| MiniGPT（Dense，GQA） | 5.44 M | 4 | 4.481 | 2 / 25 / 83 / 92% |
| MiniDeepSeek（MLA + DeepSeekMoE 1 + 31，top-7） | 27.45 M（8.58 M） | 4 | **4.281** | 1 / 11 / 51 / 85% |
| MiniQwen（`GGGAGGGA` + MoE 1 + 15，top-3） | 28.30 M（9.43 M） | 8 | 4.310 | 1 / 36 / **92 / 97%** |

| Backbone | 实验 | Greedy | Pass@1 | Pass@8 | 步骤正确 | 平均 RL Reward | 混合 Group | KL / 序列 | Clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniGPT | A 只做 SFT | 91.0% | 69.8% | 96.0% | 98.4% | | | | |
| | B + DPO | 90.7% | 65.5% | 98.0% | 98.0% | | | | |
| | C + PPO | 96.3% | **78.0%** | 96.0% | 98.6% | 0.773 | 48% | 0.28 | 0.00% |
| | D + GRPO | **97.3%** | 76.0% | 94.0% | 98.9% | 0.760 | 47% | 0.11 | 0.00% |
| | E + CISPO | 95.7% | 77.0% | 96.0% | 98.3% | 0.768 | 49% | 0.16 | 0.00% |
| MiniDeepSeek | A 只做 SFT | 82.7% | 31.8% | 90.0% | 94.1% | | | | |
| | B + DPO | 78.3% | 34.0% | 86.0% | 92.4% | | | | |
| | C + PPO | **85.7%** | 35.2% | 88.0% | 94.9% | 0.347 | 70% | 0.05 | 0.00% |
| | D + GRPO | 81.3% | **36.5%** | 94.0% | 93.7% | 0.341 | 68% | 0.05 | 0.00% |
| | E + CISPO | **85.7%** | 36.2% | 90.0% | 95.1% | 0.350 | 71% | 0.05 | 0.00% |
| MiniQwen | A 只做 SFT | 95.7% | 87.8% | 98.0% | 99.1% | | | | |
| | B + DPO | 96.0% | 87.5% | 98.0% | 99.7% | | | | |
| | C + PPO | **97.0%** | 92.8% | 98.0% | 99.4% | 0.893 | 24% | 0.11 | 0.00% |
| | D + GRPO | 96.7% | 92.2% | 100.0% | 99.4% | 0.881 | 27% | 0.07 | 0.00% |
| | E + CISPO | 96.7% | **93.8%** | 100.0% | 99.4% | 0.893 | 24% | 0.09 | 0.00% |

| Backbone | 训练显存（权重 + 梯度 + AdamW，fp32） | SFT Tokens / s | GRPO 时间：Rollout / Log-prob / 更新 | Rollout Tokens / s | 512 缓存时的 Decode TPOT | 每 Token 的 Cache 增长 |
|---|---:|---:|---|---:|---:|---:|
| MiniGPT | 83 MiB | 7,099 | 76 / 5 / 18% | 1,620 | 2.56 ms | 1,024 B |
| MiniDeepSeek | 419 MiB | 1,616 | 78 / 5 / 17% | 461 | 6.26 ms | 576 B |
| MiniQwen | 432 MiB | 1,176 | 76 / 5 / 19% | 344 | 8.71 ms | 512 B（+ 固定的 GDN State） |

![part7 exp07 reasoning post-training](../figures/part7_exp07_reasoning_posttraining.png)

| 小节 | 实测 |
|---|---|
| §3 | R1 格式数据：40,000 条对话，Padding 到 80 个 Token，只有回答部分有 Label（占 72.0% 的位置）；一个 Batch `[16, 80]` → Logits `[16, 80, 6400]` |
| §4 | MiniGPT 的 SFT 模型，219 个 On-policy 偏好对，lr 1e-5、β 0.1、150 步（用更大的步长让方向更明显）：即使偏好对是正确的，模型也从 92% 崩到 **20%**（两个 Log-prob 都在下降，与 Part 6 Phase 06 一致），把 Chosen 和 Rejected 对调后变成 **0%**；在 lr 1e-6、β 0.5（实验 B）下 DPO 稳定，但没有帮助（−0.3 / −4.4 / +0.3 个百分点） |
| §5–7 | 三个 Backbone 上真实的 GRPO Rollout，8 道题 × G 4：ids `[32, 80]`，actions / mask / old log-prob `[32, 58]`，rewards `[8, 4]`，advantages `[32]`：MLA、GDN 和 Dense Attention 用的是同样的 Tensor |
| §8 | Accuracy + 0.5 × Format 会给格式正确但答案错误的回答 0.5 分，给没有格式的正确答案 0 分；严格 Reward 只给格式正确的正确答案 1 分 |
| §9 | 课程的 131,072 个 Rollout Token、1.56 GiB 的 bf16 Logits，对比只保存选中 Token 的 Log-prob 仅 512 KiB；在三个 Backbone 上 Rollout Decode 都占每轮 GRPO 的 76–78% |

结论：
- **这里 Backbone 比 RL 算法更重要。** 相同的预训练和 SFT 之后，MiniQwen 起点为 Greedy 95.7% / Pass@1 87.8%，MiniGPT 为 91.0 / 69.8%，MiniDeepSeek 为 82.7 / 31.8%；每种 RL 算法只让各自的 Backbone 变化 1–6 个点，远小于 Backbone 之间的差距。需要说明：MiniQwen 有 8 层，另外两个只有 4 层，所以层数与 GDN + Hybrid Attention 的影响混在一起；而且这里预训练 Loss 并不能预测推理能力（MiniDeepSeek 的预训练 Loss 最好，4.281，推理却最差）。
- **在课程的设置下，PPO、GRPO 和 CISPO 没有区别。** lr 1e-6 时没有任何 Ratio 超出 [0.8, 1.2]（所有 Clip Fraction 都是 0.00%），所以 GRPO 的 Clip 和 CISPO 的截断权重从未起作用，两者退化为同一个 Policy Gradient；结果在 Greedy 上相差 ≤ 4 个点，在 300 道题、单个随机种子的噪声范围内。Reward 只在最后一个 Token 上时，PPO 的 Critic 作用也不大。要做课程想要的比较，需要更大的学习率或更长的轨迹才能把它们区分开（Part 6 Phase 04 就是这样对比 CISPO 的）。
- **RL 主要让采样更集中。** 最明显的提升在 Pass@1（MiniGPT 69.8 → 76–78%，MiniQwen 87.8 → 92–94%），Pass@8 基本不变：RL 把概率移到了模型本来就能生成的答案上。
- **混合 Group 比例说明了每个模型还能学多少**：MiniQwen 为 24–27%（大多数组全对，没有信号），MiniGPT 47–49%，MiniDeepSeek 68–71%：后者采样准确率低（Rollout Reward 0.35），信号最多，但 Policy 也最不可靠。
- **在可验证的任务上 DPO 没有帮助，还可能严重有害。** 用验证过的偏好对、在安全的学习率下，准确率变化为 −4 到 +0.3 个点；lr 1e-5 时即使偏好对正确也会毁掉模型，Label 反转时准确率直接降到 0%：偏好学习只会跟着 Label 走，不管对错。
- **这里稀疏 Backbone 的训练和 Decode 慢 4–5 倍。** MiniDeepSeek 和 MiniQwen 存储的参数是 MiniGPT 的 5 倍（训练状态 419–432 vs 83 MiB），SFT 吞吐 1,616 / 1,176 vs 7,099 Tokens/s，Rollout 461 / 344 vs 1,620 Tokens/s，Decode 每个 Token 6.3 / 8.7 vs 2.6 ms，因为在这个规模下 Python 层面的 MoE Dispatch 和 GDN 递归带来的开销大于节省；它们的 Cache 更小（每 Token 576 / 512 vs 1,024 字节），只有在长上下文下才划算。

## 下一步

Phase 08：GPU / XPU 执行与 Benchmark：Prefill / Decode 流程、MLA KV Cache 与 GDN 递归 State、Hybrid Attention Kernel、MoE Dispatch / Grouped GEMM / EP、MTP Speculative Decoding、DPAS / GRF / SLM / Subgroup、Continuous Batching 与 KV Cache 管理、vLLM 集成、吞吐 / TTFT / TPOT / 显存，以及 MiniDeepSeek 与 MiniQwen 的最终性能对比。
