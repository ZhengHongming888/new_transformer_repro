[English](../english/part6_phase01_preference_dpo.md) | **中文**

# Part 6 / Phase 01 — 偏好对齐基础与 DPO

> 对应实验：[`part6_exp01_preference_dpo.py`](../../experiments/part6_phase1_preference_dpo/part6_exp01_preference_dpo.py)，运行结果：[`part6_exp01_preference_dpo.log`](../../result_logs/part6_exp01_preference_dpo.log)。
> 共享代码：[`minigpt/dpo.py`](../../minigpt/dpo.py)（偏好对数据、课程的 `get_batch_log_probs` 和 `compute_dpo_loss`、Bradley-Terry `RewardModel`）。本阶段合并了课程 **Part 6 的 Phase 1（Preference Alignment Fundamentals）和 Phase 2（DPO）**。Policy 和 Reference 都从 Part 3 的 SFT 模型 `outputs/minigpt_sft.pth` 开始；数据是 MiniMind 的 `dpo.jsonl`（由 [`scripts/prepare_part2_data.sh`](../../scripts/prepare_part2_data.sh) 下载）。

Part 6 从 Supervised Fine-Tuning 进入 **Preference Alignment、Reinforcement Learning 和 Reasoning Model Training**。Part 1–5 解决的是：如何预测下一个 Token、如何按指令回答、如何用 LoRA、MoE 和蒸馏改变模型的能力与训练方式。还有一个问题没有解决：**模型已经能回答问题了，怎样让它学会选择更好的答案、遵循人类偏好，并通过训练逐步提升复杂推理能力？**每个主题都从 Model Architecture → Algorithm → Tensor Shape → Training Pipeline → GPU / XPU Execution → Kernel Optimization 逐层分析。

| Phase | 内容 |
|---|---|
| 起点 | SFT Model：已有 Instruction Following 能力的 Policy |
| 1 — Preference Alignment 基础 | Human Preference、Reward Model、Policy、Reference Model、KL Regularization |
| 2 — DPO | Chosen / Rejected Pair、Implicit Reward、Preference Loss、Reference Policy |
| 3 — PPO | Policy Gradient、Reward Model、Value Model、Advantage、Clipped Surrogate Objective、KL Penalty |
| 4 — GRPO | Group Sampling、Relative Advantage、去掉 Critic、Reasoning RL、Outcome Reward |
| 5 — CISPO | Importance Sampling、Off-policy Correction、Clipping、Token-level Policy Optimization |
| 6 — Reasoning / Thinking 模型训练 | Chain-of-Thought、Process / Outcome Reward、Verifiable Reward、长推理轨迹、RL Scaling |
| 7 — 整合与 Benchmark | DPO vs PPO vs GRPO vs CISPO，训练一个 MiniGPT Reasoning Model，分析训练效率与推理性能 |

| 算法 | 核心思想 | 是否需要 Reward Model |
|---|---|---|
| DPO | 直接从偏好 Pair 优化 Policy | 不需要显式 RM |
| PPO | Reward + Value + Policy Gradient | 经典 RLHF 通常需要 |
| GRPO | 同一 Prompt 多次采样，用组内相对 Reward 计算 Advantage | 不一定，可用 Verifiable Reward |
| CISPO | 用 Clipped Importance Sampling 做 Policy Optimization | 取决于训练框架和 Reward 来源 |

DPO 不是传统意义上在线 Rollout 的 RL 算法，而是把 Preference Optimization 转成直接的监督式目标；GRPO 和 CISPO 属于 Policy Optimization。CISPO 以论文定义为准，不是把 PPO 的 Clipping 换个名字。

用同一个问题 `Solve: 17 × 23 = ?` 和三个答案（A：`391. Correct.`，B：`381. Incorrect.`，C：`391. Let me verify... 17 × 20 + 17 × 3 = 340 + 51 = 391.`）理解：**DPO** 已有较好和较差的答案，直接让模型更偏好 Chosen；**PPO** 让模型自己生成，Reward Model 打分，再用 Policy Gradient 更新；**GRPO** 对同一个问题生成一组答案，用组内相对 Reward 作为 Advantage，不需要 Critic；**CISPO** 同样做 Policy Optimization，但对 Importance Sampling Weight 本身做 Clipping。四种方法最终都在改变 $\pi_\theta(y \mid x)$：给定 Prompt $x$ 时生成 Response $y$ 的概率分布。

## Phase 1 — Preference Alignment 基础

### 1. Policy Model：我们究竟在优化什么

SFT 模型本质上是条件语言模型 $P_\theta(y \mid x)$（$x$ 是 User Prompt，$y$ 是 Assistant Response，$\theta$ 是参数）。对自回归 Transformer：

$$P_\theta(y \mid x) = \prod_{t=1}^T P_\theta(y_t \mid x, y_{<t}),\qquad \log P_\theta(y \mid x) = \sum_{t=1}^T \log P_\theta(y_t \mid x, y_{<t})$$

这条公式非常重要，因为后面的 DPO、PPO、GRPO、CISPO 都要处理 Token 级的概率。如果 `17 × 23 = 391.` 被切成 6 个 Token，$\log P_\theta(y \mid x) = \log P_\theta(y_1 \mid x) + \log P_\theta(y_2 \mid x, y_1) + \cdots + \log P_\theta(y_6 \mid x, y_{<6})$：Response 的概率是每个 Token 条件概率的乘积，这也是 RL 训练要保存或重新计算每个生成 Token 的 Log Probability 的原因。

### 2. Reward Model：如何告诉模型哪个答案更好

传统 RLHF 先用偏好数据训练一个 Reward Model：

```json
{"prompt": "What is 17 × 23?", "chosen": "17 × 23 = 391.", "rejected": "17 × 23 = 381."}
```

标注者认为 $y_w \succ y_l$（$y_w$：Chosen / Winner，$y_l$：Rejected / Loser）。Reward Model $r_\phi(x, y)$ 输入 Prompt 和 Response，输出一个标量 Reward（例如 Chosen +2.4、Rejected −1.2，仅为示例）。Bradley-Terry 偏好模型：

$$P(y_w \succ y_l \mid x) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l)),\qquad \sigma(z) = \frac{1}{1 + e^{-z}},\qquad \boxed{L_{RM} = -\log\sigma(r_\phi(x, y_w) - r_\phi(x, y_l))}$$

Chosen 的 Reward 高很多时 $P \rightarrow 1$，Loss 变小；两者相同时 $P = 0.5$：模型还没学会区分。Reward Model 学到的是偏好数据集表达的偏好，不自动等于客观正确性；数据质量和 Reward Hacking 都会影响结果。

### 3. Reference Model：为什么需要 Reference Policy

RLHF 中有 **Policy** $\pi_\theta$（正在训练）、**Reference** $\pi_{\text{ref}}$（初始 SFT 模型）和 **Reward Model** $r_\phi$。SFT 模型已经能正常回答，我们希望 RL 让它回答得更好，但不希望它为了追求 Reward 完全改变原有的语言分布。例如 Reward Model 可能偏好特别长的回答，没有约束时 Policy 可能学会不必要地延长回答、重复 Reward Model 喜欢的表达、牺牲多样性，也就是 Reward Hacking。所以经典 RLHF 使用 KL Regularization：

$$\boxed{\max_\theta\ \mathbb{E}_{y\sim\pi_\theta}[r_\phi(x, y)] - \beta D_{KL}(\pi_\theta \parallel \pi_{\text{ref}})}$$

第一项让模型产生更好的答案，第二项限制 Policy 偏离 Reference；$\beta$ 控制权衡：$\beta$ 大更强调保持原有行为，$\beta$ 小允许 Policy 更自由地改变。这条公式是理解 PPO 和 DPO 的共同基础。

### 4. 四种算法的流程对比

```text
DPO:          preference dataset (chosen / rejected) → policy + reference → DPO loss → backward → update policy
PPO:          policy generates responses → reward model + value model → advantage → PPO loss → update policy
GRPO / CISPO: one prompt → a group of responses → reward / verifier → group-relative advantage → GRPO or CISPO loss
```

GRPO 不一定完全不需要 Reference Model：经典 GRPO 可以用 Reference 计算 KL，只是不需要像 PPO 那样单独训练 Value / Critic Model，不同实现对 KL 的处理也不同。CISPO 是在 GRPO 一类的 Policy Optimization 基础上，使用 Clipping 后的 Importance Sampling Weight，并通过 Stop Gradient 控制其梯度，不是简单地换一个 `clip()` 参数。

### 5. Tensor Shape：训练时需要什么数据

用 MiniGPT 的 `B = 8, T = 512, V = 6400`，一个 DPO 样本包含 Prompt、Chosen 和 Rejected Response，拼接后为 `chosen_input_ids [8, 512]` 和 `rejected_input_ids [8, 512]`。Policy Forward 得到 $\text{Logits}_{\text{chosen}}, \text{Logits}_{\text{rejected}}: [8, 512, 6400]$，再算出每个 Response 的 Log Probability $\log\pi_\theta(y_w \mid x), \log\pi_\theta(y_l \mid x): [8]$；Reference 也要算对应的两个值，最终 $L_{DPO}$ 是标量。GRPO 的数据结构完全不同：Prompt `[B, T_prompt]`，生成的 Response `[G, T_response]`，Reward `[G]`，Advantage `[G]` 或 `[G, T_response]`，$G$ 是每个 Prompt 的 Response 数量：GRPO 会产生大量 Rollout Token，与固定数据集上的 SFT 明显不同。

### 6. Phase 1 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | Policy Model 在 RLHF 中代表什么？ | 正在被优化的语言模型 |
| 2 | Reference Model 的主要作用？ | 限制 Policy 过度偏离初始 SFT 模型 |
| 3 | 经典 PPO RLHF 为什么通常需要 Value Model？ | 估计 Value 和 Advantage，降低 Policy Gradient 的方差 |
| 4 | GRPO 相对 PPO 的一个主要改变？ | 用组内 Reward 估计 Advantage，不需要独立的 Critic |
| 5 | CISPO 的 Clipping 对象是什么？ | Importance Sampling Weight |

课程推荐的资料：DPO 论文（Rafailov et al., 2023）、DeepSeekMath（GRPO）、MiniMax-M1（CISPO）和 Hugging Face TRL 的 GRPO Trainer。

## Phase 2 — DPO：Direct Preference Optimization

**DPO 直接利用人类偏好数据调整 Policy，提高 Chosen Response 的概率，同时降低 Rejected Response 的相对概率。**

### 7. 从 Preference Data 开始

对 `{"prompt": "What is 17 × 23?", "chosen": "17 × 23 = 391.", "rejected": "17 × 23 = 381."}`，DPO 不是简单地学习 Chosen，而是学习 $P_\theta(y_w \mid x) > P_\theta(y_l \mid x)$（$x$ 是 Prompt，$y_w$ / $y_l$ 是 Chosen / Rejected，$\pi_\theta$ 是 Policy）。这里是整个序列的概率，$\log P_\theta(y \mid x) = \sum_t \log P_\theta(y_t \mid x, y_{<t})$：DPO 比较的是两个完整 Response 的 Log Probability。

### 8. 为什么需要 Reference Model

SFT 得到 $\pi_{SFT}$，但不能保证模型总选择人类更喜欢的回答；我们继续优化 $\pi_{SFT} \rightarrow \pi_\theta$，但只追求 Reward 可能让 Policy 偏离 SFT 模型太远，所以用 $\max_\theta \mathbb{E}_{y\sim\pi_\theta}[r(x, y)] - \beta D_{KL}(\pi_\theta \| \pi_{\text{ref}})$，通常 $\pi_{\text{ref}} = \pi_{SFT}$：Policy 被更新，Reference 是冻结的 SFT 模型，$\beta$ 控制偏离程度。

### 9. DPO 最重要的数学推导

把 KL 展开代入目标：

$$\max_\pi \sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log\frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

在约束 $\sum_y \pi(y \mid x) = 1$ 下用 Lagrange 乘子，得到最优解

$$\boxed{\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y \mid x)\exp\left(\frac{r(x, y)}{\beta}\right)},\qquad Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\left(\frac{r(x, y)}{\beta}\right)$$

即 Reference Policy 乘上由 Reward 决定的权重。两边取 Log：$\log\pi^* = \log\pi_{\text{ref}} + r/\beta - \log Z$，所以

$$\boxed{r(x, y) = \beta\log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + C(x)},\qquad C(x) = \beta\log Z(x)$$

**Reward 可以用 Policy 和 Reference 的概率比表示**，所以不一定要单独训练 Reward Model 才能使用偏好数据。这是 DPO 论文的核心思想。

### 10. 从 Bradley-Terry 推导 DPO Loss

把这个 Reward 代入 $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$。两个 Response 用同一个 Prompt，$C(x)$ 抵消，$P(y_w \succ y_l \mid x) = \sigma(\beta\Delta)$，其中

$$\Delta = \log\pi_\theta(y_w \mid x) - \log\pi_{\text{ref}}(y_w \mid x) - \log\pi_\theta(y_l \mid x) + \log\pi_{\text{ref}}(y_l \mid x)$$

最小化偏好数据的负 Log Likelihood：

$$\boxed{L_{DPO} = -\log\sigma\left(\beta\left[\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right]\right)}$$

Policy 比 Reference 更偏向 Chosen，Chosen 的 Log Ratio 变大；更偏向 Rejected，Rejected 的 Log Ratio 变大；DPO 通过两者之差优化偏好。

### 11. DPO 的 Tensor Shape

| Tensor | Shape | 含义 |
|---|---|---|
| prompt_ids | `[8, T_prompt]` | Prompt |
| chosen_ids | `[8, 512]` | Chosen 序列 |
| rejected_ids | `[8, 512]` | Rejected 序列 |
| chosen_logits | `[8, 512, 6400]` | Chosen 的模型输出 |
| rejected_logits | `[8, 512, 6400]` | Rejected 的模型输出 |
| chosen_logps | `[8]` | 每条 Chosen 的序列 Log Probability |
| rejected_logps | `[8]` | 每条 Rejected 的序列 Log Probability |
| dpo_loss | 标量 | 最终的 DPO Loss |

每个位置模型都对整个词表预测下一个 Token，$\text{logits}: [B, T, V]$，$\log P(y_t \mid \text{context}) = \log\mathrm{Softmax}(\text{logits}_t)[y_t]$。**DPO 计算的是 Response Token 的 Log Probability，不是 Prompt Token 的。**

### 12. 实现 get_batch_log_probs()

输入 `logits [B, T, V]`、`labels [B, T]`，Prompt 和 Padding 的 Label 为 `-100`：

```python
def get_batch_log_probs(logits, labels):
    shift_logits = logits[:, :-1, :]                     # Causal LM Shift
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)      # [B, T-1, V]
    valid_mask = shift_labels != -100                    # 避免用 -100 做 gather
    safe_labels = shift_labels.masked_fill(~valid_mask, 0)
    token_log_probs = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)   # [B, T-1]
    token_log_probs = token_log_probs * valid_mask       # 忽略 Prompt 和 Padding
    sequence_log_probs = token_log_probs.sum(dim=-1)     # 对 Response Token 求和 -> [B]
    return sequence_log_probs
```

1. **Causal Shift**：`logits[:, 0:T-1, :]` 预测 `labels[:, 1:T]`，因为位置 $t$ 预测的是 Token $t + 1$。
2. **Gather**：`logits = [1.2, 0.5, 2.1, 0.8]`、正确的下一个 Token 为 `2` 时，`log_probs.gather(-1, labels)` 取第三个 Token 的 Log Probability。
3. **Sum**：3 个 Token 的 Response，$\log P(y \mid x) = \log P(y_1 \mid x) + \log P(y_2 \mid x, y_1) + \log P(y_3 \mid x, y_1, y_2)$。

这是 DPO 常用的 Sequence 级求和；Response 长度分布会影响数值，把 Sum 改成 Mean 会改变训练目标的尺度和长度偏好。

### 13. 实现 compute_dpo_loss()

```python
def compute_dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    chosen_log_ratio = policy_chosen_logps - ref_chosen_logps        # Policy vs Reference
    rejected_log_ratio = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_log_ratio - rejected_log_ratio)          # Preference Margin
    loss = -F.logsigmoid(logits).mean()                              # DPO 目标
    return loss
```

这里的 `logits` 是 Shape `[8]` 的 Preference Margin，不是语言模型 `[B, T, V]` 的 Logits；$L_{DPO}$ 是标量；`loss.backward()`、`optimizer.step()` 更新 Policy；Reference 不更新。

### 14. DPO 训练架构

```text
preference dataset (prompt + chosen + rejected)
  ├── policy model (trainable): chosen / rejected forward → log π_θ
  └── reference model (frozen): chosen / rejected forward → log π_ref
→ DPO loss −log σ(βΔ) → backward (gradient only into the policy) → policy updated
```

DPO 从固定的偏好数据集直接学习；PPO 通常需要 Policy Rollout、Reward Model 和 Value Model 来计算 Advantage。DPO 不需要独立的 Reward Model，也不需要每一步用当前 Policy 在线采样，这是它最主要的工程优势。

### 15. GPU / Intel XPU 执行：真正的开销在哪里

`B = 8, T = 512, V = 6400, d_model = 256, n_layers = 4`，每个 Pair 有两个 Response，每个都要经过 Transformer Forward。**Policy** 要做 Chosen 和 Rejected 的 Forward 以及 Backward，需要保存 Backward 所需的 Activation（或用 Activation Checkpointing 重算）。**Reference** 只做 Chosen 和 Rejected 的 Forward，不需要 Backward：

```python
reference_model.eval()
with torch.no_grad():
    ref_chosen_logits = reference_model(chosen_input_ids)
    ref_rejected_logits = reference_model(rejected_input_ids)
```

一个 BF16 Logits Tensor 是 $8 \times 512 \times 6400 \times 2 = 52{,}428{,}800$ 字节 ≈ 50 MiB；每个模型 Chosen + Rejected ≈ 100 MiB，Policy 和 Reference 同时保留四份 ≈ 200 MiB，还要加上 Transformer Activation、Attention 中间结果、梯度、Optimizer State 和 Workspace。

| 组件 | XPU 执行 |
|---|---|
| QKV Projection | GEMM / DPAS |
| Attention QKᵀ | 矩阵 / 向量计算 |
| Attention Softmax | Subgroup Reduction |
| Attention PV | 矩阵计算 |
| FFN | GEMM / DPAS |
| Log Softmax | 向量 + Reduction |
| Gather | 内存访问 |
| DPO Loss | 逐元素 + Reduction |

DPAS 加速 QKV 和 FFN 的矩阵计算，GRF 存放 Tile、Accumulator 和中间数据，SLM 可用于 Workgroup 内的数据共享（取决于 Kernel），Subgroup 适合 Softmax 和 Reduction，权重、Activation 和 Logits 都会占用 Global Memory 带宽。一个优化方向：Policy 和 Reference 把 Chosen / Rejected 拼成一个 Batch，减少部分 Kernel Launch 和调度开销，但会增大单次 Forward 的 Batch 和显存压力，需要在设备上实测。

### 16. Phase 2 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | DPO 为什么不需要独立的 Reward Model？ | Reward 之差可以用 Policy / Reference 的 Log Probability Ratio 表示，依赖 Prompt 的归一化常数会抵消 |
| 2 | DPO 中 Reference Model 的作用？ | 提供一个基准 Policy，约束新模型的偏离 |
| 3 | 为什么要对 Logits 做 Shift？ | 位置 t 的 Logits 预测位置 t + 1 的 Token |
| 4 | Reference Model 需要 Backward 吗？ | 不需要，它是冻结的 |
| 5 | β 主要控制什么？ | Policy 相对 Reference 的偏离约束强度，以及 Preference Logit 的尺度 |

本阶段要掌握：从 KL-Regularized RL 推导最优 Policy；由最优 Policy 推导 Implicit Reward 和 DPO Loss；理解 `get_batch_log_probs()` 如何从 `[B, T, V]` 得到 `[B]` 的序列 Log Probability。

## 17. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

数据：MiniMind 的 `dpo.jsonl`，seed 0 打乱，留出 1,000 对；每对用 Chat Template 编码，max_length 512，Label 在 Assistant 回答上。Policy 和 Reference 都从 Part 3 的 SFT 模型开始。每组 DPO：500 步 × 8 对（4,000 对，Chosen + Rejected 拼成一个 16 条的 Batch），AdamW，Warmup 10% + Cosine，裁剪 1.0，bf16，Reference 的 Log Probability 事先缓存一次。在 500 对留出数据上评估：**偏好准确率** = Implicit Reward 的 Margin Δ > 0 的比例，**Margin** = Δ 的均值（nats），**dlogp** = Chosen / Rejected 的序列 Log Probability 相对 Reference 的变化，**KL** = 64 条 Part 3 验证对话上每个 Assistant Token 的 KL(Policy ‖ Reference)；**RM 分数 / 长度 / EOS** = 对 40 条留出 DPO Prompt 的 Greedy 回答，用 sec 9 的 Reward Model 打分。

| 训练配置 | 偏好准确率 | Margin Δ | dlogp Chosen | dlogp Rejected | KL / Token | SFT val | RM 分数 | 长度 | EOS / 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT 模型（= Reference） | 平局 | 0 | 0 | 0 | 0 | 1.978 | +0.14 | 83 | 25 |
| DPO β 0.1，lr 1e-6 | 65.8% | +2.47 | +2.6 | +0.2 | 0.0005 | 1.978 | +0.15 | 86 | 25 |
| DPO β 0.1，lr 1e-5 | **67.8%** | **+6.95** | +7.1 | +0.1 | 0.0083 | 1.984 | +0.18 | 88 | 24 |
| DPO β 0.5，lr 1e-5 | 66.4% | +2.68 | +5.4 | +2.7 | 0.0028 | 1.980 | +0.13 | 80 | 30 |
| DPO β 0.15，lr 4e-8（MiniMind `train_dpo.py`） | 57.0% | +0.19 | −0.3 | −0.5 | 0.0000 | 1.977 | +0.14 | 82 | 26 |
| 只对 Chosen 回答做 SFT，lr 1e-5 | 51.4% | +1.30 | +173.6 | +172.3 | 0.0938 | 2.073 | +0.18 | 115 | 15 |

![part6 exp01 preference dpo](../figures/part6_exp01_preference_dpo.png)

| 章节 | 实测 |
|---|---|
| §1 | 用 MiniMind Tokenizer，`17 × 23 = 391.` 是 **10 个 Token**（`×` 单独占两个字节 Token）+ `<\|im_end\|>`；用 KV Cache 逐 Token 解码得到的 Log Probability 之和为 −49.6038，与一次 Forward + Gather 完全相同；$P(y \mid x) = 2.9\times10^{-22}$ |
| §2 | r_w +2.4、r_l −1.2：P = 0.973，L_RM = 0.027；Reward 相同：0.5，ln 2 = 0.6931；反过来：0.027，3.627 |
| §3 | 在 8 个 Response 的玩具空间上，闭式解 $\pi^* \propto \pi_{\text{ref}}\,e^{r/\beta}$ 与对目标做梯度上升的结果一致（≤ 1.9e-04）；β 0.1 / 0.5 / 1 / 5：E[r] 1.999 / 1.892 / 1.747 / 1.158，KL 0.902 / 0.525 / 0.323 / 0.036（Reference 的 E[r] 0.770） |
| §4 | DPO `[8, 512]` → Logits `[8, 512, 6400]` → log π `[8]`；GRPO：一个 Prompt 采样 4 条、每条 24 个 Token → `[4, 24]`，Reward `[4]` |
| §5 数据 | 17,166 对，全部是一轮 User + 一个回答，Prompt 相同；52% 中文、48% 英文；Token 中位数：Prompt 40，Chosen 586，Rejected 636；Chosen 更长的只有 38.8%。**82% 的 Pair 有回答被 max_length 512 截断**：用 Part 3 的 `generate_labels`（必须找到 EOS）会有 9,021 对（53%）失去所有 Label；像 MiniMind 的 `DPODataset` 那样把被截断的回答标到截断处，只丢掉 715 对 |
| §6 | $r = \beta\log(\pi^*/\pi_{\text{ref}}) + \beta\log Z$ 还原 r 的误差 1.2e-07；加上 C(x) = 0 / +3 / −7，r(y₀) − r(y₃) 都是 0.5000 |
| §7 | 课程的 `get_batch_log_probs` 与手写循环一致（109 个 Token 的回答为 −741.833）；16 对留出数据上序列 Log Probability：Chosen −646、Rejected −926，按 Token 平均 −4.92 / −5.15；MiniMind 的 `(π_c − π_r) − (ref_c − ref_r)` 只是同一个 Margin 换了写法 |
| §8 | Policy = Reference：Margin 全为 0，Loss 0.6931 = ln 2；Autograd 的 $\partial L/\partial\Delta = -\beta\,\sigma(-\beta\Delta)/N$ 完全一致 |
| §9 Reward Model | SFT Backbone + EOS 位置 Hidden State 上的标量 Head，1,000 步 × 8 对，lr 1e-5：留出准确率 **63.0%**（val Loss 0.636）；长度基线 41.3%（更长者胜）/ 33.4%（更短者胜）；分数与长度相关系数 +0.18；中文 67.4%，英文 58.2% |
| §10 Reference | SFT 模型按序列 Log Probability 只有 46.7% 的留出 Pair 把 Chosen 排在前面（按 Token 平均 50.2%）：它自己没有偏好 |
| §11 | 四个 bf16 Logits Tensor 200 MiB；8 对数据为 Backward 保存的 Activation：Policy 1,544 MiB，`no_grad` 下的 Reference 0；Chosen 和 Rejected 分两个 8 条的 Batch：435 ms，合成一个 16 条的 Batch：437 ms；缓存 4,000 对的 Reference Log Probability 一次花 132 秒，之后每步省 264 ms |

发现：
- **DPO 学到了偏好，只对 Chosen 做 SFT 学不到**：同样的数据和 lr，DPO 的留出偏好准确率 67.8%，只对 Chosen 回答做 SFT 只有 51.4%（随机水平）：SFT 把 Chosen 和 Rejected 一起抬高（+174 / +172 nats：它们共享 Prompt 和风格），偏离 Reference 远 11 倍（KL 0.094 vs 0.008），还丢掉了停止习惯（40 条中 15 条停止，回答长 115 个 Token）。
- **这里 Implicit Reward 比显式 Reward Model 更准**：DPO 看过 4,000 对后，Implicit Reward 在留出数据上排对 67.8%；用 8,000 对训练的 Bradley-Terry Reward Model 是 63.0%。两者都不只是学到了长度（长度基线 41% / 33%）。
- **这里 Chosen 的 Log Probability 是上升的**：很多报告中的 DPO 训练两者都下降、只是差距变大；在这份数据上 β 0.1 时 Chosen 的序列 Log Probability 上升（+7.1），Rejected 基本不变（+0.1）。β 0.5 时两者都上升，Margin 更小（+2.7）：β 越大 Policy 离 Reference 越近（KL 0.0028 vs 0.0083）。
- **lr 比 β 更重要**：lr 1e-6 已经有 65.8%；MiniMind 默认的 4e-8（面向大得多的模型和长得多的训练）在 500 步里几乎不动 Policy（KL 0.0000，57.0%）。
- **对生成的影响很小**：DPO 保持了 SFT 的质量（SFT val 1.978–1.984），Greedy 回答的 RM 分数只略有提升（+0.14 → +0.18）；63% 准确率的 Reward Model 加 40 个 Prompt 是很弱的裁判。
- **截断是最大的数据陷阱**：max_length 512 时大部分回答都被截断；必须找到 EOS 的标注方式会悄悄丢掉一半的数据。
- **Reference 的开销**：Reference 不需要保存 Activation（0 MiB，Policy 1,544 MiB），而且它是冻结的，Log Probability 可以只算一次缓存起来。在这台 CPU 上，把 Chosen 和 Rejected 拼成一个 Batch 没有节省时间。

## 下一步：[Part 6 / Phase 02 — PPO](part6_phase02_ppo.md)

课程的下一阶段：Policy Rollout、Reward Model 与 Value Model、用 GAE 估计 Advantage、Importance Sampling、Clipped Surrogate Objective，以及 PPO 为什么比 DPO 多出一套复杂得多的在线训练流程。
