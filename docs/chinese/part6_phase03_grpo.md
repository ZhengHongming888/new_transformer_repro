[English](../english/part6_phase03_grpo.md) | **中文**

# Part 6 / Phase 03 — GRPO：Group Relative Policy Optimization

> 对应实验：[`part6_exp03_grpo.py`](../../experiments/part6_phase3_grpo/part6_exp03_grpo.py)，运行结果：[`part6_exp03_grpo.log`](../../result_logs/part6_exp03_grpo.log)。
> 共享代码：[`minigpt/grpo.py`](../../minigpt/grpo.py)（课程的 `compute_group_advantages` 和 `compute_grpo_loss`、`r − log r − 1` KL 估计，以及 `sample_group`：把一个 Prompt 的 G 条 Response 作为一个共享 Prefill 的 Batch 采样）。对应课程的 **Part 6 Phase 4**。Policy 和 Reference 从 Part 3 的 SFT 模型开始；Reward Model RM-A / RM-B 和 Prompt 划分来自 [Phase 02（PPO）](part6_phase02_ppo.md)。

GRPO 是理解 DeepSeek-R1 等 Reasoning Model 训练方法的重要基础。它最重要的设计变化：**PPO 用 Value Model（Critic）估计每个状态的未来 Reward；GRPO 对同一个 Prompt 采样多个 Response，用组内 Reward 的相对表现估计 Advantage。**这样省掉了独立的 Critic，代价是要对同一个 Prompt 生成多个 Response。我们从 PPO 的问题出发推导 GRPO 的 Advantage 和 Loss，再落实到 Tensor Shape、PyTorch 和 Intel XPU 执行。

## 1. 为什么需要 GRPO

PPO 通常需要 Policy（生成）、Reference（KL 基准）、Reward Model（打分）和 Value Model（估计每个 State 的未来 Return，$A_t = Q(s_t, a_t) - V(s_t)$）。Critic 带来几个工程问题：额外的参数和显存；要训练 Value Head 或 Critic Backbone；Value 估计本身可能不准；还要额外的 Value Loss、GAE 和训练流程。GRPO 的思路：既然可以对同一个 Prompt 生成多个 Response，为什么不直接比较它们的 Reward？

```text
Prompt: What is 17 × 23?
Response 1: 391   Reward = 1.0
Response 2: 381   Reward = 0.0
Response 3: 391   Reward = 1.0
Response 4: 392   Reward = 0.0
```

Response 1 和 3 较好，2 和 4 较差，不一定需要再训练一个 Critic 来预测每个 Response 的价值。DeepSeekMath 论文把 GRPO 作为 PPO 的一个 Critic-free 变体提出。

## 2. GRPO 的训练结构

```text
one prompt ("What is 17 × 23?") → policy model → group sampling: G responses
→ group reward normalisation A_i = (r_i − μ_G) / σ_G → GRPO policy optimisation (policy loss + optional KL penalty)
```

GRPO 计算组内 Advantage 不需要单独的 Value Model，但这不代表完全没有其他辅助模型：实际训练可能仍有 Reference Model、Reward Model、Rule-based Verifier 或外部评估模型。例如数学推理可以直接用程序验证答案，而不是训练 Reward Model。

## 3. Group Relative Advantage 如何计算

对 Prompt $q$，Policy 生成 $G$ 个 Response $o_1, \ldots, o_G$，Reward Model 或 Verifier 给出 $r_1, \ldots, r_G$：

$$\boxed{\mu_G = \frac{1}{G}\sum_{i=1}^G r_i},\qquad \boxed{\sigma_G = \sqrt{\frac{1}{G}\sum_{i=1}^G (r_i - \mu_G)^2}},\qquad \boxed{A_i = \frac{r_i - \mu_G}{\sigma_G + \epsilon}}$$

$\epsilon$ 是数值稳定项。$r = [1, 0, 1, 0]$ 时：$\mu_G = 0.5$，$\sigma_G = 0.5$，$A = [1, -1, 1, -1]$。

| Response | Reward | Advantage |
|---|---:|---:|
| 1 | 1.0 | +1 |
| 2 | 0.0 | −1 |
| 3 | 1.0 | +1 |
| 4 | 0.0 | −1 |

除以标准差可以让不同 Prompt（Reward 分布不同，例如 Prompt A $[0.9, 1.0, 0.95, 0.85]$、Prompt B $[0, 0, 1, 1]$）的 Advantage 更有可比性。但也带来一个问题：同组 Reward 完全相同时（$[1, 1, 1, 1]$），$\sigma_G = 0$，所有 Advantage 都是 0。这一组数据无法提供区分好坏的相对信号；这不是 Bug，而是 Group Relative Learning 的固有限制。

## 4. Reward 是 Sequence 级，Advantage 怎么用到 Token 级

Reward Model 对完整 Response 打一个分 $r_i \in \mathbb{R}$，但 Transformer 是逐 Token 生成的，Policy Gradient 要对每个 Token 的 Action 求梯度。Response 1 的 Token 为 $o_1 = [y_1, \ldots, y_T]$，概率为 $\pi_\theta(y_t \mid q, y_{<t})$。经典 GRPO 的一种常见形式：先得到每条 Response 的 $A_i$，再广播到这条 Response 的每个有效 Token：

$$\boxed{A_{i,t} = A_i}$$

所以 GRPO 的训练信号比较粗：它告诉模型整条 Response 好不好，而不是哪一步推理正确。一条长推理链前面的步骤正确、最后答案错了，仅靠 Sequence 级 Reward，整条 Response 的 Token 都可能得到负 Advantage。这也是后来很多 Reasoning RL 方法关注 Token 级 Reward、过程监督和更精细 Credit Assignment 的原因。并非所有 GRPO 变体都用相同的 Advantage 计算；有些用 Token 级 Reward、不同的 Mask 或其他归一化方式。

## 5. GRPO Objective：从 PPO 到 GRPO

GRPO 同样需要 Importance Sampling Ratio，因为 Rollout 用旧 Policy $\pi_{\theta_{old}}$ 生成，训练更新的是 $\pi_\theta$：

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})}$$

一个经典的 Clipped Objective：

$$\boxed{J_{GRPO}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\left(\rho_{i,t}(\theta)A_i,\ \operatorname{clip}(\rho_{i,t}(\theta), 1-\epsilon, 1+\epsilon)A_i\right)\right]}$$

$G$ 是每个 Prompt 的 Response 数，$o_i$ 是第 $i$ 条 Response，$|o_i|$ 是它的 Token 数，$\rho_{i,t}$ 是新旧 Policy 的 Token 概率比，$A_i$ 是它的 Group Advantage，$\epsilon$ 是 Clipping 阈值；这是要最大化的目标，PyTorch 中最小化其负数。

| PPO | GRPO |
|---|---|
| 用 Critic 估计 $V(s_t)$ | 用 Group Reward 计算 Advantage |
| 常用 GAE | 常用 Group Normalization |
| 需要 Value Loss | 经典 GRPO 不需要 Value Loss |
| 通常是 Actor + Critic | 不需要独立的 Critic |

GRPO 并没有抛弃 PPO 的优化思路：仍然可以用 Importance Sampling、Probability Ratio、Clipping 和 KL Regularization；它改变的核心是 **Advantage Estimation**。

## 6. KL Regularization：GRPO 还需要 Reference Model 吗

要区分两件事：不需要独立 Critic，不代表不需要 Reference Model；GRPO 通常仍用 Reference 限制 Policy 漂移。一种常见的采样 KL 估计：

$$r_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})},\qquad \boxed{D_{KL}^{\text{approx}} = r_{i,t} - \log r_{i,t} - 1}$$

原因：$D_{KL}(P \| Q) = \mathbb{E}_{x\sim P}[\log\frac{P(x)}{Q(x)}]$，令 $r = Q(x)/P(x)$，则 $-\log r = \log\frac{P(x)}{Q(x)}$；但单样本估计 $-\log r$ 可能为负，而 $r - \log r - 1 \ge 0$、在 $r = 1$ 时为 0，并且在合适的采样分布下期望正确。它这样加入目标：

$$\boxed{J_{\text{total}} = J_{GRPO} - \beta D_{KL}^{\text{approx}}}$$

不同论文和代码对 KL 的定义、方向和采样分布可能不同，不能看到一个叫 `kl` 的变量就认为所有实现都一样。

## 7. Tensor Shape：GRPO 的数据结构

`B = 8` 个 Prompt，每个 `G = 4` 条 Response，`T_prompt = 128, T_response = 384, V = 6400, d_model = 256, n_layers = 4`：共 $N = B \times G = 32$ 条 Response。

| 步骤 | Shape |
|---|---|
| prompt_ids | `[8, 128]` |
| Group Sampling，response_ids | `[8, 4, 384]`，Flatten 为 `[32, 384]` |
| input_ids（Prompt + Response） | `[32, 512]` |
| Policy Logits | `[32, 512, 6400]` |
| 生成 Token 的 old_logps | `[32, 384]` |
| rewards（Reward Model 或 Verifier） | `[8, 4]` |
| Group Mean / Std（沿 Group 维度） | `[8, 1]` |
| advantages | `[8, 4]` → Flatten `[32]` → Broadcast `[32, 384]` |
| new_logps、ratio | `[32, 384]` |
| Masked GRPO Loss | 标量 |

`G = 8` 时，生成数量是每个 Prompt 只生成一条时的 8 倍：GRPO 不需要 Critic，但它通过 Group Sampling 获得训练信号，增加了 Rollout 计算量。**省掉 Critic，不等于整个 RL 训练一定更便宜。**

## 8. PyTorch 实现：Group Advantage

```python
def compute_group_advantages(rewards, eps=1e-4):
    """rewards: [B, G] -> advantages: [B, G]"""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    advantages = (rewards - mean) / (std + eps)
    return advantages


rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0, 1.0]])
print(compute_group_advantages(rewards))     # tensor([[ 1., -1.,  1., -1.], [-1., -1.,  1.,  1.]])
```

用 `dim=1`，因为 Rewards 是 `[B, G]`：每个 Prompt 的 Group 单独计算 Mean 和 Std，不把不同 Prompt 混在一起；A 的 Response 只和 A 的比较，B 同理。

## 9. PyTorch 实现：GRPO Loss

```python
def compute_grpo_loss(new_logps, old_logps, advantages, action_mask, clip_eps=0.2):
    """new_logps, old_logps: [B*G, T]; advantages: [B*G]; action_mask: [B*G, T]"""
    ratio = torch.exp(new_logps - old_logps)                        # [B*G, T]
    advantages = advantages.unsqueeze(-1)                           # [B*G, 1]
    loss1 = ratio * advantages                                      # 广播到 [B*G, T]
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    loss2 = clipped_ratio * advantages
    loss = -torch.minimum(loss1, loss2)                             # PPO 式 Clipped Objective
    loss = loss * action_mask                                       # Mask 无效 Token
    per_response_loss = loss.sum(dim=-1) / action_mask.sum(dim=-1).clamp_min(1)   # 每条 Response 内按 Token 平均
    return per_response_loss.mean()                                 # 再对 Response 平均
```

1. **Advantage 的广播**：`[32]` → `[32, 1]`，再 `[32, 1] × [32, 384]` → `[32, 384]`。
2. **Action Mask**：Response 长度不同（`391 EOS PAD PAD`、`381 EOS PAD PAD`），Padding 不能参与 Policy Loss。
3. **Loss Reduction**：先对每条 Response 的有效 Token 平均，再对 Response 平均。这是教学实现；论文和训练框架也会用其他 Token 归一化方式（对所有有效 Token 统一平均，或按 Group / 序列长度加权），不同的 Reduction 在数学上并不等价。

## 10. 完整的 GRPO 训练流程

```python
for prompt_batch in dataloader:
    with torch.no_grad():                                           # 1. Group Sampling
        response_ids = policy.generate(prompt_batch, num_return_sequences=G)
        response_ids = response_ids.view(-1, response_ids.size(-1))  # [B, G, T] -> [B*G, T]
        old_logps = get_action_logps(old_policy, prompt_batch, response_ids)
        ref_logps = get_action_logps(reference_model, prompt_batch, response_ids)
        rewards = reward_function(prompt_batch, response_ids)        # [B*G]
    rewards = rewards.view(B, G)                                    # 2. Group Advantage
    advantages = compute_group_advantages(rewards).reshape(-1)
    for _ in range(grpo_epochs):                                    # 3. GRPO Update
        new_logps = get_action_logps(policy, prompt_batch, response_ids)
        loss = compute_grpo_loss(new_logps, old_logps, advantages, action_mask)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
```

这是展示数据流的教学版本，不是完整的生产实现：实际代码要正确展开 Prompt、对齐 Response Token、处理 EOS 和 Padding、计算 Reference KL、管理 Rollout Policy 快照，并按具体算法版本设置 Importance Sampling 和 Loss Reduction。尤其要注意：`num_return_sequences=G` 之后，`prompt_batch` 必须按 Response 的顺序重复，才能和 Flatten 后的 Response 一一对应。

## 11. GPU / Intel XPU 执行：GRPO 的性能瓶颈

GRPO 与 SFT 最大的区别之一是 **Group Sampling**。`B = 8, G = 8, T_response = 2048` 时要生成 $8 \times 8 = 64$ 条 Response，每步最多 $64 \times 2048 = 131{,}072$ 个生成 Token（不含 Prompt），Rollout 可能占训练成本的很大一部分。每个 Prompt 都有 Prefill（处理 Prompt）、Decode（生成 Response）、KV Cache（保存历史 K / V）和 Sampling。Group 变大，有效 Batch $B \times G$（例如 64）直接影响 Decode Batch Size、KV Cache 显存、Attention Kernel 的并发度、Sampling 吞吐和 Scheduler 的 Batch 管理，这与 vLLM 的 Continuous Batching 直接相关。

| 组件 | 主要执行路径 |
|---|---|
| Policy Forward | DPAS GEMM + Attention |
| Reference Forward | DPAS GEMM + Attention |
| Reward Model | Transformer Forward |
| Group Mean / Std | Reduction |
| Advantage Broadcast | 内存 / 逐元素 |
| Probability Ratio | Exp / 逐元素 |
| Clipping | Min / Max |
| Loss Reduction | Subgroup / Workgroup Reduction |

在 Intel Xe 上：DPAS 主要用于 Transformer GEMM；GRF 决定 GEMM Tile 和中间结果的 Register Pressure；SLM 可以辅助 Workgroup 内的 Reduction 或数据共享；Subgroup 适合 Group 内或 Token 维度的局部 Reduction；Global Memory 保存 Rollout Token、Log Probability、Reward、Advantage 和 KV Cache。Group Advantage 的 Mean / Std 沿 Group 维度计算，不是沿 Token 维度：`B = 8, G = 8, T = 2048` 时 Rewards 是 `[8, 8]`，每个 Prompt 只需对 8 个数做 Reduction，与 Transformer Forward 相比可以忽略。真正的性能压力来自 Group Sampling、Policy 和 Reference Forward、KV Cache 和权重读取。所以不要只优化 GRPO Loss Kernel，而要关注整个 Rollout-to-Training 流程（Policy Rollout、KV Cache 管理、Reward 评估、Reference Log Probability、Advantage、Policy 训练）：例如数学题用 Rule-based Verifier 可以省掉一整个 Transformer Forward，但复杂的质量评价可能仍需要 Reward Model。GRPO 的性能优化要同时考虑推理引擎和训练引擎。

## 12. GRPO 的几个重要局限

1. **Group Sampling 成本**：每个 Prompt 生成 16 条 Response，Rollout 计算量会明显增加；Group 越大比较信号越丰富，但 GPU / XPU 的 Decode 成本也越高。
2. **Reward 全部相同**：同一个 Prompt 的所有 Response 都对（或都错），$r_1 = \cdots = r_G$，Group Advantage 基本为零，这组样本无法提供有效的相对信号。
3. **Reward Hacking**：Verifier 或 Reward Model 有漏洞时，Policy 可能学到投机行为，而不是提高真正的推理能力。
4. **Credit Assignment**：整个 Response 只有一个 Reward，模型不一定知道哪一步推理出了问题；对长 CoT 这是很重要的限制。

## 13. DPO vs PPO vs GRPO

| 维度 | DPO | PPO | GRPO |
|---|---|---|---|
| 输入数据 | Preference Pair | Prompt | Prompt |
| 在线 Group Sampling | 不需要 | 通常不需要 Group | 需要 |
| Reward Model | 不需要独立 RM | 经典 RLHF 通常需要 | 可选，可以用 Verifier |
| Critic | 不需要 | 经典实现需要 | 不需要独立 Critic |
| Advantage | 不需要 | GAE | Group Relative |
| Importance Sampling | 没有 PPO 式 Ratio | 使用 | 通常使用 |
| Clipping | 没有 PPO Clipping | 使用 | 经典形式使用 |
| KL Reference | 通常使用 | 通常使用 | 通常可以使用 |

DPO：比较两个回答，直接学习人类偏好；PPO：用 Critic 估计 Advantage 来优化 Policy；GRPO：用多个回答的相对 Reward 估计 Advantage，省掉独立的 Critic。

## 14. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | GRPO 相比 PPO 最重要的架构变化？ | 用 Group Reward 计算 Advantage，不需要独立 Critic |
| 2 | Rewards 为 `[B, G]` 时，Group Mean 沿哪个维度计算？ | `dim=1`：每个 Prompt 单独计算 Mean 和 Std |
| 3 | 为什么要把 Group Advantage 广播到 Token 维度？ | Reward 通常是 Sequence 级的，Policy Loss 是 Token 级的 |
| 4 | 同一 Group 的 Reward 全部相同会怎样？ | Group 标准差为 0，没有有效的相对训练信号 |
| 5 | 不需要 Critic，是否意味着也不需要 Reference Model？ | 不是：Reference 仍可用于 KL Regularization |

## 15. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

设置：Policy 和 Reference = Part 3 的 SFT 模型，没有 Critic；Prompt、划分和 Reward Model 都来自 Phase 02（≤ 128 个 Token 的中文第一轮；RM-A 给 Reward，RM-B 做裁判）。每组：500 轮 × **8 条 Response**（每轮 Rollout 预算与 Phase 02 的 PPO 相同），用 `sample_group` 以 T 1 采样、最多生成 64 个 Token，2 个 Epoch，lr 1e-5，ε 0.2，除特别说明外在 Loss 中加 β 0.04 的 k3 KL（DeepSeekMath 的取值），Reduction 用课程的按 Response 平均。两种 Reward：**Rule-based Verifier**（回答在 32 个 Token 内以 `<|im_end|>` 结束为 1，否则为 0）和 **RM-A**。留出评估：40 个 Prompt 各采样 4 条。

| 训练配置 | 任务 Reward，开始 → 结束 | 裁判 RM-B | 长度 | EOS | 全相同的 Group，前 50 → 后 50 轮 | KL / 序列 | SFT val | 用时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Verifier，G 4 × 2 个 Prompt | 12.5% → 88.1% | 0.238 → 0.109 | 24 | 99% | 45% → 61% | 5.21 | 2.044 | 2.5 分钟 |
| Verifier，**G 8** × 1 个 Prompt | 12.5% → **92.5%** | 0.238 → 0.098 | 21 | 99% | 24% → 42% | 5.36 | 2.065 | 2.0 分钟 |
| Verifier，**G 2** × 4 个 Prompt | 12.5% → 80.0% | 0.238 → 0.106 | 25 | 98% | 64% → **79%** | 5.03 | 2.034 | 3.4 分钟 |
| Verifier，G 4，**不除 Std**（A = r − mean） | 12.5% → 82.5% | 0.238 → 0.103 | 25 | 95% | 41% → 48% | 4.58 | 2.034 | 2.7 分钟 |
| RM-A，G 4 × 2，β 0.04 | 0.185 → 0.349 | 0.238 → 0.412 | 64 | **1%** | 0% → 0% | **20.89** | 2.081 | 4.2 分钟 |
| RM-A，G 4 × 2，β 0 | 0.185 → 0.385 | 0.238 → 0.438 | 64 | 0% | 0% → 0% | **116.72** | 2.918 | 4.2 分钟 |

（Phase 02 的 PPO 用同样的 RM-A、每轮 8 条 Response、Reward 中 β 0.1：RM-A 0.149 → 0.220，每条序列 KL 0.92，SFT val 1.981。）

![part6 exp03 grpo](../figures/part6_exp03_grpo.png)

| 章节 | 实测 |
|---|---|
| §1 | 没有 Critic：比 Phase 02 的 PPO 少 544 万个可训练参数、83 MiB fp32 训练状态，以及每个 8 × 214 Rollout 327 MiB 的保存 Activation |
| §3 | 课程的测试：`[[1, 0, 1, 0], [0, 0, 1, 1]]` → `[[1, −1, 1, −1], [−1, −1, 1, 1]]`；`[1, 1, 1, 1]` → 全 0。Prompt A `[0.9, 1.0, 0.95, 0.85]`：r − mean 为 `[−0.025, 0.075, 0.025, −0.075]`，除以 Std 后为 `[−0.45, 1.34, 0.45, −1.34]`（和 Prompt B 的 ±1 一样大）。不按 `dim=1`、而是把 8 个 Reward 放在一起归一化时，简单的 Prompt A 的每个回答都得到正 Advantage `[0.45, 0.69, 0.57, 0.33]` |
| §4 | Advantage `[4]` → `[4, 1]` → 与 Mask 广播为 `[4, 6]`，Padding 处为 0 |
| §5 | 用 Token 平均的 `compute_grpo_loss` 与 Phase 02 的 `compute_ppo_policy_loss`（Advantage 广播后）相同（都是 −0.377618） |
| §6 | 50 类的玩具分布（KL 1.0275，200,000 个样本）上，−log r 的均值为 1.0257，但 17% 的样本为负；r − log r − 1 的均值为 1.0200，从不为负。Policy 接近 Reference 时（KL 0.0057）它的标准差为 0.0049，−log r 为 0.106：噪声小 22 倍 |
| §7 | 真实的 Group Sampling，B 8 × G 4，最多 384 个 Token：Prompt `[8, 122]`，Response `[8, 4, 326]` → `[32, 326]`，Input `[32, 371]`，Logits `[32, 371, 6400]`，old_logps `[32, 326]`，Rewards `[8, 4]`，Mean / Std `[8, 1]`，Advantages `[8, 4]` → `[32, 326]`；3.3 秒生成 3,251 个 Token。**顺序陷阱**：Reward 只依赖 Prompt 时所有 Advantage 都应为 0；按 `repeat_interleave` 顺序最大 |A| = 0.0，按 `prompt_batch.repeat(G)` 顺序最大 |A| = 1.34 |
| §8/9 | Advantage 相同时，4 个 Token 和 40 个 Token 的 Response 中每个 Token 的梯度权重：课程的按 Response 平均为 0.125 vs 0.0125（短的高 **10 倍**）；对所有 Token 平均或用常数归一化时为 1 倍 |
| 无信号的 Group | SFT 模型通过 Verifier 的比例为 12.5%，p^G + (1 − p)^G 预测 G 2 / 4 / 8 时全相同的 Group 占 78% / 59% / 34%；训练结束时，按各组自己的 Rollout 通过率（0.855 / 0.877 / 0.905）预测为 75% / 59% / 45%，实测为 79% / 61% / 42% |
| §11 | 每一轮（G 4 × 2，≤ 64 个 Token）：Rollout 147 ms（54%），打分 26 ms（10%），更新 98 ms（36%）。同一个 Prompt 的 8 条 Response：逐条生成 733 ms，作为共享 Prefill 的一个 Group 生成 179 ms（**4.1 倍**）。B 8、G 8、T_response 2,048 时每步生成 131,072 个 Token，即使是这个 4 层模型，bf16 KV Cache 也有 136 MiB |

发现：
- **GRPO 不用 Critic 也能很快学会可验证的 Reward**：Verifier 通过率在 100 轮内从 12.5% 升到 88–93%；Policy 学会用约 20 个 Token 回答并停止。
- **Group 越大，每条 Response 提供的信号越多**：每轮同样 8 条 Response，G 8 达到 92.5%，G 4 88.1%，G 2 80.0%。二值 Reward 下，没有信号的 Group 比例与 p^G + (1 − p)^G 很接近：Policy 越好，全部答对的 Group 越多（G 2 时 79%），有效 Batch 随之变小。
- **除以 Std 会放大很小的 Reward 差异**：在 Verifier 任务上它略快一些（88.1% vs 不除 Std 的 82.5%），但用 RM-A 时它把组内极小的分数差异变成 ±1 的 Advantage。β 0.04 的 GRPO 用 RM-A 时漂移到每条序列 KL 21，回答总是达到 64 个 Token 上限（EOS 1%），SFT val 升到 2.081；而 Phase 02 的 PPO 用同样的 Reward 时 KL 只有 0.92：学习到的 Reward Model 对长度的偏好被利用得更狠。去掉 KL（β 0）时文本像 Phase 02 一样退化（KL 117，SFT val 2.918），裁判 RM-B 也再次给出更高的分。
- **Verifier 不是质量裁判**：Verifier 的几组让 RM-B 的分数下降（0.238 → 0.10）：它奖励的短回答并不是偏好数据喜欢的。Reward 检查什么，就得到什么。
- **这个 KL 估计非负，并且在接近 Reference 时方差很小**，这也是 GRPO 把它放进 Loss、而不是放进 Reward 的原因。
- **两个实现陷阱**：`num_return_sequences` 之后的 Response 顺序（Group 里混入其他 Prompt，本应为 0 的 |A| 会到 1.34），以及按 Response 平均会让短回答的 Token 权重高 10 倍。
- **成本转移到了 Group Sampling**：Rollout 仍是每轮最大的部分；共享 Prompt 的 Prefill、把 G 条 Response 作为一个 Batch 解码，在 CPU 上快 4.1 倍，这正是 GPU / XPU 上 Continuous Batching 利用的效果。

## 下一步：[Part 6 / Phase 04 — CISPO](part6_phase04_cispo.md)

课程的下一阶段：CISPO（MiniMax-M1）在 Stop-Gradient 下直接 Clip Importance Sampling Weight，而不是用 PPO / GRPO 的 `min()`；为什么 Clipped Surrogate 会阻断长推理中 Reflection Token 等低概率 Token 的梯度，以及两种 Loss 的梯度有何不同。
