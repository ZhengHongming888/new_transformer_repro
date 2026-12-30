[English](../english/part6_phase02_ppo.md) | **中文**

# Part 6 / Phase 02 — PPO：Proximal Policy Optimization

> 对应实验：[`part6_exp02_ppo.py`](../../experiments/part6_phase2_ppo/part6_exp02_ppo.py)，运行结果：[`part6_exp02_ppo.log`](../../result_logs/part6_exp02_ppo.log)。
> 共享代码：[`minigpt/ppo.py`](../../minigpt/ppo.py)（课程的 `compute_gae`、`compute_ppo_policy_loss`、`compute_value_loss`，以及采样、逐 Token 的 Action Log Probability、`ValueModel` 和 Reward Shaping）。对应课程的 **Part 6 Phase 3**。Actor、Reference，以及 Critic 和 Reward Model 的 Backbone 都从 Part 3 的 SFT 模型开始；Prompt 和偏好对来自 MiniMind 的 `dpo.jsonl`，与 [Phase 01](part6_phase01_preference_dpo.md) 相同。

PPO 是经典 RLHF 训练流程中的核心算法之一。与 DPO 对比：

- **DPO**：给模型一组 Chosen / Rejected Response，直接通过 Preference Loss 更新 Policy。
- **PPO**：让 Policy 自己生成回答，用 Reward Model 评价回答质量，用 Advantage 判断哪些行为值得强化，最后通过 PPO 更新 Policy。

**PPO 的核心思想：让模型学习产生高 Reward 的回答，但每次更新不能让新 Policy 偏离旧 Policy 太远。**关键不是简单地最大化 Reward，而是控制每次 Policy Update 的幅度，避免训练不稳定。

## 1. PPO 在 LLM 中的整体架构

```text
prompt dataset (e.g. "Explain why the sky is blue.")
  → policy / actor (trainable): generates the response
  → reward model (frozen): r(x, y) for the whole answer  |  value model / critic (trainable): V(s)
  → advantage estimation A_t = R_t − V(s_t)
  → PPO optimisation: policy loss + value loss + KL penalty
```

| 模型 | 作用 | 是否更新 |
|---|---|---|
| Policy / Actor | 生成回答 | 是 |
| Reference Policy | 约束 Policy 偏移 | 否 |
| Reward Model | 给回答打分 | 否 |
| Value / Critic | 估计未来 Reward | 是 |

Reference Policy 和 Reward Model 是完全不同的东西：前者提供概率分布基准，后者提供质量评分。Actor 和 Critic 可以共享 Transformer Backbone、只用不同的 Head，也可以是两个独立模型；这是工程选择，不是 PPO 数学定义的限制。

## 2. 把 LLM 看成一个强化学习 Agent

SFT 中是 Prompt → Transformer → Next Token。RL 中把每次生成 Token 看作一次 Action。Prompt `What is 17 × 23?`、生成 `17 × 23 = 391.` 时：

| RL 概念 | LLM 中的对应 |
|---|---|
| State $s_t$ | Prompt + 已生成的 Token |
| Action $a_t$ | 当前生成的 Token |
| Policy $\pi_\theta$ | Transformer 的 Next Token 分布 |
| Reward $r_t$ | 当前动作或最终回答获得的奖励 |
| Episode | 一次完整的 Response 生成 |
| Trajectory | 整个 Token 生成序列 |

$s_0$ = Prompt，$a_0$ = `17`，$s_1$ = Prompt + `17`，$a_1$ = `×`，$s_2$ = Prompt + `17 ×`，……一直到 EOS。LLM 的 RL 不是对整个句子做一次动作，而是把自回归生成看作一系列连续动作：

$$\boxed{\pi_\theta(a_t \mid s_t) = P_\theta(y_t \mid x, y_{<t})}$$

$s_t$ 就是当前生成位置能看到的上下文。

## 3. Reward Model：如何判断回答好不好

经典 RLHF 中 Reward Model 用人类偏好数据训练（`17 × 23 = 391.` 优于 `17 × 23 = 381.`），学习 $r_\phi(x, y_w) > r_\phi(x, y_l)$；输入 Prompt 和完整 Response，输出标量 $r_\phi(x, y) \in \mathbb{R}$（例如 +2.4 vs −1.3，仅为示例）。它不一定知道答案是否客观正确，只是按训练数据定义的偏好标准打分。这就会产生 **Reward Hacking**：Policy 一旦发现某种能骗过 Reward Model 的模式，就能拿到高 Reward，却没有真正提高回答质量。所以 PPO 训练不能只看 Reward，还需要 KL 约束、真实任务评测和其他验证机制。

## 4. Reward Shaping：为什么还需要 Reference Model

只优化 $\max_\theta \mathbb{E}[r_\phi(x, y)]$，Policy 可能逐渐偏离原来的 SFT 模型，所以经典 RLHF 在 Reward 中加入 KL Penalty。常见的逐 Token 采样估计是

$$k_t = \log\pi_{\text{old}}(a_t \mid s_t) - \log\pi_{\text{ref}}(a_t \mid s_t)$$

$\pi_{\text{old}}$ 是本轮 Rollout 使用的 Policy，$\pi_{\text{ref}}$ 是冻结的 Reference：Old Policy 和 Reference Policy 不是同一个模型。PPO 用 $r_t^{KL} = -\beta k_t$ 作为每个 Token 的 Reward Penalty，再把 Reward Model 的最终评分加到序列末尾。`17 × 23 = 391.` 的 Token 级 Penalty 为 `[-0.02, -0.03, -0.01, -0.04, -0.02]`、最终 Reward +2.4 时：Token Reward 为 `[-0.02, -0.03, -0.01, -0.04, 2.38]`（仅为示例，实际实现还要考虑 EOS、Padding、截断和 Reward 的分配方式）。最终优化目标为

$$\boxed{R_{\text{total}} = R_{\text{RM}} - \beta\,KL(\pi_{\text{old}} \| \pi_{\text{ref}})}$$

更严格地说，理论目标是对整个生成分布的 KL 约束；PPO 实现常用逐 Token 的采样 Log-ratio 作为估计。这样做是为了不让模型只学会迎合 Reward Model，而是在保持 SFT 能力的前提下改善回答质量。

## 5. Value Model：为什么 PPO 还需要 Critic

DPO 直接比较 Chosen 和 Rejected 的概率。PPO 要判断当前生成的 Token 比模型原本的预期好还是差，这就需要 Value Model：

$$\boxed{V_\psi(s_t) = \mathbb{E}[G_t \mid s_t]}$$

$G_t$ 是从当前状态开始未来能获得的累计 Reward。在 `17 × 23 = 391` 之后 Critic 预测 $V(s_t) = 1.8$（继续生成预计最终能得到约 1.8），Reward Model 实际给出 2.4，则 $A_t = G_t - V(s_t) = 2.4 - 1.8 = 0.6$：比预期好。$A_t > 0$：值得强化；$A_t < 0$：应该抑制；$A_t \approx 0$：接近预期。理论定义是 $A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t)$：某个 Action 比当前 State 的平均预期好多少。

## 6. GAE：Generalized Advantage Estimation

LLM 的 Response 有几十到几千个 Token，只在最后一个 Token 算 Advantage、再把同一个值赋给所有 Token，训练信号会很粗糙。定义 TD Error

$$\boxed{\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)},\qquad \boxed{A_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}}$$

（$r_t$ 是当前 Token 的 Reward，$\gamma$ 是折扣因子。）$\lambda = 0$ 只用当前一步的 TD Error（方差低，但 Bias 可能更大）；$\lambda = 1$ 在合适的终止和 Bootstrap 条件下接近 Monte Carlo Return 减 Value（方差更大）；中间值在 Bias 和 Variance 之间折中。

例子：三个 Token `17`、`×`、`391`，$r = [0, 0, 2]$，$V = [0.5, 0.8, 1.0, 0]$（最后的 0 是终止状态的 Value），$\gamma = \lambda = 1$：$\delta_0 = 0 + 0.8 - 0.5 = 0.3$，$\delta_1 = 0 + 1.0 - 0.8 = 0.2$，$\delta_2 = 2 + 0 - 1.0 = 1.0$，所以 $A_2 = 1.0$，$A_1 = 1.2$，$A_0 = 1.5$。

| Token | Reward | Value | TD Error | Advantage |
|---|---:|---:|---:|---:|
| 17 | 0 | 0.5 | 0.3 | 1.5 |
| × | 0 | 0.8 | 0.2 | 1.2 |
| 391 | 2 | 1.0 | 1.0 | 1.0 |

即使 Reward 只在最后出现，GAE 也能把信号传播到前面的 Token。真实训练还要处理 Padding Mask、EOS、截断、不同长度的 Response 和 Value Bootstrap。

## 7. PPO 的核心：Importance Sampling + Clipping

Rollout 用旧 Policy $\pi_{\theta_{old}}$ 生成数据，训练时更新的却是已经不同的 $\pi_\theta$。用 Importance Sampling 修正，定义 Ratio

$$\boxed{\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}} = \exp\left(\log\pi_\theta(a_t \mid s_t) - \log\pi_{\theta_{old}}(a_t \mid s_t)\right)$$

$\rho = 1$：新旧 Policy 概率相同；$\rho = 1.2$：新 Policy 概率是旧的 1.2 倍；$\rho = 0.8$：0.8 倍。$A_t = 0.6$ 时我们想提高这个 Token 的概率；$\rho_t = 1.2$ 时它已经提高了，继续无限制地提高可能让 Policy 变化过大。于是有 **Clipped Surrogate Objective**

$$\boxed{L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t A_t, \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)A_t\right)\right]}$$

这是要最大化的目标；代码中最小化 $L_{\text{policy}} = -L^{CLIP}$。$\epsilon = 0.2$ 时 Ratio 被裁到 $[0.8, 1.2]$：

| 情况 | A | ρ | ρA | clip(ρ)A | min | |
|---|---:|---:|---:|---:|---:|---|
| A：正 Advantage，概率提高 | 0.6 | 1.5 | 0.9 | 0.72 | 0.72 | 限制过大的概率提升 |
| B：正 Advantage，概率降低 | 0.6 | 0.9 | 0.54 | 0.54 | 0.54 | 不触发 Clipping，保留纠正方向的梯度 |
| C：负 Advantage，概率提高 | −0.6 | 1.5 | −0.9 | −0.72 | −0.9 | 不奖励不该提高的概率 |

`min` 会根据 Advantage 的正负选择更保守的目标。Clipping 不是把所有 Ratio 强行限制在 `[0.8, 1.2]`，而是限制 Surrogate Objective 对过大 Policy Update 的收益。**Clipping 不保证更新后的实际 Ratio 一定在这个范围内**，它是一种目标函数设计，不是严格的 Trust Region 约束。

## 8. Tensor Shape：PPO 在 MiniGPT 中的样子

`B = 8, T_prompt = 128, T_response = 384, T_total = 512, V = 6400, d_model = 256, n_layers = 4, n_heads = 8`：

- **Rollout**：`prompt_ids [8, 128]` → Policy 生成 `response_ids [8, 384]` → `input_ids [8, 512]`、`logits [8, 512, 6400]`；只需要实际采样的 Action 的 Log Probability，`old_logps [8, 384]`；Value Model 输出 `values [8, 384]`；Reward Model 对每条完整 Response 打分，`sequence_rewards [8]`；KL Penalty 是逐 Token 的，`kl [8, 384]`；Reward Shaping 得到 `token_rewards [8, 384]`；GAE 得到 `advantages [8, 384]` 和 `returns [8, 384]`。
- **Update**：当前 Policy 对同样的 Rollout Token 重新 Forward 得到 `new_logps [8, 384]`，`ratio = exp(new_logps − old_logps)` 为 `[8, 384]`，PPO Loss 对所有有效 Token 计算，再做 Masked Reduction 得到标量。

一个很容易犯的错误：`logits` 是 `[B, T, V]`，但 PPO 的 `ratio` 是 `[B, T_response]`，因为只比较模型对实际采样 Action 的概率，不需要对整个词表算 Importance Sampling Ratio。

## 9. PyTorch 实现：PPO Loss

```python
def compute_ppo_policy_loss(new_logps, old_logps, advantages, action_mask, clip_eps=0.2):
    ratio = torch.exp(new_logps - old_logps)                          # Importance Sampling Ratio
    loss1 = ratio * advantages                                        # 原始目标
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    loss2 = clipped_ratio * advantages                                # Clipped 目标
    loss = -torch.minimum(loss1, loss2)                               # 最大化目标 -> 最小化其负数
    loss = loss * action_mask                                         # 忽略 Padding / 无效 Token
    return loss.sum() / action_mask.sum().clamp_min(1)
```

`ratio = torch.exp(new_logps - old_logps)` 计算新旧 Policy 的概率比，`torch.minimum(loss1, loss2)` 实现 PPO Clipping。Critic 也要训练：$\boxed{L_V = \mathbb{E}_t[(V_\psi(s_t) - R_t)^2]}$（$R_t$ 是 GAE 得到的 Return Target）：

```python
def compute_value_loss(values, returns, action_mask):
    loss = (values - returns) ** 2
    loss = loss * action_mask
    return loss.sum() / action_mask.sum().clamp_min(1)
```

实际 PPO 还常用 Value Clipping。Entropy Bonus $H(\pi) = -\sum_a\pi(a \mid s)\log\pi(a \mid s)$ 可以防止 Policy 过早变得过于确定：

$$\boxed{L_{\text{total}} = L_{\text{policy}} + c_vL_{\text{value}} - c_hH(\pi)}$$

Reference KL 可以放进 Reward Shaping，也可以用其他方式控制；已经完整计入 Reward 时不要再重复惩罚。

## 10. PPO 训练循环

```python
for prompt_batch in dataloader:
    with torch.no_grad():                                            # 1. 用 Old Policy 做 Rollout
        response_ids = old_policy.generate(prompt_batch)
        old_logps = get_action_logps(old_policy, prompt_batch, response_ids)
        ref_logps = get_action_logps(reference_model, prompt_batch, response_ids)
        values = value_model(prompt_batch, response_ids)
        rewards = reward_model(prompt_batch, response_ids)
    kl = old_logps - ref_logps                                       # 2. Reward Shaping
    token_rewards = build_token_rewards(rewards, kl, beta=0.1)
    advantages, returns = compute_gae(token_rewards, values)         # 3. Advantage Estimation
    for _ in range(ppo_epochs):                                      # 4. PPO Update
        new_logps = get_action_logps(policy, prompt_batch, response_ids)
        new_values = value_model(prompt_batch, response_ids)
        policy_loss = compute_ppo_policy_loss(new_logps, old_logps, advantages, action_mask)
        value_loss = compute_value_loss(new_values, returns, action_mask)
        loss = policy_loss + 0.5 * value_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
```

这是帮助理解的简化版，不是生产级 PPO Trainer：实际还要处理 Rollout Buffer 和模型版本、EOS / Padding / 截断、GAE 的 Terminal Mask、Value Model 的训练、Mini-batch Shuffle、多轮 PPO Epoch、KL Controller、Policy 和 Critic 的 Optimizer，以及分布式 Rollout 与训练。`old_policy` 必须是生成这批数据时的 Policy 快照，`policy` 是正在更新的 Policy；每轮新的 Rollout 开始时要同步 Old Policy。

## 11. GPU / Intel XPU 执行：PPO 为什么比 DPO 更复杂

| 阶段 | 计算 | 是否需要 Backward |
|---|---|---|
| Policy Rollout | Transformer Forward + Sampling | 否 |
| Reference Forward | Transformer Forward | 否 |
| Reward Model | Transformer Forward | 否 |
| Value Model（Rollout 上） | Transformer Forward | 否 |
| GAE | 向量运算 + Reduction | 否 |
| Policy Update | Transformer Forward + Backward | 是 |
| Value Update | Transformer Forward + Backward | 是 |

PPO 显存压力更大，因为它不只是一个 Policy 模型：Policy、Old Policy（常通过参数快照或权重同步管理）、Reference、Reward、Value 都可能是独立的 Transformer。工程上可以：让 Policy 和 Value Model 共享部分 Backbone；把 Reward 和 Reference Model 放到其他设备；Rollout 和训练用不同设备；Offload 不参与当前计算的模型；Activation Checkpointing；BF16 / FP16；Rollout 和训练用不同的 Batch Size。

在 Intel Xe 上，大部分计算仍是 Transformer 的 GEMM 和 Attention（QKV Projection、FFN 用 DPAS；QKᵀ、Softmax、PV），外加小的 Value Head GEMM、标量 Reward Head、GAE 的向量 Reduction、Ratio 的逐元素 Exp 和 Clipping 的 Min / Max。DPAS 是主要计算路径，因为 Policy、Reference、Reward、Value 都可能运行 Transformer；GRF 在大 Batch、长序列下限制 Tile 大小，带来 Register Pressure；SLM 和 Subgroup 适合 GAE、Advantage 归一化、Entropy 和 Loss 的 Reduction（用哪种取决于数据布局和 Workgroup 大小）；**Rollout 不等于训练**：Forward + Sampling 与 Forward + Backward + Optimizer 的 Kernel Profile、Batching 和显存压力都不一样。所以 PPO 的性能不只看 GEMM 吞吐，还要看 Rollout 延迟、采样、模型同步和跨设备的数据传输。

## 12. DPO vs PPO

| 维度 | DPO | PPO |
|---|---|---|
| 训练数据 | Chosen / Rejected | Prompt + Rollout |
| Policy Rollout | 通常不需要在线 Rollout | 需要 |
| Reward Model | 不需要独立 RM | 经典 RLHF 通常需要 |
| Reference Model | 通常需要 | 通常需要 |
| Value Model | 不需要 | 通常需要 |
| Advantage | 不需要 | 需要 |
| Importance Sampling | 没有 PPO 式 Ratio | 需要 |
| Clipping | 没有 PPO Clipping | PPO Clipping |
| 训练复杂度 | 相对简单 | 更复杂 |

PPO 理论上不一定需要独立的 Reward Model，但经典 RLHF-PPO 流程通常使用；Value Model 也可以与 Policy 共享 Backbone。

## 13. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | PPO 中 Actor 的主要任务？ | 生成 Token，并优化 Token 的生成概率 |
| 2 | Reference Policy 和 Old Policy 的区别？ | Reference 是固定基准；Old Policy 是生成当前 Rollout 的策略快照 |
| 3 | Advantage A = Q − V 的含义？ | 某个 Action 比当前 State 的平均预期好多少 |
| 4 | GAE 的 λ 主要控制什么？ | TD Error 向未来累计的程度：Bias-Variance 权衡 |
| 5 | PPO Clipping 的真正目的？ | 限制 Surrogate Objective 对过大 Policy Update 的激励（并不限定 Ratio） |

## 14. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

设置：Actor = Part 3 的 SFT 模型；Reference = 冻结的副本；Critic = 另一个 SFT Backbone + 逐 Token 的 Value Head（独立模型，lr 1e-5）；**两个 Reward Model**（Bradley-Terry，SFT Backbone + 标量 Head，各 1,000 步 × 8 对），分别用 `dpo.jsonl` 训练集互不重叠的两半训练：**RM-A** 作为 PPO 的 Reward，**RM-B** 作为 PPO 从未见过的裁判。Prompt：同一划分中 ≤ 128 个 Token 的中文第一轮（训练 5,731 条，留出 40 条）。每组 PPO：300 轮 × 8 个 Prompt，T 1 采样、最多生成 64 个 Token，γ 1，λ 0.95，Advantage 按 Batch 白化，整个 Batch 做 2 个 PPO Epoch，Actor lr 1e-5，ε 0.2。留出指标：40 个 Prompt，固定种子采样。

| 训练配置 | 自身 Reward，开始 → 结束 | 裁判 RM-B，开始 → 结束 | 长度 | EOS / 40 | KL / 序列 | 最大 Ratio | SFT val | 用时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 可验证的长度 Reward（目标 24 个 Token + EOS），β 0.05 | −0.152 → **+0.771** | +0.206 → +0.104 | 25 | **40** | 4.61 | 1.78 | 2.068 | 3.0 分钟 |
| RM-A Reward，β 0.1（课程） | +0.149 → +0.220 | +0.206 → +0.280 | 58 | 10 | 0.92 | 1.82 | 1.981 | 5.7 分钟 |
| RM-A Reward，**β 0（无 KL）** | +0.149 → +0.389 | +0.206 → **+0.437** | 64 | **0** | **88.58** | 1.82 | 2.254 | 6.1 分钟 |
| RM-A，β 0.1，**不做 Clipping**，4 个 Epoch | +0.149 → +0.208 | +0.206 → +0.263 | 57 | 9 | 2.57 | **7.05** | 2.003 | 6.9 分钟 |
| RM-A，β 0.1，**不用 Critic**（A = 白化后的 Reward-to-go） | +0.149 → +0.186 | +0.206 → +0.244 | 54 | 14 | 0.95 | 1.82 | 1.983 | 4.8 分钟 |

（SFT 模型的 SFT val 为 1.973。）

![part6 exp02 ppo](../figures/part6_exp02_ppo.png)

| 章节 | 实测 |
|---|---|
| §1 | 四个 544 万参数的 Transformer（+ 257 个参数的 Head）：Actor 和 Critic 可训练，Reference 和 Reward Model 冻结；Old Policy 是 Rollout 时的 Log Probability 快照，不是第五个模型 |
| §2 | 在 [Prompt, Response] 上一次 Forward 得到的 $\pi(a_t \mid s_t)$ 与逐步 Decode 的分布一致（6e-06） |
| §3 | RM-A 和 RM-B 的留出准确率都是 63.9%；82.5% 的留出 Pair 两者排序相同，分数相关系数 +0.87 |
| §4 | 课程的 Shaping 例子可以复现：`[-0.02, -0.03, -0.01, -0.04, 2.38]` |
| §6 | 课程例子的 GAE：λ 1 → A `[1.5, 1.2, 1.0]`，Return `[2, 2, 2]`；λ 0 → A = δ = `[0.3, 0.2, 1.0]`；λ 0.95 → `[1.392, 1.15, 1.0]`；带 Padding 的批量实现与直接求和 $\sum(\gamma\lambda)^l\delta_{t+l}$ 一致（4.8e-07） |
| §7 | 课程的几种情况：A（A > 0，ρ 1.5）目标 0.72，**梯度为 0**；B（A > 0，ρ 0.9）0.54，有梯度；C（A < 0，ρ 1.5）−0.90，有梯度；D（A < 0，ρ 0.5）−0.48，梯度为 0。Clipping 只是去掉了继续往同一方向走的激励 |
| §8 | 一次真实的 Rollout（8 个 Prompt，最多采样 384 个 Token）：Prompt `[8, 52]`，Response `[8, 109]`，Input `[8, 130]`（Prompt 和 Response 都比上限短），Logits `[8, 130, 6400]`，old_logps / values / kl / token_rewards / advantages / returns / ratio 都是 `[8, 109]`，序列 Reward `[8]` |
| §10 | 每一轮：Rollout 753 ms（71%），打分（Old / Ref / Value / Reward 的 Forward + GAE）69 ms（6%），更新 240 ms（23%）。8 × 214 的 Rollout 上为 Backward 保存的 Activation：Actor 512 MiB，Critic 327 MiB，所有 no_grad 的模型 0。可训练状态：Actor 83 MiB + Critic 83 MiB |

发现：
- **实现能优化一个已知的 Reward**：用可验证的 Reward（在 24 个 Token 左右停止），150 轮内留出 Reward 从 −0.152 升到 +0.771，40 条回答全部以 EOS 结束；Critic 也在学习（Explained Variance 0.02 → 0.32）。
- **去掉 KL 就出现 Reward Hacking，而且裁判也被骗了**：β 0 时 RM-A 的 Reward 涨得最快，与 Reference 的 KL 达到每条序列 89 nats，文本退化成重复的字（`…色色色色色根…`），从不停止（EOS 0 / 40，总是到 64 个 Token 上限）。用不同数据训练的 RM-B 也给它更高的分（+0.437）：两个 Reward Model 共享 SFT Backbone、数据分布和对长回答的偏好，第二个 Reward Model 不是独立的检验。只有 KL 和 SFT Loss（2.254 vs 1.973）暴露了问题。
- **β 0.1 让 Policy 保持可用**：每条序列 KL 0.92，SFT Loss 几乎不变（1.981），两个 Reward Model 上都有小幅提升（RM-A 和 RM-B 都 +0.07）；回答变长（58 个 Token）、停止更少（10 / 40），因为两个 Reward Model 都偏好更长的回答。
- **Clipping 不限定 Ratio，但它有作用**：即使 ε 0.2，更新中的 Ratio 也会到 1.8（第一个 Epoch 是 On-policy 的，第二个已经变了）。不做 Clipping 且用 4 个 Epoch 时 Ratio 到 7.05，每条序列 KL 变成 2.8 倍（2.57），Reward 却没有提高。
- **这里 Critic 的帮助有限**：不用 Critic（Advantage = 白化后的 Reward-to-go）时 Reward 涨得少一些（RM-A +0.186 vs +0.220）；Critic 需要时间才变得有用（β 0.1 时 Explained Variance 0.13 → 0.55）。
- **时间主要花在 Rollout**：每轮 71% 的时间是逐 Token 采样，带 Backward 的更新只占 23%。在 GPU / XPU 上，批量生成（以及独立的推理引擎）在这里收益最大。
- 长度 Reward 那一组也说明了塑造 Policy 的代价：它达到了目标，但偏离了 SFT 模型（SFT val 2.068，KL 4.6）。

## 下一步：[Part 6 / Phase 03 — GRPO](part6_phase03_grpo.md)

课程的下一阶段：GRPO 去掉 Value / Critic Model，用同一个 Prompt 的一组 Response 的 Reward 来估计 Advantage：Group Sampling 的 Shape、组内相对 Advantage、Reward 归一化、GRPO 中的 KL 与 Importance Sampling，以及它的训练循环。
