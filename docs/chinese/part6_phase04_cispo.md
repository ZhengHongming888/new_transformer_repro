[English](../english/part6_phase04_cispo.md) | **中文**

# Part 6 / Phase 04 — CISPO：Clipped Importance Sampling Policy Optimization

> 对应实验：[`part6_exp04_cispo.py`](../../experiments/part6_phase4_cispo/part6_exp04_cispo.py)，运行结果：[`part6_exp04_cispo.log`](../../result_logs/part6_exp04_cispo.log)。
> 共享代码：[`minigpt/cispo.py`](../../minigpt/cispo.py)（课程的 `compute_cispo_loss`，以及 `zero_gradient_tokens`：标出 GRPO Clipped Surrogate 没有梯度的 Token）。对应课程的 **Part 6 Phase 5**。其余部分（Policy、Reference、Prompt、Verifier、Reward Model RM-A / RM-B、Group Sampling）与 [Phase 03（GRPO）](part6_phase03_grpo.md) 相同。

CISPO 是 MiniMax-M1 论文提出的一种 Policy Optimization 方法，与 GRPO / PPO 一样属于基于 Policy Gradient 的方法。核心问题：**GRPO 已经有 Clipping 了，为什么还需要 CISPO？**

## 1. 从 GRPO 的问题开始

GRPO：Prompt → 生成 G 条 Response → Reward / Verifier → 组内相对 Advantage → PPO 式 Clipped Policy Objective → 更新。它使用 Importance Sampling Ratio

$$r_t(\theta) = \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{old}}(y_t \mid s_t)}$$

$\pi_{\theta_{old}}$ 是生成 Response 时的旧 Policy，$\pi_\theta$ 是正在训练的 Policy；$r_t$ 衡量当前 Policy 对这个 Token 的概率相对旧 Policy 改变了多少。

| Token | 旧 Policy | 新 Policy | Ratio |
|---|---:|---:|---:|
| A | 0.20 | 0.22 | 1.1 |
| B | 0.10 | 0.15 | 1.5 |
| C | 0.20 | 0.05 | 0.25 |

Ratio 很大或很小，说明当前 Policy 和生成数据时的 Policy 已经有明显差异。GRPO 使用 PPO 式 Clipping：

$$J_{GRPO} = \min\left(r_t A_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)A_t\right)$$

$\epsilon = 0.2$、$A_t = 1$、$r_t = 1.5$ 时：$J_{GRPO} = \min(1.5, 1.2) = 1.2$。对这个正 Advantage 的 Token 选中了 Clipped 分支，梯度不再通过 Ratio 增长：Ratio 超出 Clipping 区间的 Token，在相应条件下可能不再从这个 Surrogate Objective 得到梯度信号。

**这在长 Chain-of-Thought 训练中可能成为问题。**例如模型生成：

```text
Let me think.
Wait, this assumption may be wrong.
Aha, I should reconsider.
Let me verify the calculation.
The final answer is 391.
```

其中 `Wait`、`Aha`、`reconsider` 等 Token 可能是模型反思和纠错的重要部分。MiniMax-M1 提出 CISPO 的动机之一，就是改变对这些 Token 的梯度处理方式。

## 2. CISPO 的核心思想：Clip Weight，而不是 Clip Gradient Path

CISPO 不是简单地改一下 GRPO 的 Clipping 区间，而是改变了优化目标。Ratio

$$r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})}$$

（$i$ 是第几条 Response，$t$ 是第几个 Token，$q$ 是 Prompt，$o_{i,<t}$ 是之前已经生成的 Token）先做 Clipping：

$$\hat r_{i,t} = \operatorname{clip}(r_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}),$$

例如 $\epsilon_{\text{low}} = \epsilon_{\text{high}} = 0.2$ 时为 $\operatorname{clip}(r, 0.8, 1.2)$；最关键的是 $\boxed{\operatorname{sg}(\hat r)}$，即 **Stop Gradient**（detach）：

$$\boxed{J_{CISPO} = \mathbb{E}\left[\operatorname{sg}(\hat r_{i,t})\,\hat A_{i,t}\,\log\pi_\theta(o_{i,t} \mid q, o_{i,<t})\right]}$$

1. `clipped_ratio.detach()`：Importance Sampling Weight 被截断并停止梯度。
2. `log πθ`：仍然保留梯度，可以继续更新 Policy。

**CISPO 限制了 Importance Sampling Weight 的大小，但不会因为 Weight 超出 Clipping 区间就切断 `log πθ` 的梯度路径。**

## 3. 数学推导：为什么 CISPO 和 GRPO 的梯度不同

**GRPO**，未被 Clipping 的分支：$J_{GRPO} = r_t A_t$，$r_t = \pi_\theta / \pi_{\text{old}}$，旧 Policy 不参与梯度，所以 $\nabla_\theta r_t = r_t\nabla_\theta\log\pi_\theta$，

$$\nabla_\theta J_{GRPO} = r_t A_t\nabla_\theta\log\pi_\theta$$

选中 Clipped 分支时，Ratio 被替换成常数边界，这个样本对 Surrogate Objective 的梯度可能变成 0。

**CISPO**：$J_{CISPO} = \operatorname{sg}(\hat r_t)A_t\log\pi_\theta$，所以

$$\boxed{\nabla_\theta J_{CISPO} = \operatorname{sg}(\hat r_t)\,A_t\,\nabla_\theta\log\pi_\theta}$$

即使 Ratio 超出 Clipping 区间，`log πθ` 仍然有梯度：这是 CISPO 和 GRPO 的本质差异。

## 4. 一个具体例子

$\epsilon = 0.2$，$A = 1$，当前 Token $r = 1.5$，所以 $\hat r = 1.2$：

| | 目标 | 梯度 |
|---|---|---|
| GRPO | $J = \min(1.5, 1.2) = 1.2$ | 这个样本对 Ratio 的梯度为 0 |
| CISPO | $J = 1.2\log\pi_\theta$ | $\nabla J = 1.2\,\nabla\log\pi_\theta$：仍然能更新 Policy |

GRPO 并不是所有被 Clipping 的 Token 都没有梯度：是否选择 Clipped 分支取决于 Advantage 的正负。上面是正 Advantage 且 Ratio 超过上界的情况。

## 5. Tensor Shape：CISPO 在 MiniGPT 中如何工作

沿用 GRPO 的配置 `B = 8, G = 4, T_prompt = 128, T_response = 384, V = 6400`，$N = B \times G = 32$：

| Tensor | Shape | 说明 |
|---|---|---|
| Prompt IDs | `[8, 128]` | 原始 Prompt |
| Response IDs | `[32, 384]` | 生成的 Response |
| Input IDs | `[32, 512]` | Prompt + Response |
| Logits | `[32, 512, 6400]` | Policy 输出 |
| New Logps | `[32, 384]` | 当前 Policy 的 Token Log-prob |
| Old Logps | `[32, 384]` | Rollout Policy 的 Token Log-prob |
| Ratio | `[32, 384]` | Importance Sampling Ratio |
| Clipped Ratio | `[32, 384]` | 截断后的 Weight |
| Advantage | `[32, 384]` | Token Advantage |
| Action Mask | `[32, 384]` | 有效的 Response Token |
| Loss | 标量 | 最终训练 Loss |

用 GRPO 的 Sequence 级 Advantage $A_i = (r_i - \mu_G)/(\sigma_G + \epsilon)$ 时，Advantage 原本是 `[32]`，扩展成 `[32, 1]`，再广播到 `[32, 384]`。

## 6. PyTorch 实现

```python
import torch

def compute_cispo_loss(new_logps, old_logps, advantages, action_mask, eps_low=0.2, eps_high=0.2):
    ratio = torch.exp(new_logps - old_logps)                          # [N, T]
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) # Clip Importance Sampling Weight
    weight = clipped_ratio.detach()                                   # 关键：Weight 不传梯度
    if advantages.dim() == 1:                                         # Advantage 可以是 [N] 或 [N, T]
        advantages = advantages.unsqueeze(-1)
    objective = weight * advantages * new_logps                       # CISPO 目标
    loss = -objective                                                 # 最大化 -> 最小化
    loss = loss * action_mask                                         # 忽略 Padding / 无效 Token
    return loss.sum() / action_mask.sum().clamp_min(1)                # Token 级平均
```

重点理解这三行：

```python
ratio = torch.exp(new_logps - old_logps)
weight = torch.clamp(ratio, 0.8, 1.2).detach()
objective = weight * advantages * new_logps
```

为什么必须有 `.detach()`：没有它，梯度还会经过 Clipped Ratio 这条路径，得到的就不是这里定义的 CISPO 梯度。这是简化的教学实现；论文和具体框架在 Token / Sequence Reduction、Advantage 定义、KL 项的位置上可能有不同设计，不能只凭这段代码就认为完全复现了 MiniMax-M1 的完整训练流程。

## 7. GPU / Intel XPU 执行：CISPO 的 Kernel 在做什么

CISPO 本身不是很重的计算，真正昂贵的仍是 Transformer Policy 的 Forward、Backward 和 Rollout：

```text
1. policy forward: Transformer GEMMs, attention, logits
2. token log-prob extraction: log-softmax + gather
3. CISPO weight: exp → clip → detach
4. policy gradient: weight × advantage × log-prob
5. backward + optimizer: update the policy parameters
```

| 硬件 | CISPO 中的工作 |
|---|---|
| DPAS | Transformer QKV、Attention、FFN 等矩阵运算 |
| GRF | GEMM Tile、Accumulator 和中间数据 |
| Subgroup | Log-Softmax、Reduction、逐元素协作 |
| SLM | 可能用于 Workgroup 内的 Reduction 或数据共享 |
| Global Memory | Logits、Logps、Advantages、Masks、KV Cache |

优化方向：（1）融合 `log_softmax + gather`，因为只需要目标 Token 的 Log-prob，不需要把完整的 Log-probability Tensor 写回 Global Memory；（2）Ratio、Clip、Detach、乘 Advantage、Mask 和 Reduction 都是逐元素 / Reduction 操作，可以融合成一个 Kernel，减少 Global Memory 读写和 Kernel Launch；（3）detach 的 Weight 不建反向路径，可以省掉一部分 Autograd 图和梯度计算，但不会消除 Policy Forward / Backward 的主要开销。某个 Intel XPU Kernel 是否真的做了这些融合需要看实际实现；这里讲的是可行的方向，不是断言已有 Kernel 这样实现。

## 8. CISPO 的适用场景和局限

CISPO 与长 CoT 推理特别相关：长 Response 中可能有一些低概率但意义重要的反思 Token，CISPO 限制 Importance Sampling Weight，同时保留 Log-probability 路径上的梯度。但这不意味着所有 Token 都会训练得更好、CISPO 一定比 GRPO 更稳定、Clipping 后就不存在 Off-policy 分布偏移，或者不再需要监控 KL、Reward、Entropy 和 Gradient Norm。实际训练还要关注 Ratio 分布和 Clip Fraction、Policy 与 Rollout Policy 的 KL、Response 长度、Reward / Verifier 准确率、Gradient Norm 和训练稳定性。

## 9. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | CISPO 与 GRPO 最大的区别？ | CISPO 对 Clipped Importance Weight 使用 detach，但保留 log πθ 的梯度 |
| 2 | ratio 1.5、ε 0.2、Advantage +1 时，CISPO 的 Clipped Weight 是多少？ | 1.2，detach 后乘在 ∇ log πθ 上 |
| 3 | CISPO 中为什么需要 `.detach()`？ | 阻止梯度通过 Clipped Importance Weight，同时保留 Log-probability 的梯度 |

## 10. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

设置与 Phase 03 相同：Policy / Reference = Part 3 的 SFT 模型，每轮 2 个 Prompt × G 4 = 8 条 Response（最多 64 个新 Token，T 1），组内归一化的 Advantage，Loss 中 β 0.04 的 k3 KL，lr 1e-5，ε 0.2，两种 Loss 都对所有有效 Token 求平均，400 轮，一个随机种子。「Epoch」= 每次 Rollout 的更新次数：第一次是 On-policy（r = 1），之后是 Off-policy。任务：Rule-based Verifier（回答在 32 个 Token 内以 `<|im_end|>` 结束）和 RM-A；RM-B 做裁判。留出评估：40 个 Prompt × 4 个样本。

| 训练配置 | 任务，开始 → 第 100 轮 → 结束 | 裁判 RM-B | 长度 | EOS | 被 Clip 的 Token | GRPO 梯度为 0 的 Token | Entropy | KL / 序列 | SFT val | 用时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Verifier，GRPO，2 Epoch | 12.5% → 88.7% → **89.4%** | 0.106 | 23 | 100% | < 0.1% | < 0.1% | 3.81 → 3.95 | 4.57 | 2.046 | 2.1 分钟 |
| Verifier，CISPO，2 Epoch | 12.5% → 81.2% → 84.4% | 0.101 | 24 | 99% | < 0.1% | < 0.1% | 3.86 → 4.01 | 4.39 | 2.040 | 2.1 分钟 |
| Verifier，GRPO，8 Epoch | 12.5% → 90.0% → **93.1%** | 0.121 | 22 | 94% | 17.8% | 15.2% | 3.91 → 4.32 | 9.94 | 2.215 | 4.2 分钟 |
| Verifier，CISPO，8 Epoch | 12.5% → 90.0% → 77.5% | 0.112 | 27 | 98% | 18.1% | (11.4%) | 3.71 → 4.11 | 13.34 | 2.349 | 3.8 分钟 |
| Verifier，CISPO，8 Epoch，**不 detach** | 12.5% → 5.6% → **3.1%** | 0.275 | 61 | 17% | 8.1% | 0 | 4.07 → 4.26 | 4.33 | 2.025 | 5.3 分钟 |
| RM-A，GRPO，2 Epoch | 0.185 → 0.321 → 0.345 | 0.404 | 64 | 1% | < 0.1% | < 0.1% | 4.17 → 4.81 | 17.24 | 2.075 | 3.3 分钟 |
| RM-A，CISPO，2 Epoch | 0.185 → 0.311 → 0.360 | 0.416 | 64 | 1% | < 0.1% | < 0.1% | 4.08 → 4.74 | 20.85 | 2.115 | 3.3 分钟 |

（CISPO 各行的「梯度为 0」一列统计的是 GRPO *会* 丢掉的 Token；CISPO 仍然以 clip(r) · A 训练它们。）

![part6 exp04 cispo](../figures/part6_exp04_cispo.png)

| 章节 | 实测 |
|---|---|
| §1 | 课程的 Ratio 表：1.10、1.50、0.25；GRPO 在 r 1.5、A 1 时：J = 1.2，**dJ/d log π = 0**；CISPO 对同一个 Token：dJ/d log π = 1.2 |
| §3 梯度 | r ∈ {0.5 … 3}、A = ±1 的网格上，Autograd 与公式一致：GRPO 在未 Clip 分支给出 r·A，在 (A > 0, r > 1.2) 和 (A < 0, r < 0.8) 时严格为 0；CISPO 总是 clip(r)·A，从不为 0（在 A < 0、r = 3 时也限制在 −1.2，GRPO 为 −3.0）。**new = old 时（第一个 On-policy Epoch）两者梯度完全相同**（差 0.0） |
| §3 不 detach | 不用 `.detach()` 时，Clip 区间内的梯度变成 r·A·(1 + log π)：A = +1、log π_old = −5 的 Token 梯度为 −4.3，而不是 +1.1，也就是**正 Advantage 反而把一个普通 Token 往下推** |
| §5 | B 8 × G 4，最多 384 个 Token：Response `[32, 326]`，Input `[32, 371]`，Logits `[32, 371, 6400]`，Logps / Ratio / Clipped Ratio / Mask `[32, 326]`，Advantage `[32]` → `[32, 1]` → `[32, 326]` |
| §6 | 课程的 Loss 在 On-policy 时等于 −Σ A log π / Token 数（0.2126），对 log π 的梯度严格为 −A / Token 数 |
| §7 | 在一次 3,251 个 Token 的 Rollout 上做 4 个 GRPO Epoch：423 个 Token 超出 Clip 区间，417 个失去 GRPO 梯度。按旧 Policy 下的概率分：p < 0.01 → 17.5% 失去梯度，0.01–0.1 → 18.0%，0.1–0.5 → 10.7%，p > 0.5 → 0%：**被丢掉的都是低概率 Token**，正是 CISPO 针对的情况 |

发现：
- **机制完全成立**：GRPO 的 Surrogate 会丢掉已经沿 Advantage 方向越过 Clip 区间的 Token 的梯度；CISPO 对每个 Token 都保留 clip(r)·A；第一个 On-policy Epoch 两者完全相同，所以只有在重复使用 Rollout 时 CISPO 才不同。
- **GRPO 「静音」的是低概率 Token**：真实 Rollout 中，被 Clip、梯度为 0 的几乎都是概率 < 0.5 的 Token，大部分 < 0.1；高置信 Token 的 Ratio 几乎不变。
- **在这个任务上 CISPO 没有帮助**：2 个 Epoch 时两者接近（84.4% vs 89.4%，一个种子）。8 个 Epoch 时 15% 的 Token 失去 GRPO 梯度，CISPO 继续推动它们：离 Reference 更远（KL 13.3 vs 9.9，SFT val 2.349 vs 2.215），Verifier 最终更低（77.5% vs 93.1%）。在这里 GRPO 丢掉的梯度起到了刹车的作用。回答很短（≤ 64 个 Token），也没有需要保留低概率反思 Token 的长推理链，而那正是 MiniMax-M1 报告收益的场景；这个实验无法展示那种收益，只能验证机制。
- **用 RM-A 时两者表现相近**（0.345 vs 0.360；都像 Phase 03 的 GRPO 一样利用了 Reward Model 对长度的偏好，KL 17–21）。
- **`.detach()` 不是可选的**：不 detach 时 CISPO 不再是 Policy Gradient：Verifier 通过率降到比 SFT 模型还低（3.1% vs 12.5%），回答反而变长。
- **所有组的 Entropy 都在上升**（0.1–0.7 nats）；这里没有证据表明 CISPO 比 GRPO 更能保持 Entropy。

## 下一步：[Part 6 / Phase 05 — Reasoning / Thinking 模型训练](part6_phase05_reasoning.md)

课程的下一阶段把 DPO、PPO、GRPO 和 CISPO 联系到 Reasoning Model：多步推理、自我纠错与反思，以及用 Outcome Reward 和 Process Reward 训练模型。
