[English](../english/part6_phase05_reasoning.md) | **中文**

# Part 6 / Phase 05 — Reasoning / Thinking 模型训练

> 对应实验：[`part6_exp05_reasoning.py`](../../experiments/part6_phase5_reasoning/part6_exp05_reasoning.py)，运行结果：[`part6_exp05_reasoning.log`](../../result_logs/part6_exp05_reasoning.log)。
> 对应课程的 **Part 6 Phase 6**。从 Part 3 的 SFT 模型开始，用 `sft_runner.train_sft` 做 Cold-start SFT，用 [Phase 03（GRPO）](part6_phase03_grpo.md) 的 `sample_group` / `compute_group_advantages` 和 [Phase 04（CISPO）](part6_phase04_cispo.md) 的 `compute_cispo_loss`。任务特意选成可验证的：三位数加法（`计算：457+386=？`），这样 Outcome Reward 和 Process Reward 都可以精确计算。

DPO、PPO、GRPO、CISPO 主要解决**如何让模型更倾向于生成高质量的回答**。Reasoning Model 还要解决更深层的问题：**如何让模型学会分解问题、探索不同解法、发现错误、重新检查，并最终得出正确答案**。这是普通 Chat Model 和 Reasoning Model 在训练目标上的重要区别。仍然从 Model Architecture → Training Algorithm → Tensor Shape → GPU / XPU Execution 逐层理解。

## 1. Chat Model 和 Reasoning Model 有什么不同

对 `What is 17 × 23?`，普通 Chat Model 可能直接回答 `17 × 23 = 391.`；Reasoning Model 可能生成

```text
Let me calculate this step by step.
17 × 23 = 17 × (20 + 3) = 340 + 51 = 391.
Let me verify: 17 × 20 = 340, 17 × 3 = 51, 340 + 51 = 391.
Therefore, the answer is 391.
```

最终答案相同，生成过程不同。Chat Model 主要学习 $P(y \mid x)$；Reasoning Model 还要学会产生中间推理过程，$P(y \mid x) = P(z, a \mid x)$，其中 $x$ 是 Prompt，$z$ 是中间推理 / Thinking Token，$a$ 是最终答案：

$$P(z, a \mid x) = P(z \mid x)\,P(a \mid x, z)$$

模型不仅要学会给出答案，还要学会生成能帮助自己得到答案的中间推理。$z$ 和 $a$ 只是概念上的划分，不代表有两个独立的 Decoder 或两个网络，实际上通常还是同一个自回归 Transformer。

## 2. Reasoning Model 的架构

```text
input prompt ("What is 17 × 23?")
→ Transformer backbone (self-attention + FFN / MoE, KV cache + autoregressive decoding)
→ thinking tokens z (decompose → calculate → verify → reflect) → final answer a (391)
```

**Reasoning Model 通常不需要全新的 Transformer 架构**：Transformer / GQA / RoPE、Dense FFN 或 MoE、KV Cache、自回归解码、MTP / Speculative Decoding（如果支持）都可以沿用。变化主要在训练目标、训练数据和 Policy Optimization，所以前面学的 GRPO、CISPO 都可以直接用。

## 3. Reasoning 训练的三个核心阶段

1. **Cold-start SFT**：先教模型如何组织推理过程。
2. **Outcome-based RL**：根据最终答案是否正确优化 Policy。
3. **Process-based RL**：进一步评价推理过程中的中间步骤。

```text
cold-start SFT:     prompt + thinking tokens + final answer → supervised fine-tuning
outcome-based RL:   generate several responses → verify the final answer → GRPO / PPO / CISPO
process-based RL:   step-level evaluation → process reward → policy optimisation
```

这是一种常见设计，不是所有 Reasoning Model 都严格按这个顺序训练；有些系统会混合 SFT、Outcome Reward、Process Reward 和其他目标。

**Cold-start SFT**：像 `{"prompt": "What is 17 × 23?", "reasoning": "17 × 23 = 17 × (20 + 3) = 340 + 51 = 391.", "answer": "391"}` 这样的数据套进 Chat Template（User 一轮，推理和 `The final answer is 391.` 作为 Assistant 一轮），仍然是普通的 Causal Language Modeling：

$$L_{SFT} = -\sum_{t=1}^T m_t\log P_\theta(y_t \mid x, y_{<t})$$

$m_t$ 是 Label Mask：和 Part 3 一样，Prompt Token 参与 Forward 但通常不计入 Loss；推理和答案 Token 两者都参与。模型学到 $P_\theta(z, a \mid x)$。为什么需要 Cold-start SFT：直接拿普通 Base Model 做 RL，模型可能还没掌握基本的推理表达方式；高质量示范让 Policy 先进入一个合理的初始状态。它的局限：主要是模仿数据中的推理模式，不代表模型已经学会判断自己的推理是否正确。这就需要 RL。

## 4. Outcome-based RL

**Outcome Reward 只关心最终答案是否正确，不直接评价中间推理。**同一个 Prompt，Policy 生成四条 Response（`17 × 23 = 391.`；`17 × 23 = 381.`；`17 × 20 + 17 × 3 = 340 + 51 = 391.`；`17 × 20 + 17 × 3 = 340 + 31 = 371.`），数学 Verifier 给出

$$R(x, y) = \begin{cases}1 & \text{最终答案正确}\\ 0 & \text{否则}\end{cases}$$

Response 1 没有展示推理但答案正确，仍然得到 1：Outcome Reward 不要求推理过程漂亮，只评价结果。

**Group Relative Advantage**（Phase 03）：$R = [1, 0, 1, 0]$，$\mu_G = 0.5$，$\sigma_G = 0.5$，$A_i = (R_i - \mu_G)/(\sigma_G + \epsilon) = [1, -1, 1, -1]$：Response 1、3 得到正 Advantage（提高其生成概率），2、4 得到负 Advantage。**GRPO 并不直接告诉模型哪一步推理错了，而是用整条 Response 的 Reward 作为生成它的所有 Token 的训练信号**：这就是 Outcome-based RL 的 Credit Assignment 问题。

**Outcome Reward 的局限**：`17 × 23 = 391.` 和 `17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391.` 都得到 1，Outcome Reward 无法区分哪个推理更清晰、更可靠、更容易发现错误、更容易泛化到复杂问题。Outcome RL 仍然有效：通过大量不同难度的问题和采样，模型可以逐渐学到更有效的推理行为；但它不能直接监督每个中间步骤。这就引出了 Process Reward。

## 5. Process Reward Model（PRM）

| 模型 | 评价对象 | 典型输出 |
|---|---|---|
| Outcome Reward Model / Verifier | 整个 Response 的结果 | 一个 Sequence 级 Reward |
| Process Reward Model | 每个推理步骤 | Step 级 Reward |

对 `17 × 23 = 17 × (20 + 3)` → `17 × 20 = 340` → `17 × 3 = 51` → `340 + 51 = 391`，PRM 对每一步打分，模型不仅知道答案对不对，还能得到每一步的反馈。把 Response 分成 $K$ 步，$y = (s_1, \ldots, s_K)$，PRM 预测每一步的质量 $r_\phi(x, s_1, \ldots, s_k)$（可以结合 Prompt 和之前的步骤，不只看当前步），一个简单的累计 Reward 是

$$R_{\text{process}} = \sum_{k=1}^K r_\phi(x, s_{\le k})$$

真实系统会用不同的聚合、归一化、步骤权重或终止 Reward。

**PRM 如何训练**：构造 Step 级数据，例如 `17 × 23 = 17 × (20 + 3)`（label 1，正确 / 有效）和 `17 × 3 = 31`（label 0，错误），用 Binary Cross Entropy

$$L_{PRM} = -\left[z\log p + (1 - z)\log(1 - p)\right]$$

$z$ 是 Step Label，$p$ 是 PRM 预测该步骤正确的概率；也可以用 Pairwise Preference 或 Ranking Loss。

**Step Segmentation**：模型生成的是 Token 序列 $y = [y_1, \ldots, y_T]$，PRM 要知道哪些 Token 构成一个完整步骤。可以用换行、Step Marker 或结构化格式划分（`First, calculate 17 × 20 = 340.` / `Next, …` / `Finally, …`），但一个逻辑步骤可能跨多个句子，一个句子也可能包含多个推理动作；PRM 的质量不仅取决于 Label，还取决于步骤边界的设计和标注一致性。

## 6. Tensor Shape：Outcome Reward vs Process Reward

`B = 8, G = 4, T_prompt = 128, T_response = 384, V = 6400`，每条 Response 平均 `K = 6` 步，$N = B \times G = 32$：

| Outcome Reward | Shape | Process Reward | Shape |
|---|---|---|---|
| Prompt IDs | `[8, 128]` | Step Representations | `[32, 6, H]` |
| Response IDs | `[32, 384]` | PRM Logits | `[32, 6, 1]` |
| Policy Logits | `[32, 512, 6400]` | Step Rewards | `[32, 6]` |
| Response Rewards | `[32]` | Step Masks | `[32, 6]` |
| Group Rewards / Advantages | `[8, 4]` | Aggregated Rewards | `[32]` |
| Flattened Advantages | `[32]` | | |

$H = 256$ 时：`step_hidden [32, 6, 256]`、`prm_logits [32, 6, 1]`、`step_rewards [32, 6]`。PRM 不一定直接接收 `[32, 6, 256]`：它可以是对每一步打分的独立 Transformer，也可以是共享 Policy Backbone Hidden State 的 Reward Head，还可以是输入 Prompt 和部分推理上下文的独立 PRM。区别在于：Outcome RL 从 `[32, 384]` 的 Token 序列得到 `[32]` 的序列 Reward；Process RL 从 `[32, 384]` 得到 `[32, 6]` 的 Step Reward，再经过映射得到 `[32, 384]` 的 Token 级 Reward / Advantage。最简单的映射把 Step 1 的 Reward 分给它的 Token（例如 0–39），Step 2 的分给 40–79，依此类推；更复杂的方法用 Token 级 Credit Assignment、GAE 或其他 Reward 传播方式。

## 7. 如何把 PRM 和 GRPO / CISPO 结合

GRPO 用 $A_i = (R_i - \mu_G)/(\sigma_G + \epsilon)$，每条 Response 一个 Reward。有了 Step Reward $R_i = [r_{i,1}, \ldots, r_{i,K}]$，可以先聚合 $R_i = \sum_k w_kr_{i,k}$ 再用 GRPO：这是简单的 Process Reward + GRPO 组合。想保留每一步的差异，可以构造 Step 级 Advantage

$$A_{i,k} = \frac{r_{i,k} - \mu_k}{\sigma_k + \epsilon}$$

$\mu_k, \sigma_k$ 在同一 Group 第 $k$ 步的 Reward 上计算（真实系统要处理步数不一致、步骤边界不一致和 Mask），再映射到 Token：$A_{i,t} = A_{i,k(t)}$，$k(t)$ 是 Token $t$ 所属的步骤，于是 $A \in \mathbb{R}^{N\times T}$，而不是 $\mathbb{R}^N$。它可以直接送入 Token 级目标，例如 CISPO：

$$J = \mathbb{E}\left[\operatorname{sg}(\hat r_{i,t})\,A_{i,t}\,\log\pi_\theta(y_{i,t} \mid s_{i,t})\right]$$

**PRM 负责产生更细粒度的 Reward，GRPO / CISPO 负责用这些 Reward 更新 Policy。**PRM 的 Step Score 不一定天然就是正确的 Advantage，通常还需要 Reward Shaping、Baseline、归一化或其他 Credit Assignment 处理。

## 8. PyTorch：一个简化的 Reasoning RL 流程

一个 Prompt、4 条 Response、每条 6 步，PRM 打分后用 GRPO：

```python
step_rewards = torch.tensor([[0.9, 0.8, 0.9, 0.8, 0.9, 1.0],
                             [0.9, 0.1, 0.2, 0.1, 0.2, 0.0],
                             [0.8, 0.9, 0.8, 0.9, 0.9, 1.0],
                             [0.9, 0.2, 0.1, 0.2, 0.1, 0.0]])
sequence_rewards = step_rewards.mean(dim=1)                       # 1. 聚合步骤 -> [4]
group_mean = sequence_rewards.mean()                              # 2. 组内相对归一化
group_std = sequence_rewards.std(unbiased=False)
advantages = (sequence_rewards - group_mean) / (group_std + 1e-6)
token_advantages = advantages.unsqueeze(1).expand(-1, 384)        # 3. 扩展到 Token -> [4, 384]
```

```text
PRM → step rewards [4, 6] → sequence rewards [4] → group advantage [4] → token advantage [4, 384] → GRPO / CISPO loss → policy backward
```

把 Step Reward 平均成一个序列 Reward，最后仍是每条 Response 一个 Advantage，还没有真正做 Step 级 Credit Assignment；要做到这一点，需要按 Token 到 Step 的映射，在 `[4, 384]` 上生成不同的 Advantage。

## 9. GPU / Intel XPU 执行：Reasoning 训练为什么特别耗资源

Reasoning RL 需要大量 Rollout 采样。`B = 8, G = 8, T_prompt = 512, T_response = 4096` 时：$N = 64$ 条 Response，一次 Rollout 最多 $64 \times 4096 = 262{,}144$ 个 Response Token。**Prefill** 处理 Prompt，$X \in \mathbb{R}^{64\times512\times d_{\text{model}}}$，建立 KV Cache；GQA 下 $H_q = 16$、$H_{kv} = 2$、$D = 128$：$Q: [64, 16, 512, 128]$，$K, V: [64, 2, 512, 128]$。**Decode** 接着生成 4,096 个 Token，每一步都要计算当前 Token 的 Q / K / V、读取 KV Cache、做 Attention、经过 FFN / MoE、生成下一个 Token：长 CoT 训练成本高，因为 Response 更长，而且每个 Prompt 要采样多次。

| 硬件 | Reasoning RL 中的工作 |
|---|---|
| DPAS | Transformer Attention、FFN / MoE GEMM |
| GRF | Q / K / V Tile、Accumulator、中间值 |
| SLM | Workgroup 内数据共享、Reduction |
| Subgroup | Attention、Softmax、Reduction 的协作 |
| Global Memory | 模型权重、KV Cache、Rollout Buffer、Reward Tensor |

**Rollout 生成和 Policy 训练的硬件瓶颈并不相同**：Rollout / Decode 持续读取 KV Cache，可能受内存带宽限制，需要优化 Continuous Batching 和 KV Cache 管理，KV Cache 随生成长度增长；训练需要 Forward + Backward、保存或重算 Activation、计算 Log-prob、Ratio、Advantage，处理更大的 Batch 和梯度。所以实际系统常把 Rollout 和训练放在不同的 GPU / XPU 上，这与 P/D Disaggregation 的设计思想相似，但这里分离的是 RL 的 Rollout 和训练，而不是 Prefill 和 Decode。

## 10. Reasoning Model 训练的四个关键挑战

1. **Reward Hacking**：Verifier 只检查答案里是否包含 `391`，模型可能学会 `The answer is 391.`，即使推理完全错误也能拿到高 Reward。解决方向：更严格的 Verifier，检查答案格式和数学等价性，代码用 Unit Test，加入 Process Reward，监控 Reward 与真实任务准确率是否一致。
2. **长 CoT 的计算成本**：Response 从 512 增长到 4,096 个 Token，KV Cache 也随之增长；每层 $M_{KV} = 2BTH_{kv}DS$（2 是 K 和 V，$B$ Batch，$T$ 长度，$H_{kv}$ KV Head 数，$D$ Head 维度，$S$ 每个元素的字节数）。`B = 64, T = 4096, Hkv = 2, D = 128, S = 2` 时：$2 \times 64 \times 4096 \times 2 \times 128 \times 2 = 256$ MiB / 层，32 层 = 8 GiB（不含 Block Metadata 和分配器碎片）。长 CoT 不只是增加 Token 数，还显著增加 KV Cache 显存和 Decode 工作量。
3. **Process Reward 可能误导模型**：模型可能学会生成看起来很规范的步骤（`Step 1: Let's analyze the problem. Step 2: Let's verify the calculation. Step 3: The answer is correct.`），实际上没有有效推理；PRM 过度奖励这种形式，模型就会优化 PRM 的分数而不是真正的推理质量。需要独立的 Outcome Verifier、PRM 校准和真实任务评估。
4. **Reasoning Token 不等于真正的推理**：很长的 Thinking Text 不代表有效推理；真正要关注的是准确率、对没见过问题的泛化、自我纠错、对小变化的鲁棒性，以及效率（用更少的 Token 得到正确结果），所以不能简单认为 CoT 越长越好。训练时使用 Reasoning Token，也不意味着产品必须向用户公开完整的内部推理；训练监督、内部计算和最终展示是不同的设计问题。

## 11. 整合：DPO、PPO、GRPO、CISPO 与 Reasoning 训练

| 算法 | 核心机制 | 在 Reasoning 训练中的作用 |
|---|---|---|
| DPO | Chosen vs Rejected | 学习偏好的回答和推理风格 |
| PPO | Policy + Value + Advantage | 基于 Reward 优化 Policy |
| GRPO | 组内相对 Advantage | 比较同一问题的多个推理结果 |
| CISPO | Clipped、Detached 的 IS Weight | 限制 IS Weight，同时保留 Log-prob 梯度 |
| PRM | Step 级评价 | 为中间步骤提供反馈 |
| Verifier | 结果评价 | 检查最终结果是否正确 |

```text
pretrained model → reasoning SFT (cold-start data) → reasoning rollouts (several responses per prompt)
→ outcome verifier (final answer) + process reward (intermediate steps) → reward / advantage construction
→ GRPO / CISPO / PPO → improved reasoning policy
```

这是概念上的组合架构，不代表所有模型都同时使用 Verifier、PRM、GRPO 和 CISPO。

## 12. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | Reasoning Model 相比普通 Chat Model 最核心的训练区别？ | 训练时学习中间推理 / Thinking Token，并用相应目标优化推理行为 |
| 2 | Outcome Reward 和 Process Reward 最大的区别？ | Outcome Reward 评价最终结果，Process Reward 评价中间步骤 |
| 3 | 为什么 GRPO + Outcome Reward 可能无法准确指出错误的步骤？ | Outcome Reward 只评价最终结果，Sequence 级 Advantage 由很多 Token 共享 |
| 4 | 每条 Response 384 个 Token、6 步，共 32 条，PRM 的 Step Reward Shape？ | `[32, 6]` |
| 5 | 为什么长 CoT 会增加 Intel XPU 的推理成本？ | Response 变长，Decode 次数增加，KV Cache 随序列长度增长 |

## 13. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

任务：三位数加法 `计算：a+b=？`，40,000 道训练题，留出 300 道三位数和 200 道四位数题（互不重叠）。两种回答格式：**直接** `答案：843`（5 个 Token）和 **CoT** `7+6+0=13，写3进1；5+8+1=14，写4进1；4+3+1=8，写8进0；答案：843`（44 个 Token：每一位一步，用 `；` 分隔，最后是答案）。Cold-start SFT 从 Part 3 的 SFT 模型开始，用 `sft_runner.train_sft`（lr 3e-4，batch 16，完整模型 3,000 步）。RL 从只做了 160 步 SFT 的 CoT 模型开始（正确率 41%），300 轮 × 4 道题 × G 8 个样本（≤ 80 个 Token），2 个 Epoch，lr 1e-5，ε 0.2，不加 KL；除特别说明外以温度 0.7 采样，Log Probability 用同一温度计算。准确率用 Greedy 解码。

| 模型 | 三位数准确率 | 四位数准确率 | 正确的位步骤 | 每条回答 Token 数 | 用时 |
|---|---:|---:|---:|---:|---:|
| Cold-start SFT，直接回答，3,000 步 | 80.3% | 0.0% | — | 5 | 2.2 分钟 |
| Cold-start SFT，**CoT**，3,000 步 | **100.0%** | 0.0% | 100.0% | 44 | 3.7 分钟 |
| Cold-start CoT，160 步（RL 起点） | 41.0% | 0.0% | 79.4% | 44 | |
| + GRPO，Outcome Reward，T 1.0 采样 | 33.7% | 0.0% | 69.4% | 44 | 4.3 分钟 |
| + GRPO，Outcome Reward | 37.3% | 0.0% | 74.0% | 44 | 4.2 分钟 |
| + GRPO，**Outcome + Step 级 Process Advantage** | **53.0%** | 0.0% | 78.8% | 44 | 4.3 分钟 |
| + CISPO，Outcome Reward | 23.0% | 0.0% | 60.8% | 44 | 4.3 分钟 |

![part6 exp05 reasoning](../figures/part6_exp05_reasoning.png)

| 章节 | 实测 |
|---|---|
| §1 | CoT 模型的 log P(z, a \| x) = −0.004，拆成 `答案` 之前 45 个带 Label 的 Token 上的 log P(z \| x) = −0.004（模板的空 `<think>` 块加上各位步骤）和 6 个答案 Token 上的 log P(a \| x, z) = −0.001；两者之和与整条序列完全一致。MiniMind Tokenizer 对数字的切分不规则（`457+386` → `45`、`7`、`+`、`3`、`8`、`6`） |
| §3 | 同样的数据和步数：留出三位数题上 CoT 100.0%，直接回答 80.3%；CoT 的 Token 是 9 倍（43 vs 5），每条回答的时间是 7 倍（63 vs 9 ms）。**两者都不能推广到四位数（0%）**：模型学到的是三步的格式，而不是加法算法 |
| §4 | 课程的 Group `[1, 0, 1, 0]` → `[1, −1, 1, −1]`；中间一步错误（`5+8+1=15，写5进1`）但最终答案正确的回答，Outcome Reward 为 1.0，Step Reward 为 `[1, 0, 1, 1]` |
| §5 | 规则的步骤检查器按 `；` 分段（3 个位步骤 + 答案）；学习到的 PRM（SFT Backbone + 每步最后一个 Token 上的 Head，BCE，300 步 × 16 条回答，其中一半有一步被篡改）在留出步骤上的准确率为 **84.3%**，Step Representation `[200, 3, 256]` → Logits `[200, 3]` |
| §6 | 8 道题 × G 4 的真实 Rollout：Response `[32, 45]`，Logits `[32, 73, 6400]`；Outcome Reward `[32]` → `[8, 4]` → `[32]`；Process：Step Reward 和 Mask `[32, 4]`，聚合后 `[32]`，Token 级 Advantage `[32, 45]` |
| §8 | 课程的流程：序列 Reward `[0.8833, 0.25, 0.8833, 0.25]` → Group Advantage `[1, −1, 1, −1]` → Token Advantage `(4, 384)`，每个 Token 都相同 |
| RL 起点 | 160 步的 CoT 模型 Greedy 正确率 41.0%，但 T 1.0 采样只有 **3.0%** 正确，T 0.7 为 12.5%（T 0.3 为 33.0%）：很多位数字不确定，约 12 个数字 Token 的错误会累积 |
| §10 | 1：`答案：842，843，844` 能通过宽松的 Verifier（答案出现在任何位置即可），通不过严格的 Verifier（最后一个 `答案：` 等于和）。2：课程的 KV Cache 例子，2 × 64 × 4096 × 2 × 128 × 2 字节 = 每层 256 MiB，32 层 8 GiB。3：只看格式的 PRM 给 `7+6+0=12，写2进1；…；答案：912` 满分 `[1, 1, 1]`，精确检查为 `[0, 0, 0]`。4：答案正确但有一步错误的情况在所有模型中都 ≤ 0.3%，因为这种格式没有走捷径的空间 |

发现：
- **Thinking Token 对这个模型有帮助**：同样 3,000 步 SFT，先写出各位步骤让留出准确率从 80.3% 升到 100.0%，代价是 9 倍的 Token；给定步骤后答案几乎是确定的（log P(a \| x, z) = −0.001）。
- **但它学到的是格式，不是算法**：两个模型在四位数加法上都是 0%：只在一种长度上训练的 500 万参数模型，有没有 CoT 都无法外推。
- **Process Reward 带来最明显的 RL 收益**：从同样较弱的起点（41%）出发，用 Step 级 Process Advantage（每一步的组内归一化分数加上 Outcome Advantage）的 GRPO 达到 53.0%；只用 Outcome Reward 时先下降（100 轮后 18%），300 轮内只恢复到 37.3%。每条回答只有一个 Reward 时，一个错误的数字和它周围正确的数字共享同一个负 Advantage；Step Reward 只打在错误的那一位上。
- **采样温度对 Outcome RL 很重要**：T 1.0 时只有 3% 的 Rollout 正确，大部分 Group 没有信号，模型最终更低（33.7%）。这组实验的第一版用 T 1.0、lr 2e-5：只用 Outcome 的 GRPO 塌到 0.3%，CISPO 塌到 0.0%，Process 那一组只有 32.3%；改为 lr 1e-5、T 0.7 后（即这里报告的重跑）训练稳定。
- **CISPO 在这里最不稳定**（23.0%），与 Phase 04 一致：没有 Clipped Surrogate 那种梯度为 0 的「刹车」，它会一直推动低概率 Token。
- **四个挑战都很具体**：宽松的 Verifier 会被列出多个候选答案骗过，只看格式的 PRM 会奖励格式正确但内容错误的步骤，长 CoT 会成倍增加 Decode 成本（这里 9 倍 Token，课程例子中 8 GiB KV Cache）。

## 下一步：[Part 6 / Phase 06 — 整合与 Benchmark](part6_phase06_integrate_benchmark.md)

课程 Part 6 的最后一个阶段：把 MiniGPT + SFT + LoRA、偏好数据 + DPO、Reward Model / Verifier 和 GRPO / CISPO 训练循环整合起来，评估推理 Rollout，并对准确率、Reward、回答长度、TTFT、TPOT、Tokens / 秒做 Benchmark，以及 Intel XPU 上 Rollout、KV Cache、Policy Forward / Backward 和显存的分析。
