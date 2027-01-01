[English](../english/part7_phase03_deepseek_reasoning.md) | **中文**

# Part 7 / Phase 03 — DeepSeek 推理训练：MiniDeepSeek-R0 → MiniDeepSeek-R1

> 对应实验：[`part7_exp03_deepseek_reasoning.py`](../../experiments/part7_phase3_deepseek_reasoning/part7_exp03_deepseek_reasoning.py)，运行结果：[`part7_exp03_deepseek_reasoning.log`](../../result_logs/part7_exp03_deepseek_reasoning.log)。
> 对应课程的 **Part 7 Phase 3**，是 Track A 的第二个阶段。新增共享代码：[`minigpt/reasoning.py`](../../minigpt/reasoning.py) 中的 `R1AdditionTask`：把 [Phase 05](part6_phase05_reasoning.md) 的三位数加法题改成 DeepSeek-R1 的输出格式 `<think>` 推理 `</think>` `<answer>` 和 `</answer>`（`<think>` / `</think>` 是 MiniMind Tokenizer 的特殊 Token），并带有基于规则的 Accuracy 和 Format Reward。训练使用 [Phase 06](part6_phase06_integrate_benchmark.md) 的 Pipeline（`rl_pipeline.rollout` / `update`）。模型是 Part 3 的 Dense SFT MiniGPT：Track A 先在不变的架构上学习推理（[Phase 01](part7_phase01_architecture_evolution.md)）。

这一阶段从**模型架构转向模型训练**。[Phase 02](part7_phase02_deepseek_architecture.md) 研究了 DeepSeek 的两项架构创新：MLA（更便宜的 KV Cache）和 DeepSeekMoE（在控制激活计算的同时增加容量）。现在研究 DeepSeek-R1 的另一面：**一个完成预训练的 Base Model，是怎样通过 SFT 和强化学习逐渐学会复杂数学、代码和多步推理的？** 本阶段项目：**MiniDeepSeek-R0 → MiniDeepSeek-R1**，这是我们自己实验版本的名称，不代表复现 DeepSeek 官方模型。

## 1. DeepSeek-R1 的训练路线

| 模型 | 起点 | 主要训练方式 | 研究意义 |
|---|---|---|---|
| DeepSeek-V3-Base | 预训练 Base | 大规模预训练 | 通用语言与知识能力 |
| DeepSeek-R1-Zero | V3-Base | 直接 RL | RL 能否诱导出推理能力 |
| DeepSeek-R1 | V3-Base | Cold Start + RL + SFT + RL | 改善推理能力与输出质量 |

R1-Zero 和 R1 的最大差异，是是否先用 Cold-Start 数据做监督微调，以及后续训练流程如何组织。可以看成两个实验：**A，R1-Zero**：Base Model → RL → Reasoning Model。**B，R1**：Base Model → Cold-start SFT → Reasoning RL → Rejection Sampling → SFT → 进一步 RL。R1-Zero 展示了模型不经过常规 Reasoning SFT，也能通过 RL 学到更有效的推理行为；但这不代表 SFT 没有价值：R1 的 Cold Start 以及后续的数据筛选和 SFT，都是为了改善可读性、稳定性和更广泛的任务表现。

## 2. 为什么普通语言模型不会自动成为推理模型？

预训练最小化 $L_\text{pretrain} = -\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})$：预测下一个 Token。对 `What is 17 × 23?` → `The answer is 391.`，只要模型能预测训练数据中的后续 Token，Loss 就会下降。**Next-token Prediction 并不直接告诉模型哪一种推理过程更可靠。** 在 `17 × 23 = 391.`（正确）和 `17 × 23 = 381.`（错误）之间，语言建模目标没有独立的数学验证机制，只是从数据中学习条件概率。推理训练增加了一层学习机制：生成 → 评估 → 给 Reward → 更新 Policy：这就是 Part 6 的强化学习。

## 3. Reasoning RL 的核心：Policy、Trajectory、Reward

**Policy。** 语言模型就是 Policy $\pi_\theta(y \mid x)$（$x$ 是 Prompt，$y$ 是生成的 Response，$\theta$ 是参数），$P_\theta(y \mid x) = \prod_{t=1}^{T} P_\theta(y_t \mid x, y_{<t})$，$\log P_\theta(y \mid x) = \sum_t \log P_\theta(y_t \mid x, y_{<t})$，与 DPO、PPO、GRPO、CISPO 中的定义相同。

**Trajectory。** 普通 Chat Model 的 Response 可能只有一句话；推理模型的 Response 是一条长的推理轨迹（`17 × 23 = 17 × (20 + 3) = 340 + 51 = 391`，然后 `Answer: 391`）。每个生成的 Token 是一个 Action $a_t = y_t$，State 为 $s_t = (x, y_{<t})$，Policy 为 $\pi_\theta(a_t \mid s_t)$；完整的 Response 是一条 Trajectory $\tau = (s_1, a_1, \dots, s_T, a_T)$。Reasoning RL 优化的是生成整条推理轨迹的策略。

**Reward。** 要判断数学结果好不好，可以用一个独立的 Math Verifier：

```python
def math_verifier(response, ground_truth):
    predicted = extract_final_answer(response)
    return 1.0 if predicted == ground_truth else 0.0
```

正确时 $R(x, y) = 1$，否则为 0。对代码，运行生成的程序跑测试用例，返回 `passed / len(test_cases)`。这就是 **Verifiable Reward** 的思路：用可执行的规则检查结果，而不完全依赖 Learned Reward Model。真实的 Verifier 必须考虑超时、异常、Sandbox、安全隔离、测试覆盖率和答案格式；简单的字符串比较只适用于教学例子。

## 4. DeepSeek-R1-Zero：不经过 Reasoning SFT，直接做 RL

传统顺序是 Base Model → Reasoning SFT → Reasoning Model → RL，因为通常认为模型必须先看大量正确的推理示例。R1-Zero 尝试了 Base Model → GRPO + Verifiable Reward → Reasoning Model，不先教模型一步步解题。

**RL 为什么能起作用？** 对 `A store sells 3 notebooks for $12. How much do 7 notebooks cost?`，模型可能写出 `7 notebooks cost $28.`（Reward 1）或 `$24.`（Reward 0）。经过多次采样和更新，模型逐渐提高能拿到 Reward 的输出模式的概率：没有人直接给它 $7 \times 12/3 = 28$，而是 Reward 让它学到哪些生成行为更容易正确。一次正确并不能证明什么，需要大量不同难度的问题、不同的轨迹和可靠的 Verifier。

**Accuracy Reward + Format Reward。** R1-Zero 使用基于规则的 Reward $R = R_\text{accuracy} + R_\text{format}$：Accuracy 检查最终答案或程序执行结果，Format 检查输出是否符合规定的推理格式，例如 `<think> 3 notebooks cost $12. One notebook costs $12 / 3 = $4. Therefore, 7 notebooks cost $4 * 7 = $28. </think> <answer> $28 </answer>`。`<think>` 和 `<answer>` 是训练数据中的格式标记，用来区分推理文本和最终答案，本身不是特殊的推理计算模块。论文明确说明，R1-Zero 的推理 RL 没有用 Neural Reward Model 评价数学和代码，以降低 Reward Hacking 的风险。

**为什么不能只看格式？** `<think> I will solve this carefully. </think> <answer> 999 </answer>` 格式完全正确，答案可能完全错误；只奖励标签，模型会学会格式而不是数学。用 `compute_reward = accuracy + format_score` 时，如果两部分都是 0 / 1，答案错误但格式正确的回答也能得 1 分，所以要小心设置权重。课程建议一个更严格的教学起点：答案正确**且**格式合法时 $R = 1$，否则为 0（这并非 DeepSeek 论文所有阶段都使用的唯一配置）。

## 5. MiniDeepSeek 的 GRPO Pipeline

```text
1 Prompt 数据（数学 / 代码 / 逻辑）→ 2 Policy 对每个 Prompt 生成 G 个 Response → 3 记录 Old Policy 的 Log-prob
→ 4 Reward Verifier（Accuracy + Format）→ 5 组内相对 Advantage → 6 GRPO 更新（Clipped Objective + 可选 KL）→ 重复
```

**Tensor Flow。** `B = 8, G = 4, T_prompt = 128, T_response = 384, V = 6400`：$N = 32$；$X$ `[8, 128]` → 重复为 `[32, 128]`；$Y$ `[32, 384]`；拼接输入 `[32, 512]`；Logits `[32, 512, 6400]`；只有 Response Token 参与 Log-prob：New / Old 均为 `[32, 384]`；$R$ `[8, 4]` → $\mu, \sigma$ `[8, 1]` → $A$ `[8, 4]` → `[32]` → 广播为 $A_\text{token}$ `[32, 384]`；Ratio `[32, 384]`；Loss 是标量。

**不需要 Critic。** PPO 需要 Value Model，$A_t = R_t - V_\psi(s_t)$；GRPO 比较同一 Prompt 的多个 Response，$A_i = (R_i - \mu_G)/(\sigma_G + \epsilon)$，不需要训练 Value Model：少一个模型，少一部分显存。但仍然需要 Old Policy Log-prob、Reference（如果用 KL）、Rollout Buffer、Reward 计算和 Policy Forward / Backward；$G$ 越大，Rollout 成本越高。

**全错或全对怎么办？** $R = [0, 0, 0, 0]$ 时 $\mu = 0, \sigma = 0$，$A = [0, 0, 0, 0]$；$R = [1, 1, 1, 1]$ 也一样：这样的 Group 没有相对学习信号。所以训练初期模型的能力和采样分布很重要；要监控 Group Accuracy、有混合 Reward 的 Group 比例、平均 Reward、Response 长度、KL 和 Clip Fraction，而不是只看 Loss。

## 6. DeepSeek-R1：为什么还需要 Rejection Sampling + SFT？

RL 提高 Reward，但输出可能很长、格式不稳定、普通问答能力退化，或者重复冗长。R1 引入 **Rejection Sampling + SFT**：对 1,000 道题让 RL 模型各生成 8 个候选（$1000 \times 8 = 8000$），检查答案、格式、异常或重复输出，保留高质量的，得到 $D_\text{reasoning} = \{(x_i, y_i^\text{good})\}$，再训练 $L_\text{SFT} = -\sum_t \log P_\theta(y_t^\text{good} \mid x, y_{<t}^\text{good})$：把 RL 找到的优秀推理轨迹重新蒸馏回模型。SFT 告诉模型什么是好的回答；RL 通过 Reward 自己探索更好的策略；Rejection Sampling 从探索结果中挑出优秀样本；再次 SFT 让模型稳定地学会它们：SFT → RL → Sampling → Filtering → SFT。R1 论文描述的正是这条路线：从 Cold-start 数据开始，做 Reasoning RL，用 Rejection Sampling 构造新的 SFT 数据，最后在更广泛的任务上做进一步 RL。

```python
def build_reasoning_dataset(prompts, policy, verifier, num_samples=8):
    selected = []
    policy.eval()
    for prompt in prompts:
        for response in generate(policy, prompt, num_return_sequences=num_samples):
            if verifier(prompt, response) >= 1.0:
                selected.append({"prompt": prompt, "response": response})
    return selected

reasoning_dataset = build_reasoning_dataset(prompts, policy, verifier, num_samples=8)
train_sft(policy, reasoning_dataset)
```

这是教学级逻辑；生产实现还要处理 Batch Generation、EOS、截断、去重、数据质量分层和多任务混合。

## 7. 整合：MiniDeepSeek-R0 → MiniDeepSeek-R1

```text
Stage 0 MiniGPT Base（预训练 Checkpoint；Dense 或 MiniDeepSeek 架构）
→ Stage 1 Reasoning SFT（数学 / 代码 / 逻辑；推理 + 最终答案）
→ Stage 2 GRPO（Group Sampling + Verifiable Reward）
→ Stage 3 Rejection Sampling（采样、验证、过滤、去重）
→ Stage 4 Reasoning SFT v2（学习高质量轨迹）
→ Stage 5 Final RL（GRPO / CISPO + 更广泛的任务 Reward）→ MiniDeepSeek-R1
```

我们的实验可以先从 R1-Zero 式的直接 RL 开始，再实现带 Cold-start SFT 的 R1 路线，直接比较两种策略。

## 8. GPU / XPU：Reasoning RL 的真正计算成本

Reasoning RL 在训练中要反复生成 Response。$B = 8, G = 8, T_\text{response} = 2048$ 时：64 条 Response，每轮 $64 \times 2048 = 131{,}072$ 个生成 Token。**Rollout**（自回归生成：Prefill、逐 Token Decode、KV Cache、保存 Old Log-prob）和 **Training**（Policy Forward、New Log-prob、Ratio / Clip、Loss / Backward、Optimizer）的瓶颈不同：

| 组件 | 主要瓶颈 |
|---|---|
| Prefill | 大规模 GEMM、Attention |
| Decode | KV Cache 读取、Memory Bandwidth |
| Reward Verification | CPU / Sandbox / 外部执行 |
| GRPO Advantage | Group Reduction |
| Policy Backward | GEMM、Activation Memory |
| Optimizer | 参数 / Optimizer State 显存 |

在 Intel Xe 上：DPAS 做 QKV / FFN GEMM；GRF 存放 QKV、Attention、梯度、Accumulator；SLM 做局部共享；Subgroup 做 Reduction 和 Softmax；Global Memory 存放 KV Cache、Rollout Buffer、权重；带宽消耗在 Decode、KV Cache 和 Activation 上。2,048 个推理 Token 即使最后只展示一个答案 Token，也要执行 2,048 步 Decode：长 CoT 直接增加 Decode 延迟、KV Cache 显存、Rollout 时间、Log-prob 存储和训练 Token 数。推理质量和推理效率必须一起研究。

**显存估算。** $N = 64, T = 2048, V = 6400$ 时完整 Logits 是 `[64, 2048, 6400]`，$838{,}860{,}800$ 个元素，BF16 约 1.56 GiB，仅这一个 Tensor。所以：Rollout 时只保存生成 Token 的 Log-prob；训练时按 Batch 或 Token Chunk 重新计算 Logits；Reference Log-prob 可以预先计算或缓存；对 Padding / EOS 使用正确的 Action Mask；避免保存不必要的 `[N, T, V]` 中间结果。

## 9. 第一个 MiniDeepSeek 实验

先做一个能跑通完整训练闭环的 MiniDeepSeek-R0，而不是复现完整 R1。**实验 1：数学推理 GRPO**，初始配置 `d_model 256, n_layers 4, n_heads 8, vocab_size 6400, max_seq_len 512, group_size 4, learning_rate 1e-6, beta 0.01, clip_eps 0.2, max_new_tokens 128`（实验起点，不是验证过的最优超参数），只做数学题（`{"prompt": "What is 17 * 23?", "answer": "391"}` 等），组件包括 `reasoning_dataset.py`、`generation.py`、`math_verifier.py`、`reward.py`、`grpo.py`、`train_grpo.py`、`evaluate.py`。**实验 2：模型真的变好了吗？** 记录数学准确率、平均 Reward、Group Accuracy、混合 Reward 的 Group、Response 长度、近似 KL、Entropy 和 Clip Fraction，并对比不做 GRPO 的 SFT Baseline、Model A（Reasoning SFT + GRPO）和 Model B（Base Model + 直接 GRPO），研究 Cold Start 的作用。

## 10. 总结

| 组件 | 作用 |
|---|---|
| Base Model | 基本语言能力 |
| Cold-start SFT | 高质量的初始推理行为 |
| GRPO | 优化推理 Policy |
| Verifiable Reward | 判断结果是否正确 |
| Rejection Sampling | 选出高质量推理轨迹 |
| SFT v2 | 把优秀轨迹重新蒸馏回模型 |
| Final RL | 进一步提升不同任务的表现 |

**Reasoning Model 不只是一个能输出 `<think>` 标签的 Chat Model，而是一个通过数据、Reward、Sampling 和 Policy Optimization 持续改善生成策略的语言模型。** 最终答案正确并不能证明中间每一步都正确；之后还要研究 Process Reward、Verifier 质量、Reward Hacking 和泛化。

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

任务沿用 [Phase 05](part6_phase05_reasoning.md) 的题目划分（留出 300 道三位数和 200 道四位数加法），回答用 R1 格式，例如 `<think>\n7+6+0=13，写3进1；5+8+1=14，写4进1；4+3+1=8，写8进0\n</think>\n\n<answer>843</answer>`；Prompt 结束在 `assistant\n`，由模型自己写出 `<think>`。严格 Reward = 答案正确且格式合法（推理非空、只有一个数字 `<answer>`、之后没有多余内容）。GRPO：4 道题 × G 8，≤ 80 个 Token，T 0.7，2 个 Epoch，lr 1e-5，β 0（Model A），或课程实验 1 的设置 G 4 × 8 道题、lr 1e-6、β 0.01、≤ 128 个 Token（Model L），300 轮。Pass@k：100 道题、每题 T 0.7 采样 8 次。

| 阶段 | 三位数（Greedy） | 格式 | 步骤正确 | Pass@1 | Pass@8 | 四位数 |
|---|---:|---:|---:|---:|---:|---:|
| Base：Part 3 SFT | 0.0% | 0.0% | — | 0.0% | 0.0% | 0.0% |
| Cold Start：R1 格式 CoT SFT，160 步 | 41.0% | 100.0% | 81.2% | 17.2% | 65.0% | 0.0% |
| + GRPO，lr 1e-5，G 8（Model A） | 51.7% | 100.0% | **64.8%** | 33.0% | 77.0% | 0.0% |
| + GRPO，课程配置（Model L） | 62.3% | 99.0% | 88.4% | 27.4% | 74.0% | 0.0% |
| SFT v2：Base + Model A 的样本（课程过滤：正确 + 格式） | 8.7% | 100.0% | 42.1% | 2.0% | 13.0% | 0.0% |
| SFT v2：Base + Model L 的样本（质量过滤：+ 每一步都对） | 78.3% | 100.0% | 92.2% | 63.2% | 91.0% | 0.0% |
| **MiniDeepSeek-R1**：SFT v2 + Final GRPO（课程配置，150 轮） | **79.0%** | 100.0% | **92.4%** | **65.6%** | 90.0% | 0.0% |
| RFT：Cold Start + 用它自己的正确样本做 SFT（无 RL） | 55.7% | 100.0% | 89.1% | 26.2% | 76.0% | 0.0% |

R1-Zero：从 Base Model 直接做 RL（没有 Cold Start）：

| 运行 | Rollout Reward | 有信号的 Group | Held-out 结果 |
|---|---:|---:|---|
| 三位数，严格 Reward，T 1.0 下 50 轮 | 0.000 | 0% | 准确率 0.0%，格式 0.0% |
| 三位数，Accuracy + Format，50 轮 | 0.000 | 0% | 0.0% / 0.0% |
| 一位数加法，宽松 Verifier（和出现在任意位置），150 轮 | 0.30 → **0.66** | 79–90% | 严格准确率 3.7% → **0.0%**；含 ≥ 3 个数字的回答 53% → **100%** |
| 一位数加法，严格 Verifier（只有一个数字且等于和），150 轮 | 0.007 → 0.043 | 6–22% | 严格准确率 3.7% → 8.6%；含 ≥ 3 个数字的回答 53% → 0% |

Model A 的 GRPO 监控指标（每 50 轮的均值）：

| 轮次 | Reward | 混合 Group | 长度 | KL / 序列 | Entropy | Clip |
|---|---:|---:|---:|---:|---:|---:|
| 1–50 | 0.177 | 54% | 57.8 | 1.14 | 0.062 | 0.24% |
| 101–150 | 0.265 | 70% | 57.8 | 1.86 | 0.053 | 0.19% |
| 251–300 | 0.414 | 82% | 57.8 | **10.55** | 0.046 | 0.22% |

![part7 exp03 DeepSeek reasoning](../figures/part7_exp03_deepseek_reasoning.png)

| 小节 | 实测 |
|---|---|
| §2 | Part 3 SFT 模型给 `17 × 23 = 391.` −40.97，给 `= 381.` −41.03；在 200 道随机两位数乘法上，它偏好正确回答而非相近错误答案（±1 / ±10 / ±100）的比例只有 **45.5%**（平均差 −0.18 nats）：不比随机猜好 |
| §3 | 457 + 386 的 R1 格式回答有 57 个 Action Token，Base Model 下 log P(y\|x) 为 −322.28（它从没见过这种格式）；Math Verifier 从四条回答中分别取出 843 / 833 / 无 / 999；在沙箱里运行的 Code Verifier（独立的 `python -I` 进程，2 秒超时）给出 1.000（正确）、0.667（一个测试失败）、0.000（抛异常）、2.00 秒后 0.000（死循环，超时）、0.000（语法错误） |
| §4 | 课程的 `<think> I will solve this carefully. </think> <answer> 999 </answer>` 格式 1、准确 0：在 Accuracy + Format 下得 1 分，比没有格式的正确答案（0）还高，是格式正确的正确答案（2）的一半；在严格 Reward 下为 0 |
| §5 | `[0,0,0,0]` 和 `[1,1,1,1]` → Advantage 全为 0；`[1,0,1,0]` → `[1,−1,1,−1]`；有信号的 Group 比例 $1 - p^G - (1-p)^G$：p 0.01 时 3.9% / 7.7%（G 4 / 8），p 0.1、G 8 时 57.0%，p 0.5 时 99.2% |
| §6 | 从 Model A 做 Rejection Sampling：8,000 个样本，2,894 个正确，保留 865 个（去重）来自 779 道题，其中 **488 个（56%）有错误的位步骤**；从 Model L 用质量过滤：16,000 个样本，4,961 个正确，保留 1,579 个；从 Cold Start：8,000 个，1,496 个正确，保留 659 个 |
| §8 | 64 × 2,048 = 131,072 个 Rollout Token；`[64, 2048, 6400]` = 838,860,800 个元素 = 1.5625 GiB（bf16）、3.125 GiB（fp32）。按 8 行分块只对 Response 位置做 LM Head 得到的 Log-prob 与完整计算完全相等（0.0）；这个 Batch 的 Logits 只需 11.3 MiB 而非 125.0 MiB，保存的 Log-prob 14.5 KiB。Model A 的运行：Rollout Decode 58%、Verifier 0%、log π_old / π_ref 10%、更新 33%，共 4.8 分钟 |

结论：
- **R1-Zero 需要一个有时能答对的 Base。** 从 5 M 的 Base Model 出发，所有三位数 Rollout 都得 0 分：没有任何 Group 有信号，GRPO 完全不动（0% → 0%）。R1-Zero 对 DeepSeek 有效，是因为 V3-Base 本来就能解出一部分题；在小模型上，Cold Start 不是可选项。
- **宽松的 Verifier 50 轮内就被钻空子。** 一位数加法上，"和出现在任意位置"让训练 Reward 从 0.30 涨到 0.66，而真实准确率跌到 0%：每个回答都变成一串数字（`3、4、5、8、8、8…`）。严格 Verifier 下 Reward 涨得很慢（0.007 → 0.043），但涨的是真的（3.7% → 8.6%），数字列表也消失了。
- **只看结果的 RL 会用错误推理换正确答案。** Model A（lr 1e-5）把 Greedy 准确率从 41.0% 提到 51.7%、Pass@1 从 17.2% 提到 33.0%，但步骤正确率从 81.2% 降到 64.8%，与起点的 KL 达到每序列 10.55：**它的不重复正确样本中 56% 含有错误的位步骤**。课程的小学习率加 KL（Model L）提升更多（62.3%），步骤也保持正确（88.4%），KL 只有 0.78。
- **Rejection Sampling 的效果取决于过滤器。** 用课程的过滤条件（正确 + 格式）把 Model A 的样本蒸馏进 Base，只得到 8.7%：一半数据在教错误的步骤。加上过程检查（每一步都对）、并从 Model L 采样，得到 1,579 条干净轨迹，SFT v2 达到 78.3%；再做一小段 Final GRPO 得到 **Greedy 79.0%、Pass@1 65.6%**（MiniDeepSeek-R1），几乎是 Cold Start 的两倍。
- **大部分提升来自过滤后样本的 SFT，而不是最后的 RL**（+0.7 个百分点）。完全不用 RL 的 Rejection-sampling Fine-tuning（Cold Start + 它自己的 659 个正确样本）已经达到 55.7%，接近 Model A。需要说明：SFT v2 训练了 296 步，而 Cold Start 只有 160 步；Phase 05 表明在这个任务上用标准答案 CoT 做 3,000 步 SFT 就能达到 100%，所以这里 RL 生成的数据是获得正确轨迹的一种方式，而不是比标准答案更好的数据。
- **所有模型都无法泛化到四位数（全部 0%）**，与 Phase 05 一致：学会的是格式和三个步骤，而不是算法。
- **成本主要在 Rollout**（58% 的时间），只保存 Response 的 Log-prob（分块计算）让 Logits 只占完整 Tensor 的 9%。

## 下一步：[Part 7 / Phase 04 — Qwen Hybrid Attention](part7_phase04_qwen_hybrid_attention.md)

Phase 04：Track B 开始，研究 Qwen 的 Hybrid Attention 以及它所基于的 Gated DeltaNet：为什么 Qwen 不只用 Full Attention，Linear Attention 与 Softmax Attention 的区别，Delta Rule 的推导，State 矩阵 $S_t$ 如何更新，GDN 的 Q / K / V / Gate Shape，为什么 Prefill 可以并行而 Decode 采用递归 State Update，以及用 PyTorch 实现一个最小版 Gated DeltaNet。
