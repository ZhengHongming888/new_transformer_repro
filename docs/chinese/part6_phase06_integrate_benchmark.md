[English](../english/part6_phase06_integrate_benchmark.md) | **中文**

# Part 6 / Phase 06 — 整合与 Benchmark

> 对应实验：[`part6_exp06_integrate_benchmark.py`](../../experiments/part6_phase6_integrate_benchmark/part6_exp06_integrate_benchmark.py)，运行结果：[`part6_exp06_integrate_benchmark.log`](../../result_logs/part6_exp06_integrate_benchmark.log)。
> 对应课程的 **Part 6 Phase 7**，也是 Part 6 的最后一个阶段。新增共享代码：[`minigpt/rl_pipeline.py`](../../minigpt/rl_pipeline.py)（PPO、GRPO、CISPO 共用的一条 Rollout / Reward / Advantage / Update 流程）和 [`minigpt/reasoning.py`](../../minigpt/reasoning.py)（把 [Phase 05](part6_phase05_reasoning.md) 的可验证三位数加法任务做成模块）。模型从 Part 3 的 SFT Checkpoint 和 Phase 05 的 160 步 CoT 模型开始。

这一阶段不再单独学习 DPO、PPO、GRPO、CISPO，而是把它们整合成一个完整的 **Reasoning Model Training System**，回答三个工程问题：

1. 如何把这些模块连接成一个能够训练的系统？
2. 如何设计训练数据和 Tensor Pipeline？
3. 如何判断训练出来的模型真的变好了，以及在硬件（Intel XPU）上时间花在哪里？

## 1. 系统与其中的角色

```text
Base Model（预训练 Transformer / MoE）
  → SFT / LoRA（Instruction + Reasoning 数据）
  → Policy Model：每个 Prompt 生成多个 Response
  → Reward Model（偏好分数） | Verifier / PRM（正确性 / 步骤分数）
  → Reward 与 Advantage 构造（Group Normalization、Token 级 Credit Assignment）
  → Policy Optimization：DPO / PPO / GRPO / CISPO
  → 更新后的 Reasoning Model → Evaluation + Benchmark
```

**Policy、Old Policy、Reference Policy、Reward Model、Verifier 是不同的逻辑角色，不一定是几个独立的完整模型。** Policy 需要训练；Reference 通常冻结；Reward Model 通常冻结，只负责打分；Verifier 可以是 Python 程序、Unit Test、数学规则，也可以是一个模型；PRM 可以是独立模型，也可以共享部分 Backbone。这直接决定训练的显存和计算量。

| 模型 | 是否更新 | 用途 |
|---|---|---|
| Policy $\pi_\theta$ | 是 | 当前要优化的模型 |
| Old Policy $\pi_{\theta_\text{old}}$ | 否（在一个 Rollout Batch 内） | 记录生成数据时的概率 |
| Reference $\pi_\text{ref}$ | 否 | 提供 KL / Preference 的基准 |

Old Policy 和 Reference **不是同一个概念**：$\pi_{\theta_\text{old}}$ 是 Importance Sampling Ratio $\rho_t = \pi_\theta(y_t \mid s_t) / \pi_{\theta_\text{old}}(y_t \mid s_t)$ 的分母；$\pi_\text{ref}$ 出现在 KL 约束 $D_\text{KL}(\pi_\theta \,\|\, \pi_\text{ref})$ 中，用来限制模型偏离初始（或指定的）基准 Policy。

## 2. 统一的模型结构

沿用之前的 MiniGPT 配置：`vocab_size 6400, max_seq_len 512, d_model 256, n_layers 4, n_heads 8, d_ff 1024`，$X \to$ Embedding $\to$ Transformer $\to$ LM Head $\to$ Logits。

| 阶段 | Tensor Shape（课程，MHA） |
|---|---|
| Input IDs | `[B, T]` |
| Embedding | `[B, T, 256]` |
| QKV Projection | `[B, T, 768]` |
| Attention Output | `[B, T, 256]` |
| FFN Hidden | `[B, T, 1024]` |
| Transformer Output | `[B, T, 256]` |
| LM Head | `[B, T, 6400]` |

课程先用 Dense FFN 做教学实现；把 Dense FFN 换成 MoE，不改变 RL Pipeline 的基本思想。

## 3. 统一的训练数据流程

对 Prompt `Solve this problem: What is 17 × 23?`，Policy 采样 4 个 Response（`17 × 23 = 391.`、`17 × 23 = 381.`、`17 × 20 + 17 × 3 = 391.`、`17 × 20 + 17 × 3 = 371.`）。用一个数据结构保存一次 Rollout：

```python
rollout_batch = {
    "prompt_ids":   ...,   # [B, T_prompt]
    "response_ids": ...,   # [B, G, T_response]
    "old_logps":    ...,   # [B, G, T_response]
    "ref_logps":    ...,   # [B, G, T_response]
    "action_mask":  ...,   # [B, G, T_response]
    "rewards":      ...,   # [B, G]
    "advantages":   ...,   # [B, G] 或 [B, G, T_response]
}
```

当 `B = 8, G = 4, T_prompt = 128, T_response = 384` 时：$N = B \times G = 32$；`response_ids.reshape(32, 384)`；`input_ids = torch.cat([prompt_ids_repeated, response_ids], dim=1)` 是 `[32, 512]`，Policy Forward 得到 Logits `[32, 512, 6400]`。Policy Loss 只需要 **Response** Token 的 Log-prob，`new_logps: [32, 384]`，这会减少 Ratio、Advantage 和 Loss 的计算量；但 Transformer Forward 仍然需要 Prompt 作为 Context，不能因为 Prompt 不计算 Loss 就把它删掉。

## 4. 四种优化算法接入同一个 Pipeline

它们共享 Rollout、Log-probability 和 Reward 基础设施，只有 Loss 不同。

- **DPO，不需要在线 Rollout。** 使用固定的 Preference Dataset `{prompt_ids, chosen_ids, rejected_ids}`；$\Delta = \log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}$，$L_\text{DPO} = -\log\sigma(\beta\Delta)$。不需要采样，也不需要单独的 Reward Model；需要 Policy 和 Reference 对 Chosen / Rejected 的 Log-prob；Reference 冻结。
- **PPO，Policy + Value Model。** Rollout → Reward Model → Value Model → GAE Advantage → Clipped Objective → Policy 和 Value 更新；$L_\text{PPO} = -\min(\rho_t A_t, \text{clip}(\rho_t) A_t)$，再加 $L_V = (V_\psi(s_t) - R_t)^2$。额外开销是 Critic 和 Advantage Estimation。
- **GRPO，Group Sampling + Group Advantage，不需要 Critic。** `rewards [B, G]` → 沿 `dim=1` 做 `(rewards - mean) / (std + eps)` → Flatten 成 `[B·G]` 并广播到 Response Token；$J_\text{GRPO} = \mathbb{E}[\min(\rho_t A_i, \text{clip}(\rho_t) A_i)]$。
- **CISPO，Clip 后 Detach 的 Importance Weight。** $J_\text{CISPO} = \mathbb{E}[\text{sg}(\text{clip}(\rho_t)) A_t \log\pi_\theta]$：先 Clip Weight，再 Detach，Log-probability 保留 Gradient。

| | DPO | PPO | GRPO | CISPO |
|---|---|---|---|---|
| 在线 Rollout | 通常不需要 | 需要 | 需要 | 需要 |
| Preference Pair | 需要 | 不直接需要 | 不直接需要 | 不直接需要 |
| Reward Model | 不需要 | 常见设计需要 | 可选 | 可选 |
| Critic | 不需要 | 需要 | 不需要 | 不需要 |
| Group Sampling | 不需要 | 不一定 | 常见 | 常见 |
| IS Ratio | 不使用 | 使用 | 使用 | 使用 |
| Clipping | 没有 PPO Clip | 使用 | 使用 | Clip Weight |

GRPO 和 CISPO 的 Reward 可以来自 Verifier、Reward Model 或两者组合。

## 5. Training Loop

课程里简化的 GRPO / CISPO 循环：

```python
for batch in train_loader:
    with torch.no_grad():                                     # 1. 每个 Prompt 生成多个 Response
        responses = policy.generate(batch["prompt_ids"], num_return_sequences=4)
    old_logps = compute_log_probs(policy, batch["prompt_ids"], responses)          # 2. Old Policy
    with torch.no_grad():                                     # 3. Reference
        ref_logps = compute_log_probs(reference_policy, batch["prompt_ids"], responses)
    with torch.no_grad():                                     # 4. 评估 Response
        rewards = verifier_or_reward_model(batch["prompt_ids"], responses)
    advantages = compute_group_advantages(rewards)            # 5. Group Advantage
    new_logps = compute_log_probs(policy, batch["prompt_ids"], responses)          # 6. 当前 Policy
    loss = compute_policy_loss(new_logps, old_logps, advantages)                   # 7. GRPO 或 CISPO Loss
    optimizer.zero_grad(); loss.backward()                    # 8. 更新
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); optimizer.step()
```

这是教学流程，不是可以直接上生产的 RL Trainer。要注意五点：

1. **Old Policy 必须对应真正生成这批 Response 的 Policy。** 如果 Rollout 用的是 Policy Version 10，而计算 `old_logps` 用了 Version 11，Ratio 的分母就不对。更可靠的做法是在 Rollout 时保存 Log-prob，或保证 Old Policy Snapshot 与 Rollout 版本完全一致。
2. **不要把 Reference Log-prob 和 Old Log-prob 混为一谈**：Old Log-prob → Importance Sampling；Reference Log-prob → KL Regularization。
3. **正确处理 EOS、Padding 和 Truncation。** Response `Token 1, Token 2, Token 3, EOS, PAD, PAD` 的 Action Mask 是 `[1, 1, 1, 1, 0, 0]`；不处理 Mask，Padding Token 会错误地参与 Advantage、KL 和 Policy Loss。
4. **多个 Optimization Epoch 时，Old Policy 不能悄悄变成当前 Policy。** 它在 Rollout 时就固定了；每个 Mini-batch / Epoch 的 Ratio 都相对于这个 Rollout Policy 计算。
5. **Rollout 与 Training 要同步。** 使用异步 Rollout Worker 时，Worker 还在生成，Policy 可能已经更新；要记录 Policy Version、监控 Staleness，并设计合理的 Importance Sampling 或数据丢弃策略。

代码实现在 [`rl_pipeline.py`](../../minigpt/rl_pipeline.py)：`rollout()` 用冻结的 Snapshot 采样，在 `no_grad` 下记录 `old_logps`，连同 `ref_logps`、Reward `[B, G]`、Group Advantage `[N]`、Action Mask 和 Policy Version 一起放进 `RolloutBatch`；`update()` 相对固定的 `old_logps` 跑多个 Epoch；`policy_loss()` 在 Clipped Surrogate（PPO / GRPO）和 CISPO 之间切换。

## 6. Benchmark：如何证明 Reasoning Model 真的变好了？

只看 Training Loss 不够：SFT Loss 下降不代表推理准确率提高，Reward 上升不代表真实任务能力提高，Response 变长不代表推理更好，KL 变大不代表 Policy 更聪明。要从四个层面评估：

**模型质量。** Accuracy（最终答案）、Pass@1、Pass@k（k 次采样至少一次正确）、Reward、格式正确率、Self-Correction Rate、对未见过问题的泛化。8 次采样中 3 次正确时 Pass@8 = 1；Pass@1 取决于第一次采样。Pass@k 随 k 增大而上升，所以比较模型时必须固定采样次数、Temperature 和其他 Sampling 参数。

**训练稳定性。** Policy Loss、Reward 均值与标准差、KL、Entropy、Clip Fraction、Gradient Norm、Response Length。对 GRPO / CISPO 建议同时观察 Reward Mean、Reward Std、KL、Entropy、Clip Fraction 和 Response Length：Reward 一直上升而 Entropy 快速下降，可能说明模型越来越倾向少数固定输出；这不一定是坏事，但要检查是否发生了 Policy Collapse。

**推理性能。** TTFT、TPOT、Prefill 吞吐（Prompt Tokens/s）、Decode 吞吐（Output Tokens/s）、端到端延迟、KV Cache 峰值、并发请求数。**Reasoning Model 的输出 Token 比普通 Chat Model 多得多，所以不能只比较 Decode Tokens/s。** 模型 A：准确率 90%，输出 2,000 个 Token；模型 B：92%，5,000 个（2.5 倍）：在成本敏感的推理系统中，A 的"准确率 / Token 成本"可能更好。推荐同时报告 **Accuracy**、**每个正确答案的 Token 数** 和 **每个正确答案的延迟**。

## 7. Intel XPU：训练系统的执行与优化

分三个阶段：Rollout（生成推理 Response）、Reward Evaluation（Verifier / RM / PRM 打分）、Policy Training（Loss、Backward、Optimizer）。

**Rollout 是推理瓶颈。** 每生成一个 Token：计算 $Q_t = X_t W_Q$、$K_t = X_t W_K$、$V_t = X_t W_V$，在 $\text{Attention}(Q_t, K_\text{cache}, V_\text{cache})$ 中读取 KV Cache，再经过 FFN / MoE 生成下一个 Token。Intel Xe 上：DPAS 执行 Transformer GEMM；GRF 保存 Q / K / V Tile 和 Accumulator；Subgroup 协作执行 Attention；SLM 用于 Workgroup 内数据复用；Global Memory 保存权重和 KV Cache。长 CoT 让 KV Cache 随 Token 不断增长，主要优化方向是 GQA / MQA、Paged KV Cache、Continuous Batching、Flash Decoding 和 Speculative Decoding。

**Reward Evaluation。** 对 `responses [64, 4096]`，独立的 Reward Model 给出 `reward_logits [64, 1]`；PRM 是 `step_hidden [64, 6, 256]` → `step_rewards [64, 6]`，可能需要额外一次 Transformer Forward，也可能只用一个小的 Reward Head。**如果 Verifier 能用程序直接判断答案，就不需要启动 Reward Model**：数学题比较标准答案或做符号验证，代码题运行 Unit Test，格式题做 JSON Schema 校验，逻辑题用可执行规则检查。这既省计算，也避免了 Learned Reward Model 的误判。

**Policy Training。** Logits → Log-prob → Loss → Backward → Gradient；主要计算是 Attention、FFN / MoE、LM Head 和 Gradient 的 GEMM，以及 Optimizer State 更新。DPAS 能加速合适的矩阵乘法，但不是所有 RL 操作都是 GEMM：

| 操作 | 主要计算类型 |
|---|---|
| QKV Projection、FFN | GEMM |
| Attention | GEMM + Reduction |
| Router | GEMM + Top-k |
| Log-softmax | Reduction |
| Ratio | Elementwise Exp |
| Clipping | Elementwise |
| Advantage Normalization | Reduction |
| Policy Loss | Elementwise + Reduction |

**为什么 Kernel Fusion 重要（GRF、SLM）。** 对 `[64, 4096]` 的 `new_logps, old_logps, advantages, mask`，朴素实现会启动六个 Kernel（`new - old`、`exp`、`clamp`、乘 Advantage、乘 Mask、Reduction），每个都读写 Global Memory。融合后只读一次四个输入，在寄存器里算 Ratio、Clipped Weight、乘 Advantage 和 Mask，再 Reduce，最后写一个 Loss：Global Memory 流量和 Kernel Launch 都减少。但 Fusion 不能无限扩大：Tile 太大会增加 GRF Pressure，寄存器压力过高会降低 Occupancy，Reduction 要设计好 Subgroup / Workgroup 协作，SLM 占用过多会减少同时驻留的 Workgroup。这和 vLLM XPU FMHA、KV Tile、Split-KV 的优化原理一致：性能不仅取决于 FLOPs，还取决于 Data Movement、Register 使用和 Workgroup Scheduling。

## 8. Benchmark 实验设计：公平比较 Dense、LoRA、MoE 和 Reasoning RL

**实验 A：模型质量。** 固定 Tokenizer、评测集、Prompt Template、Temperature、Sampling 配置和最大输出 Token 数；比较 Base、SFT、DPO、GRPO、CISPO 的 Accuracy、Pass@1、Pass@8 和平均输出 Token 数。不能预先假设 DPO、GRPO、CISPO 按某个顺序提高，必须在相同数据和 Evaluation Protocol 下实测。

**实验 B：训练效率。** Training Samples/s、Generated Tokens/s、Training Tokens/s、峰值显存、设备利用率、训练时间、每设备小时的 Reward 提升；分别记录 Rollout 和 Training 的时间：$T_\text{total} = T_\text{rollout} + T_\text{reward} + T_\text{training}$。如果 Rollout 占 70% 的时间，只优化 Policy Backward 不可能带来很大的端到端加速。

**实验 C：推理效率。** 固定模型、Batch、Prompt 和输出长度，测 TTFT、TPOT、Decode Tokens/s、KV Cache 峰值、并发请求数、端到端延迟，再在 CoT 长度 512 / 1,024 / 2,048 / 4,096 / 8,192 上测，观察长 Context 对 KV Cache、Memory Bandwidth 和 Decode 吞吐的影响。

**正确地测量。** PyTorch XPU 是异步执行的：

```python
for _ in range(10):                     # Warm-up
    output = model(input_ids)
torch.xpu.synchronize()
start = time.perf_counter()
for _ in range(100):
    output = model(input_ids)
torch.xpu.synchronize()
print("Average latency:", (time.perf_counter() - start) / 100)
```

没有 `torch.xpu.synchronize()`，CPU 可能只测到 Kernel 提交的时间。正式 Benchmark 还要固定 Warm-up 次数和输入 / 输出 Shape、多次重复测量、报告 Median 和 P95，并记录精度（BF16 / FP16 / FP8）以及模型、驱动、PyTorch、vLLM 和 Kernel 版本。

## 9. Capstone：从 MiniGPT 到 Reasoning Model

1. **Base Model**：加载预训练 Checkpoint，检查 Tokenizer / Vocab 兼容性，跑 Baseline 评测。
2. **Reasoning SFT**：准备推理数据、Chat Template 和 Assistant Label Masking，训练 SFT 模型。
3. **Preference Alignment**：构造 Chosen / Rejected 数据，实现 DPO Loss，训练并评测。
4. **Reasoning RL**：多 Response Rollout、Verifier、Group Advantage、GRPO、CISPO。
5. **Performance**：Rollout 吞吐、Policy Training 吞吐、KV Cache 显存、Accuracy / Pass@k、XPU Kernel Profile。

先在小规模 MiniGPT 上（CPU / CUDA / XPU）跑通算法正确性，再扩大模型和 Sequence Length；在大模型上调试 Reward、Mask、Ratio 和 Advantage 要困难得多。

## 10. 最终测试（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | Old Policy 和 Reference Policy 的主要区别？ | Old Policy 提供 Importance Sampling 的分母，Reference 提供 KL / Reference Regularization |
| 2 | GRPO 中 B = 8、G = 4，Flatten 后的 Response Batch Size？ | 32 |
| 3 | Rollout 用 Version 10，Old Log-prob 用 Version 11，有什么问题？ | Ratio 的分母不再对应真正生成这批 Response 的 Policy |
| 4 | 为什么 Reasoning RL 的端到端性能不能只看 Policy Backward？ | Rollout、Reward Evaluation 和 Training 都要花时间 |
| 5 | 在 Intel Xe 上，DPAS 最适合加速哪类操作？ | Transformer GEMM |
| 6 | 为什么 Benchmark Reasoning Model 时要固定输出长度 / Sampling 配置？ | 为了公平比较准确率和推理成本 |

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

任务和模型沿用 [Phase 05](part6_phase05_reasoning.md)：三位数加法 `计算：a+b=？`，留出 300 道三位数和 200 道四位数题；RL 起点是 160 步的 CoT 模型（Greedy 41.0%）。RL：300 轮 × 4 道题 × G 8（≤ 80 个 Token），2 个 Epoch，lr 1e-5，ε 0.2，采样和 Log-prob 都用 T 0.7，Verifier Reward。DPO：从 600 道 RL 题 × 8 个 On-policy 样本构造 599 对（Chosen = 一个正确样本，没有正确样本时用参考 CoT；Rejected = 一个错误样本），300 步 × 8 对。Pass@k：100 道题、每题 T 0.7 采样 8 次，用无偏估计 $1 - \binom{n-c}{k}/\binom{n}{k}$。

**Benchmark A：质量与成本**（Greedy 准确率；Token 数和 ms 指每条 Greedy 回答，Batch 1）：

| 模型 | 三位数 | 四位数 | Pass@1 | Pass@8 | Token 数 | Token / 正确答案 | ms / 正确答案 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base：Part 3 SFT，无任务数据 | 0.0% | 0.0% | 0.0% | 0.0% | 79.3 | — | — |
| SFT 直接回答，3,000 步 | 80.3% | 0.0% | 76.4% | 97.0% | 4.7 | **5.8** | **11.6** |
| SFT CoT，3,000 步 | **100.0%** | 0.0% | **99.9%** | **100.0%** | 43.6 | 43.6 | 63.3 |
| SFT CoT，160 步（RL 起点） | 41.0% | 0.0% | 14.6% | 60.0% | 43.8 | 106.8 | 153.2 |
| + DPO，β 0.1，lr 1e-5 | 1.7% | 0.0% | 0.9% | 3.0% | 45.3 | 2720.0 | 3924.6 |
| + DPO，β 0.5，lr 1e-6 | 44.7% | 0.0% | 14.0% | 56.0% | 43.8 | 98.1 | 139.2 |
| + GRPO，Outcome Reward | 37.3% | 0.0% | 23.2% | 63.0% | 44.0 | 117.8 | 171.3 |
| + GRPO，**Outcome + Step 级 Process** | **53.0%** | 0.0% | **31.2%** | **78.0%** | 43.9 | 82.8 | 124.2 |
| + CISPO，Outcome Reward | 23.0% | 0.0% | 11.8% | 46.0% | 43.9 | 190.7 | 282.3 |

**Benchmark B：训练效率**（每轮墙钟时间的占比；提升 = 相对 41.0% 起点的 Greedy 准确率百分点）：

| 方法 | 轮数 × 样本 | Rollout Decode | Reward | log π_old / π_ref | 训练 | 总时间 | 提升 | 点 / 分钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO，Outcome | 300 × 32 | 56% | 0% | 9% | 34% | 4.0 分钟 | −3.7 | −0.9 |
| GRPO，Outcome + Process | 300 × 32 | 55% | 0% | 10% | 34% | 3.9 分钟 | **+12.0** | **+3.0** |
| CISPO，Outcome | 300 × 32 | 54% | 0% | 11% | 35% | 4.0 分钟 | −18.0 | −4.5 |
| DPO，β 0.5，lr 1e-6（偏好对来自 4,800 个样本） | 300 × 8 对 | 61%（构造偏好对） | 0% | — | 39% | 1.8 分钟 | +3.7 | +2.0 |
| PPO + Critic | 20 × 32 | 46% | 0% | 11% | 42% | 每轮 0.95 秒（GRPO 0.80） | | |

**Benchmark C：推理**（Dense SFT 模型，fp32，KV Cache；Warm-up 后计时 20 / 50 次）：

| Batch | Context | TTFT Median / P95 | TPOT Median / P95 | KV Cache |
|---:|---:|---:|---:|---:|
| 1 | 64 | 3.65 / 3.67 ms | 1.36 / 1.38 ms | 0.13 MiB |
| 1 | 448 | 8.81 / 8.95 ms | 1.71 / 1.73 ms | 0.88 MiB |
| 8 | 64 | 8.38 / 8.48 ms | 2.01 / 2.04 ms | 1.02 MiB |
| 8 | 256 | 20.07 / 20.44 ms | 2.43 / 2.45 ms | 4.02 MiB |
| 8 | 448 | 104.66 / 106.71 ms | 2.39 / 2.42 ms | 7.02 MiB |

![part6 exp06 integrate & benchmark](../figures/part6_exp06_integrate_benchmark.png)

| 小节 | 实测 |
|---|---|
| §1 角色 | Policy 5.44 M 参数，fp32 训练状态 83.0 MiB（权重、梯度、AdamW 的 m 和 v）；Reference 冻结 20.8 MiB；π_old 不占空间：它的 Log-prob `[N, R]` 在 Rollout 时就存下了。模型显存：DPO 和带 Verifier 的 GRPO / CISPO 103.8 MiB，带 Reward Model 和 Critic 的 PPO 207.6 MiB，β 0 的 GRPO 83.0 MiB |
| §2 Shape | q `[2, 16, 256]`，k / v 各 `[2, 16, 64]`：用 GQA（8 个 Query Head、2 个 32 维 KV Head）时 QKV Projection 宽 384，不是课程里的 768 |
| §3 Batch | 8 道题 × G 4 的真实 Rollout：ids `[32, 73]`，actions / mask / old / ref log-prob `[32, 45]`，rewards `[8, 4]`，advantages `[32]`；只取 Response 的 Log-prob 与完整 `[32, 73, 6400]` Log-softmax 的切片完全相等，只占它 57.0 MiB 的 1/10,382；Response 网格中 0.9% 是 Padding，每条 Response 都以 EOS 结尾 |
| §4 一条 Pipeline | `rl_pipeline.update` 与 Phase 05 内联的 GRPO、CISPO 更新得到**逐位相同的权重**；完整的 Phase 05 RL 运行结果也精确复现（37.3 / 53.0 / 23.0%） |
| §5.1 | 课程循环在没有 `no_grad` 的情况下、用同一组权重算 `old_logps`：ρ = exp(new − old) 的梯度为 ρ(∇new − ∇old) = 0，GRPO 的梯度范数是 **4.8e-9** 而不是 0.486；CISPO 不受影响（它的 Weight 已经 Detach） |
| §5.2 | 每次 Rollout 训练 8 个 Epoch：π_old 固定在 Rollout 时，1.65% 的 Token 被 Clip；每个 Epoch 前重新计算 π_old 时为 **0.00%**：Ratio 每次都从 1 重新开始，Clip 从不起作用 |
| §5.3 | β 0.1，100 轮后每条序列的 KL(π_θ ‖ π_start)：对 π_ref 的 KL 0.62；误把 KL 算到 π_old 上是 **1.66**，与不加 KL（β 0：1.57）一样 |
| §5.4 | 这个任务上不加 Action Mask 的梯度与正确梯度的余弦相似度是 0.985：只有 0.9% 的 Padding，所有 Response 都接近 44 个 Token；Response 长度差别越大，误差越大 |
| §5.5 | 用 k 个版本之前的 Policy 生成的 Rollout，Ratio 相对生成它的 Snapshot：被 Clip 的 Token 0.70%（k 1）、2.96%（k 4）、4.10%（k 32），最大 ρ 达 34 |
| §6 Pass@k | 课程例子 8 次中 3 次正确：Pass@8 1.000，Pass@1 0.375，Pass@4 0.929。同一个模型、三个温度：T 0.3 / 0.7 / 1.0 时 Pass@1 为 30.2 / 14.6 / 5.9%，Pass@8 为 63 / 60 / 37%；Greedy 41.0% |
| §7 执行 | CPU Self Time：Rollout Decode 中 GEMM 20%、copy / cat / index 21%、Elementwise 及其他 56%；Policy Update 中 GEMM 37%（仅 `mm` 就占 35%）。`[512, 4096]` 上的 Policy Loss：7 个全尺寸中间结果 0.46 ms，用 In-place 只留 2 个中间结果 0.30 ms，数值相同 |

结论：
- **一条 Pipeline 就够了。** PPO、GRPO、CISPO 共享 Rollout、Log-prob 和 Reward 代码，只有 Advantage 和 Loss 不同。整合后的 `RolloutBatch` + `update` 路径精确复现了 Phase 05 的每一次运行；DPO 则用同一批 Rollout 构造的偏好对接入。
- **这里 Process Reward 明显最好**：从 41.0% 起点到 Greedy 53.0%、Pass@8 78.0%，"每分钟准确率提升"也最高（+3.0 点 / 分钟）。只用 Outcome 的 GRPO 最后低于起点（37.3%），但 Pass@1 从 14.6% 升到 23.2%：RL 先让采样分布变尖锐，之后才改变 Greedy 答案。CISPO 最低（23.0%）。
- **DPO 的学习率决定一切。** lr 1e-5（β 0.1）时两个 Log-probability 都在下降，300 步后每条回答的 Chosen 降了 12.7 nats、Rejected 降了 17.7 nats：Margin 在变大，模型却把任务忘了（1.7%）。lr 1e-6、β 0.5 时训练稳定，略有提升（44.7%）。
- **CoT 要花 Token。** 课程里 A 与 B 的例子实测：CoT 达到 100.0%，但每个正确答案要 43.6 个 Token、63.3 ms；直接回答 80.3%，只要 5.8 个 Token、11.6 ms。有准确率下限时 CoT 胜出；按每个正确答案的 Token 计，直接回答便宜 7.5 倍。
- **Rollout 占主导。** 每轮 GRPO / CISPO 中 Decode 占 54–56%，Verifier 0%，更新 34–35%；PPO 的 Critic 让每轮多 19%。只优化 Backward，端到端最多快约 1.5 倍。
- **这些陷阱都是静默的。** 没有 Detach 的 `old_logps` 让 GRPO 梯度为零却不报错，重新计算 π_old 会关掉 Clip，对 π_old 的 KL 什么也没约束；它们都不会崩溃，只会在指标里体现。
- **推理和训练的扩展方式不同。** 这里 TPOT 几乎不随 Context 增长（Batch 1 时 1.36 → 1.71 ms），而 Batch 8、448 个 Token 的 Prompt 让 TTFT 从 8.4 ms 涨到 104.7 ms：在这台 CPU 上 Prefill 变成计算受限，Decode 仍受每步固定开销限制。GQA 让 KV Cache 保持在每个 Token 2 KiB。

## 下一步：[Part 7 / Phase 01 — 架构演进](part7_phase01_architecture_evolution.md)

Part 6 完成：偏好对齐、DPO、PPO、GRPO、CISPO、推理训练，以及它们的整合与 Benchmark。课程的下一步是 Part 7：高级 Reasoning Model 架构与训练（DeepSeek-R1 式的 GRPO 推理、Process Supervision、Self-Verification，以及长 CoT 对 KV Cache、MTP 和 Decode Kernel 的影响）。
