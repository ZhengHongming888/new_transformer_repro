[English](../english/part5_phase05_evaluation.md) | **中文**

# Part 5 / Phase 05 — 模型评估与性能对比

> 对应实验：[`part5_exp05_evaluation.py`](../../experiments/part5_phase5_evaluation/part5_exp05_evaluation.py)，运行结果：[`part5_exp05_evaluation.log`](../../result_logs/part5_exp05_evaluation.log)。
> 比较本 Part 构建的四个模型：Dense（Part 3 的 Full Fine-Tuning）、LoRA（[Phase 02](part5_phase02_lora.md)）、MoE（[Phase 03](part5_phase03_moe.md)）和蒸馏得到的 Student（[Phase 04](part5_phase04_distillation.md)），全部在同样的 935 条验证对话、Tokenizer、Prompt 和序列长度下，在 CPU 上单独运行。

整个 MiniGPT 项目的最后一个阶段，回答 LLM Engineering 中一个非常重要的问题：**同样的数据集、硬件和评估条件下，Dense、LoRA、MoE、Distillation，究竟哪个更好？**不能只看参数量，也不能只看 Training Loss，要从模型质量、显存、计算量、延迟和硬件效率几个维度评价。

## 1. 统一的 Benchmark 设置

```text
same evaluation dataset (same tokenizer / prompts / sequence length)
  → dense (standard FFN) | LoRA (base + adapter) | MoE (router + experts) | distilled (small student)
  → benchmark & evaluation: quality · memory · latency · throughput · hardware utilisation
```

所有模型必须使用一致的测试条件，例如不能让 Dense 用 Batch Size 1、MoE 用 Batch Size 16，然后直接比较 Latency。

## 2. 指标 1 — 参数量

`d_model = 256, d_ff = 1024, n_layers = 4, vocab_size = 6400`，MHA + Dense FFN（不含 Bias）：

$$P_{FFN} = d_{\text{model}}d_{ff} + d_{ff}d_{\text{model}} = 2 \times 256 \times 1024 = 524{,}288,\qquad P_{FFN,\text{total}} = 4 \times 524{,}288 = 2{,}097{,}152$$

改成 `num_experts = 8, top_k = 2`：每层 $P_{\text{experts}} = 8 \times 524{,}288 = 4{,}194{,}304$，四层 $16{,}777{,}216$，但每个 Token 只激活 $P_{\text{active}} = 2 \times 524{,}288 = 1{,}048{,}576$。**MoE 的总参数可以远大于 Dense，但每个 Token 不需要激活全部 Expert。**Router 参数也要计入总参数。

```python
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}
```

LoRA 重点看：总参数（Base + Adapter）、可训练参数（通常只有 Adapter）、冻结参数（Base）。MoE 重点看：Expert 总参数、每个 Token 激活的 Expert 参数、Router 参数。不要把激活参数当成实际的 Weight 显存：即使某个 Token 只用两个 Expert，所有 Expert 的权重通常都要存储。

## 3. 指标 2 — 显存

参数量不等于训练显存：要分别考虑 Weight、Gradient、Optimizer State、Activation，以及临时 Workspace / 通信 Buffer。FP32 权重、FP32 梯度加 AdamW 时：

| 组件 | 每个参数的字节数 |
|---|---:|
| FP32 Weights | 4 |
| FP32 Gradients | 4 |
| Adam 一阶矩 | 4 |
| Adam 二阶矩 | 4 |
| 合计 | 16 |

$M_{\text{training}} \approx 16P$ 字节；1 亿参数 ≈ 1.6 GB，不含 Activation、Workspace 和框架开销（BF16 混合精度的内存布局不同，不能简单按 16 字节计算）。LoRA 能省训练显存，是因为 Base 不需要保存 Weight Gradient，也不用为冻结参数维护 AdamW State；但冻结的权重仍在内存中，为计算 LoRA 梯度也仍要保留一部分 Activation。MoE 的 $M_{\text{weights}} \propto P_{\text{total}}$：top-2 降低的是每个 Token 的激活计算量，不是存储的权重。

## 4. 指标 3 — Perplexity

$$PPL = e^{\text{Loss}}$$

| 模型 | Validation Loss | Perplexity |
|---|---:|---:|
| Dense | 2.00 | 7.39 |
| LoRA | 1.75 | 5.75 |
| MoE | 1.60 | 4.95 |
| Distilled | 1.85 | 6.36 |

（用于说明计算方式的假设数据，例如 $e^{2.00} = 7.39$、$e^{1.60} = 4.95$；越低越好。）Perplexity 只能在可比较的评估集和 Tokenizer 下解释；SFT 模型的 Perplexity 应在 Assistant 回答的验证集上计算；Perplexity 低不代表 Instruction Following 更好；蒸馏得到的模型也不一定比 Teacher 好。

```python
@torch.no_grad()
def evaluate_perplexity(model, loader, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for input_ids, labels in loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        logits = model(input_ids)
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        loss_sum = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
                                   ignore_index=-100, reduction="sum")
        valid_tokens = (shift_labels != -100).sum()
        total_loss += loss_sum.item()
        total_tokens += valid_tokens.item()
    mean_loss = total_loss / max(total_tokens, 1)
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss)}
```

`reduction="sum"` 很重要：不同 Batch 的有效 Token 数不同，直接平均 Batch Loss 会让短序列和长序列权重相同。Token 级平均是 $L = \frac{\sum_b \text{Loss}_b^{\text{sum}}}{\sum_b N_b^{\text{valid}}}$。

## 5. 指标 4 — Prefill 与 Decode 延迟

- **Prefill** 一次处理整个 Prompt 并生成 KV Cache：`[B, T_prompt, d_model]` → Attention + FFN → KV Cache。$B = 8, T = 512$ 时 Dense FFN 的计算量约为 $\text{FLOPs}_{FFN} \approx 4BTd_{\text{model}}d_{ff}$（一次乘加计 2 FLOPs，忽略 Bias 和激活函数）。
- **Decode** 每一步处理一个新 Token，读取历史 KV Cache：`[B, 1, d_model]`，$\text{FLOPs}_{FFN} \approx 4Bd_{\text{model}}d_{ff}$；实际延迟还受内存带宽、Batch Size 和 Kernel 效率影响。

| 模型 | Decode 主要影响 |
|---|---|
| Dense | 常规 GEMM |
| LoRA | 未 Merge 时多两个小 GEMM |
| MoE | Router、Dispatch、Expert GEMM、Combine |
| Distilled | Student 更小，通常权重和计算都更少 |

即使激活 FLOPs 更低，MoE 也可能因为 Dispatch、小 GEMM 和 Expert 负载不均而拿不到预期的延迟优势。

## 6. 指标 5 — 吞吐量

要测：Prefill 吞吐（Prompt Tokens / 秒）、Decode 吞吐（生成 Tokens / 秒）、端到端延迟、TTFT（首 Token 时间）和 TPOT（每个输出 Token 的时间）。实际 Serving 还要固定 Batch Size、Prompt 长度、输出长度、并发请求数、KV Cache 配置、精度和 Warm-up 次数。

```python
@torch.no_grad()
def benchmark_forward(model, input_ids, device, warmup=10, iterations=50):
    model.eval()
    for _ in range(warmup):
        _ = model(input_ids)
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        _ = model(input_ids)
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {"avg_latency_ms": elapsed * 1000 / iterations}
```

必须 `synchronize()`，因为 GPU / XPU 是异步执行的：Python 发起 Kernel 之后 CPU 会立即继续，而设备上的 Kernel 可能还没完成，不同步测到的就不是设备真正的执行时间。这个例子测的是固定输入下的 Forward 延迟，不等于完整的自回归 Decode 延迟，也不包含 Serving Scheduler 的开销。

## 7. Intel Xe：如何分析四种模型

| 组件 | Dense | LoRA | MoE | Distilled |
|---|---|---|---|---|
| DPAS | Dense GEMM | Base + 小 GEMM | Expert GEMM | 较小的 GEMM |
| GRF | Tile / Accumulator | 额外的 LoRA 中间结果 | Routing / Expert Tile | 较小的工作集 |
| SLM | 特定的 Tile 共享 | 取决于 Kernel | Token / Expert 协作 | 取决于 Kernel |
| Subgroup | GEMM / Softmax | GEMM / 逐元素 | Top-k / Reduction | GEMM / Softmax |
| Memory BW | Weight / KV | Base Weight / Adapter | Expert Weight / Dispatch | 较少的 Weight |

**FLOPs 减少不一定意味着 Kernel 延迟减少。**Dense FFN 是一个大 GEMM `[4096, 256] × [256, 1024]`，DPAS 可以用较大的 Tile 提高利用率；MoE 把 Token 分到 8 个更小、不均匀的 GEMM（`[1024, 256]`、`[900, 256]`、`[800, 256]` …），影响 DPAS Tile 利用率、Workgroup 调度、内存访问模式、GRF 压力和 Kernel Launch 开销。所以 MoE 的优化重点也包括 Token Permutation、Grouped GEMM 和 Load Balancing。这些是架构层面的分析方向；某个 Xe Kernel 是否采用特定的 SLM 或 DPAS 映射，需要结合实际 Kernel 源码和 Profiler 验证。

## 8. 最终的对比框架

| 评估项 | Dense | LoRA | MoE | Distilled |
|---|---|---|---|---|
| 总参数 | 基准 | 接近 Base | 通常较大 | 较小 |
| 可训练参数 | 全量 | 少量 Adapter | 取决于训练方式 | Student 全量 |
| Weight 显存 | 基准 | 接近 Base | 可能较大 | 通常较小 |
| 训练成本 | 较高 | 通常较低 | 取决于 Expert 数量 | Teacher + Student |
| 推理计算 | 基准 | Merge 后接近 Base | 激活计算可以降低 | 通常较低 |
| Routing 开销 | 无 | 无 | 有 | 无 |
| 部署复杂度 | 低 | Adapter 管理 | 较高 | 低 |

没有绝对的赢家：低成本适配已有大模型选 LoRA；扩大容量同时控制激活计算选 MoE；部署更小的模型选 Knowledge Distillation；简单、稳定的 Baseline 仍然是 Dense Transformer。

## 9. Benchmark 报告

| 指标 | Dense | LoRA | MoE | Student |
|---|---:|---:|---:|---:|
| 总参数、可训练参数、Weight 显存、Validation Loss、Perplexity、Prefill 延迟、Decode TPOT、Tokens / 秒 | — | — | — | — |

（课程给的模板；建议先用相同的 BF16 精度、Batch Size 和序列长度测试，再分别测各模型的最佳配置。）第 11 节给出实测结果。

## 10. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | 8 个 Expert、Top-2，Weight 显存是否只需存 2 个 Expert？ | 不是：通常要存全部 Expert |
| 2 | LoRA Merge 后，推理还需要单独的 LoRA Branch 吗？ | 不需要：$W_{\text{merged}} = W + \frac{\alpha}{r}BA$ 就是普通 Linear |
| 3 | GPU / XPU Benchmark 为什么要 Synchronize？ | 避免异步执行导致计时不准确 |
| 4 | MoE 激活 FLOPs 更低，是否一定比 Dense 快？ | 不一定：Dispatch、Grouped GEMM、内存访问和负载不均都可能抵消优势 |
| 5 | Perplexity 越低是否意味着 Instruction Following 一定越好？ | 不是 |

课程以学习路线回顾收尾：Part 1 从零构建 MiniGPT（Transformer、MHA、GQA、RoPE、KV Cache、推理），Part 2 预训练，Part 3 SFT，Part 4 LoRA / MoE / 蒸馏，Part 5 整合与评估；并提醒：设计完路线不等于项目已经验证，必须真正跑通训练、保存 Checkpoint 和 Benchmark。本仓库的每一部分都已实际运行；建议的下一步是在 Intel XPU 上端到端跑同样的流程，并用 PyTorch Profiler 分析 DPAS、内存带宽、Kernel 延迟和利用率。

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU，16 线程，机器上没有其他任务）

模型：**Dense** = Part 3 的 Full Fine-Tuning（`outputs/minigpt_sft.pth`）；**LoRA** = Phase 02 最好的 Adapter（全部 7 个 Linear，r 16），包括 Merge 后（`part5_lora_merged.pth`）和未 Merge（Base + Adapter）；**MoE** = Phase 03 Upcycling 得到的 8 × d_ff 1024 top-2（`part5_moe_sft.pth`）；**Student** = Phase 04 蒸馏得到的 d_model 128 Student（`part5_student.pth`）。质量在 935 条验证对话（Assistant Token）和 500 篇预训练文档上评估；对话用 100 条留出第一轮做 Greedy 生成（≤ 160 个 Token）；延迟在 fp32 下用 KV Cache 测，TTFT / TPOT 的 Prompt 长度 128，取 3 次中最好的一次，Decode 64 步。

| 指标 | Dense | LoRA | MoE | Student |
|---|---:|---:|---:|---:|
| 总参数 | 5.44 M | 5.44 M（Merge 后） | 27.47 M | 1.77 M |
| 可训练参数（各自的训练方式） | 5.44 M | 0.35 M | 27.47 M | 1.77 M |
| 每个 Token 激活的参数 | 5.44 M | 5.44 M | 8.60 M | 1.77 M |
| Weight 显存 bf16（部署） | 10.4 MiB | 10.4 MiB | 52.4 MiB | 3.4 MiB |
| 训练状态（可训练参数 16 B + 冻结参数 4 B） | 83.0 MiB | 26.1 MiB | 419.2 MiB | 37.4 MiB（+ bf16 Teacher） |
| 每步保存的 Activation（8 × 512，bf16） | 778 MiB | 736 MiB | 1,022 MiB | 488 MiB |
| SFT val Loss / **Perplexity** | 1.975 / 7.21 | 2.949 / 19.08 | **1.848 / 6.35** | 2.070 / 7.93 |
| 预训练 Perplexity | 121.9 | 103.1 | 120.3 | 511.9 |
| Greedy 回答以 EOS 结束 / 100 | 83 | 85 | **88** | 80 |
| 回答含重复 8-gram / 100 | 52 | 61 | **39** | 49 |
| 身份回答（jingyaogong）/ 100 | 6 | 7 | 1 | 0 |
| Prefill 1 × 512 / 8 × 512 | 9.9 / 214 ms | 10.2 / 227 ms | 24.6 / 231 ms | **6.9 / 57 ms** |
| TTFT，1 × 128 Prompt | 5.5 ms | 5.5 ms | 12.8 ms | **3.3 ms** |
| Decode TPOT batch 1 / batch 8 | 1.49 / 2.35 ms | 1.53 / 2.35 ms | 2.60 / 6.25 ms | **1.08 / 1.97 ms** |
| Decode Tokens / 秒，batch 8 | 3,402 | 3,403 | 1,281 | **4,058** |
| Prefill GFLOP，8 × 512 | 53.2 | 53.2 | 79.0 | 18.8 |

![part5 exp05 evaluation](../figures/part5_exp05_evaluation.png)

| 章节 | 实测 |
|---|---|
| §2 | 课程的参数计算可以复现：524,288 / 2,097,152 / 4,194,304 / 16,777,216 / 1,048,576；本仓库的 SwiGLU FFN 每层 786,432。未 Merge 的 LoRA：总参数 5,794,048，可训练 352,256，冻结 5,441,792；MoE Router 8,192 个参数 |
| §4 | 课程的 `evaluate_perplexity`（Token 求和 / 有效 Token 数）对比「每个 Batch 平均再平均」：1.975 vs 1.975、2.949 vs 2.948、1.848 vs 1.848：这里结果一样，因为每个 Batch 4 条长对话的 Assistant Token 数相近；`PPL = e^loss` 与课程一致（e^2.00 = 7.39） |
| §5 FLOPs | 课程的 Dense FFN Prefill 估算 $4BTd\,d_{ff}$ = 每层 4.29 GFLOP 针对两个矩阵的 FFN；SwiGLU 有 3 个矩阵，为 6.44，`FlopCounterMode` 证实了这一点。MoE：每个 FFN 层 12.90 GFLOP（top-2 个全尺寸 Expert = 2 倍）。未 Merge 的 LoRA Prefill FLOPs +5.4% |
| §6 | 带 Warm-up 的 `benchmark_forward`：新模型第一次 Forward 11.8 ms，稳定后 10.0 ms；CPU 上不需要 `synchronize`（执行是同步的） |
| LoRA Merge 与否 | 质量完全相同（2.949）；未 Merge 时 TPOT 1.98 vs 1.53 ms（+29%），Prefill 8 × 512 265 vs 227 ms，每个 Decode 步 93 vs 37 个矩阵乘、806 vs 526 个 aten 算子 |
| 每个 Decode 步的算子（batch 1） | Dense 526 个 aten 算子 / 37 个矩阵乘；MoE 770 / 53，其中有 **48 个 `_local_scalar_dense`**（`MoEFFN.forward` 中的 `.item()`：8 个 Expert 计数，加上 2 个选中 Expert 各 2 个偏移 = 每层 12 个），这是主机端的往返，在 GPU / XPU 上每一步都会让设备同步；Student 518 / 37 |

发现：
- **正如课程所说，没有唯一的赢家，而实测说明了各自的位置**：MoE 质量最好（Perplexity 6.35 vs 7.21，循环最少、EOS 停止最多），代价是 5 倍的权重和 1.7–2.7 倍的延迟；蒸馏得到的 Student 最快也最小（权重少 3.1 倍，Decode 快 1.4 倍，批量 Prefill 快 3.8 倍），Perplexity 比 Dense 差 10%；LoRA 只训练了 6.5% 的参数，训练状态少 3.2 倍，但在这里明显是最弱的模型（19.08）；Dense 仍是均衡的 Baseline。
- **小 Batch 时延迟更多由字节数和 Kernel 数决定，而不是 FLOPs**：batch 1 时 Student 的 FLOPs 比 Dense 少 2.8 倍，Decode 只快 1.4 倍；MoE 的 FLOPs 是 Dense 的 1.5 倍，Decode 却慢 1.7 倍（batch 8 时 2.7 倍），因为它每个 Decode 步要做 53 个而不是 37 个矩阵乘，还有 48 次主机端 `.item()` 读取。只有在 8 × 512 Prefill 时 MoE 才接近 Dense（231 vs 214 ms），此时 Expert 的 GEMM 足够大。
- **部署时要 Merge LoRA**：Merge 后开销与 Dense 完全相同；未 Merge 时每个 Decode 步多出 56 个小 GEMM，FLOPs 只多 0.8–5%，TPOT 却多 29%。
- **Perplexity 不能说明一切**：Student 的 SFT Perplexity（7.93）接近 Dense，但预训练 Perplexity 是 512（除了 Teacher 的 Soft Target 带来的那部分，它没见过通用文本）；而且所有模型的 Greedy 回答仍有 39–61% 会循环：Instruction Following 的质量需要单独评估。
- **换到 GPU / XPU 上，MoE 的结果变化最大**：对 Expert 计数的主机读取会变成设备同步，而不均匀的各 Expert M（629–1,367 个 Token）会影响 DPAS Tile 利用率；Grouped GEMM、无同步的 Dispatch 是第一个值得用 Profiler 分析的优化方向。

## 下一步：[Part 6 / Phase 01 — 偏好对齐基础与 DPO](part6_phase01_preference_dpo.md)

课程的学习路线到这里结束：Part 1–5 全部完成，从零写 Transformer 到预训练、SFT、LoRA、MoE、蒸馏，以及对它们的统一 Benchmark。建议的 Capstone 是在 Intel XPU 上端到端运行同样的流程，并用 PyTorch Profiler 分析（DPAS、内存带宽、Kernel 延迟、利用率）。
