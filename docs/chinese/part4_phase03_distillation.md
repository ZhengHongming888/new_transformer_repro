[English](../english/part4_phase03_distillation.md) | **中文**

# Part 4 / Phase 03 — Knowledge Distillation（知识蒸馏）

> 对应实验：[`part4_exp03_distillation.py`](../../experiments/part4_phase3_distillation/part4_exp03_distillation.py)，运行结果：[`part4_exp03_distillation.log`](../../result_logs/part4_exp03_distillation.log)。
> Teacher：Part 3 的 SFT 模型 `outputs/minigpt_sft.pth`（544 万参数）。Student：129 万参数的 ModernGPT（d_model 128，2 层），Tokenizer 相同，在 [Part 3](part3_phase02_sft_training_loop.md) 的 SFT 数据上训练。

这是 Part 4 最后一个核心技术。LoRA 减少 Fine-Tuning 需要训练的参数；MoE 增加模型容量，同时让每个 Token 只激活部分 Expert；**Knowledge Distillation 把大模型学到的知识迁移到小模型。**本阶段的重点：为什么 Student 学习 Teacher 的输出分布，能比单纯学习 Ground Truth 得到更丰富的信息？

## 1. 为什么需要 Knowledge Distillation？

一个 Teacher Model（例如 32 B 参数，有较好的语言理解和生成能力）和一个 Student（例如 1 B），希望 Student 在 Teacher 的指导下学到更好的输出行为。当然可以直接训练 1 B 模型，但小模型的容量有限，训练数据和监督信号也可能不足。

传统的 Supervised Learning 使用 Ground Truth：输入 `What is the capital of France?`，目标 `Paris`，模型学习 $P(\text{Paris} \mid x) \rightarrow 1$，其他答案的概率尽量接近 0。但 Teacher 实际可能输出：

| 候选 | Teacher 概率 |
|---|---:|
| Paris | 0.85 |
| Lyon | 0.05 |
| Marseille | 0.03 |
| London | 0.02 |
| Other | 0.05 |

这个分布比单一的正确答案信息更丰富：Paris 最可能；Lyon 和 Marseille 也是法国城市；London 是城市但不在法国。Teacher 的概率分布包含了它对不同候选的相对判断。只学 Ground Truth，Student 只能看到正确答案；学 Teacher 的分布，还能学到 Teacher 对其他候选的判断。这就是 Knowledge Distillation 的基本动机。

## 2. Hard Label vs Soft Label

- **Hard Label**：传统 CrossEntropy，`target = torch.tensor([0])`；词表为 4 时 $y = [1, 0, 0, 0]$，只有一个正确类别。
- **Soft Label**：Teacher 输出 $P_T = [0.85, 0.05, 0.03, 0.07]$，Student 输出 $P_S = [0.60, 0.20, 0.10, 0.10]$。

Student 不再只学哪个类别正确，而是学习 Teacher 的完整概率分布，使 $P_S \approx P_T$。Teacher 提供了更丰富的训练信号。

## 3. 从模型结构理解 Distillation

Teacher 和 Student 都是 GPT 风格的 Decoder-only Transformer（Embedding → Transformer Blocks → Final Norm → LM Head → Logits）。例如：

| 参数 | Teacher | Student |
|---|---:|---:|
| 层数 | 32 | 8 |
| d_model | 4096 | 1024 |
| Attention Heads | 32 | 16 |
| Vocab Size | 6400 | 6400 |

Hidden Dimension 不同，但词表相同，所以 $\text{Logits}_T: [B, T, 6400]$ 和 $\text{Logits}_S: [B, T, 6400]$ 可以直接比较。**Teacher 和 Student 必须对齐词表的 Token ID，才能直接做 Logits Distillation。**Tokenizer 不同时，同一位置的 Logits 无法直接比较，需要额外设计词表映射或其他蒸馏方法。

## 4. Temperature

$$P_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\qquad \boxed{P_i^{(\tau)} = \frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}} = \mathrm{Softmax}\!\left(\frac{z_i}{\tau}\right)}$$

（这里用 $\tau$ 表示 Temperature，避免与序列长度 $T$ 混淆。）

| τ | Softmax | 结果 |
|---:|---|---|
| 1 | Softmax([4, 2, 1]) | [0.84, 0.11, 0.04] |
| 2 | Softmax([2, 1, 0.5]) | [0.63, 0.23, 0.14] |
| 0.5 | Softmax([8, 4, 2]) | [0.98, 0.02, 0.00] |

τ > 1 分布更平滑，τ < 1 更尖锐，τ = 1 是原始 Softmax。Distillation 通常用较高的 Temperature，因为 Teacher 的原始分布可能过于集中，其他 Token 的概率接近 0；提高 τ 后，Student 能看到更多候选 Token 之间的相对关系。

## 5. KL Divergence：衡量 Student 和 Teacher 的差距

$$\boxed{D_{KL}(P_T \parallel P_S) = \sum_i P_T(i)\log\frac{P_T(i)}{P_S(i)}} = \sum_i P_T(i)\log P_T(i) - \sum_i P_T(i)\log P_S(i)$$

第一项对 Student 是常数（Teacher 固定），所以最小化 KL 等价于最小化

$$\boxed{H(P_T, P_S) = -\sum_i P_T(i)\log P_S(i)}$$

**Knowledge Distillation 可以理解为：把 Teacher 的 Soft Distribution 当作目标，用 Cross Entropy 训练 Student。**例子：$P_T = [0.8, 0.2]$，$P_S = [0.6, 0.4]$：

$$D_{KL} = 0.8\log\frac{0.8}{0.6} + 0.2\log\frac{0.2}{0.4} \approx 0.0915$$

当 $P_S = [0.8, 0.2]$ 时 $D_{KL} = 0$。KL 不对称，$D_{KL}(P_T \parallel P_S) \ne D_{KL}(P_S \parallel P_T)$；通常用 Teacher → Student 的方向，因为希望 Student 去拟合 Teacher。

## 6. 为什么要乘以 τ²？

$P_T^{(\tau)} = \mathrm{Softmax}(z_T/\tau)$，$P_S^{(\tau)} = \mathrm{Softmax}(z_S/\tau)$，经典的 Hinton 蒸馏 Loss 是

$$\boxed{L_{KD} = \tau^2 D_{KL}(P_T^{(\tau)} \parallel P_S^{(\tau)})}$$

原因在于梯度尺度。令 $p_i^S = \mathrm{Softmax}(z_i^S/\tau)$：

$$\frac{\partial D_{KL}}{\partial z_i^S} = \frac{1}{\tau}(p_i^S - p_i^T)$$

在 Logit 差异有限时，$p_i^S - p_i^T$ 本身也大致按 $1/\tau$ 缩小，所以整体梯度大致按 $1/\tau^2$ 缩小。乘以 $\tau^2$ 可以在较高的 Temperature 下保持相对稳定的梯度尺度。这是一种补偿，不代表任何任务、任何 Temperature 下梯度都严格不变。

## 7. PyTorch 实现：Teacher → Student

`B = 2, T_seq = 128, vocab_size = 6400` 时 $\text{Logits}_T$ 和 $\text{Logits}_S$ 都是 $[2, 128, 6400]$，在每个 Token 位置上计算 KL。

```python
with torch.no_grad():                      # Step 1：Teacher Forward
    teacher_logits = teacher(input_ids)
student_logits = student(input_ids)        # Step 2：Student Forward（需要梯度）

temperature = 2.0                          # Step 3：Soft Probability
teacher_probs = torch.softmax(teacher_logits / temperature, dim=-1)
student_log_probs = torch.log_softmax(student_logits / temperature, dim=-1)

kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")   # Step 4
kd_loss = kd_loss * temperature**2
```

- Teacher 不更新参数，所以用 `torch.no_grad()`：不需要 Teacher 的梯度，也不需要保存它 Backward 所需的 Activation，可以减少显存。
- Student 用 `log_softmax`，因为 KL 需要 $\log P_S$，直接计算 Log Probability 比先 Softmax 再取 Log 更稳定。
- `F.kl_div(input, target)` 的参数顺序容易弄错：`input` 是 Student 的 Log Probability，`target` 是 Teacher 的 Probability，所以 `F.kl_div(student_log_probs, teacher_probs)` 计算的是 $D_{KL}(P_T \parallel P_S)$，不是反过来。

## 8. 完整 Distillation Loss：Soft Label + Hard Label

$$\boxed{L_{\text{total}} = \lambda L_{KD} + (1-\lambda) L_{CE}}$$

$L_{KD}$ 是 Teacher Soft Label Loss，$L_{CE}$ 是 Ground Truth Hard Label Loss，$\lambda$ 是蒸馏权重；例如 `alpha = 0.7, temperature = 2.0` 时 $L_{\text{total}} = 0.7L_{KD} + 0.3L_{CE}$。

```python
def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7):
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)                 # 1. Teacher Soft Probability
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)         # 2. Student Log Probability
    kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)   # 3. Soft-label KD Loss
    valid_mask = labels != -100                                                    # 忽略 labels == -100
    kd_loss = (kd_loss * valid_mask).sum() / valid_mask.sum().clamp_min(1)
    kd_loss = kd_loss * temperature**2
    ce_loss = F.cross_entropy(student_logits.reshape(-1, student_logits.size(-1)),   # 4. Hard-label CE Loss
                              labels.reshape(-1), ignore_index=-100)
    total_loss = alpha * kd_loss + (1 - alpha) * ce_loss                           # 5. 合并
    return total_loss, kd_loss, ce_loss
```

`valid_mask = labels != -100` 与之前的 SFT 直接相关：如果 SFT Dataset 把 User Prompt 的 Label 设为 -100，KD Loss 也只在 Assistant 目标位置上计算，Student 不会被要求在 User Prompt 位置上拟合 Teacher 的分布。也可以设计在所有位置上做 KD 的训练方式，但需要明确自己的监督目标。**代码假设 Teacher 和 Student 使用相同的 Tokenizer 和序列位置，并且 labels 已经完成了 Causal LM Shift。**Tokenizer 或 Chat Template 不同时，需要先解决 Token 对齐。

**关于 `reduction="batchmean"`**：Logits 为 `[B, T, V]` 时，PyTorch 会把所有非 Batch 维度的 KL 加起来再除以 Batch Size，这不等于按有效 Token 平均。所以有 `-100` Mask 时，上面的实现用 `reduction="none"`，对词表维度求和，用 Mask 过滤，再除以有效 Token 数，与 SFT CrossEntropy 的 Token 平均口径一致。

## 9. Distillation Training Loop

```python
teacher.eval()
student.train()
for p in teacher.parameters():           # Teacher 不能被训练
    p.requires_grad = False
optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)

for input_ids, labels in train_loader:
    input_ids, labels = input_ids.to(device), labels.to(device)
    with torch.no_grad():
        teacher_logits = teacher(input_ids)              # Teacher Forward
    student_logits = student(input_ids)                  # Student Forward
    loss, kd_loss, ce_loss = distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    optimizer.step()
```

两个模型都要 Forward，只有 Student 要 Backward：Teacher = Forward、无梯度、无 Optimizer；Student = Forward、Backward、Optimizer Update。Teacher 可以是训练好的 Base Model 或 SFT Model，Student 可以是更小的 MiniGPT；如果 Teacher 会遵循指令，Student 也可以通过蒸馏学到 Instruction Following 的行为。

## 10. Hidden-State Distillation：不只学习最终输出

Logits Distillation 只要求 $\text{Logits}_S \approx \text{Logits}_T$；**Hidden-State Distillation** 还希望中间层表示也接近，$H_S \approx H_T$。Teacher 32 层、宽 4096，Student 8 层、宽 1024 时，$H_T: [B, T, 4096]$ 和 $H_S: [B, T, 1024]$ 不能直接计算 MSE，于是加一个 Projection $W_P \in \mathbb{R}^{1024\times4096}$：$H_{T,\text{projected}} = H_T W_P^T: [B, T, 1024]$，$L_{\text{hidden}} = \mathrm{MSE}(H_{T,\text{projected}}, H_S)$。

```python
projection = nn.Linear(4096, 1024, bias=False)
projected_teacher = projection(teacher_hidden)
hidden_loss = F.mse_loss(student_hidden, projected_teacher)
```

Projection 本身也要训练。Teacher 的哪一层对应 Student 的哪一层需要设计，例如 Teacher 第 4 / 8 / 12 / 16 层 → Student 第 1 / 2 / 3 / 4 层；实际方法还会用不同的层映射、多个 Teacher 层、Attention Map 或 Feature Relation。Loss 扩展为

$$L = \lambda_1 L_{KD} + \lambda_2 L_{CE} + \lambda_3 L_{\text{hidden}}$$

## 11. 从 GPU / XPU 执行理解 Distillation

例子：Teacher 32 层、d_model 4096、BF16；Student 8 层、d_model 1024、BF16；Batch 8、序列长度 512、词表 6400。Teacher 执行 Embedding、32 个 Block、Final Norm 和 LM Head，但不需要 Backward，所以不保存完整的 Backward 计算图；Student 执行 8 个 Block 的 Forward 和 Backward，以及 Optimizer Update。

| 组件 | Teacher | Student |
|---|---|---|
| Parameters | 需要 | 需要 |
| Gradients | 不需要 | 需要 |
| Optimizer States | 不需要 | 需要 |
| Forward Activations | 可及时释放 | 要为 Backward 保存 |
| Logits | KD 需要 | KD 需要 |

Teacher Logits 可以及时转换成 Soft Probability 并释放中间数据，但 Logits 本身仍然很大：

$$\text{Memory}_{\text{logits}} = B \times T \times V \times S = 8 \times 512 \times 6400 \times 2 = 52{,}428{,}800\ \text{bytes} \approx 50\ \text{MiB}$$

Teacher 和 Student 各一份。在 Intel XPU 上，DPAS 执行两个模型的 Attention / FFN GEMM，GRF 保存 Tile 和 Accumulator，SLM 可能用于 Workgroup 内的数据共享，Subgroup 参与 Softmax、Reduction 和逐元素计算；Teacher Weight、Student Activation、Logits 和 Gradient 都会占用内存带宽。两个模型同时常驻 XPU 可能造成很大的显存压力，可以考虑：Teacher 用 BF16；精度允许时 Teacher 用更低精度推理；Teacher Logits 分 Chunk 计算；Teacher 和 Student 放在不同 Device；或者用 **Offline Teacher Logits Cache**（Dataset → Teacher Forward → 保存 Logits / Soft Targets → Student Training，训练时不再重复 Teacher Forward）。缓存需要额外存储，而且数据增强、Packing 或 Tokenization 一旦改变，必须保证缓存仍然对齐。

## 12. 三种 Distillation 方式

| 方法 | Teacher 提供什么 | Student 学什么 |
|---|---|---|
| Logits Distillation | 最终 Logits | 输出概率 |
| Hidden-State Distillation | 中间层 Hidden State | 内部表示 |
| Attention Distillation | Attention Map | Attention 模式 |

最容易入门的是 Logits Distillation；MiniGPT 项目应先实现它，再逐步加入 Hidden-State Distillation。

## 13. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | Teacher 的主要作用？ | 提供 Soft Probability Distribution 等知识信号 |
| 2 | 为什么 Soft Label 比 Hard Label 信息更多？ | 包含不同候选之间的相对概率关系 |
| 3 | `F.kl_div(input, target)` 中哪个是 Teacher？ | `target`，即 Teacher 的 Probability |
| 4 | 经典 KD Loss 为什么用 τ²？ | 补偿较高 Temperature 下梯度尺度的缩小 |
| 5 | Teacher 为什么用 `torch.no_grad()`？ | 不计算 Teacher 梯度，也不保存它的 Backward 计算图 |

LoRA、MoE 和 Distillation 都完成后，Part 4 的核心概念就学完了。课程建议下一阶段把它们整合进同一个 MiniGPT 项目（MiniGPT + LoRA、+ 带 Load Balancing 的 MoE、+ Logits Distillation），并比较参数量、可训练参数、显存、延迟和 Perplexity。

## 14. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

Teacher：Part 3 的 SFT 模型（544 万参数，SFT val CE 1.976）。Student：ModernGPT d_model 128、d_ff 512、4 / 1 个 Head、2 层，129 万参数（小 4.2 倍），N(0, 0.02) 初始化。每组都在 17,823 条 SFT 对话上训练 1500 步 × batch 8 × 512（0.67 个 Epoch；「1k 数据」只用前 1,000 条，12 个 Epoch），AdamW 1e-3，Warmup 5% + Cosine，裁剪 1.0，bf16；KD 和 CE 只在 Assistant 目标位置上计算，Label 只 Shift 一次。指标在 400 条验证对话上：对 Ground Truth 的 CE、τ = 1 时的 KL(Teacher ‖ Student)、Student 的 top-1 与 Teacher 一致的比例。

| Student 训练 | Val CE | KL(T ‖ S) | top-1 与 Teacher 一致 | 用时 |
|---|---:|---:|---:|---:|
| 只用 CE（α = 0） | 2.605 | 0.637 | 64.3% | 3.4 分钟 |
| KD α 0.7，τ 2（课程） | 2.552 | 0.494 | 65.2% | 7.1 分钟 |
| KD α 0.7，τ 1 | **2.502** | **0.482** | **69.1%** | 7.9 分钟 |
| KD α 0.7，τ 4 | 2.614 | 0.544 | 64.0% | 8.4 分钟 |
| 纯 KD α 1，τ 2 | 2.698 | 0.571 | 61.2% | 8.5 分钟 |
| KD τ 2，只用 Teacher 的 top-32 Logits | 3.076 | 1.156 | 62.2% | 6.7 分钟 |
| KD τ 2 + Hidden-State MSE（Teacher 第 2、4 层 → Student 第 1、2 层） | 2.575 | 0.516 | 64.6% | 8.1 分钟 |
| 1k 数据：只用 CE | 4.252 | 2.129 | 40.6% | 3.7 分钟 |
| 1k 数据：KD α 0.7，τ 2 | **3.406** | 1.272 | 47.5% | 10.3 分钟 |

![part4 exp03 distillation](../figures/part4_exp03_distillation.png)

| 章节 | 实测 |
|---|---|
| §1/2 | 在 `中国的首都是` 之后 Teacher 的概率很分散：现代 0.063、经典 0.063、传统 0.042、古 0.041 …（前 6 个合计 0.27），离 One-hot 目标很远 |
| §4 | 课程的 Softmax 例子可以复现：[0.84, 0.11, 0.04]、[0.63, 0.23, 0.14]、[0.98, 0.02, 0.00]。Teacher 在 Assistant 目标位置上的熵：τ 1 为 2.40 nats，**τ 2 为 7.23**，τ 4 为 8.54（ln 6400 = 8.76）；top-1 概率 0.549 → 0.100 → 0.005 |
| §5 | D_KL([0.8, 0.2] ‖ [0.6, 0.4]) = 0.0915 = H(P_T, P_S) 0.5919 − H(P_T) 0.5004；反方向为 0.1046 |
| §6 | Autograd 与 $(1/\tau)(p_S - p_T)$ 一致（7e-10）；τ 1 / 2 / 4 / 8 / 32 / 128 / 512 时 KL 梯度范数 0.585 / 5.7e-02 / 2.8e-03 / 5.2e-04 / 3.0e-05 / 1.8e-06 / 1.2e-07，乘以 τ² 后为 0.585 / 0.228 / 0.044 / 0.033 / 0.031 / 0.030 / 0.030：只有 τ 远大于 Logit 的跨度（最大值 − 中位数 ≈ 13.6）时才是常数 |
| §7 | `F.kl_div(student_log_probs, teacher_probs)` = 手算 D_KL(P_T ‖ P_S) = 8.2924；参数对调得到 8.8813（反向 KL）；`[2, 512, 6400]` 上 `batchmean` 是按 Token 平均的 512 倍（总和 / B） |
| §8 | 课程的 `distillation_loss` 配上本仓库未 Shift 的 Label，Teacher 自己对自己的 CE 是 **8.515**，正确应为 2.371：它把位置 t 与 Label t 比较，而不是 t + 1 |
| §9 | Teacher no_grad Forward [8, 512] 0.14 秒，Forward + Backward 0.58 秒；Teacher Forward 占 KD 每步的 18%，全词表的 Softmax / KL 让每步时间约为只用 CE 的 2 倍 |
| §11 | Teacher bf16 权重 10.4 MiB；Student fp32 权重 + 梯度 + AdamW 19.8 MiB；每个 `[8, 512, 6400]` 的 bf16 Logits 50 MiB；为 548 万个 Assistant 目标做离线缓存：完整 Logits 65.3 GiB（所有位置 109 GiB），top-32 只要 0.65 GiB |

发现：
- **蒸馏有用，数据少时最明显**：全量数据下 KD（τ 1）把 Student 的 Val CE 从 2.605 降到 2.502，与 Teacher 的 top-1 一致率从 64% 升到 69%；只有 1,000 条对话时是 4.252 → 3.406。Hard Label 不足时，Teacher 的 Soft Target 起到了正则化的作用。
- **课程的 τ = 2 对这个 Teacher 太高**：它的 Logits 在 6,400 个 Token 上有很长、很平的尾部，τ 2 时目标几乎是均匀分布（熵 7.23 / 8.76 nats，top-1 0.10），τ 4 更差；这里 τ 1 最好。合适的温度取决于 Teacher 分布有多尖锐。
- **τ² 是高温下的近似**：对这个 Teacher，τ 2–8 时 KL 梯度缩小得比 1/τ² 快得多；τ²·|grad| 要到 τ ≈ 32 以后才稳定。
- **要保留一部分 Hard Label CE**：纯 KD（α = 1）在所有指标上都比 α 0.7 差：129 万参数的 Student 拟合不了 Teacher 的完整分布，需要 Ground Truth 的帮助。
- **Top-k 缓存必须保留尾部概率**：τ 2 时 Teacher 的 top-32 个 Token 只占 23% 的概率（τ 1 为 85%，τ 4 为 4%；在 16 条验证对话上单独测得），只对它们重新归一化就丢掉了 77% 的目标分布，用它训练的 Student 是全量数据中最差的（3.076）。Top-k 缓存只适合低温，或者额外保留一个「其余」桶。
- **Hidden-State Distillation 这里没有额外收益**（2.575 vs 2.552）：Student 只有 2 层，直接对 Hidden State 做 MSE，Projection 和层映射还需要调。
- **注意 Label 约定**：课程的 Loss 假设 Label 已经 Shift；配上 Part 3 的 `SFTDataset`（以及 MiniMind 的）会悄悄地让位置 t 去学 Token t。MiniMind 自己的 Loss 是 $\alpha \cdot CE + (1-\alpha) \cdot KD$（α 0.5，τ 1.5），α 的含义与课程相反。

## 下一步：[Part 5 / Phase 01 — 项目架构与实验设置](part5_phase01_project_setup.md)

Part 4 的三种技术（LoRA、MoE、蒸馏）都完成了。课程建议下一步把它们整合进同一个 MiniGPT 项目，比较 Dense、MoE、LoRA 和蒸馏模型的参数量、可训练参数、显存、延迟和 Perplexity。
