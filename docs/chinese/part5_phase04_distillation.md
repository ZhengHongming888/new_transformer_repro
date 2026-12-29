[English](../english/part5_phase04_distillation.md) | **中文**

# Part 5 / Phase 04 — Teacher-Student 知识蒸馏实现

> 对应实验：[`part5_exp04_distillation.py`](../../experiments/part5_phase4_distillation/part5_exp04_distillation.py)，运行结果：[`part5_exp04_distillation.log`](../../result_logs/part5_exp04_distillation.log)。
> Teacher：Part 3 的 SFT 模型。Student：[`minigpt/config.py`](../../minigpt/config.py) 中的 `STUDENT`（d_model 128，4 层，177 万参数），用 [`minigpt/sft_runner.py`](../../minigpt/sft_runner.py) 训练。为 [Phase 05](part5_phase05_evaluation.md) 写出 `outputs/part5_student.pth`。原理在 [Part 4 / Phase 03](part4_phase03_distillation.md)；这一阶段真正搭建两个 MiniGPT，为项目写出蒸馏训练循环。

LoRA 和 MoE 集成完成后，下一个问题是：**能不能让一个小模型学习大模型的知识，从而得到一个更小、更容易部署的 LLM？**

## 1. Teacher 和 Student

| 配置 | Teacher | Student |
|---|---:|---:|
| d_model | 512 | 256 |
| n_layers | 8 | 4 |
| n_heads | 8 | 8 |
| d_ff | 2048 | 1024 |
| vocab_size | 6400 | 6400 |

Teacher 更大（冻结），Student 更小（可训练）。两者读入相同的 Input Tokens `[B, T]`，输出 $\text{Logits}_T: [B, T, 6400]$ 和 $\text{Logits}_S: [B, T, 6400]$，由 Distillation Loss（KL Divergence + 可选的 Cross Entropy）在词表维度上比较。Hidden Dimension 不同，但**词表必须对齐**才能直接比较 Logits。Tokenizer 不一致时，即使词表大小都是 6400，Token ID 的含义也不一致，不能这样做 Logits Distillation。

## 2. 为什么不直接用 CrossEntropy？

Pretraining 用 $L_{CE} = -\log P_S(y_{\text{true}})$。假设真实的下一个 Token 是 `cat`：

| Token | Student 概率 | Teacher 概率 |
|---|---:|---:|
| cat | 0.60 | 0.55 |
| dog | 0.20 | 0.35 |
| apple | 0.10 | 0.05 |
| car | 0.10 | 0.05 |

CrossEntropy 只告诉 Student「正确答案是 cat」。Teacher 还告诉它 dog 比 apple 更接近正确答案，这就是 Soft Target 的价值。

**Temperature**：$P_i^{(\tau)} = \frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}$；τ = 1 是正常 Softmax，τ > 1 更平滑，τ < 1 更尖锐。课程的示意图：cat / dog / apple / car 在 τ 1 时为 0.70 / 0.20 / 0.07 / 0.03，τ 3 时为 0.40 / 0.30 / 0.18 / 0.12；Temperature 增大后，Student 可以学到更多次高概率候选之间的相对关系。

## 3. KL Divergence：Student 如何学习 Teacher

$$D_{KL}(P_T \parallel P_S) = \sum_i P_T(i)\log\frac{P_T(i)}{P_S(i)},\qquad L_{KD} = D_{KL}(P_T \parallel P_S)$$

```python
F.kl_div(student_log_probs, teacher_probs)
```

第一个参数是 Student 的 Log Probability，第二个是 Teacher 的 Probability，计算的是 KL(Teacher ‖ Student)，不是反过来。标准的 Loss 写成

$$\boxed{L_{KD} = \tau^2 D_{KL}(P_T^{(\tau)} \parallel P_S^{(\tau)})}$$

因为 Temperature 越高，Softmax 对 Logits 的梯度通常越小；乘以 $\tau^2$ 是经典的梯度尺度补偿：想用更平滑的 Teacher 分布，又不希望仅仅因为 τ 变大就让蒸馏梯度过度变小。

## 4. 完整的 Distillation Loss

```python
def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7):
    """student_logits: [B, T, V], teacher_logits: [B, T, V], labels: [B, T]"""
    student_logits = student_logits[:, :-1, :]               # Causal LM Shift
    teacher_logits = teacher_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)    # Temperature 缩放后的分布
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    kd_per_token = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)   # 每个 Token 的 KL
    valid_mask = (shift_labels != -100)                      # 忽略 Padding / 被 Mask 的位置
    kd_loss = (kd_per_token * valid_mask).sum() / valid_mask.sum().clamp_min(1)
    kd_loss = kd_loss * (temperature ** 2)
    ce_loss = F.cross_entropy(student_logits.reshape(-1, student_logits.size(-1)),   # Hard-label CE
                              shift_labels.reshape(-1), ignore_index=-100)
    total_loss = (alpha * kd_loss + (1 - alpha) * ce_loss)  # 合并
    return total_loss, kd_loss, ce_loss
```

$$\boxed{L_{\text{total}} = \alpha L_{KD} + (1-\alpha) L_{CE}}$$

| Loss | Student 学什么 |
|---|---|
| KD Loss | Teacher 的 Soft Distribution |
| CE Loss | Dataset 的真实 Next Token |
| Total Loss | 同时学习 Teacher 和 Ground Truth |

$\alpha = 0.7$ 表示 KD 占 70%、CE 占 30%；这只是教学起点，不是所有模型的最佳配置。

## 5. Training Loop：训练 Student

```python
teacher = MiniGPT(teacher_config)
student = MiniGPT(student_config)
teacher.load_state_dict(torch.load("teacher.pth"))       # 加载预训练权重
teacher.eval()                                            # Teacher 冻结
for param in teacher.parameters():
    param.requires_grad = False
student.train()                                           # Student 可训练
optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)

for input_ids, labels in train_loader:
    input_ids, labels = input_ids.to(device), labels.to(device)
    with torch.no_grad():
        teacher_logits = teacher(input_ids)               # Teacher Forward
    student_logits = student(input_ids)                   # Student Forward
    loss, kd_loss, ce_loss = distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
    optimizer.step()
```

两个模型使用相同的 Tokenizer，Checkpoint 分别与各自的结构匹配。**Teacher 不参与 Backward，只有 Student 更新参数。**`teacher.eval()` 和 `torch.no_grad()` 不一样，两者都需要：`eval()` 关闭 Dropout 等训练行为，`no_grad()` 不记录 Teacher Forward 的梯度计算图。

## 6. Tensor Shape：完整追踪一次蒸馏

`B = 8, T = 512, V = 6400`：

| Tensor | Shape |
|---|---|
| Input IDs | `[8, 512]` |
| Teacher Hidden | `[8, 512, 512]` |
| Student Hidden | `[8, 512, 256]` |
| Teacher / Student Logits | `[8, 512, 6400]` |

Causal Shift 之后 $[B, T, V] \rightarrow [B, T-1, V]$：Teacher 与 Student Logits `[8, 511, 6400]`，Labels `[8, 511]`。KL 沿词表维度计算，$[8, 511, 6400] \rightarrow [8, 511]$，然后对有效 Token 求平均：

$$L_{KD} = \frac{\sum_{b,t} m_{b,t}\,KL_{b,t}}{\sum_{b,t} m_{b,t}},\qquad m_{b,t} = \mathbf{1}(\text{label}_{b,t} \ne -100)$$

这样 Padding 和被 Mask 的 Label 不会进入 Loss。

## 7. GPU / Intel XPU：蒸馏的显存开销

一个 BF16 Logits Tensor：$M = B \times T \times V \times 2 = 8 \times 512 \times 6400 \times 2 = 52{,}428{,}800$ 字节 ≈ 50 MiB，Teacher 和 Student 各一个；此外还有 Softmax 中间结果、Student Activation、Gradient 和其他 Workspace。

```text
SFT:           student forward → student logits → cross entropy → backward
distillation:  teacher forward (no grad) → teacher logits ─┐
               student forward → student logits ───────────┴→ KL loss → student backward
```

Teacher 虽然没有 Backward，但仍要加载权重并执行 Forward。在 Intel Xe 上：DPAS 执行两个模型的 QKV、FFN GEMM；GRF 存放矩阵 Tile、Accumulator 和局部数据；SLM 在 Workgroup 内共享数据，取决于 Kernel 设计；Subgroup 做 Softmax、Reduction 和部分逐元素计算；Global Memory Bandwidth 承担 Teacher Weight、Student Activation、Logits 和中间概率 Tensor 的读写。Teacher 太大时可以：把 Teacher 和 Student 放在不同设备；缓存 Teacher Logits 做 Offline Distillation；按 Sequence 或 Vocabulary 分块；用合适的低精度存储 Teacher Logits。Offline Distillation 必须保证 Tokenizer、Input Sequence、Position 和 Target 完全对齐。

## 8. 进阶：Hidden-State Distillation

Student 还可以学习 Teacher 的 Hidden Representation。$H_T: [B, T, 512]$ 和 $H_S: [B, T, 256]$ Shape 不同，增加一个 Projection $W_P: [256, 512]$ 映射 Student：$H'_S = H_S W_P: [B, T, 512]$，$L_{\text{hidden}} = \mathrm{MSE}(H_T, H'_S)$：

$$L = \lambda_1 L_{KD} + \lambda_2 L_{CE} + \lambda_3 L_{\text{hidden}}$$

层数不同时需要设计 Layer Mapping，也不一定每层都需要做 Hidden-State Distillation。

## 9. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | Teacher 和 Student 的 d_model 不同，能直接做 Logits Distillation 吗？ | 可以，只要输出词表和 Token ID 对齐 |
| 2 | Teacher Forward 为什么用 `torch.no_grad()`？ | Teacher 不需要计算梯度 |
| 3 | KL Divergence 在 PyTorch 中的参数顺序？ | `kl_div(student_log_probs, teacher_probs)` |
| 4 | Temperature 增大有什么效果？ | 分布更平滑 |

## 10. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

Teacher：Part 3 的 SFT 模型（d_model 256，4 层，5,441,792 参数，SFT val 1.975）。Student：`STUDENT`（d_model 128，4 层，4 个 Head，1 个 KV Head，d_ff 512，1,770,624 参数，小 3.1 倍），N(0, 0.02) 初始化，没有预训练。每组 Student 都用 `sft_runner.train_sft`：3000 步 × batch 8 × 512（17,823 条 SFT 对话的 1.35 个 Epoch），AdamW 1e-3，Warmup 5% + Cosine，裁剪 1.0，bf16；KD 只在 Assistant 位置上计算。「KL(T ‖ S)」和「一致率」（Student 的 top-1 与 Teacher 相同）在 320 条验证对话上、τ = 1 时计算；「EOS / 50」是 50 条留出第一轮的 Greedy 回答中以 `<|im_end|>` 结束的数量。

| 模型 | SFT val | Pretrain val | KL(T ‖ S) | 一致率 | EOS / 50 | 用时 |
|---|---:|---:|---:|---:|---:|---:|
| Teacher（Part 3 SFT） | 1.975 | 4.803 | — | — | 46 | — |
| Student，只用 CE | 2.074 | 6.417 | 0.511 | 70.6% | 45 | 10 分钟 |
| Student，KD α 0.7 τ 2（课程） | 2.162 | **5.887** | **0.275** | 74.6% | 43 | 20 分钟 |
| Student，KD α 0.7 τ 1 | 2.118 | 5.969 | 0.289 | 77.1% | 44 | 16 分钟 |
| Student，KD α 0.3 τ 1 | **2.070** | 6.238 | 0.405 | 73.4% | 44 | 16 分钟 |
| Student，KD α 0.7 τ 1 + Hidden-State MSE | 2.113 | 5.947 | 0.282 | **77.3%** | 45 | 15 分钟 |

| 章节 | 实测 |
|---|---|
| §1 | Teacher Hidden `[8, 512, 256]`，Student `[8, 512, 128]`；两者 Logits 都是 `[8, 512, 6400]` |
| §2 | 课程的 cat / dog 例子：CE −log 0.60 = 0.511；KL(Teacher ‖ Student) = 0.0787，会把 dog 从 0.20 推向 0.35。课程的 Temperature 图是示意：[0.70, 0.20, 0.07, 0.03] 真实的 softmax(log p / 3) 是 [0.40, 0.27, 0.19, 0.14]（图中画的是 [0.40, 0.30, 0.18, 0.12]） |
| §3 | `F.kl_div(student_log_probs, teacher_probs)` = KL(T ‖ S) = 0.0787；参数对调为 0.0789 |
| §4 | 课程 Part 5 版的 `distillation_loss`（带 Causal Shift）与本仓库的 Mask 版 Loss 一致（误差 < 1e-3；未训练的 Student：总 7.2830、KD 6.6438、CE 8.7745）；Teacher 对自己：KD 2e-08，CE 1.674。加上 Shift 修正了 Part 4 版本的问题（CE 8.5） |
| §5 | Dropout 0.1 的 Teacher 在 train 模式下两次调用的 Logits 最多相差 5.45；eval 模式下完全相同。只用 `eval()` 时，[2, 512] 上仍会为 Backward 保存 **279 MiB** Activation（参数仍 requires grad）；加 `torch.no_grad()` 后为 0 MiB |
| §6 | `[8, 512, 6400] → [8, 511, 6400]`，Labels `[8, 511]`，每个 Token 的 KL `[8, 511]`；4,088 个位置中 2,803 个是有效的 Assistant 目标 |
| §7 | 为 Backward 保存的 Activation（[8, 512]，bf16）：SFT 一步 488 MiB，按课程在全部位置计算 KL 的蒸馏 638 MiB，只在 Assistant 位置计算 KL 562 MiB；Forward + Loss：SFT 77 ms，KD 324–329 ms（含 Teacher Forward） |
| §8 | $W_P$ `[256, 128]` 把 $H_S$ `[8, 512, 128]` 映射到 `[8, 512, 256]`；Teacher 第 i 个 Block → Student 第 i 个 Block |
| 示例 | `请写一句关于春天的诗。` Teacher：`阳光真的，阳光明媚的，阳光明媚，…`；KD Student：`你是不是能像鸟飞的书…`；CE Student：`我最想过最喜欢的书…`（两个 Student 都没有写诗） |

发现：
- **KD 让 Student 更像 Teacher，但不一定在数据上更好**：α 0.7 时 Student 与 Teacher 的 KL 减半（0.511 → 0.275–0.289），top-1 一致率从 70.6% 升到 77%，但对 Ground Truth 的 CE 略差（2.074 → 2.118 / 2.162）。这里 Teacher 本身只比从零训练的 Student 好 0.10（1.975 vs 2.074），拟合 Teacher 也会学到它的错误；α 0.3（CE 权重更大）时 Student 与只用 CE 一样好（2.070），同时更接近 Teacher。
- **Teacher 传递了通用语言能力**：Student 从没见过预训练文本，但 KD Student 的预训练 Loss 为 5.89–5.97，只用 CE 为 6.42：Teacher 的 Soft Target 带有 Base Model 的语言知识。
- **τ 2（课程）vs τ 1**：τ 2 的 KL 最低但 CE 最高；和 Part 4 一样，这个 Teacher 的长尾很平，τ 2 的目标非常「软」。
- **Hidden-State MSE 收益很小**（2.113 vs 2.118，一致率 77.3% vs 77.1%）。
- **`eval()` 不等于 `no_grad()`**：`eval()` 固定 Dropout（目标是确定的）；只有 `no_grad()` 能让 Teacher Forward 不再为每个 [2, 512] 保存 279 MiB Activation。
- **蒸馏要多花显存和时间**：按课程在整个序列上算 KL，每步多保存 150 MiB Activation（只算 Assistant 位置时多 74 MiB）；在 CPU 上每步比 SFT 慢约 4 倍（Teacher Forward 加上 6,400 维的 Softmax / KL）。
- 保存的 `outputs/part5_student.pth` 是 SFT val 最低的一组（KD α 0.3 τ 1）。

## 下一步：[Part 5 / Phase 05 — 模型评估与性能对比](part5_phase05_evaluation.md)

把 Dense、LoRA、MoE 和蒸馏得到的 Student 放在一起比较：参数量、显存、Perplexity、Prefill 与 Decode 延迟、吞吐量，以及硬件上发生了什么变化。
