[English](../english/part2_phase02_training_loop.md) | **中文**

# Part 2 / Phase 02 — 深入 MiniMind 的 Pretraining Training Loop

> 对应实验：[`part2_exp02_training_loop.py`](../../experiments/part2_phase2_training_loop/part2_exp02_training_loop.py)，运行结果：[`part2_exp02_training_loop.log`](../../result_logs/part2_exp02_training_loop.log)。
> 本阶段新增的共享代码：[`minigpt/train_utils.py`](../../minigpt/train_utils.py)（`compute_loss`、`get_lr`、`init_weights`、Checkpoint 工具）和 [`minigpt/dataset.py`](../../minigpt/dataset.py) 中的 `AlignedPretrainDataset`。

上一阶段建立了最基本的训练闭环：Dataset → Tokenizer → Input / Labels → ModernGPT Forward → Cross Entropy Loss → Backward → AdamW Update。本阶段把它升级成更接近真实 LLM Pretraining 的训练系统。模型架构不变，重点是理解 **训练算法如何控制参数更新**，以及 MiniMind 为什么需要 Gradient Accumulation、Learning Rate Warmup、Gradient Clipping、Checkpoint 等机制。

## 1. MiniMind 的 Label Shift

MiniMind 的 `PretrainDataset` **不在** Dataset 里把 Input 和 Labels 错开，而是返回同一条 Token 序列，由模型在内部 Shift（[`dataset/lm_dataset.py`](https://github.com/jingyaogong/minimind/blob/master/dataset/lm_dataset.py)）：

```python
# dataset/lm_dataset.py
input_ids = tokens + padding
input_ids = torch.tensor(input_ids)
labels = input_ids.clone()
labels[input_ids == pad_token_id] = -100
return input_ids, labels
```

Input 和 Labels 的 Shape、内容都相同，只有 Padding 的 Label 被设为 `-100`。Phase 1 预先错位的 Dataset 是合理的教学实现，但**两种约定不能混用**。

## 2. MiniMind 的训练参数

来自 [`trainer/train_pretrain.py`](https://github.com/jingyaogong/minimind/blob/master/trainer/train_pretrain.py)：

| 参数 | MiniMind 默认值 | 作用 |
|---|---:|---|
| `batch_size` | 32 | 每个 Micro Batch 的样本数 |
| `learning_rate` | 5e-4 | 峰值 Learning Rate |
| `accumulation_steps` | 8 | Gradient Accumulation 次数 |
| `grad_clip` | 1.0 | Gradient Clipping 阈值 |
| `warmup_ratio` | 0.0 | Warmup 占总步数的比例 |
| `dtype` | bfloat16 | 混合精度类型 |
| `epochs` | 2 | 训练轮数 |
| `save_interval` | 1000 | Checkpoint 保存间隔 |
| `max_seq_len` | 340 | 截断长度 |

## 3. Gradient Accumulation：为什么不能一直增大 Batch Size

一次 Forward + Backward 只能放下 4 个样本，但我们想要 batch 32，就把它拆成 8 个 Micro Batch，最后只更新一次：

```text
Global Batch = 32
Micro Batch 0..7：每个 4 个样本 → Forward → Backward（梯度累加）
                                  → Optimizer Step
```

### 3.1 数学原理

$$L(\theta) = \frac{1}{N}\sum_{i=1}^{N} L_i(\theta),\qquad N = K \times B_{\text{micro}},\qquad \boxed{\nabla L = \frac{1}{K}\sum_{k=1}^{K} \nabla L_k}$$

```python
accumulation_steps = 8
for step, (input_ids, labels) in enumerate(loader):
    logits = model(input_ids)
    loss = compute_loss(logits, labels)
    loss = loss / accumulation_steps          # 得到平均梯度，而不是 8 倍梯度
    loss.backward()
    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 3.2 Effective Batch Size

$$\boxed{B_{\text{global}} = B_{\text{micro}} \times \text{accumulation\_steps} \times \text{world\_size}}$$

例如单卡 4 × 8 = 32，4 个进程时 4 × 8 × 4 = 128。这里数的是样本数；如果样本的有效 Token 数不同，严格的 Loss 归一化还要考虑 Token 数。

**Gradient Accumulation 节省的是单次 Forward/Backward 的 Activation 显存，不会减少处理同样数量样本所需的总计算量。**

## 4. AdamW：参数究竟怎么更新

梯度 $g_t = \nabla_\theta L(\theta_t)$，SGD 是 $\theta_{t+1} = \theta_t - \eta g_t$。AdamW 维护两个移动平均：

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\hat m_t = \frac{m_t}{1-\beta_1^t},\qquad \hat v_t = \frac{v_t}{1-\beta_2^t},\qquad \boxed{\theta_{t+1} = \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\theta_t\right)}$$

η 是 Learning Rate，λ 是 Weight Decay；「W」表示 Weight Decay 与基于梯度的更新解耦。

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
```

| 每个参数对应的 Tensor | 用途 |
|---|---|
| Parameter | 模型权重 |
| Gradient | 当前梯度 |
| First Moment | Adam 的 m |
| Second Moment | Adam 的 v |

所以训练时显存不仅要存权重，还要存梯度和 Optimizer State，这就是训练显存明显高于推理显存的原因。

## 5. Learning Rate Warmup + Cosine Decay

MiniMind 的 [`trainer_utils.py`](https://github.com/jingyaogong/minimind/blob/master/trainer/trainer_utils.py)：

```python
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))
```

**为什么需要 Warmup**：刚开始权重是随机初始化的，直接用较大的 Learning Rate 可能让更新过大、训练不稳定，所以先从很小的值逐渐增加：$\mathrm{LR}(t) = \mathrm{LR}_{\max}\, t / T_w$。`learning_rate = 5e-4`、Warmup 1000 步时：

| Step | Learning Rate |
|---:|---:|
| 1 | 0.0000005 |
| 100 | 0.00005 |
| 500 | 0.00025 |
| 1000 | 0.0005 |

**为什么之后又要下降**：一直用固定 Learning Rate，训练后期较难稳定收敛，所以用 Cosine 衰减：

$$\boxed{\mathrm{LR}(t) = \mathrm{LR}_{\max}\left[0.1 + 0.45\,(1 + \cos(\pi p))\right]},\qquad p = \frac{t - T_w}{T - T_w}$$

p = 0 时为 $\mathrm{LR}_{\max}$，p = 1 时为 $0.1\,\mathrm{LR}_{\max}$：MiniMind 最后保留 10% 的 Learning Rate，而不是衰减到 0。

## 6. Gradient Clipping：为什么要限制梯度

训练中偶尔会出现梯度爆炸（Gradient Norm 0.2、0.5、15、1000……）。Gradient Clipping 在梯度范数超过阈值 c 时整体缩小梯度：

$$g' = g \cdot \min\left(1, \frac{c}{\lVert g\rVert_2}\right)$$

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)    # MiniMind：grad_clip = 1.0
```

MiniMind 的混合精度训练使用 GradScaler，所以顺序是：

```python
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
scaler.step(optimizer)
scaler.update()
```

GradScaler 为了避免 fp16 梯度下溢，会先把 Loss 放大 s 倍，得到的梯度是 $s\nabla L$；如果在 `unscale_()` 之前裁剪，阈值比较的就不是真实梯度的范数。

## 7. 混合精度：BF16 / FP16 为什么能省显存

Activation `[32, 512, 768]` 在 fp32 下是 $32 \times 512 \times 768 \times 4 = 48$ MiB，bf16 下是 24 MiB。

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits = model(input_ids)
    loss = compute_loss(logits, labels)
```

- BF16 的指数范围大，通常不需要 Loss Scaling。
- FP16 的指数范围小，可能需要 GradScaler。
- Autocast 并不会让参数变成低精度；普通 AMP 训练会保留 fp32 的参数和 Optimizer State。

**Intel XPU 注意事项**：MiniMind 的混合精度和 DDP 路径是按 CUDA / NCCL 写的，仅设置 `device="xpu"` 并不代表整套代码已支持 Intel XPU（`torch.xpu` 的 autocast、分布式 Backend 和 Profiling 都需要单独适配）。

## 8. 整合到我们的 ModernGPT

两个设计要求，与 MiniMind 一致：Dataset 返回完整序列、Labels 与 Input 对齐；计算 Loss 时做 Shift。

### 8.1 Loss 函数

```python
def compute_loss(logits, labels):
    # 位置 t 的 logits 预测位置 t+1 的 label
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
```

Logits `[2, 8, 6400]`、Labels `[2, 8]` Shift 后为 `[2, 7, 6400]` 和 `[2, 7]`。

### 8.2 完整 Training Loop

保留 MiniMind 的核心设计，去掉分布式训练、WandB 和续训：

```python
def get_lr(step, total_steps, max_lr, warmup_ratio=0.05):
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return max_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def train(model, loader, device, epochs=10, lr=3e-4, accumulation_steps=4, grad_clip=1.0):
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(len(loader) / accumulation_steps)
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for step, (input_ids, labels) in enumerate(loader):
            input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)
            loss = compute_loss(logits, labels) / accumulation_steps
            loss.backward()
            total_loss += loss.item() * accumulation_steps
            is_update_step = (step + 1) % accumulation_steps == 0 or (step + 1) == len(loader)
            if is_update_step:
                global_step += 1
                current_lr = get_lr(global_step, total_steps, lr)
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"Epoch {epoch + 1}: Loss={total_loss / len(loader):.4f}, LR={current_lr:.7f}")
```

如果一个 Epoch 最后剩下的 Micro Batch 不足 `accumulation_steps`，严格来说应按这一组的实际大小归一化，而不是固定除以 `accumulation_steps`；上面是简化版本。

## 9. Checkpoint：为什么要保存两种文件

**Model Weights**（如 `out/pretrain_768.pth`）保存 `model.state_dict()`，用于推理、SFT、评估和模型转换。

**Resume Checkpoint**（如 `checkpoints/pretrain_768_resume.pth`）还要保存：

```python
{"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "step": step}
```

AdamW 除了权重还有 m 和 v，只保存权重会丢失这些历史状态。MiniMind 先写入临时文件，再用 `os.replace()` 替换正式 Checkpoint，避免保存中途中断导致文件损坏。

## 10. GPU/XPU：训练与推理的显存区别

100 M 参数、fp32 AdamW：

| 显存组成 | 每个参数的字节数 |
|---|---:|
| Model Parameters | 4 |
| Gradients | 4 |
| Adam First Moment | 4 |
| Adam Second Moment | 4 |
| 合计 | 16 |

$100\text{M} \times 16 = 1.6$ GB，还不包括 Activation、临时 Tensor、Attention 中间结果、Kernel Workspace 和分配器开销。在 Intel Xe 上，DPAS 执行 QKV Projection、FFN、LM Head 的 GEMM，GRF 存放 GEMM Tile 与累加器，SLM 在 Workgroup 内共享数据，Subgroup 执行 RMSNorm、Softmax 等 Reduction，内存带宽决定 Activation、梯度和 Optimizer State 的读写速度。训练要保留 Activation 供 Backward 使用、还要读写梯度和 Optimizer State；推理不执行 Backward。

## 11. 本阶段练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | batch_size = 4、accumulation_steps = 8，单卡 Effective Batch Size？ | 32 |
| 2 | MiniMind 为什么在 `scaler.unscale_(optimizer)` 之后才做 Gradient Clipping？ | 先恢复真实梯度，再按真实范数裁剪 |
| 3 | AdamW 需要额外维护哪两个状态？ | First Moment 和 Second Moment（m、v） |
| 4 | Warmup 的主要目的？ | 训练开始时逐渐增大 Learning Rate，降低初期更新不稳定的风险 |
| 5 | 想从中断位置继续训练，应该保存什么？ | Model + Optimizer + 训练进度，必要时还有 Scaler 和 RNG 状态 |

## 12. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU，16 线程）

| 章节 | 实测 |
|---|---|
| §1 | 对齐的 Dataset + `compute_loss` 与 Phase 1 预先错位的 Dataset + 普通 CE 得到完全相同的 Loss（6.350171）；把预先错位的 Dataset 交给 `compute_loss` 会错位两次，得到 7.4846 |
| §3 累积 | 一次算 batch 32 与 8 个 batch 4 的 Micro Batch（loss / 8）：梯度差 7.8e-09；不除以 8 时梯度正好是 8 倍；用真实 MiniMind 样本（每条 43–127 个有效 Target）时，每个 Micro Batch 的 `loss / 8` 与大 batch 的梯度相对差 10.5%，而「Token Loss 求和 / 总有效 Token 数」差 3.5e-07 |
| §3 最后一组 | 10 个 Micro Batch、累积 4：最后一组只有 2 个，仍除以 4 会让这一组的梯度减半 |
| §4 AdamW | `torch.optim.AdamW` 3 步与框中公式差 1.2e-07；每个参数的状态是 `exp_avg`、`exp_avg_sq`；MiniMind 没有传 `weight_decay`，使用 PyTorch 默认的 0.01 |
| §5 学习率 | Warmup 表格完全复现；最后一步为 0.1 × lr；MiniMind 默认 `warmup_ratio = 0` 时第 1 步就是峰值；课程的 `get_lr` 每一步都与 MiniMind 相同，只是在超过总步数后会截断（第 25000 步 0.000050 vs 0.000123） |
| §6 裁剪 | `clip_grad_norm_` 返回裁剪前的范数（13.0），裁剪后范数为 1.0、方向不变；GradScaler 缩放 1024 时，先裁剪再 `unscale_` 会看到 1024 倍的范数，把更新缩小约 1000 倍（0.000825 vs 0.8451） |
| §7 bf16 | 该 Activation fp32 48 MiB、bf16 24 MiB；autocast 内 logits 为 bf16、Loss 为 fp32、参数保持 fp32；Loss 8.7967 vs 8.7968；1e-8 在 fp16 下变成 0，bf16 不会；一步训练（batch 32 × 128）fp32 218 ms，bf16 autocast 147 ms |
| §8 训练 | 相同数据量（96,000 条样本，约 3.2 个 Epoch，训练 3 万 / 留出 1 千），见下表 |
| §9 Checkpoint | fp16 权重文件 12.0 MiB，通过 `.tmp` + `os.replace` 写入；续训 Checkpoint 的键为 `epoch, model, optimizer, rng_cpu, step`；连续训练 64 步 vs 训练 32 步 + 保存 + 加载 + 再 32 步：参数**逐位相同**；只从权重续训（新的 AdamW）最大差 1.0e-02 |
| §10 显存 | 我们 4,655,360 个参数的模型：权重 17.8 + 梯度 17.8 + AdamW m、v 35.5 MiB，正好每个参数 16 字节 |
| §11 | 五道题都用代码验证 |

| 训练配置（都用 N(0, 0.02) 初始化） | Optimizer Steps | 留出集 Loss | 用时 |
|---|---:|---:|---:|
| baseline = Phase 1 循环：batch 32、固定 lr 3e-4、不裁剪、无 Weight Decay、fp32 | 3000 | 3.493（ppl 32.9） | 11.9 分钟 |
| 本阶段循环：Micro 8 × 累积 4 = 32、lr 5e-4、Warmup 5% + Cosine 到 0.1、裁剪 1.0、wd 0.01、bf16 | 3000 | **3.464（ppl 32.0）** | 8.5 分钟 |
| 同上，但用 MiniMind 的有效 batch 32 × 8 = 256 | 375 | 4.624（ppl 101.9） | 8.5 分钟 |

![part2 exp02 training loop](../figures/part2_exp02_training_loop.png)

发现：
- **升级后的训练循环有帮助，但幅度不大**：这次小规模训练中，Warmup + Cosine + 裁剪 + Weight Decay 把留出集 Loss 从 3.493 降到 3.464，bf16 autocast 让速度快 1.4 倍。这些机制对大模型、长时间训练的稳定性更重要，对 470 万参数的模型作用有限。
- **Batch Size 与数据量**：MiniMind 的有效 batch 256 是为完整数据集训练设定的；只有 9.6 万条样本时只剩 375 个 Optimizer Step，最终 Loss 4.62。更大的 batch 需要更多数据（或更高的 Learning Rate）才划算。
- **裁剪几乎一直在起作用**：训练中梯度范数会涨到 1.5–2 左右，所以 `grad_clip = 1.0` 在 96% 的更新中都在缩放梯度；它实际上是在限制每步更新的大小，而不只是防止偶发的梯度尖峰。
- **有 Padding 时的累积**：把每个 Micro Batch 的平均 Loss 除以 `accumulation_steps`（课程和 MiniMind 的做法）是按 Micro Batch 而不是按 Token 加权；样本长度不同时，梯度与一次大 batch 相差约 10%。对 Token Loss 求和、再除以总有效 Token 数才完全一致。
- **两种约定、一个 Bug**：Phase 1 的 Dataset 已经错位过一次，本阶段的 `compute_loss` 会再错位一次。要么 `AlignedPretrainDataset` + `compute_loss`，要么 `PretrainDataset` + 普通 Cross Entropy，不能混搭。

## 下一步：[Part 2 / Phase 03 — Training Data Pipeline & Token Packing](part2_phase03_packing_and_pretraining.md)

深入 MiniMind 的 Dataset 设计：为什么每条文本需要 BOS / EOS、为什么 Padding 会浪费 GPU/XPU 算力、什么是 Document Concatenation 和 Token Packing、`max_seq_len` 如何影响 Attention 的 FLOPs 和显存、如何把 JSONL 改造成高效的 Tokenized Dataset，以及如何避免拼接后不合理的跨文档 Attention。
