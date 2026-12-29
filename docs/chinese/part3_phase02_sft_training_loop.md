[English](../english/part3_phase02_sft_training_loop.md) | **中文**

# Part 3 / Phase 02 — SFT Training Loop

> 对应实验：[`part3_exp02_sft_training.py`](../../experiments/part3_phase2_sft_training/part3_exp02_sft_training.py)，运行结果：[`part3_exp02_sft_training.log`](../../result_logs/part3_exp02_sft_training.log)。
> 对应课程的 **SFT Phase 3 — Implement the SFT Training Loop**（课程的 Phase 1–2 在 [Part 3 / Phase 01](part3_phase01_sft_dataset.md)）。从 Part 2 的 Base Model `outputs/minigpt_pretrained.pth` 开始，使用 [`minigpt/sft.py`](../../minigpt/sft.py) 中的 `SFTDataset`。

现在进入真正的 Fine-Tuning：加载 Pretraining 得到的 Base Model，用 SFT Dataset 更新参数，让 MiniGPT 从一个 Text Completion Model 变成 Instruction Following Model。本阶段最重要的三个问题：

1. 为什么 SFT 要从预训练 Checkpoint 开始，而不是随机初始化？
2. 为什么 SFT 的 Learning Rate 通常比 Pretraining 小？
3. SFT 训练循环与 Pretraining 训练循环有什么不同？

## 1. 从预训练模型开始

```text
随机初始化 θ0  ──Pretraining（Next Token Prediction）──▶  θ_pretrained（Base Model：语言模式、上下文关系、续写能力）
              ──SFT（Instruction / Response）─────────▶  θ_SFT（Assistant：学会按指令组织和生成回答）
```

假设 SFT Dataset 只有 10,000 条对话：对一个已有语言能力的模型，足够让它学会如何回答问题；但通常不足以从零学会语言的基本结构、大量词汇和语义关系、长距离上下文和基本的生成规律。所以

$$\boxed{\theta_{\text{SFT initialization}} = \theta_{\text{pretrained}}}$$

我们不是重新创建一个模型，而是在预训练模型上继续训练。

```python
model = MiniGPT(config)
checkpoint = torch.load("minigpt_pretrained.pth", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint)
model.to(device)
```

Pretraining 和 SFT 必须使用兼容的结构、Tokenizer、词表和参数 Shape，不能随意改 `vocab_size`、`d_model`、`n_layers` 或 Attention 配置。

## 2. 为什么 SFT 的 Learning Rate 通常更小

$$L_{\text{pretrain}} = -\sum_t \log P_\theta(x_{t+1} \mid x_{\le t}),\qquad L_{\text{SFT}} = -\sum_t m_t \log P_\theta(y_t \mid x, y_{<t})$$

$m_t$ 是 Label Mask，只有 Assistant 回答的位置参与 Loss。SFT 的目标不是重新学习语言，而是调整已经学到的参数，让模型更符合 Instruction Following 的要求。AdamW 的更新可以简化为 $\theta_{t+1} = \theta_t - \eta \cdot \mathrm{Update}(g_t)$。

- η **太大**：原本学到的语言知识可能被破坏，模型过度适应有限的 SFT 数据，Training Loss 下降很快但泛化变差（与 **Catastrophic Forgetting** 有关）。
- η **太小**：参数几乎不动，训练很慢，模型可能无法充分适应 Instruction / Response 格式。

例子：`pretrain_lr = 3e-4`，SFT 可以先试 `sft_lr = 5e-5`，即 $3\times10^{-4} / 5\times10^{-5} = 6$ 倍。这只是教学起点，不是固定规则；实际取值取决于预训练 Checkpoint、数据量、Batch Size、训练步数、模型规模和微调方法。**核心原则：SFT 应该温和地调整预训练权重，而不是大幅重写它们。**

## 3. Optimizer：继续使用 AdamW

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01, betas=(0.9, 0.999))
```

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

SFT 仍然是基于梯度的优化。**从预训练模型开始一个全新的 SFT Run 时，通常重新初始化 AdamW State**，而不是复用 Pretraining 的：数据分布和训练目标变了，之前的梯度动量不一定适用。如果是从中断的 SFT Checkpoint 恢复，则要同时恢复 Optimizer State。

## 4. 一次 SFT Training Step

```python
batch = next(iter(train_loader))
input_ids = batch["input_ids"]    # [B, T]
labels = batch["labels"]          # [B, T]

logits = model(input_ids)                                  # Step 1：Forward，[4, 512, 6400]
shift_logits = logits[:, :-1, :].contiguous()              # Step 2：Shift，[4, 511, 6400]
shift_labels = labels[:, 1:].contiguous()                  #               [4, 511]
loss = F.cross_entropy(shift_logits.reshape(-1, V), shift_labels.reshape(-1), ignore_index=-100)   # Step 3
optimizer.zero_grad(set_to_none=True)
loss.backward()                                            # Step 4：Backward
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # Step 5：Gradient Clipping
optimizer.step()                                           # Step 6：Update
```

Dataset 已经完成了 Assistant-only Label Masking，但**没有** Shift；Shift 只在计算 Loss 时做一次。梯度从 LM Head（$\mathrm{logits} = hW_{\text{lm}}^T$，$h: [B,T,C]$，$W_{\text{lm}}: [V,C]$）经过 Transformer Block 一直传回 Embedding。User Token 不是 Loss 目标，但参与了 Attention，所以仍会影响回答的梯度。

## 5. 完整训练脚本

```python
def compute_sft_loss(logits, labels):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100)


def train_sft(model, train_loader, val_loader, device, epochs=2, learning_rate=5e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    for epoch in range(epochs):
        model.train()
        total_loss, total_steps = 0.0, 0
        for batch in train_loader:
            input_ids, labels = batch["input_ids"].to(device), batch["labels"].to(device)
            loss = compute_sft_loss(model(input_ids), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item(); total_steps += 1
        train_loss = total_loss / max(total_steps, 1)
        model.eval()
        val_total_loss, val_steps = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss = compute_sft_loss(model(batch["input_ids"].to(device)), batch["labels"].to(device))
                val_total_loss += loss.item(); val_steps += 1
        val_loss = val_total_loss / max(val_steps, 1)
        print(f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
        torch.save(model.state_dict(), f"minigpt_sft_epoch_{epoch + 1}.pth")
    return model
```

先加载预训练权重，再调用 `train_sft(model, train_loader, val_loader, device, epochs=2, learning_rate=5e-5)`。这个基础版本还没有 Warmup、Cosine Scheduler、Gradient Accumulation 和混合精度。

**Loss 统计问题**：对每个 Batch 的 Loss 简单平均 $L_{\text{epoch}} = \frac{1}{N}\sum_b L_b$，在各 Batch 有效 Assistant Token 数相近时比较合理；否则应按 Token 加权：

$$L_{\text{epoch}} = \frac{\sum_b \text{loss\_sum}_b}{\sum_b \text{valid\_tokens}_b}$$

其中 `valid_tokens = (shift_labels != -100).sum()`，并用 `F.cross_entropy(..., reduction="sum")` 计算。

## 6. Gradient Accumulation：SFT 也需要吗

`micro_batch_size = 2`、`accumulation_steps = 8`，$B_{\text{effective}} = 16$。SFT 的序列可能比较长，一次加载很大的 Batch 会占用大量 Activation 显存；梯度累积先算 Micro Batch 的梯度、暂不更新，累积多个后统一更新一次。

```python
optimizer.zero_grad(set_to_none=True)
for step, batch in enumerate(train_loader):
    loss = compute_sft_loss(model(batch["input_ids"].to(device)), batch["labels"].to(device))
    (loss / accumulation_steps).backward()
    if (step + 1) % accumulation_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

这是简化示例：最后一组不足 `accumulation_steps` 时要按实际累积次数处理；各 Micro Batch 的有效 Assistant Token 数差异很大时，简单平均各 Batch Loss 不等于全局 Token 级平均，应该按有效 Token 数归一化。梯度累积减少的是同时驻留的 Activation 显存，不会减少整个有效 Batch 的总计算量；Optimizer（AdamW）更新次数也随之减少。

## 7. 混合精度：BF16

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):      # 在支持的 Intel XPU 环境中用 "xpu"
    logits = model(input_ids)
    loss = compute_sft_loss(logits, labels)
```

BF16 每个元素 2 字节（FP32 为 4 字节），指数范围大，通常比 FP16 更容易保持数值稳定。Autocast 并不会把参数和 AdamW State 变成 BF16，常见 AMP 路径会保留 FP32 参数和 Optimizer State。在 Intel Xe 上，QKV Projection 和 FFN 的 GEMM 可以用 DPAS，BF16 矩阵运算能减少数据搬运，GRF 影响 Tile 和累加器的驻留，SLM 用于 Workgroup 内的数据共享，Subgroup Reduction 对 LayerNorm、Loss 等操作很重要。

## 8. Learning Rate Scheduler：Warmup + Cosine Decay

$$\mathrm{LR}(t) = \mathrm{LR}_{\max}\frac{t}{T_{\text{warmup}}},\qquad \mathrm{LR}(t) = \mathrm{LR}_{\min} + \tfrac{1}{2}(\mathrm{LR}_{\max} - \mathrm{LR}_{\min})(1 + \cos(\pi p)),\qquad p = \frac{t - T_{\text{warmup}}}{T_{\text{total}} - T_{\text{warmup}}}$$

```python
from torch.optim.lr_scheduler import LambdaLR
import math

def lr_lambda(step):
    warmup_steps = 100
    total_steps = 2000
    if step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
# 每次 Optimizer Update 之后：
optimizer.step()
scheduler.step()
```

`0.1` 表示最终保留初始 Learning Rate 的 10%。Warmup 让模型刚接触新的 Instruction 数据时更新幅度较小、优化更平稳；Cosine Decay 让训练后期的参数调整幅度更小。

## 9. Checkpoint：保存 SFT 模型

```python
torch.save(model.state_dict(), "minigpt_sft.pth")

checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "scheduler": scheduler.state_dict(), "epoch": epoch, "global_step": global_step}
torch.save(checkpoint, "sft_resume.pth")

checkpoint = torch.load("sft_resume.pth", map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
scheduler.load_state_dict(checkpoint["scheduler"])
start_epoch, global_step = checkpoint["epoch"], checkpoint["global_step"]
```

正式的续训 Checkpoint 最好还保存 RNG State、Sampler 状态，以及（如果用到）GradScaler State。

## 10. Pretraining vs SFT

| 比较 | Pretraining | SFT |
|---|---|---|
| Dataset | 普通文本 | Instruction / Response |
| 训练目标 | Next Token Prediction | Next Token Prediction |
| Loss Mask | 通常所有有效文本 Token | 通常只有 Assistant Token |
| 初始化 | 随机参数 | 预训练参数 |
| Learning Rate | 相对较大 | 相对较小 |
| Optimizer | AdamW | AdamW |
| 结构 | GPT | 通常仍然是 GPT |
| 目标 | 学习语言规律 | 学习遵循指令 |

这里是 **Full Fine-Tuning**：整个 Transformer 的参数都可以更新，不只是 LM Head 或最后几层。LoRA / QLoRA 只训练少量新增的 Adapter 参数，是另一种微调方式，后面再介绍。

## 11. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | SFT 应该从什么状态初始化模型？ | 预训练模型的 Checkpoint |
| 2 | 为什么 SFT 的 Learning Rate 通常较小？ | 避免大幅破坏已有的预训练知识 |
| 3 | 从预训练 Checkpoint 开始新的 SFT Run，AdamW State 怎么处理？ | 通常重新初始化 |
| 4 | Gradient Accumulation 的主要作用？ | 减少同时驻留的 Activation 显存 |
| 5 | User Prompt 不参与 Loss，是否就不会影响回答的梯度？ | 会影响：User Token 参与了 Attention |

课程的下一阶段（其 Phase 4，即本仓库的 Part 3 / Phase 03）是评估与对话推理，用同样的 Prompt 比较随机模型、Base Model 和 SFT 模型（解码设置、推理时的 Chat Template、EOS 与停止、Label Mask 与 Attention Mask、指令遵循还是记忆）。

## 12. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU，16 线程）

设置：SFT 数据来自课程的 `SFTDataset`（max_length 512），**去掉了没有可训练 Label 的样本**（训练 19,000 条中 1,177 条、验证 1,000 条中 65 条，对应课程的 `assert valid_tokens > 0`）；每组 1500 步 × batch 8 × 512（12,000 条样本，0.67 个 Epoch），AdamW wd 0.01，Warmup 5% + Cosine 到 0.1 倍，裁剪 1.0，bf16 autocast。「SFT val」是 935 条验证对话上按 Token 加权、只计算 Assistant 的 Loss；「Pretrain val」是 500 条留出的预训练文档上的 Loss，用来衡量遗忘。

| 训练配置 | SFT val | Pretrain val | 用时 |
|---|---:|---:|---:|
| Base Model，未做 SFT | 5.078 | 3.822 | — |
| 从 Base 做 SFT，lr 5e-5（课程） | 2.631 | 4.272 | 11 分钟 |
| 从 Base 做 SFT，lr 3e-4（预训练的 lr） | **1.975** | 4.803 | 12 分钟 |
| 从 Base 做 SFT，lr 1e-5（MiniMind `train_full_sft.py` 默认） | 3.293 | 4.027 | 12 分钟 |
| 从随机初始化做 SFT，lr 3e-4 | 2.589 | 6.709 | 12 分钟 |

![part3 exp02 sft training](../figures/part3_exp02_sft_training.png)

其他检查：

| 章节 | 实测 |
|---|---|
| §1 | Base Checkpoint 可以 `strict=True` 加载（544 万参数）；`n_kv_heads=8` 的模型无法加载（`k_proj` 尺寸不匹配） |
| §3 | 新的 AdamW 在第一步之前 State 为空（0 项）：没有沿用预训练的动量 |
| §4 | `[4, 512] → [4, 512, 6400] → [4, 511, 6400]`；38/38 个参数张量都有梯度（Full Fine-Tuning）；第一步 Loss 5.002，裁剪前梯度范数 9.2，`q_proj` 变化 5.0e-05（≈ lr，Adam 第一步就是这样） |
| §5 | 验证集上课程「每个 batch 平均再平均」1.9753 vs 按 Token 加权 1.9749：这里很接近，因为每个 batch 16 条长对话，差异被平均掉了 |
| §6 | Micro 2 × 8 vs batch 16：`loss / 8` 的梯度相对误差 1.95e-02，Loss 求和 / Assistant Token 总数相对误差 1.55e-07 |
| §8 | `LambdaLR(lr_lambda)` 让**第一次 optimizer.step() 用的 lr 为 0**（`lr_lambda(0) = 0`）；超过 `total_steps` 后曲线会再次上升（第 3000 步 → 2.9e-05） |
| §9 | `minigpt_sft.pth`（20.8 MiB）重新加载后 logits 完全相同；包含 model + optimizer + scheduler 的续训 Checkpoint 可以逐位一致地继续（连续 40 步 = 20 步 + 保存 / 加载 + 20 步） |
| §10 | Base Model 对所有对话 Prompt 都输出编号列表的空壳；SFT 之后回答变成助手口吻的流畅中文，**50 条留出对话的第一轮中有 46 条以 `<\|im_end\|>` 结束**（Base：0/50） |
| 显存 | 16 字节 × 5,441,792 个参数 = 83 MiB（权重 + 梯度 + AdamW，不含 Activation） |

发现：
- **预训练很重要**：同样用 3e-4，从 Base 开始的 SFT 达到 1.975，从随机初始化开始只有 2.589；随机初始化的模型也没有通用语言能力（Pretrain val 6.71）。
- **在这么小的规模下，课程的 lr 偏小**：5e-5（以及 MiniMind 的 1e-5）在 0.67 个 Epoch 里欠拟合，3e-4 的 SFT Loss 最好。代价是遗忘：预训练验证 Loss 从 3.82 涨到 4.80（3e-4）、4.27（5e-5）、4.03（1e-5）。课程说的权衡是真实存在的，但对 500 万参数、几千步的训练，天平偏向更大的 lr；MiniMind 的 1e-5 是给数据量大得多、训练长得多的场景用的。
- **LambdaLR 差一步**：用课程的 `lr_lambda`，PyTorch 会把 `lr_lambda(0) = 0` 用在第一次更新上，第 1 步白白浪费；而且没有截断，训练超过 `total_steps` 时 Cosine 会重新上升。实验里把 step 平移一位并对 progress 做了截断。
- **去掉没有 Label 的样本**：max_length 512 时课程的 Dataset 有 6% 的样本没有任何目标（Part 3 Phase 1），只会浪费计算，这里过滤掉了。
- **梯度累积**：和预训练一样，只有按 Token 加权归一化才能复现大 batch 的梯度；SFT 各 batch 的 Assistant Token 数差异更大。
- **先学会格式，内容还很弱**：SFT 很快学会了格式，模型会用助手口吻回答并以 `<|im_end|>` 停止。但内容很弱：问 `中国的首都是哪里？` 或 `1+1等于几？`，lr 3e-4 的模型会回答 MiniMind 的身份介绍（`我是由jingyaogong创建的高效小参数AI模型…`），因为 `sft_t2t_mini.jsonl` 开头的对话都是身份问答，500 万参数的模型会退回到最常见的回答。lr 5e-5 的模型更常保持在话题上，但不够流畅。如何区分指令遵循和记忆，是下一阶段的内容。
- 留给下一阶段的模型 `outputs/minigpt_sft.pth`（被 git 忽略）来自 lr 3e-4 那一组。

## 下一步：[Part 3 / Phase 03 — Evaluate & Chat Inference](part3_phase03_chat_inference.md)

用同样的 Prompt 比较随机模型、Base Model 和 SFT 模型；解码方式（Greedy、Temperature、Top-k、Top-p），推理时如何构造 Chat Template，EOS 与停止生成，以及如何判断模型是真的学会了遵循指令，还是只是记住了训练数据。
