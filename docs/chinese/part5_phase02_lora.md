[English](../english/part5_phase02_lora.md) | **中文**

# Part 5 / Phase 02 — MiniGPT + LoRA

> 对应实验：[`part5_exp02_lora.py`](../../experiments/part5_phase2_lora/part5_exp02_lora.py)，运行结果：[`part5_exp02_lora.log`](../../result_logs/part5_exp02_lora.log)。
> 从 Part 2 的 Base Model 开始，用 [`minigpt/sft_runner.py`](../../minigpt/sft_runner.py)（Part 3 的 SFT 设置）训练。为 [Phase 05](part5_phase05_evaluation.md) 写出 `outputs/part5_lora_adapter.pth` 和 Merge 后的 `outputs/part5_lora_merged.pth`。原理已在 [Part 4 / Phase 01](part4_phase01_lora.md) 讲过；这一阶段把 LoRA 真正加入从零实现的 MiniGPT，完成一个可以训练的 LoRA Fine-Tuning Model。

## 1. LoRA 到底修改了什么

Attention 计算 $Q = XW_Q$、$K = XW_K$、$V = XW_V$；$X: [B, T, 256]$、$W_Q: [256, 256]$ 时 $Q: [B, T, 256]$。Full Fine-Tuning 会更新整个 $W_Q$。LoRA 冻结它，增加两个小矩阵：

$$W'_Q = W_Q + \Delta W_Q,\qquad \Delta W_Q = \frac{\alpha}{r}BA,\qquad A: [r, 256],\ B: [256, r]$$

```text
original:     X [B, T, 256] → frozen W_Q [256, 256] → Q [B, T, 256]
LoRA branch:  X [B, T, 256] → A [8, 256] → B [256, 8] → ΔQ [B, T, 256]
add:          Q + ΔQ
```

LoRA 不改变 Transformer 的输入和输出 Shape，只改变 Linear Projection 的计算路径。

## 2. Parameter Count：为什么 LoRA 节省训练参数

Q Projection 有 $256 \times 256 = 65{,}536$ 个参数；LoRA r 8 新增 $8 \times 256 + 256 \times 8 = 4{,}096$ 个，约 6.25%。如果 Q、K、V、O 都加 LoRA，每层新增 $4 \times 4096 = 16{,}384$。实际节省多少训练显存，还取决于 Optimizer State、Gradient 和 Activation。

## 3. 从零实现 LoRALinear

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank=8, alpha=16, dropout=0.0, bias=False):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)   # 原始 Linear Layer
        self.base.requires_grad_(False)                               # 冻结原始权重
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)   # LoRA A 和 B
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        base_output = self.base(x)                                    # 原始 Projection
        lora_output = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)   # LoRA Branch
        return base_output + self.scaling * lora_output
```

$$Y_{\text{base}} = XW^T,\qquad Y_{\text{lora}} = (XA^T)B^T,\qquad Y = XW^T + \frac{\alpha}{r}(XA^T)B^T$$

先乘 A 再乘 B，就不需要构造完整的 $\Delta W$。$X: [8, 512, 256]$、$A: [8, 256]$、$B: [256, 8]$ 时：$XA^T: [8, 512, 8]$，然后 $(XA^T)B^T: [8, 512, 256]$；LoRA 分支的中间 Tensor 只有 8 个 Feature，而不是 256 个。

**为什么 B 初始化为 0**：$B = 0$ 时 $\Delta W = BA = 0$、$W' = W$，刚加入 LoRA 时模型行为与原始 Base Model 完全一致。训练开始后 B 逐渐更新，LoRA 分支学习新任务。初始时 A 的梯度为零（因为 B 为零），但 B 能得到非零梯度，这是正常的。

## 4. 把 LoRA 加入 MiniGPT Attention

```python
self.q_proj = nn.Linear(d_model, d_model)          # 原来
self.k_proj = nn.Linear(d_model, d_model)
self.v_proj = nn.Linear(d_model, d_model)
self.o_proj = nn.Linear(d_model, d_model)

self.q_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)   # 替换后：Q / K / V / O 都有 LoRA
self.k_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)
self.v_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)
self.o_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)
```

如果原始模型已经训练好，必须把 Pretrained Weights 加载到 `base.weight`（和 `base.bias`）：先加载再插入 LoRA，或者先构造 LoRA Model 再正确映射原始 Linear Weights，不能让原始 Weight 丢失。

## 5. 冻结 Base Model，只训练 LoRA

```python
for name, param in model.named_parameters():
    if "lora_A" in name or "lora_B" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4)
```

Filter 的作用：Base Model 已被冻结，不希望 AdamW 为这些参数创建和维护 Optimizer State。

## 6. GPU / Intel XPU：LoRA 会更快吗？

LoRA 减少了可训练参数、Gradient 显存、Optimizer State 和 Weight Gradient 计算，但**不一定减少 Forward FLOPs**。Q Projection 原来的 GEMM 是 $[BT, 256] \times [256, 256]$，LoRA 再加两个 $[BT, 256] \times [256, 8]$ 和 $[BT, 8] \times [8, 256]$，所以未 Merge 的 LoRA Forward 计算更多。在 Intel Xe 上：Base GEMM 可以用 DPAS，LoRA 的两个小 GEMM 可能达不到同样的硬件利用率；GRF 要存放中间 Tensor 和 Accumulator；小 GEMM 可能受 Kernel Launch 开销影响；合理的 Kernel Fusion 可以减少中间结果的 Global Memory 访问。推理时可以 Merge：$W_{\text{merged}} = W + \frac{\alpha}{r}BA$，重新使用普通 Linear GEMM；但需要同时服务多个 Adapter 时，不能简单地把它们都 Merge 进同一份 Weight。

## 7. 练习

```python
layer = LoRALinear(in_features=256, out_features=256, rank=8, alpha=16)
x = torch.randn(8, 512, 256)
y = layer(x)
print("Input:", x.shape)
print("Output:", y.shape)
trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
total = sum(p.numel() for p in layer.parameters())
print("Trainable:", trainable)
print("Total:", total)
```

| # | 问题 | 答案 |
|---|---|---|
| 1 | `rank=8` 时，`[8, 512, 256]` 经过 LoRA A 后的 Shape？ | `[8, 512, 8]`：A 把最后一维从 256 压缩到 Rank |
| 2 | 为什么 LoRA B 通常初始化为 0？ | 保证初始的 Weight Update $BA$ 为 0，不改变 Base Model |
| 3 | LoRA 一定会减少推理 FLOPs 吗？ | 不会：未 Merge 时多两个 GEMM；Merge 后恢复为普通 Linear |

## 8. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

设置：从 Part 2 的 Base Model 开始，用 `sft_runner.train_sft`：Part 3 顺序的 17,823 条 SFT 对话，1500 步 × batch 8 × 512，AdamW wd 0.01，Warmup 5% + Cosine 到 0.1，裁剪 1.0，bf16，α = 16。LoRA 用课程的 `LoRALinear` 插入（把 W 复制到 `base.weight`），用课程的按名称过滤冻结。

| 训练配置 | 可训练参数 | SFT val | Pretrain val | 用时 |
|---|---:|---:|---:|---:|
| Base Model，未做 SFT | — | 5.078 | 3.822 | — |
| Full Fine-Tuning lr 3e-4（Part 3） | 5,441,792 | **1.975** | 4.803 | 12 分钟 |
| LoRA q、k、v、o，r 8，lr 5e-4，课程的 A 初始化（课程设置） | 53,248 | 3.882 | 4.217 | 8.2 分钟 |
| LoRA q、k、v、o，r 8，lr 2e-3，课程的 A 初始化 | 53,248 | 3.682 | 4.330 | 8.7 分钟 |
| LoRA q、k、v、o，r 8，lr 2e-3，Kaiming A 初始化 | 53,248 | 3.688 | 4.339 | 7.3 分钟 |
| LoRA 全部 7 个 Linear，r 16，lr 2e-3，Kaiming A | 352,256 | **2.949** | 4.636 | 8.9 分钟 |

| 章节 | 实测 |
|---|---|
| §1 | `X [8, 512, 256] → X Aᵀ [8, 512, 8] → ΔQ [8, 512, 256]`；Q + ΔQ 与 Q 的 Shape 相同 |
| §2 | 每个 256 × 256 Projection：65,536 vs 4,096（6.25%）；本仓库是 GQA，`k_proj` / `v_proj` 为 256 → 64，所以 q、k、v、o 每层新增 4,096 + 2,560 + 2,560 + 4,096 = **13,312**（不是 16,384），整个模型 53,248 |
| §3 / §7 | 课程的练习打印 `Input (8, 512, 256)`、`Output (8, 512, 256)`、`Trainable 4096`、`Total 69632`；B = 0 时输出与 Base 完全相同；第一次 Backward：A 的梯度为 0，B 的梯度不为 0。课程的 A 初始化（0.01·N(0, 1)，std 0.010）比 Kaiming Uniform（std 0.036，Part 4 / PEFT）小 3.6 倍 |
| §4 | 按课程写的 `self.q_proj = LoRALinear(d_model, d_model)` 会**新建一个随机的 Base**：预训练 val Loss 7.919，而不是 3.739；把 W 复制进 `base.weight` 则严格保持 3.739。共 16 个 `LoRALinear`（q、k、v、o × 4 层）；k_proj 的 Base `[64, 256]`、A `[8, 256]`、B `[64, 8]` |
| §5 | 按名称过滤后：总参数 5,495,040，可训练 53,248，冻结 5,441,792；AdamW 一步后有 32 个张量、106,496 个值（= 2 × 可训练参数）；冻结参数都没有 `.grad` |
| §6 | 未 Merge 的 Forward [8, 512]：53.59 vs 53.15 GFLOP（+0.82%）；训练一步 0.28 秒，Full Fine-Tuning 0.34 秒（测量时其他训练也在跑；干净的延迟见 Phase 05） |
| §8 Merge | Merge 前后 logits 差 1.5e-05；Merge 后 SFT val 2.949；保存 `outputs/part5_lora_merged.pth`（普通 ModernGPT）和 Adapter（1,376 KiB） |
| §8 多 Adapter | 同一个冻结的 Base，换装两个 q、k、v、o Adapter：SFT val 3.670 和 3.674；把两个都 Merge 进一份权重 $W + \Delta W_1 + \Delta W_2$：**6.209**，比 Base Model 还差 |

发现：
- **课程的设置能用，但在这个规模下偏弱**：q、k、v、o r 8、lr 5e-4 得到 3.882（比 Part 4 的 q、v r 8 的 4.157 好）。lr 提高 4 倍有帮助（3.682）；把 FFN 也覆盖并用 r 16 帮助最大（2.949），但仍比 Full Fine-Tuning 高 1.0，与 Part 4 找到的原因一致：Embedding / LM Head 被冻结。
- **A 的初始化在这里影响很小**：0.01·N(0, 1) 和 Kaiming 分别为 3.682 和 3.688：Adam 的逐参数归一化在最初几步之后就抹平了 3.6 倍的尺度差异。
- **课程的插入代码会丢掉预训练权重**：用新构造的 `LoRALinear` 替换 `nn.Linear`，相当于在随机 Base 上训练 Adapter，而且不报错；要把 W 复制进 `base.weight`（或者像 `minigpt.lora` 那样包装已有的层）。
- **Adapter 不能靠 Merge 叠加**：两个在同一 Base 上分别训练的 Adapter，单独换装都正常，但相加后严重过冲（6.209）：多 Adapter Serving 要让它们保持独立。
- **LoRA 省的是训练状态，不是计算量**：AdamW 只保存 106,496 个值，而不是 1090 万；在 Merge 之前，Forward 还多 0.8% 的 FLOPs。

## 下一步：[Part 5 / Phase 03 — MiniGPT + MoE](part5_phase03_moe.md)

在 Transformer Block 中使用课程的 `MoEFeedForward`：Router、Top-k、Token Dispatch 与 Combine、负载均衡 Loss，以及对转换成 MoE 的 Dense Checkpoint 做微调。
