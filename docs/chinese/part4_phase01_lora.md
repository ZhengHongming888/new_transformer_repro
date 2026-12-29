[English](../english/part4_phase01_lora.md) | **中文**

# Part 4 / Phase 01 — LoRA：Low-Rank Adaptation

> 对应实验：[`part4_exp01_lora.py`](../../experiments/part4_phase1_lora/part4_exp01_lora.py)，运行结果：[`part4_exp01_lora.log`](../../result_logs/part4_exp01_lora.log)。
> 共享代码：[`minigpt/lora.py`](../../minigpt/lora.py)（课程的 `LoRALinear`，加上 `apply_lora`、`merge_lora`、Adapter 保存 / 加载）。从 Part 2 的 Base Model 开始，使用 [Part 3](part3_phase02_sft_training_loop.md) 的 SFT 数据。

Part 3（SFT）的内容已经完成，Part 4 进入更高级的 LLM Training Techniques：从 MiniGPT 出发，理解每种技术的设计目的、数学原理、PyTorch 实现，以及在 GPU / XPU 上的执行方式。

| Phase | 主题 | |
|---|---|---|
| 1 | **LoRA（Low-Rank Adaptation）**：不完整更新模型参数，而是通过低秩矩阵学习参数更新 | Parameter-Efficient Fine-Tuning |
| 2 | **MoE（Mixture of Experts）**：把一个大 FFN 拆成多个 Expert，由 Router 为每个 Token 选择部分 Expert 计算 | Sparse Model Computation |
| 3 | **Knowledge Distillation**：让 Student Model 学习 Teacher Model 的知识，而不只是学习 Ground Truth Labels | Model Compression |
| 4 | **Advanced Training Integration**：把 LoRA、MoE、Distillation 与已有的 MiniGPT Pretraining / SFT Pipeline 联系起来 | |

| 技术 | 主要解决的问题 |
|---|---|
| LoRA | 如何低成本地 Fine-Tune 大模型？ |
| MoE | 如何增加模型容量，同时控制每个 Token 的计算量？ |
| Distillation | 如何把大模型的知识迁移到小模型？ |

它们也可以组合使用，例如 MoE Model 用 LoRA Fine-Tuning，再通过 Distillation 训练更小的 Student Model。

## 1. 为什么需要 LoRA？

预训练模型的一个 Linear Layer 计算 $Y = XW$。$d_{\text{in}} = d_{\text{out}} = 4096$ 时，$W \in \mathbb{R}^{4096\times4096}$ 有 $4096 \times 4096 = 16{,}777{,}216$ 个参数（约 16.8 M）。传统 Full Fine-Tuning 更新整个矩阵：

$$W_{\text{new}} = W_{\text{pretrained}} + \Delta W,\qquad \Delta W \in \mathbb{R}^{4096\times4096}$$

这意味着要为大量参数计算和保存 Gradient，并维护 AdamW 的 Optimizer State。**LoRA 的核心想法：Fine-Tuning 可能只需要学习一个低秩（Low-Rank）的 Weight Update，而不需要学习完整的矩阵更新。**

## 2. 数学原理：Low-Rank Decomposition

LoRA 不直接训练 $\Delta W$，而是把它分解为两个小矩阵：

$$\boxed{\Delta W = BA},\qquad A \in \mathbb{R}^{r\times4096},\quad B \in \mathbb{R}^{4096\times r}$$

$r$ 就是 **LoRA Rank**。$r = 8$ 时 $A: [8, 4096]$，$B: [4096, 8]$，$BA: [4096, 4096]$。最终的 Weight Update Shape 仍然是 `[4096, 4096]`，但真正训练的只有 A 和 B。

| | Shape | 可训练参数 |
|---|---|---:|
| Full Fine-Tuning，$\Delta W$ | 4096 × 4096 | 16,777,216 |
| LoRA，A | 8 × 4096 | 32,768 |
| LoRA，B | 4096 × 8 | 32,768 |

$$N_{\text{Full}} = 4096^2 = 16{,}777{,}216,\qquad N_{\text{LoRA}} = 2 \times 4096 \times 8 = 65{,}536,\qquad \frac{N_{\text{Full}}}{N_{\text{LoRA}}} = 256$$

**这个例子中，LoRA 的可训练参数减少了 256 倍。**但这是单个 Linear Layer 的对比，不代表整个模型的训练显存或计算量也减少 256 倍：Base Model 的 Forward、Activation 和部分 Backward 计算仍然存在。

## 3. LoRA 如何改变 Forward

```python
self.q_proj = nn.Linear(d_model, d_model, bias=False)
```

PyTorch 内部 Weight Shape 是 $W: [d_{\text{out}}, d_{\text{in}}]$，Forward 计算 $Y = XW^T$。LoRA 在原始 Linear Layer 旁边增加一个低秩分支：

$$\boxed{Y = XW^T + \frac{\alpha}{r} X A^T B^T}$$

- $W$：Pretrained Weight，冻结。
- $A, B$：LoRA 可训练参数。
- $r$：Rank；$\alpha$：LoRA Scaling Factor。

为什么需要 $\alpha / r$：Rank 变化会影响 LoRA Update 的数值尺度，Scaling Factor 用来控制 LoRA 分支对原始输出的影响。也有使用不同 Scaling 规则的变体，例如 Rank-Stabilized LoRA（rsLoRA），这里先学习标准 LoRA。

Tensor Shape（`B = 2, T = 128, d_model = 256, r = 8`）：$X: [2, 128, 256]$，$W: [256, 256]$，$A: [8, 256]$，$B_{\text{lora}}: [256, 8]$。

```text
input X [2, 128, 256]
├── base path:  X @ W.T                     -> [2, 128, 256]
└── LoRA path:  X @ A.T -> [2, 128, 8] -> @ B.T -> [2, 128, 256]
add the two paths                           -> [2, 128, 256]
```

最重要的一点：LoRA 分支的中间维度只有 8。它先把 256 维 Feature 压缩到 8 维，再从 8 维映射回 256 维，这就是 Low-Rank Adaptation 的核心。

## 4. 为什么两个小矩阵相乘就能工作？

$$\mathrm{rank}(BA) \le \min(\mathrm{rank}(B), \mathrm{rank}(A)) \le r$$

所以 $r = 8$ 时 $\mathrm{rank}(\Delta W) \le 8$：LoRA 只能学习 Rank 不超过 8 的 Weight Update，不能表示任意的 256 × 256 更新矩阵。它仍然有效，是因为很多 Fine-Tuning Task 并不需要把预训练模型的全部参数重新学习；模型已经通过 Pretraining 获得了大量通用特征，Fine-Tuning 可能只需要调整其中一部分表示，LoRA 用低维空间来表达这种调整。

- **事实**：LoRA 将更新矩阵限制为低秩分解。
- **经验观察**：很多模型和任务中，较低的 Rank 就能取得不错的 Fine-Tuning 效果。
- **不是数学保证**：Rank 越低不一定越好；不同任务、模型和目标模块需要实验确定。

## 5. 初始化：为什么 B 通常初始化为 0

标准 LoRA 通常采用 A：随机初始化（例如 Kaiming Uniform），B：零初始化。因此一开始 $\Delta W = BA = 0$，$Y = XW^T$：LoRA 刚加入时，模型输出与原始预训练模型完全一致。训练开始后，B 先获得梯度，随后 A 和 B 都可以学习。如果 A 和 B 都初始化为 0，两个矩阵的梯度都是 0，学习无法启动。

## 6. 从 Algorithm 到 PyTorch 实现

先不引入 Hugging Face PEFT，而是自己写一个 LoRA Linear Layer，更容易理解底层实现。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=16):
        super().__init__()
        self.base = base_layer
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.rank = rank
        self.scaling = alpha / rank
        # Freeze original pretrained weight
        for p in self.base.parameters():
            p.requires_grad = False
        # Low-rank matrices
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_output = self.base(x)                       # 原始 Linear 路径
        lora_hidden = F.linear(x, self.lora_A)           # LoRA 路径
        lora_output = F.linear(lora_hidden, self.lora_B)
        return base_output + (self.scaling * lora_output)
```

1. **Freeze Base Model**：`p.requires_grad = False`。原始 Weight 不更新，但冻结 Weight 不代表不经过 Base Model Forward。
2. **创建两个小矩阵**：`in_features = 256, out_features = 256, rank = 8` 时，A 为 `[8, 256]`，B 为 `[256, 8]`。
3. **计算 LoRA Branch**：`lora_hidden = F.linear(x, self.lora_A)`，`lora_output = F.linear(lora_hidden, self.lora_B)`；Shape 为 `x [2, 128, 256]`、`lora_hidden [2, 128, 8]`、`lora_output [2, 128, 256]`。
4. **两个 Branch 相加**：`return base_output + scaling * lora_output`，这就是完整的 LoRA Forward。

## 7. 把 LoRA 应用到 MiniGPT Transformer

```text
TransformerBlock
├── SelfAttention
│   ├── q_proj
│   ├── k_proj
│   ├── v_proj
│   └── o_proj            (本仓库中叫 out_proj)
└── FeedForward
    ├── gate_proj / up_proj
    └── down_proj
```

LoRA 可以应用到其中一部分或全部 Linear Layer：

```python
self.q_proj = nn.Linear(256, 256)                       # 原始
self.q_proj = LoRALinear(self.q_proj, rank=8, alpha=16)  # 替换为 LoRA
```

| Target Module | 作用 |
|---|---|
| `q_proj` | 调整 Query 表示 |
| `k_proj` | 调整 Key 表示 |
| `v_proj` | 调整 Value 表示 |
| `o_proj` | 调整 Attention Output |
| FFN projections | 调整 Feature Transformation |

一个常见的实验起点是 `q_proj` 和 `v_proj`，但并不是所有模型都应该只选这两个。

MiniGPT 预训练之后用 LoRA 做 Instruction Fine-Tuning 的流程：

```text
Pretrained MiniGPT → 加载预训练权重 → 冻结 Base Model → 在 Linear Layer 中插入 LoRA
→ 训练 LoRA A 和 B → 保存 LoRA Adapter → 加载 Base Model + Adapter → Instruction Following
```

Optimizer 只需要接收 LoRA 参数：

```python
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
```

这里的 `5e-4` 只是教学实验起点，不是所有 LoRA Task 的最佳值。

## 8. GPU / XPU 执行：LoRA 为什么能降低训练成本

`X [B, T, 256]`、`W [256, 256]`、`A [8, 256]`、`B_lora [256, 8]`：Base Path $XW^T$ 的规模与 $B \times T \times 256 \times 256$ 相关；LoRA Path $(XA^T)B^T$ 是两次矩阵乘法，规模与 $B \times T \times 256 \times 8$ 和 $B \times T \times 8 \times 256$ 相关，远小于完整的 Linear Projection。但在 Intel Xe GPU / XPU 上，还要考虑 Kernel Launch、Tile Utilization 和 Memory Traffic：

- **DPAS**：Base Model 的大 GEMM 可以利用 DPAS；小 Rank 的 LoRA GEMM 是否高效，取决于 Kernel 的 Tile Shape 和硬件支持的数据类型。
- **GRF**：保存矩阵 Tile、Accumulator 和中间结果。
- **SLM**：Workgroup 内有数据复用时可以用 SLM 共享，但小型 LoRA GEMM 不一定值得用 SLM。
- **Subgroup**：参与矩阵计算和 Reduction。
- **Memory Bandwidth**：冻结的 Base Weight 仍然要读取；LoRA 不会自动消除 Base Model 的 Weight Read。

所以 LoRA 的主要收益是减少可训练参数、Gradient 存储和 Optimizer State，而不是让整个模型的 Forward 计算消失。

## 9. LoRA Inference：把 Adapter Merge 回 Base Model

训练时 $W_{\text{effective}} = W + \frac{\alpha}{r}BA$。推理时可以一次性计算

$$\boxed{W' = W + \frac{\alpha}{r}BA}$$

然后使用 $Y = XW'^T$，不再单独运行 LoRA Branch。这叫做 **Merge LoRA Weights**：不需要额外的 LoRA GEMM 和 Kernel Launch，推理时仍然是原来的 Linear Layer 结构。如果要同时服务多个不同的 Adapter，就不适合把 Adapter 永久 Merge 到同一个 Base Weight；多 Adapter Serving 通常需要保留独立的 Adapter。

## 10. 练习

建议先用 MiniGPT 的 `d_model = 256` 做实验。

- **Exercise A — LoRA 参数计算器**：256 × 256 的 Linear Layer，Full Fine-Tuning 训练 65,536 个参数；LoRA 训练 $2 \times 256 \times r$ 个，Rank 越大可训练参数越多（减少倍数 $65{,}536 / (512 r)$）。
- **Exercise B — 哪些层应该加 LoRA？**（a）只给 `q_proj` 和 `v_proj`；（b）给所有 Attention 和 FFN Linear Layer；（c）只给 Embedding。参考思路：`q_proj + v_proj` 是合理的入门实验，需要训练的模块更少；覆盖全部 Linear Layer 可能有更大的适应能力，代价是更多 Adapter 参数和计算。两种都可以试，最后比较 Validation Loss 和 Instruction Following 质量。

本阶段需要掌握：为什么用两个低秩矩阵 A、B；为什么 $\Delta W = BA$；为什么 Base Model 冻结而 A / B 可训练；LoRA Forward 的 Tensor Shape；为什么 B 零初始化；LoRA 如何减少 Gradient 和 Optimizer State 显存；LoRA 如何 Merge 回 Base Model。

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

设置：与 Part 3 Phase 02 的 SFT 完全相同（同样 17,823 条训练对话、样本顺序、1500 步 × batch 8 × 512、Warmup 5% + Cosine 到 0.1、裁剪 1.0、bf16 autocast、AdamW wd 0.01），从 Base Model 开始，$\alpha = 16$。Full Fine-Tuning 对照是上一阶段的 `outputs/minigpt_sft.pth`（lr 3e-4）。「Pretrain val」是 500 条留出预训练文档上的 Loss（遗忘）。

| 训练配置 | 可训练参数 | SFT val | Pretrain val | 秒 / 步 |
|---|---:|---:|---:|---:|
| Base Model，未做 SFT | — | 5.078 | 3.822 | — |
| Full Fine-Tuning，lr 3e-4 | 5,441,792 | **1.975** | 4.803 | 0.25 |
| LoRA q、v，r 8，lr 5e-4（课程） | 26,624 | 4.157 | 4.122 | 0.18 |
| LoRA 全部 7 个 Linear，r 8，lr 5e-4 | 176,128 | 3.311 | 4.405 | 0.29 |
| LoRA q、v，r 8，lr 2e-3 | 26,624 | 4.000 | 4.257 | 0.22 |
| LoRA 全部，r 8，lr 2e-3 | 176,128 | 3.135 | 4.608 | 0.32 |
| LoRA 全部，r 32，lr 2e-3 | 704,512 | 2.804 | 4.640 | 0.27 |
| LoRA 全部，r 8，lr 2e-3 **+ 可训练 Embedding** | 1,814,528 | 2.054 | 5.373 | 0.28 |

![part4 exp01 lora](../figures/part4_exp01_lora.png)

| 章节 | 实测 |
|---|---|
| §1 | 4096²：16,777,216 vs 65,536（256 倍）；MiniGPT 256²，r 8：65,536 vs 4,096（16 倍）；练习 A：r 1 / 4 / 8 / 16 / 32 / 64 → 512 / 2,048 / 4,096 / 8,192 / 16,384 / 32,768。整个模型：q、v r 8 占 544 万参数的 0.49%，全部 Linear r 8 占 3.24%，r 32 占 12.95% |
| §2–3 | `[2, 128, 256] → [2, 128, 8] → [2, 128, 256]`；B 随机时 $\Delta W$ 是 256 × 256，但 Rank 为 8；Forward 与 $XW^T + \frac{\alpha}{r}XA^TB^T$ 完全相同 |
| §5 | B = 0：LoRA 的 logits 与 Base 完全相同（差 0）；第一次 Backward：A 的梯度为 0，B 的梯度不为 0（B 先学习）；A = B = 0：5 步 AdamW 之后仍然严格为 0 |
| §6 陷阱 | 用课程的 `LoRALinear` 包装 `q_proj` / `v_proj`，只会冻结这两层：用 `requires_grad` 过滤后交给 AdamW 的是 **5,140,736** 个参数（Embedding / LM Head、其他 Linear、RMSNorm），而不是 26,624 个。应先冻结整个模型（`apply_lora(freeze_base=True)`） |
| §4 | 对 Full Fine-Tuning 的更新 $W_{\text{sft}} - W_{\text{base}}$ 做 SVD：28 个矩阵平均有 27.4% 的更新能量在前 8 个奇异值里（Attention q / k / v 32–62%，FFN 10–16%），同形状随机矩阵为 7–24%；`blocks.0 q_proj` 要 Rank 32 才有 73%，Rank 128 才有 98% |
| 显存 | fp32 权重 + 梯度 + AdamW：Full 83.0 MiB；LoRA q、v r 8 21.1；全部 r 8 22.8；全部 r 32 28.8；+ Embedding 41.5 MiB。在这台 CPU 上每步时间**没有**变短（0.18–0.32 秒 vs 0.25 秒）：冻结模型的 Forward、Activation 的梯度和额外的小 GEMM 都还在 |
| §9 Merge | Merge 前后 logits 相差 1.6e-05；Merge 后的 `state_dict` 可以 `strict=True` 加载进普通 `ModernGPT`；Base + 保存的 Adapter 可以复现；CPU 上 Forward [8, 512] 未 Merge 203 ms，Merge 后 203 ms |
| Adapter | r 32 的 Adapter（56 个张量）2,768 KiB，模型 20.8 MiB；r 8 的 Adapter 704 KiB；同一个 Base 可以切换 Adapter：q、v Adapter → 清零（== Base）→ 再换回 q、v（逐位一致） |
| §8 计算 | [8, 512] 上一个 256 × 256 Projection：LoRA 分支的 FLOPs 在 r 8 时是 Base 的 6.2%，r 32 时 25%；但 CPU 上 `LoRALinear` r 8 要 364 µs，`nn.Linear` 160 µs（多了两个小 Kernel） |
| 对话 | 50 条留出第一轮以 `<\|im_end\|>` 结束：Full Fine-Tuning 46 条，LoRA 全部 r 32 40 条，LoRA + Embedding 44 条 |

320 条验证对话上按 Label 类别拆分的 Loss（空 think 块是每个回答的前 6 个 Label Token）：

| 模型 | think 块 | 回答正文 | `<\|im_end\|>` |
|---|---:|---:|---:|
| Base Model | 7.061 | 5.012 | 5.335 |
| Full Fine-Tuning lr 3e-4 | 0.119 | 2.032 | 0.390 |
| LoRA 全部 r 8 lr 2e-3 | 0.449 | 3.204 | 0.533 |
| LoRA 全部 r 32 lr 2e-3 | 0.430 | 2.870 | 0.476 |
| LoRA 全部 r 8 lr 2e-3 + Embedding | 0.119 | 2.116 | 0.496 |

发现：
- **在这个规模下 LoRA 达不到 Full Fine-Tuning**：课程的设置（q、v，r 8，lr 5e-4）只有 4.157，Full 为 1.975；更多目标模块（3.311）、更大的 lr（3.135）、更大的 Rank（2.804）都有帮助，但都达不到。500 万参数的 Base Model 本身的通用能力很少，可「引导」的东西不多，SFT 需要改变很多；实际更新只有 27% 的能量落在 Rank 8 里，Rank 8 的 Adapter 表达不了大部分更新。
- **缺的是 Embedding / LM Head**：差距主要在回答正文（3.20 vs 2.03），而不是模板 Token。MiniGPT 的 LM Head 与 Embedding 绑定，只在 7 个 Linear 上做 LoRA 时它是冻结的；只把 Embedding 设为可训练（其他地方仍是 LoRA），差距基本消失（2.054 vs 1.975）。实际的训练方案对新的对话 Token 也是这样做的（把 `embed_tokens` / `lm_head` 作为 "modules to save" 一起训练）。
- **LoRA 遗忘更少，但不是不遗忘**：纯 LoRA 的预训练 Loss 最后在 4.12–4.64，Full Fine-Tuning 是 4.80；权衡与 SFT 拟合程度一致：拟合得越好，遗忘越多。训练绑定的 Embedding 遗忘最多（5.37），因为每个输出 logit 都依赖它。
- **真实更新的 Rank 比方法本身更重要**：Full Fine-Tuning 的更新比随机矩阵集中得多（Rank 8 内的能量 27% vs 7–24%），所以低秩假设在这里部分成立；Attention 矩阵的更新比 FFN 更低秩。
- **在 CPU 上 LoRA 省的是显存，不是时间**：可训练状态从 83 MiB 降到 21–29 MiB，但每步时间没有变短，冻结模型的 Forward 和 Backward 仍然需要。Merge 之后，推理开销与 Base Model 完全一样。
- **要冻结整个模型**：课程的 `LoRALinear` 只冻结它包装的那一层；配合课程的 Optimizer 过滤，插到 q / v 上之后仍有 510 万参数可训练。
- Adapter 保存为 `outputs/part4_exp01_*.pth`（被 git 忽略）；`outputs/minigpt_lora_adapter.pth` 是纯 LoRA 中最好的一组（全部 Linear，r 32）。

## 下一步：[Part 4 / Phase 02 — MoE（Mixture of Experts）](part4_phase02_moe.md)

从 MiniMind 的 `MOEFeedForward` 开始：Router、Top-k Expert 选择、Expert 计算、Load Balancing，以及 MoE 在 GPU / XPU 上如何执行；为什么 MoE 可以有很大的参数量，但每个 Token 只激活部分 Expert。
