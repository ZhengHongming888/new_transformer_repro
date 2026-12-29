[English](../english/part5_phase01_project_setup.md) | **中文**

# Part 5 / Phase 01 — 项目架构与实验设置

> 对应实验：[`part5_exp01_project_setup.py`](../../experiments/part5_phase1_project_setup/part5_exp01_project_setup.py)，运行结果：[`part5_exp01_project_setup.log`](../../result_logs/part5_exp01_project_setup.log)。
> 本阶段新增的共享代码：[`minigpt/config.py`](../../minigpt/config.py)（`MiniGPTConfig`、`build_model`、`count_parameters`、Checkpoint 路径）、[`minigpt/sft_runner.py`](../../minigpt/sft_runner.py)（整个 Part 5 共用的 SFT 数据 / 训练 / 评估设置），以及 [`minigpt/moe.py`](../../minigpt/moe.py) 中的 `upcycle_dense_to_moe`。

Part 1–4 分别学习了 Transformer、Pretraining、SFT、LoRA、MoE 和 Knowledge Distillation。Part 5 要做一件更重要的事：**把这些技术真正整合进一个 MiniGPT 项目，让它们从独立的概念变成可以运行、训练和比较的模型。**

| Phase | 内容 |
|---|---|
| 1 — 项目架构与实验设置 | 统一 Model、Tokenizer、Checkpoint、Dataset 和 Training Pipeline（本阶段） |
| 2 — MiniGPT + LoRA | 加载 Base Model、冻结原始权重、插入 LoRA Adapter，并完成 SFT |
| 3 — MiniGPT + MoE | 把 Dense FFN 替换成 Router + Experts，加入 Load Balancing Loss |
| 4 — Teacher-Student Distillation | 用较大的 Teacher 训练较小的 Student |
| 5 — 模型评估与性能对比 | 比较 Dense、LoRA、MoE、Distilled Model 的参数量、显存、Latency、Perplexity |

这一阶段先不写 Kernel，也不急着训练，先把整个项目设计正确。

## 1. 整个项目最终是什么样子

```text
MiniMind dataset (pretraining / SFT / distillation)
  → tokenizer (text → input_ids → [B, T])
  → MiniGPT backbone: embedding → Transformer blocks → norm
       FFN: dense FFN | MoE FFN;  optional LoRA adapters on the linear layers
  → LM head ([B, T, d_model] → [B, T, vocab_size])
  → next-token prediction / chat response
```

LoRA 和 MoE 是两种不同的模型修改：LoRA 修改 Linear Layer 参数的训练方式，MoE 修改 FFN 的计算架构。两者可以同时使用，例如 MoE Expert 内部的 Linear Layer 也可以加 LoRA。

## 2. 统一 Model Configuration

```python
class MiniGPTConfig:
    vocab_size = 6400
    max_seq_len = 512
    d_model = 256
    n_layers = 4
    n_heads = 8
    d_ff = 1024
    dropout = 0.1
```

模型所有 Tensor 的 Shape 都依赖这些参数，$X \in \mathbb{R}^{B\times T\times d_{\text{model}}}$。B = 8、T = 512、d_model = 256、vocab_size = 6400，`head_dim = 256 / 8 = 32` 时：

| Tensor | Shape |
|---|---|
| Input IDs | `[8, 512]` |
| Embedding | `[8, 512, 256]` |
| Q / K / V | `[8, 8, 512, 32]` |
| Attention Scores | `[8, 8, 512, 512]` |
| FFN Hidden | `[8, 512, 1024]` |
| LM Logits | `[8, 512, 6400]` |

## 3. Checkpoint 兼容性：非常重要

```python
pretrained_model = MiniGPT(config)
checkpoint = torch.load("pretrained_model.pth", map_location="cpu")
pretrained_model.load_state_dict(checkpoint)
```

**Pretrained Model 和 Fine-Tuning Model 必须保持兼容的参数 Shape。**Q Projection $W_Q \in \mathbb{R}^{256\times256}$ 加上 LoRA 后是 $W'_Q = W_Q + \frac{\alpha}{r}BA$，$A \in \mathbb{R}^{r\times256}$、$B \in \mathbb{R}^{256\times r}$，所以 $BA \in \mathbb{R}^{256\times256}$：原始 Weight 的 Shape 不变，LoRA 只是额外增加两个低秩矩阵。

MoE 不一样。Dense FFN 只有一个 $W_1 \in \mathbb{R}^{1024\times256}$；MoE 有多个 Expert，每个都有自己的 FFN Weight。**Dense Checkpoint 不能直接无损加载成 MoE Checkpoint**，需要额外设计 Weight Initialization 或 Conversion。

## 4. 项目目录

```text
MiniGPT/
├── config.py, model.py, tokenizer.py
├── dataset/        pretrain_dataset.py, sft_dataset.py
├── modules/        attention.py, feedforward.py, lora.py, moe.py
├── trainers/       pretrain.py, sft.py, train_lora.py, train_moe.py, distillation.py
├── checkpoints/
└── evaluation/     perplexity.py, benchmark.py
```

## 5. GPU / Intel XPU 执行角度

| 组件 | 主要计算 | XPU 关注点 |
|---|---|---|
| QKV Projection | GEMM | DPAS、GRF |
| Attention | QKᵀ、PV | GRF、SLM、Subgroup |
| Dense FFN | GEMM | DPAS、Memory Bandwidth |
| MoE Router | GEMM + Top-k | Reduction、Gather、Scatter |
| MoE Experts | Grouped GEMM | DPAS、Workgroup Scheduling |
| LoRA | 两个小 GEMM | Kernel Launch、融合机会 |
| Distillation | Softmax + KL | Memory Bandwidth、Reduction |

最终不只是比较模型参数量，还要研究这些架构变化如何改变 GPU / XPU 上的执行模式。

## 6. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | LoRA 的核心特点？ | 冻结 Base Model，只训练低秩 Adapter |
| 2 | Dense FFN 转成 MoE，为什么不能直接加载原始 Checkpoint？ | Expert 改变了参数布局和数量 |
| 3 | LoRA 和 MoE 能否同时使用？ | 可以：LoRA 是参数适配方法，MoE 是 FFN 架构 |

## 7. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

**所有模型用同一个工厂函数构建**（`minigpt/config.py` 中的 `build_model`）：

| 模型 | 总参数 | 可训练 | 冻结 |
|---|---:|---:|---:|
| Dense（Part 2 / 3 的模型） | 5,441,792 | 5,441,792 | 0 |
| Dense + LoRA q、k、v、o r 8 | 5,495,040 | 53,248 | 5,441,792 |
| MoE 8 × d_ff 512，top-2 | 14,887,168 | 14,887,168 | 0 |
| MoE + 每个 Expert 内 LoRA r 8（96 个 `LoRALinear`） | 15,476,992 | 589,824 | 14,887,168 |
| Student d_model 128，4 层 | 1,770,624 | 1,770,624 | 0 |

| 章节 | 实测 |
|---|---|
| §2 配置 | 本仓库的 Backbone 是 Part 1 的 ModernGPT：**GQA**（2 个 KV Head），没有 Dropout；课程的配置是 MHA、Dropout 0.1。用 Hook 在 8 × 512 条真实 SFT 样本的 Forward 上测得的 Shape 与课程的表一致，只有 **K / V 是 `[8, 2, 512, 32]`**（比 MHA 的 `[8, 8, 512, 32]` 小 4 倍）；一层 Attention Scores fp32 占 64 MiB，Logits 100 MiB |
| §3 LoRA | 先构建 LoRA 模型、再用 `strict=False` 加载 Dense Checkpoint：48 个 Missing Key（`*.lora_A`、`*.base.weight`）、16 个 Unexpected Key（`*.q_proj.weight`），**Base Weight 保持随机**：预训练 val Loss 7.827，而不是 3.739。把 Key 重映射到 `*.base.weight`，或者先加载 Dense Checkpoint 再包装（`apply_lora`），都得到严格的 3.739；`merge_lora` 之后的 state_dict 可以 `strict=True` 加载进普通模型 |
| §3 MoE | 把 Dense Checkpoint 加载进 MoE 模型，`strict=True` 时报错（缺少 `mlp.gate`、`mlp.experts.*`，多出 `mlp.gate_proj`）；`strict=False` 时 100 个 Key 保持随机初始化，Loss **8.511**，悄无声息地出错。**Upcycling**（把每个 Block 的 Dense SwiGLU 复制到全部 8 个 Expert）复现 Dense 的 Logits：top-2 差 8.1e-06，top-1 差 9.4e-06，因为归一化后的 Routing 权重之和为 1；加 1% 权重噪声后仍为 3.739 |
| §4 目录 | 课程目录中的每一项都对应本仓库的一个文件（见下表） |
| §5 开销 | 一层，[8, 512]，fp32，16 线程（见下表） |

| 课程的目录 | 本仓库 |
|---|---|
| `config.py` | `minigpt/config.py` |
| `model.py`、`modules/attention.py`、`feedforward.py` | `minigpt/modern_gpt.py` |
| `tokenizer.py` | `data/minimind`（MiniMind Tokenizer） |
| `dataset/pretrain_dataset.py`、`sft_dataset.py` | `minigpt/dataset.py`、`minigpt/sft.py` |
| `modules/lora.py`、`moe.py` | `minigpt/lora.py`、`minigpt/moe.py` |
| `trainers/*.py` | `minigpt/train_utils.py`、`minigpt/sft_runner.py`、`experiments/` |
| `checkpoints/` | `outputs/`（被 git 忽略） |
| `evaluation/perplexity.py`、`benchmark.py` | `experiments/part5_phase5_evaluation/` |

| 组件（一层，[8, 512]） | ms | GFLOP | GFLOP/s |
|---|---:|---:|---:|
| QKV Projection | 0.50 | 0.81 | 1,619 |
| Attention 核心 QKᵀ、Softmax、PV | 14.1 | 2.15 | 152 |
| 完整 Attention 模块（含 RoPE、Mask、GQA repeat） | 31.1 | | |
| Dense SwiGLU FFN d_ff 1024 | 8.6 | 6.44 | 750 |
| MoE Router GEMM + Softmax + top-2 | 0.35 | 0.02 | 48 |
| MoE FFN 8 × d_ff 512，top-2 | 6.1 | 6.44 | 1,057 |
| 带 LoRA r 8 的 q_proj（未 Merge） | 0.29 | 0.57 | 1,992 |
| 普通 q_proj | 0.15 | 0.54 | 3,484 |
| KD：6,400 维上的 softmax + log_softmax + KL（4,096 个位置） | 57.1 | | |

发现：
- **用同一个工厂函数和同一套数据设置**：Part 5 后面的实验都用 `build_model` 构建模型、用 `sft_runner.train_sft` 训练（与 Part 3 Phase 02 相同的 17,823 条对话、样本顺序、学习率曲线和评估），结果可以直接比较。
- **Checkpoint 错误会悄悄发生**：`strict=False` 是把 Base Model 加载进改造后模型的常用方式，但这里它会让 LoRA 的 Base Weight（Loss 7.8）或 MoE 的 Expert（Loss 8.5）保持随机，而且不报错。应该先加载 Dense Checkpoint 再包装，并在加载后立即检查 Loss。
- **Dense → MoE 有无损的转换方法**：把 Dense FFN 复制进每个 Expert，第 0 步时就是严格的 Dense 函数；Phase 3 从这里开始微调。
- **在 CPU 上 FLOPs 也不等于时间**：Attention 核心只有 152 GFLOP/s，Projection 是 1,600–3,500（Softmax、Mask、小的 Batched GEMM）；词表上的 KD Softmax / KL 比一整层 FFN 还慢；未 Merge 的 LoRA 分支只多 6% FLOPs，却让一个 Projection 的时间翻倍。

## 下一步：[Part 5 / Phase 02 — MiniGPT + LoRA](part5_phase02_lora.md)

在 MiniGPT 的 Attention 中使用课程的 `LoRALinear`：冻结 Base Weight、统计可训练参数，以及完整的 LoRA SFT 训练循环。
