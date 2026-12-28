[English](../english/part2_phase03_packing_and_pretraining.md) | **中文**

# Part 2 / Phase 03 — 数据管线与 Token Packing，然后运行 Pretraining 并评估

> 对应实验：[`part2_exp03_packing_pretrain.py`](../../experiments/part2_phase3_packing_pretraining/part2_exp03_packing_pretrain.py)，运行结果：[`part2_exp03_packing_pretrain.log`](../../result_logs/part2_exp03_packing_pretrain.log)。
> 本阶段合并了两课：**Phase 3 — Training Data Pipeline & Token Packing**（第 1–6 节）和 **Phase 4 — Run Pretraining & Evaluate**（第 7–13 节）。完成后 Pretraining 就结束了，下一部分是监督微调（SFT）。

为什么不直接做 SFT？SFT 不是从零训练语言模型，而是在已经具备基本语言建模能力的预训练模型上，用 Instruction–Response 数据继续训练。如果 Pretraining 还没有完整跑通，就很难判断问题出在模型结构、数据管线还是训练过程。

## 1. 完整的数据流

```text
原始文本 "The Transformer is a neural network."
   → Tokenizer → Token IDs [101, 2048, 318, 257, ...]
   → BOS / EOS / Padding / Packing → 训练张量 input_ids [B, T]、labels [B, T]
   → GPT Forward + Causal LM Loss → Next Token Prediction
```

## 2. BOS 和 EOS 是什么

BOS = Beginning of Sequence，EOS = End of Sequence。`The Transformer is powerful.` 变成 `[BOS, 205, 318, 900, EOS]`。

为什么需要 EOS？语言模型不仅要学会预测下一个 Token，还要学会**什么时候结束一段文本**：在 `The Transformer is` 之后，目标是 `powerful EOS`，EOS 也是需要预测的 Token。

| Token | 作用 |
|---|---|
| BOS | 标记序列开始 |
| EOS | 标记序列结束 |
| PAD | 把不同长度的序列补齐 |

EOS 不一定等于 PAD，两者作用不同。并不是所有 GPT 式预训练都必须用 BOS，但 EOS 对文档边界和生成结束通常很有用。

## 3. Padding：为什么要补齐

长度为 5、3、4 的三条文本被组织成一个规则的 Tensor `[B, T] = [3, 5]`：

```python
input_ids = [
    [10, 20, 30, 40, 50],
    [11, 21, 31,  0,  0],
    [12, 22, 32, 42,  0],
]
```

第二条文本只有 3 个真实 Token，GPU 却要处理 5 个位置，这部分计算被浪费了。Batch 32、`max_seq_len` 2048、每条平均 512 个 Token 时，有效比例是 $512 / 2048 = 25\%$。Dense Attention 的计算量与 T² 相关，所以 Padding 还会浪费更多 Attention 计算；实际效率还取决于 Attention Mask、Kernel 是否跳过 Padding，以及 Batch 内的长度分布。

## 4. Token Packing：Pretraining 中非常重要的优化

```text
Document A: [10, 20, 30]
Document B: [40, 50]
Document C: [60, 70, 80, 90]
```

分别 Padding 到长度 8：24 个位置里只有 9 个有效 Token。Packing 用 EOS 把多个 Document 拼起来：

```python
packed_sequence = [10, 20, 30, EOS, 40, 50, EOS, 60, 70, 80, 90, EOS]   # max_seq_len 12 → input_ids [1, 12]
```

几乎没有 Padding：Packing 提高了 GPU/XPU 的有效计算比例，在很多 Document 都比较短的 Pretraining 里尤其明显。

**但有一个重要问题**：把 `The cat is sleeping.` 和 `The GPU is fast.` 拼成 `The cat is sleeping EOS The GPU is fast EOS`，Causal Attention 允许后一个 Document 读取前一个。这是否正确取决于训练目标：

- **Standard GPT Packing**：允许跨 Document Attention，EOS 作为边界标记，这是常见的高效预训练方式。
- **Strict Document Isolation**：每个 Document 只看自己内部的 Token，需要额外的 Block-Diagonal Attention Mask。

**EOS 只是一个普通 Token，不是 Attention 的屏障。**

## 5. max_seq_len 为什么重要

| Tensor（B 4、T 1024、d_model 512、8 个 Head、head_dim 64） | Shape |
|---|---|
| Input X | `[4, 1024, 512]` |
| Q / K / V | `[4, 8, 1024, 64]` |
| QKᵀ | `[4, 8, 1024, 1024]` |
| Attention Output | `[4, 8, 1024, 64]` |

Score 矩阵有 $B \times H \times T^2 = 4 \times 8 \times 1024^2 = 33{,}554{,}432$ 个元素；T 从 1024 增到 2048，变成 $2048^2 / 1024^2 = 4$ 倍。所以 `max_seq_len` 不只是 Dataset 参数，它直接影响 Attention FLOPs、Activation 显存、GPU/XPU 显存和训练吞吐。Flash Attention 可以不把完整的 Score 矩阵写出来，但不会把 Full Attention 的 $O(T^2)$ 变成 $O(T)$。

## 6. 实现一个 Packing 函数

```python
def pack_documents(documents, eos_token_id, max_seq_len):
    all_tokens = []
    for tokens in documents:
        all_tokens.extend(tokens)
        all_tokens.append(eos_token_id)
    chunks = []
    for i in range(0, len(all_tokens), max_seq_len):
        chunk = all_tokens[i:i + max_seq_len]
        if len(chunk) == max_seq_len:
            chunks.append(chunk)
    return chunks
```

这个教学版本会丢掉最后一个不足 `max_seq_len` 的 Chunk；实际训练中可以把它 Padding 保留，或继续跨更多 Document 拼接。Chunk 再构造成 `input_ids` 和 `labels`，在 Loss 里做 Shift（`logits[:, :-1]`、`labels[:, 1:]`）；不要在 Dataset 和 Loss 里重复 Shift。

Phase 3 练习答案：BOS 标记开始、EOS 标记结束；Packing 通过减少 Padding 提高效率（不会让 Attention 变成 O(T)）；用 EOS 拼接后，后一个 Document 默认**可以**读取前一个（Causal Mask 只阻止读取未来）；T 从 1024 增加到 2048，Full Attention 的主要计算量约为 **4 倍**。

## 7. 要训练的模型

| 参数 | 值 |
|---|---:|
| vocab_size | 6400（以 Tokenizer 实际值为准） |
| d_model | 256 |
| n_layers | 4 |
| n_heads | 8（这里用 2 个 KV Head，即 GQA） |
| d_ff | 1024 |
| max_seq_len | 512 |
| Batch Size | 8 |
| Optimizer | AdamW |
| Learning Rate | 3e-4 |

**Tokenizer 的 vocab_size 必须与模型完全一致**：Token ID 范围是 $0 \le \mathrm{id} < 6400$，Embedding 必须是 `nn.Embedding(6400, 256)`，LM Head 必须输出 `nn.Linear(256, 6400)`，否则会出现索引越界，或无法加载与 Tokenizer 对应的权重。每个 Transformer Block 的输入输出都是 `[B, T, 256]`，只有 LM Head 把 256 映射到 6400。

## 8. 从 JSONL 到 Tensor

用 MiniMind 风格的 Dataset，DataLoader 返回 `input_ids [8, 512]` 和 `labels [8, 512]`：

```python
input_ids = token_ids
labels = input_ids.clone()
labels[input_ids == pad_token_id] = -100      # 这里不 Shift，由 Loss 来 Shift
```

## 9. 真实训练中的 CrossEntropyLoss

`logits [8, 512, 6400]`（8 条序列、512 个位置、每个位置 6400 个分数）Shift 成 `[8, 511, 6400]`，对应 `labels [8, 511]`。`input_ids = labels = [10, 20, 30, 40]` 时，位置 10、20、30 的目标分别是 20、30、40：

$$L = -\frac{1}{N}\sum_{t=1}^{N}\log P_\theta(x_{t+1} \mid x_{\le t})$$

```python
loss = F.cross_entropy(shift_logits.reshape(-1, vocab_size), shift_labels.reshape(-1), ignore_index=-100)
```

Target 是 Token ID，不需要 One-hot；PyTorch 会按每个位置真实的 Token ID 取对应的 Log Probability。

## 10. Training Loop 与评估

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
model.train()
for epoch in range(num_epochs):
    total_loss = 0
    for input_ids, labels in train_loader:
        logits = model(input_ids.to(device))                                         # 1. Forward
        shift_logits = logits[:, :-1, :].contiguous()                                # 2. Shift
        shift_labels = labels.to(device)[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.reshape(-1, vocab_size),
                               shift_labels.reshape(-1), ignore_index=-100)          # 3. Cross Entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                                                              # 4. Backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)             # 5. Gradient Clipping
        optimizer.step()                                                             # 6. Update
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.4f}")
```

只看 Training Loss 下降还不够，要用一份不参与参数更新的 Validation Dataset 来评估：

```python
model.eval()
val_loss = 0.0
with torch.no_grad():
    for input_ids, labels in val_loader:
        logits = model(input_ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
        val_loss += loss.item()
val_loss /= len(val_loader)
perplexity = torch.exp(torch.tensor(val_loss))
```

$$\mathrm{PPL} = e^{\mathrm{Loss}}$$

| Validation Loss | Perplexity |
|---:|---:|
| 4.0 | 54.60 |
| 3.0 | 20.09 |
| 2.0 | 7.39 |
| 1.0 | 2.72 |

PPL 越低越好。Training Loss 和 Validation Loss 都下降：模型在学习；Training 下降、Validation 上升：可能过拟合；两者都不下降：检查 Learning Rate、Tokenizer、Label Shift、Dataset 和模型 Forward。PPL 不能跨不同 Tokenizer 或不同 Dataset 比较。

## 11. 保存训练好的模型

```python
torch.save(model.state_dict(), "minigpt_pretrained.pth")
model = MiniGPT(config)
model.load_state_dict(torch.load("minigpt_pretrained.pth", map_location=device, weights_only=True))
model.eval()
```

| 类型 | 保存内容 | 用途 |
|---|---|---|
| Model Checkpoint | `model.state_dict()` | 推理、SFT |
| Resume Checkpoint | Model + Optimizer + Scheduler + Step | 中断后继续训练 |

后面做 SFT 时，主要需要预训练模型的 Model Checkpoint。

## 12. 预测下一个 Token 与生成

```python
input_ids = torch.tensor([tokenizer.encode("The Transformer", add_special_tokens=True)], device=device)   # 注意事项见下文
with torch.no_grad():
    logits = model(input_ids)                         # [1, 4, 6400]
    next_token_logits = logits[:, -1, :]              # [1, 6400]
    next_token_id = torch.argmax(next_token_logits, dim=-1)   # [1]
```

位置 t 的输出预测位置 t+1，所以只取最后一个位置，就能预测 Prompt 之后的下一个 Token。贪心自回归生成：

```python
@torch.no_grad()
def generate(model, input_ids, max_new_tokens, eos_id):
    model.eval()
    for _ in range(max_new_tokens):
        context = input_ids[:, -model.max_seq_len:]
        logits = model(context)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == eos_id:
            break
    return input_ids
```

每生成一个 Token 都要再做一次 Forward；Part 1 Phase 7 的 KV Cache 就是为了避免重复计算历史 Token。

从 GPU/XPU 看一个训练 Step：Embedding（查表，访存）、QKV Projection 和 FFN（GEMM，DPAS / 矩阵引擎）、Attention（QKᵀ、Softmax、PV：GEMM + Reduction）、LayerNorm / RMSNorm（Subgroup / SIMD 上的 Reduction）、Backward（梯度 GEMM 和 Reduction）、AdamW（逐元素更新，受内存带宽限制）。训练要保存或重算 Forward 的 Activation，还要存参数、梯度和 AdamW 状态；Decode 推理更关注 KV Cache 的读取和内存带宽。

## 13. 完成检查与下一步

- [x] Tokenizer 的 vocab_size 与模型一致
- [x] Dataset 正确处理 BOS / EOS / PAD
- [x] Dataset 没有提前 Shift Labels（在 Loss 里 Shift）
- [x] Training Loss 持续下降
- [x] Validation Loss 没有明显恶化
- [x] 成功保存并重新加载 Model Checkpoint
- [x] 输入 Prompt 后能生成新的 Token

**Pretraining 与 SFT 的区别**：Pretraining 学习语言和知识（`The capital of France is` → `Paris`，Next Token Prediction）；SFT 学习遵循指令（`User: What is the capital of France?` → `Assistant: The capital of France is Paris.`）。SFT 仍用同一个 GPT 和 CrossEntropyLoss，变化在于：数据变成 Instruction / Response、要组织成 Chat Template、Loss 通常只算 Assistant 回答，以及用预训练 Checkpoint 初始化模型。

## 14. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU，16 线程）

| 章节 | 实测 |
|---|---|
| §2 | MiniMind 的特殊 Token：BOS `<\|im_start\|>` 1、EOS `<\|im_end\|>` 2、PAD `<\|endoftext\|>` 0，三者不同 |
| §3 | `[3,5]` 的例子 15 个位置里有 12 个真实 Token；MiniMind 子集：613 万个文本 Token，平均每条 204 个（中位数 176，最长 1756）。Padding 后真实 Token 占比：**max_len 128 时 91.7%，但 73% 的文本被截断、43% 的 Token 被丢弃**；512 时 40.1%（1.6% 被截断）；2048 时 10.1% |
| §4/6 Packing | `pack_documents` 复现 `[10,20,30,EOS,40,50,EOS,60,70,80,90,EOS]`；max_seq_len 5 时丢掉最后的 `[90, EOS]`。把训练集按每个 Document `BOS 文本 EOS` 拼接、切成 512：12,093 个 Chunk，Padding 0%，只丢弃 248 个 Token（0.004%），每个 Chunk 平均有 2.5 个 Document 起点 |
| §4 Attention | 拼接 `The cat is sleeping.` + `The GPU is fast.`：替换 Document A 会让 Document B 的 logits 变化 0.37（跨文档 Attention）；加上 Block-Diagonal 文档 Mask 后，Document B 的 logits 与单独运行 Document B 一致（2.1e-07） |
| §5 | T 1024 时 Score 矩阵 33,554,432 个元素（fp32 128 MiB），2048 时 512 MiB；实测 Attention 矩阵乘 FLOPs 在 T 每翻倍时变成 4.0 倍 |
| §7/8 | 上面的配置：544 万参数；`tokenizer.encode(..., add_special_tokens=True)` 与 `False` 返回完全相同的 ID（见下文说明） |
| §10 训练 | 两组都是：batch 8 × 512、3000 步、AdamW 3e-4、wd 0.01、Warmup 5% + Cosine、裁剪 1.0、bf16、N(0, 0.02) 初始化；留出集 = 1,000 条没见过的 Document，每条单独评估 |
| §10 结果 | **Padded**（每行一个 Document、补到 512）：训练了 490 万个真实目标 Token，留出集 Loss 4.231（PPL 68.8），17.9 分钟。**Packed**：训练了 1226 万个真实目标 Token，留出集 Loss **3.835（PPL 46.3）**，19.6 分钟。Validation Loss 每次评估都在下降（5.33 → 3.84），并且与 Training Loss（3.79）接近：训练约 2 个 Epoch 没有过拟合 |
| §10 评估 | 在 Packed 的留出 Chunk 上，按 Token 加权的 Loss 3.8260 与课程「每个 batch 平均再平均」的 3.8259 一致，因为每个 Chunk 都是满的 |
| §11 | `minigpt_pretrained.pth` 20.8 MiB；用 `weights_only=True` 重新加载后 logits 完全相同，Embedding 与 LM Head 的权重共享仍然保留 |
| §12 | 课程的 `generate()` 与带 KV Cache 的版本，对每个 Prompt 都生成相同的 Token；200 条留出文本在真实结尾处的 P(EOS) 平均 0.351，在中间只有 0.0026 |
| §13 | 7 项检查全部通过 |

![part2 exp03 packing pretraining](../figures/part2_exp03_packing_pretrain.png)

Packed 模型的生成（贪心，最多 40 个 Token）：

```text
今天天气很好，我们一起去 → 公园散步。我喜欢在公园里玩耍。我喜欢去海滩，享受着海滩。…
人工智能是             → 人工智能的，它是如何解决的？人工智能在医疗领域的应用，包括医疗、医疗、医疗…
中国的首都是           → “中国”的诗歌。“中国”是“中国”的诗句。…
The capital of France is → a good. 1. 什么？ 2. 你喜欢吃什么？ …
```

发现：
- **Packing 是目前效果最大的改进**：相同计算量（3000 步 × 8 × 512）下，Padding 浪费了 60% 的位置；Packing 训练的真实 Token 是 2.5 倍，留出集 Loss 从 4.231 降到 3.835。两组用时差不多：CPU 上的 Kernel 不会跳过 Padding。
- **之前阶段的截断**：Part 2 Phase 1–2 用的是 `max_len 128`，看起来效率很高（92% 是真实 Token），但截断了 73% 的文本、丢掉了 43% 的数据。那两个阶段的 Loss（3.46–3.49）不能和本阶段直接比较：序列长度不同，而且评估的是截断后的文档。
- **`add_special_tokens=True` 什么也没加**：MiniMind Tokenizer 没有定义 post-processor，课程里的 `tokenizer.encode(text, add_special_tokens=True)` 与 `False` 结果相同，既没有 BOS 也没有 EOS。依赖这个参数的数据管线会在没有边界 Token 的情况下训练而不报错；本实验像 MiniMind 的 Dataset 一样显式插入 BOS / EOS，推理时也在开头加 BOS。
- **EOS 不是屏障**：标准 Packing 下 Document 能看到前面的 Document；Block-Diagonal Mask 可以精确地隔离它们，而且因为 RoPE 是相对位置，结果和单独运行每个 Document 完全一样。本实验的训练用的是标准 Packing。
- **仍然没有学到事实**：544 万参数、1200 万个 Token，学到的是风格、话题和什么时候结束（文本结尾处 P(EOS) 0.35），而不是知识：`The capital of France is` → ` a`。这个规模下这是预期的；SFT 教的是问答格式，而不是事实。
- 课程 Phase 4 的结构图画的是早期的 MiniGPT（可学习位置编码、LayerNorm）；这里训练的是 Part 1 的 ModernGPT（RoPE、RMSNorm、GQA、SwiGLU）。

## 下一步：[Part 3 — Supervised Fine-Tuning (SFT)](part3_phase01_sft_dataset.md)

从 MiniMind 的 SFT 数据开始，研究 `User → Assistant` 数据格式、Chat Template、Label Masking，以及为什么 SFT 只对 Assistant 回答计算 Loss，把一个只会续写文本的 Base Model 变成能回答问题的 Assistant Model。
