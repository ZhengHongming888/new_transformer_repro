[English](../english/part2_phase01_pretraining_data.md) | **中文**

# Part 2 / Phase 01 — 用 MiniMind 数据预训练我们的 GPT

> 对应实验：[`part2_exp01_pretrain.py`](../../experiments/part2_phase1_pretraining/part2_exp01_pretrain.py)，运行结果：[`part2_exp01_pretrain.log`](../../result_logs/part2_exp01_pretrain.log)。
> 数据：先运行 [`scripts/prepare_part2_data.sh`](../../scripts/prepare_part2_data.sh)（MiniMind Tokenizer + `pretrain_t2t_mini.jsonl` 前 31,000 行）。
> 共享代码：[`minigpt/modern_gpt.py`](../../minigpt/modern_gpt.py)（Part 1 Phase 10 的模型，未改动）和 [`minigpt/dataset.py`](../../minigpt/dataset.py)（本阶段的 `PretrainDataset`）。

从这里开始进入第二部分：**把 Part 1 写好的 MiniGPT 真正训练起来，通过 Pretraining 学习语言，最后能根据 Prompt 预测下一个 Token。**
这部分参考 [MiniMind](https://github.com/jingyaogong/minimind) 仓库的 Pretraining Dataset、Data Pipeline 和 Training Loop，但把这些设计迁移到我们自己的 `ModernGPT` 上，而不是直接用 MiniMind 已经实现好的模型。

```text
Raw Text Dataset → Tokenizer → Token IDs → Training Dataset → ModernGPT → Next Token Prediction
      → Loss（Cross Entropy）→ Backpropagation → Optimizer Update → Trained GPT → Prompt → 下一个 Token
```

**Pretraining 不是让模型背下一份文本**，而是通过海量的 Next Token Prediction，让模型学到 Token 之间的统计和语义关系。

## 1. MiniMind 的 Pretraining 数据

我们用 MiniMind 当前的 MiniMind-3 数据，而不是早期的 `pretrain_hq.jsonl`。

| 文件 | 大小 | 用途 | README 推荐的 max_seq_len |
|---|---:|---|---:|
| `pretrain_t2t_mini.jsonl` | 1.2 GB | 轻量预训练，适合快速复现（推荐入门） | 约 768 |
| `pretrain_t2t.jsonl` | 10 GB | 主线预训练数据 | 约 380 |

下载地址：[Hugging Face](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main) · [ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files)。两份数据都已统一成 `text → next token prediction` 格式，包含通用文本、对话整理文本和蒸馏补充文本等来源。

建议：先用轻量数据集，但**第一步不要直接训练 1.2 GB，先自己建一个小 JSONL，把整个 Pipeline 跑通。**

### 1.1 JSONL 长什么样

```json
{"text": "如何才能摆脱拖延症？治愈拖延症并不容易。"}
{"text": "Transformer 通过 Self Attention 学习 Token 之间的关系。"}
{"text": "The sun rises in the east and sets in the west."}
```

每行一个 JSON 对象，只有一个 `text` 字段。我们的第一份数据集 [`dataset/pretrain_tiny.jsonl`](../../dataset/pretrain_tiny.jsonl)：

```jsonl
{"text": "The Transformer is a neural network architecture."}
{"text": "Machine learning allows computers to learn patterns from data."}
{"text": "Attention helps a model understand relationships between tokens."}
{"text": "PyTorch is a deep learning framework."}
{"text": "A language model predicts the next token based on previous tokens."}
```

## 2. Tokenizer：原始文本如何变成模型输入

Part 1 用的是随机 ID、`vocab_size = 100`。真实文本需要真正的 Tokenizer：

```text
"The Transformer is powerful."  →  ["The", " Transformer", " is", " powerful", "."]  →  [101, 305, 42, 891, 13]   （ID 仅为示意）
```

**模型的 `vocab_size` 必须和 Tokenizer 的词表大小一致。** MiniMind 用自己的 Tokenizer，词表大小 6400。两个选择：

| 方案 | 说明 |
|---|---|
| A. 用 MiniMind Tokenizer | 直接复用它的词表和规则，方便使用 MiniMind 数据 |
| B. 用自己的 Tokenizer | 自己训练词表，但必须重新设置模型的 `vocab_size` |

我们选 **A**，把注意力放在训练算法上，而不是先花时间训练 Tokenizer：

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("./minimind_tokenizer")   # 本仓库中为 data/minimind
vocab_size = len(tokenizer)                                          # 6400

model = ModernGPT(vocab_size=vocab_size, d_model=256, d_ff=768, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=128)
```

先用小模型配置，便于快速实验。如果仍用 `vocab_size=100`，Tokenizer 输出的 ID 可能超出 Embedding 的索引范围。

## 3. Dataset：从 JSONL 到 Input / Label

`The Transformer is powerful` 编码为 `[10, 20, 30, 40]`，模型要学：

| Input | Target |
|---|---|
| The | Transformer |
| The Transformer | is |
| The Transformer is | powerful |

$$X = [10, 20, 30, 40],\qquad \boxed{\mathrm{Input} = X[:-1] = [10, 20, 30]},\qquad \boxed{\mathrm{Target} = X[1:] = [20, 30, 40]}$$

这是 Causal Language Modeling 的核心训练方式。

### 3.1 为什么需要 BOS、EOS、PAD

MiniMind 的 `PretrainDataset` 会：对文本分词，开头加 BOS，结尾加 EOS，超过最大长度就截断，不足就 Padding，并把 Padding 对应的 Label 设为 `-100`，不参与 Loss。设 BOS = 1、EOS = 2、PAD = 0：

```text
Original:            The Transformer is powerful
After Tokenizer:     [10, 20, 30, 40]
Add BOS / EOS:       [1, 10, 20, 30, 40, 2]
Pad to max_length 8: [1, 10, 20, 30, 40, 2, 0, 0]

Input:   [1, 10, 20, 30, 40, 2, 0]
Target:  [10, 20, 30, 40, 2, -100, -100]
```

`-100` 是 PyTorch `CrossEntropyLoss` 默认的 `ignore_index`，这些位置不参与 Loss 计算。

### 3.2 实现我们自己的 PretrainDataset

[`minigpt/dataset.py`](../../minigpt/dataset.py)：

```python
import json
import torch
from torch.utils.data import Dataset


class PretrainDataset(Dataset):

    def __init__(self, data_path, tokenizer, max_length):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        text = self.samples[index]["text"]
        # 1. Tokenization
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        # 2. Truncate
        tokens = tokens[:self.max_length - 2]
        # 3. Add BOS / EOS
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        # 4. Padding
        pad_id = self.tokenizer.pad_token_id
        tokens += [pad_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        # 5. Ignore PAD labels
        labels[labels == pad_id] = -100
        return input_ids, labels
```

这和 MiniMind 内部的处理等价，但更容易理解：**Dataset 直接返回已经错位的 Input 和 Target**，所以 `ModernGPT` 内部不需要再处理 Label Shift。

## 4. DataLoader 输出的 Shape

```python
from torch.utils.data import DataLoader
dataset = PretrainDataset("dataset/pretrain_tiny.jsonl", tokenizer, max_length=8)
loader = DataLoader(dataset, batch_size=2, shuffle=True)
input_ids, labels = next(iter(loader))
print(input_ids.shape, labels.shape)    # [2, 7] [2, 7]
logits = model(input_ids)               # [2, 7, 6400] = [B, T, V]
```

每条样本返回 `input_ids [7]` 和 `labels [7]`，模型对每个位置预测一个 Token。

## 5. 如何计算 Training Loss

$\mathrm{Logits} \in \mathbb{R}^{B \times T \times V}$，B = 2、T = 7、V = 6400：每个位置得到一个长度 6400 的分数向量。假设正确答案是 Token 20：

$$P(\mathrm{token} = 20) = \mathrm{Softmax}(\mathrm{Logits})_{20},\qquad \boxed{\mathrm{Loss} = -\log P(\mathrm{token} = 20)}$$

对整个 Batch 和序列求平均，N 只统计没有被 `-100` 屏蔽的 Target：

$$\mathrm{Loss} = -\frac{1}{N}\sum_{b,t}\log P(y_{b,t} \mid x_{b,\le t})$$

```python
import torch.nn.functional as F
loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
```

| Tensor | Shape |
|---|---|
| Logits | `[2,7,6400]` |
| Flattened Logits | `[14,6400]` |
| Labels | `[2,7]` |
| Flattened Labels | `[14]` |
| Loss | 标量 `[]` |

**Dataset 里已经做过 Input / Target Shift，这里不能再 Shift 一次。**

## 6. Training Loop：让模型真正学习

ModernGPT 已经有 Token Embedding、GQA、RoPE、RMSNorm、SwiGLU 和 LM Head，不需要改架构，只要加上训练流程：

```python
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torch.nn.functional as F

dataset = PretrainDataset("dataset/pretrain_tiny.jsonl", tokenizer, max_length=128)
loader = DataLoader(dataset, batch_size=2, shuffle=True)
optimizer = AdamW(model.parameters(), lr=3e-4)

model.train()
for epoch in range(10):
    total_loss = 0
    for input_ids, labels in loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        logits = model(input_ids)                                                  # Forward
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               labels.reshape(-1), ignore_index=-100)             # Loss
        optimizer.zero_grad()
        loss.backward()                                                            # Backward
        optimizer.step()                                                           # Update
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(loader):.4f}")
```

Forward → Loss → Backward → Optimizer Update → 重复。MiniMind 的 `train_pretrain.py` 用的是同一个核心流程，并在实际训练中加了 Gradient Accumulation、Gradient Clipping、Learning Rate Schedule、Checkpoint 等功能，这些放到下一阶段。

## 7. 预测下一个 Token

```python
prompt = "The Transformer"
tokens = tokenizer.encode(prompt, add_special_tokens=False)
input_ids = torch.tensor([tokens], dtype=torch.long, device=device)   # BOS 的问题见下文
model.eval()
with torch.no_grad():
    logits = model(input_ids)
    next_token_logits = logits[:, -1, :]          # P(x_{t+1} | x_1 ... x_t)
next_token_id = next_token_logits.argmax(dim=-1)
print(tokenizer.decode(next_token_id.tolist()))
```

模型预测的是**下一个 Token，不一定是下一个完整的词**；一个英文单词可能由多个 Token 组成。要生成完整句子，就不断把新 Token 加回输入、重复预测，也就是 Part 1 学过的自回归生成。

## 8. 本阶段练习

- [x] 创建自己的 JSONL 数据集（`pretrain_tiny.jsonl`，至少 5 条文本）
- [x] 实现 `PretrainDataset`，完成 BOS、EOS、Padding、Input/Label Shift
- [x] 打印 `input_ids`、`labels`、`logits` 的 Shape，确认维度正确
- [x] 用 Cross Entropy 训练至少 10 个 Epoch，观察 Loss
- [x] 输入 Prompt，用 `logits[:, -1, :]` 预测下一个 Token

需要记住的三点：

1. **Tokenizer 和模型的 `vocab_size` 必须一致。**
2. **Input 与 Target 必须错开一个 Token，而且不能 Shift 两次。**
3. **训练的本质是用 Cross Entropy + Backpropagation 提高正确 Next Token 的概率。**

## 9. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU，16 线程）

| 章节 | 实测 |
|---|---|
| §1 数据 | `pretrain_t2t_mini.jsonl` 前 31,000 行（24 MB），每行都是 `{"text": ...}`；文本长度中位数 231 个字符（共 880 万字符） |
| §2 Tokenizer | 词表 6400，BOS / EOS / PAD = `<\|im_start\|>` 1 / `<\|im_end\|>` 2 / `<\|endoftext\|>` 0；"The Transformer is powerful." 是 9 个 Token（`The`、` T`、`rans`、`form`、`er`……）；`vocab_size=100` 的模型会报 `IndexError` |
| §3 Dataset | `[10,20,30,40]` → input `[1,10,20,30,40,2,0]`，labels `[10,20,30,40,2,-100,-100]`；长文本截断到 16 时结尾仍是 EOS；同一条样本，我们预先错位的数据集与 MiniMind 自己的写法（labels = input_ids、在 Loss 里错位）算出的 Loss 完全相同 |
| §4 Shape | `[2,7]`、`[2,7]`，logits `[2,7,6400]` |
| §5 Loss | Loss 等于只对非 `-100` Target 求的平均；再 Shift 一次会改变 Target（位置 t 去预测 t+2） |
| §6 小数据 | 课程的训练循环在 5 行数据上训练 10 个 Epoch：230 → 22.5（属于记忆，用来检查流程） |
| §6 MiniMind 数据 | 训练 30,000 条、留出 1,000 条，max_length 128、batch 32、3000 步（约 3 个 Epoch，每组约 9 分钟）；模型 466 万参数 |
| §6 结果 | 留出集 Loss：**A（课程模型原样）** 248.4 → 5.445（ppl 231.5）；**B（权重 N(0, 0.02) 初始化）** 8.80 → **3.493（ppl 32.9）**；见下图 |
| §7 预测 | `今天天气很好，我们一起去` → `公园`，p = 0.84；`人工智能是` → `人类` 0.15；`The Transformer` → `,` 0.18；一条留出样本上的 Next Token 准确率 51.9% |
| §7 BOS | `中国的首都是` 加不加开头的 BOS，Next Token 分布的总变差距离为 0.50 |

![part2 exp01 pretraining loss](../figures/part2_exp01_pretrain_loss.png)

模型 B 的贪心续写（24 个 Token）：

```text
今天天气很好，我们一起去 → 公园散步吗？回答上面的问题。根据以上文本，我们可以得出结论：今天天气很好
人工智能是             → 人类的生理和人类的生理。人工智能是一种人类的生理和人类的生理，它可以
中国的首都是           → 古典文学的首都，并用作作作作作。中国的四大发明是中国古代
The Transformer       → , the park, and we can doing to eat pizza.这句英文句子的中文
```

模型学到了数据的风格（中文句式、MiniMind 文本里的问答模板、英文之后转成中文），但还没学到事实知识：466 万参数、约 350 万个训练 Token，远不足以记住首都这类知识，而且贪心解码时会重复。

发现：
- **共享权重时的初始化**：课程的 `ModernGPT` 把 LM Head 和 `nn.Embedding` 共享权重，而 `nn.Embedding` 默认初始化是 N(0, 1)，导致输出 logits 很大：第一步 Loss 约 248，而不是 ln 6400 ≈ 8.76；训练 3000 步后 A 组仍停在 5.45。像 MiniMind 和 GPT-2 那样用 N(0, 0.02) 初始化，起点就是均匀猜测的 Loss，同样步数降到 3.49。留给后续阶段的 Checkpoint（`outputs/part2_exp01_modern_gpt.pt`，被 git 忽略）来自 B 组。
- **课程图示与代码不一致**：课程例子里 Target 写成 `[10,20,30,40,2,0,-100]`；它自己的代码会把所有 PAD 的 Label 都屏蔽，结果是 `[…,2,-100,-100]`（上面已验证）。
- **推理时的 BOS**：每条训练样本都以 BOS 开头，但课程的预测示例编码 Prompt 时没加 BOS。这会明显改变 Next Token 分布（总变差 0.50），所以实验在预测时会在开头加上 `tokenizer.bos_token_id`。
- **截断后仍保留 EOS**：超过 `max_length` 的文本被截断后结尾仍是 EOS，模型也会在没写完的句子后看到「结束」；MiniMind 也是这样处理的。

## 下一步：[Part 2 / Phase 02](part2_phase02_training_loop.md)

逐段研究 MiniMind 的 `train_pretrain.py`：Gradient Accumulation、AdamW 设置、Learning Rate Warmup、Gradient Clipping、Checkpoint 和 Loss 曲线，把我们的基础训练循环改造得更接近真实的 LLM Pretraining。
