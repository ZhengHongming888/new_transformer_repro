[English](../english/part3_phase01_sft_dataset.md) | **中文**

# Part 3 / Phase 01 — SFT Dataset、Chat Template 与 Label Masking

> 对应实验：[`part3_exp01_sft_dataset.py`](../../experiments/part3_phase1_sft_dataset/part3_exp01_sft_dataset.py)，运行结果：[`part3_exp01_sft_dataset.log`](../../result_logs/part3_exp01_sft_dataset.log)。
> 共享代码：[`minigpt/sft.py`](../../minigpt/sft.py)（`find_subsequence`、`generate_labels`、`SFTDataset`）。数据：[`scripts/prepare_part2_data.sh`](../../scripts/prepare_part2_data.sh) 也会下载 MiniMind `sft_t2t_mini.jsonl` 的前 20,000 行。
> 本阶段合并了两课：**Phase 1 — 理解 SFT Dataset、Chat Template 和 Label Masking**（第 1–8 节）和 **Phase 2 — 从零实现 SFTDataset**（第 9–14 节）。

Pretraining 阶段我们得到了一个 GPT 式的 Base Model。监督微调（SFT）要让它学会理解用户指令，并以 Assistant 的方式回答。在写训练循环之前，先弄清一个问题：**为什么 SFT 仍然是 Next Token Prediction，训练数据却从普通文本变成了 User / Assistant 对话？**

## 1. Pretraining vs SFT：训练目标有什么变化

Pretraining 数据：`The Transformer is a neural network architecture.`，模型学习 `The Transformer is a neural network → architecture`。

SFT 数据是对话：

```text
User: What is a Transformer?
Assistant: A Transformer is a neural network architecture.
```

模型学习 `User: What is a Transformer? Assistant: → A Transformer is a neural network architecture.`

**底层训练目标没有变，仍然是 Next Token Prediction。变的是训练样本的组织方式，以及哪些 Token 参与 Loss。**

## 2. 模型结构没有本质变化

```text
Chat Template（User + Assistant + 特殊 Token）→ Tokenizer → Token IDs [B, T]
   → 预训练好的 GPT（Transformer Blocks）→ LM Head → Logits [B, T, V]
   → Masked Cross Entropy Loss（只训练 Assistant 回答对应的 Token）
```

SFT 最关键的新知识就是最后一步的 **Masked Cross Entropy Loss**。

## 3. MiniMind 的 SFT Dataset

MiniMind 主线 SFT 数据是 `sft_t2t_mini.jsonl`（较小，适合先跑通流程）和 `sft_t2t.jsonl`（更完整）。每条记录不再是 `text` 字段，而是一个 `conversations` 数组；这套格式面向多轮对话，也包含 reasoning 和 tool calling 等场景。

```json
{"conversations": [
  {"role": "user", "content": "What is a Transformer?"},
  {"role": "assistant", "content": "A Transformer is a neural network architecture."}
]}
```

`role` 表示消息来自谁，`content` 是消息内容。多轮对话：

```json
{"conversations": [
  {"role": "user", "content": "What is a GPU?"},
  {"role": "assistant", "content": "A GPU is a processor optimized for parallel computation."},
  {"role": "user", "content": "Why is it useful for AI?"},
  {"role": "assistant", "content": "Neural networks perform many parallel mathematical operations, which GPUs can accelerate."}
]}
```

SFT 样本不是把 User 和 Assistant 两段文字简单拼起来；需要一个 **Chat Template**，把角色、消息边界和结束标记转换成模型能学习的 Token 序列。

## 4. Chat Template：把对话转成 Token 序列

```text
<|im_start|>user
What is a Transformer?<|im_end|>
<|im_start|>assistant
A Transformer is a neural network architecture.<|im_end|>
```

| 特殊 Token | 作用 |
|---|---|
| `<\|im_start\|>` | 一条新消息开始 |
| `user` / `assistant` | 消息角色 |
| `<\|im_end\|>` | 当前消息结束 |

真实模板还可能包含 `system`、`tool`、thinking 和 tool-call 等结构。可以把 Chat Template 理解成一个 Serializer：

$$\mathrm{Messages} \xrightarrow{\text{ChatTemplate}} \mathrm{Text} \xrightarrow{\text{Tokenizer}} \mathrm{TokenIDs}$$

```python
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
input_ids = tokenizer(prompt).input_ids
```

`tokenize=False` 先得到带特殊标记的字符串；`add_generation_prompt=False` 是因为训练样本里已经有 Assistant 的回答，不需要再加一个等待生成的 Assistant Header；`tokenizer(prompt)` 再把字符串编码成 Token ID。**训练和推理必须使用兼容的模板**，否则模型可能认不出 User / Assistant 的边界。MiniMind 的 `SFTDataset.create_chat_prompt()` 就是通过 `tokenizer.apply_chat_template()` 完成这一步的。

## 5. 为什么不训练 User Prompt

**Attention Mask 和 Loss Mask 不是一回事。** Attention Mask 决定模型可以读取哪些 Token；Loss Mask 决定哪些位置的预测参与训练目标。User Prompt 仍要参与 Attention（Assistant 必须理解用户的问题），但通常不要求模型去生成用户的文字：

- User Token：参与 Forward 和 Attention，不算 Loss；
- Assistant Token：参与 Forward、Attention 和 Loss；
- Padding Token：不算 Loss。

这就是 **Assistant-only Loss**。

## 6. Label Masking：SFT 最核心的细节

用 `-100` 表示忽略这个位置；`CrossEntropyLoss(ignore_index=-100)` 会跳过它，既不算 Loss，也不产生梯度。对于 `What is 2 + 2?` → `2 + 2 = 4.` 这条样本，所有 Token 都输入模型，但 Labels 只保留回答和结束标记：

```python
labels = [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100,   # <|im_start|> user ... <|im_end|> <|im_start|> assistant
          30, 31, 32, 33, 34, 102]                                         # 2 + 2 = 4. <|im_end|>
```

`labels` 与 `input_ids` 长度相同、内容不同。Assistant Header `<|im_start|>assistant\n` 只是格式信息，不属于回答正文，所以也不训练；模型重点学习 Header 之后的回答和消息结束标记。MiniMind 的 `generate_labels()` 也是这样处理的。

## 7. 从 Label Mask 到 CrossEntropyLoss

`input_ids [1, 16]`、`labels [1, 16]` → `logits [1, 16, 6400]` → Shift 后 `logits[:, :-1]` 为 `[1, 15, 6400]`，对应 `labels[:, 1:]` 的 `[1, 15]`。Shift 之后，回答的第一个 Token 仍能被正确预测，它由 Header 的最后一个位置来预测：

```text
输入位置：assistant_header → 2 → + → 2 → = → 4. → im_end
预测目标：2 → + → 2 → = → 4. → im_end
```

$$L_{\text{SFT}} = -\frac{1}{N}\sum_{t=1}^{T-1} m_{t+1}\log P_\theta(x_{t+1} \mid x_{\le t}),\qquad m_t = \begin{cases}1 & \text{Assistant 目标 Token}\\ 0 & \text{被忽略的 Token}\end{cases}$$

N 是参与 Loss 的有效 Token 数。PyTorch 代码与 Pretraining 完全相同：

```python
loss = F.cross_entropy(shift_logits.reshape(-1, vocab_size), shift_labels.reshape(-1), ignore_index=-100)
```

Pretraining 几乎训练所有真实 Token；SFT 主要只训练 Assistant 回答。**User Prompt 并没有从模型的计算中消失，只是从 Loss Target 中被屏蔽了。**

## 8. MiniMind 源码：SFTDataset

[`dataset/lm_dataset.py`](https://github.com/jingyaogong/minimind/blob/master/dataset/lm_dataset.py)，主要看三个函数：

- **`create_chat_prompt()`**：`tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, tools=tools)`。
- **`generate_labels()`**：先 `labels = [-100] * len(input_ids)`；搜索 Assistant Header `self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids`（是一段 Token 序列，不是单独一个 BOS）；从那里继续搜索结束标记 `self.eos_id`；把回答和结束标记复制进 Labels。
- **`__getitem__()`**：`pre_processing_chat()` → `create_chat_prompt()` → `input_ids = tokenizer(prompt).input_ids[:max_length]` → Padding → `generate_labels()` → Tensor。

```text
JSONL conversations → pre_processing_chat() → create_chat_prompt() → Tokenizer → input_ids
   → generate_labels() → labels；  input_ids [B, T]、labels [B, T]
```

两个细节：Padding 默认不会进入 Loss（Labels 初始全是 `-100`）；**截断发生在前面**，如果截断落在某个 Assistant 回答中间，最后一个回答会变成不完整的训练目标。

Phase 1 练习答案：SFT 通常用同一个 Transformer，主要改变 Dataset 和 Loss Mask；User Prompt 参与 Forward 和 Attention；`-100` 让 CrossEntropyLoss 忽略对应位置；结束标记也要训练，让模型学会何时结束；Chat Template 把结构化对话转换成模型使用的消息格式和 Token 序列。

## 9. 实现 SFTDataset：一条样本

```python
sample = {"conversations": [
    {"role": "user", "content": "What is a GPU?"},
    {"role": "assistant", "content": "A GPU is a processor for parallel computation."},
]}
```

两件事：把 conversations 转成 Chat Template；再生成 Input IDs 和 Labels。模板里的标记必须是 Tokenizer 能识别的特殊 Token，而不是普通字符串。

## 10. Label 生成算法

1. 把所有 Label 初始化为 `-100`；
2. 在 `input_ids` 中找 Assistant Header；
3. 回答从 Header 之后开始；
4. 继续找消息结束 Token；
5. 把回答和结束 Token 复制到 Labels；
6. 其他位置保持 `-100`。

```python
assistant_header_ids = tokenizer(tokenizer.bos_token + "assistant\n", add_special_tokens=False).input_ids
eos_ids = tokenizer(tokenizer.eos_token, add_special_tokens=False).input_ids


def find_subsequence(sequence, pattern, start=0):
    n = len(pattern)
    for i in range(start, len(sequence) - n + 1):
        if sequence[i:i + n] == pattern:
            return i
    return -1


def generate_labels(input_ids, assistant_header_ids, eos_ids):
    labels = [-100] * len(input_ids)
    search_pos = 0
    while True:
        header_pos = find_subsequence(input_ids, assistant_header_ids, search_pos)
        if header_pos == -1:
            break
        response_start = header_pos + len(assistant_header_ids)
        end_pos = find_subsequence(input_ids, eos_ids, response_start)
        if end_pos == -1:
            break
        response_end = end_pos + len(eos_ids)
        labels[response_start:response_end] = input_ids[response_start:response_end]
        search_pos = response_end
    return labels
```

它支持普通的多轮 User / Assistant 对话；Tool Calling、`tool` 消息或其他结束标记需要进一步扩展。`assistant_header_ids` 是一段 Token 序列，不一定只有一个 Token。

## 11. Padding、截断与完整的 Dataset

`max_length = 16`、`pad_token_id = 0` 时，Padding 在 `input_ids` 后补 `0`，在 `labels` 后补 `-100`。即使 `pad_token_id == eos_token_id`，也不能把 Padding 当作真实 EOS 训练。

```python
class SFTDataset(Dataset):

    def __init__(self, jsonl_path, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        self.assistant_header_ids = tokenizer(tokenizer.bos_token + "assistant\n", add_special_tokens=False).input_ids
        self.eos_ids = tokenizer(tokenizer.eos_token, add_special_tokens=False).input_ids
        self.pad_token_id = tokenizer.pad_token_id
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        prompt = self.tokenizer.apply_chat_template(sample["conversations"], tokenize=False, add_generation_prompt=False)   # 1
        input_ids = self.tokenizer(prompt).input_ids                                                                         # 2
        input_ids = input_ids[:self.max_length]                                                                              # 3
        labels = generate_labels(input_ids, self.assistant_header_ids, self.eos_ids)                                         # 4
        padding_length = self.max_length - len(input_ids)                                                                    # 5
        input_ids += [self.pad_token_id] * padding_length
        labels += [-100] * padding_length
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long), "labels": torch.tensor(labels, dtype=torch.long)}
```

要检查真实的 Token ID，而不是只看字符串：如果模板里已经有 BOS、Tokenizer 又自动加一个，就会重复；以 MiniMind 自己 `SFTDataset` 中 `bos_id`、`eos_id` 的定义为准。

## 12. DataLoader 与 Loss

```python
dataset = SFTDataset(jsonl_path="sft_train.jsonl", tokenizer=tokenizer, max_length=512)
train_loader = DataLoader(dataset, batch_size=4, shuffle=True)
batch = next(iter(train_loader))
print(batch["input_ids"].shape, batch["labels"].shape)    # [4, 512] [4, 512]
logits = model(batch["input_ids"])                         # [4, 512, vocab_size]
loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), batch["labels"][:, 1:].reshape(-1), ignore_index=-100)
```

$input\_ids, labels \in \mathbb{Z}^{B \times T}$，B = 4、T = 512。Loss 代码和 Pretraining 完全一样，差别已经体现在 Dataset 的 Labels 里。

## 13. 从 Tensor 到 GPU/XPU

| Tensor（B 4、T 512、V 6400、d_model 256、8 个 Head） | Shape |
|---|---|
| Input IDs | `[4, 512]` |
| Embedding Output | `[4, 512, 256]` |
| Q / K / V | `[4, 8, 512, 32]` |
| Attention Scores | `[4, 8, 512, 512]` |
| LM Head Logits | `[4, 512, 6400]` |
| Labels | `[4, 512]` |

硬件仍然要处理 User Prompt 和 Assistant 回答的全部有效 Token：Embedding、它们之间允许的 Causal Attention、FFN、每个位置的 LM Head Logits；只有 Cross Entropy 被限制在 Assistant Labels 上。**Label Masking 改变的是 Loss 和梯度监督的位置，并不会直接减少 Forward 的 FLOPs。** 可以考虑的优化：Dynamic Padding（按 Batch 中最长样本补齐）、Length Bucketing、Packing、Fused Cross Entropy（减少大 Logits Tensor 的临时显存）、Flash Attention。在 Intel XPU 上，QKV / FFN 仍是适合 DPAS 的矩阵运算，LayerNorm 和 Cross Entropy 是 Reduction，GRF、SLM、Subgroup 和内存带宽会影响实际 Kernel 性能。

## 14. 最重要的 Debug：把 Token 和 Label 打印出来

训练前一定做一次逐 Token 检查：

```python
sample = dataset[0]
for i, (token_id, label_id) in enumerate(zip(sample["input_ids"].tolist(), sample["labels"].tolist())):
    token = tokenizer.decode([token_id])
    status = "IGNORE" if label_id == -100 else "TRAIN"
    print(f"{i:3d} | {token_id:6d} | {token:30s} | {label_id:6d} | {status}")
```

如果 Assistant 回答全部是 `-100`，就没有 SFT 训练目标；如果 User Prompt 被标成 TRAIN，模型会额外学习预测用户的文字。每条样本都应检查：`assert (labels != -100).sum() > 0`。

Phase 2 练习答案：`input_ids` 是模型输入，`labels` 决定监督目标；Padding 位置的 Label 设为 `-100`，避免模型把 Padding 当作训练目标；Label Masking **不能**减少 User Prompt 在 Forward 中的计算；B 4、T 512、V 6400 时 Logits 为 `[4, 512, 6400]`；统计 `labels != -100` 是为了确保每条样本都有有效的 Assistant 目标。

后续：Part 3 Phase 3 — SFT Training Loop（加载预训练 Checkpoint，用 SFT Dataset 训练；为什么 SFT 用比 Pretraining 更小的 Learning Rate：预训练权重、灾难性遗忘、微调稳定性），然后是 Phase 4 — SFT 评估与对话推理，并与 Base Model 比较。

## 15. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

| 章节 | 实测 |
|---|---|
| §3 数据 | 20,000 条样本，每条都是 `{"conversations": [...]}`；71,745 条 User 消息、71,669 条 Assistant 消息；每条样本 1–8 个 Assistant 回答（89% 是多轮）；**91.2% 的样本带有 `reasoning_content`**；这个子集里没有 Tool Calling |
| §4 模板 | 实际输出为 `<\|im_start\|>user\nWhat is a GPU?<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n</think>\n\nA GPU is …<\|im_end\|>\n`；生成提示以 `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` 结尾；`<\|im_start\|>` 每条消息出现一次，没有多余的 BOS |
| §6 Labels | 2 + 2 例子逐 Token：User 轮次和 Header 为 IGNORE；空的 think 块、回答和 `<\|im_end\|>` 为 TRAIN；`<\|im_end\|>` 之后的 `\n` 为 IGNORE。Header 是 5 个 Token：`<\|im_start\|>`、`ass`、`ist`、`ant`、`\n` |
| §7 Loss | 第一个被训练的目标由 Header 最后一个 Token 预测；Masked CE 8.597184 与公式一致；被忽略位置的 d loss / d logits 正好为 0，但 **User Token 的输入 Embedding 仍有梯度**（2.4e+01）：它们通过 Attention 影响回答 |
| §8 MiniMind | MiniMind 匹配 `<\|im_end\|>\n`（2 个 Token），课程匹配 `<\|im_end\|>`（1 个 Token）。5,000 条样本、max_length 512：84.1% 被截断；Labels 完全相同的只有 0.1%；24.2% 只差那个被训练的 `\n`；75.7% 差在被截断的最后一个回答（MiniMind 训练不完整的回答，课程直接丢掉）。可训练 Token：课程 145 万 vs MiniMind 210 万。MiniMind 默认 768 时：截断 25.3%，259 万 vs 277 万 |
| §8 think | 始终存在的空 think 块占被训练 Token 的 2.6%；MiniMind 的 `post_processing_chat()` 在 80% 的样本中会去掉它，课程的 Dataset 从不去掉 |
| §12 Shape | `[4, 512]`、`[4, 512]`，logits `[4, 512, 6400]`；GQA 下 K 为 `[4, 2, 512, 32]`；随机初始化时 SFT Loss 8.839 ≈ ln 6400 |
| §14 Debug | `dataset[0]`：前 25 个位置（User 轮次 + Header）为 IGNORE，从 `<think>` 开始 TRAIN；全部 20,000 条样本的有效 Label 数 0–488（中位数 319）；**max_length 512 时 1,242 条样本（6.2%）没有任何可训练 Label**，会触发课程的 assert |
| §13 计算 | 512 长度下真实 Token 占 96.9% 的位置，Assistant 目标占真实 Token 的 58.8%；用真实 Labels 和只训练 11 个位置时，Forward + Backward FLOPs 完全相同（79.7 G）；这批数据上 Dynamic Padding 没有节省（渲染后长度中位数 681），Length Bucketing 只省 3% |
| Base Model | Part 2 Phase 3 的 Base Model 在 400 条 SFT 样本上：Assistant Token Loss 5.119，其余 Token 5.837；用对话格式问 `中国的首都是哪里？`，输出的是编号列表的空壳：它从没见过这种格式 |

发现：
- **空的 think 块**：MiniMind 的 Chat Template 会在每个 Assistant 回答前插入 `<think>\n\n</think>\n\n`，生成提示里也会预先填上。用课程的 Dataset 时这些 Token 总会被训练（占目标的 2.6%），MiniMind 只在 20% 的样本里保留。无论哪种做法，推理时都必须用同一个模板。
- **截断会悄悄丢掉训练目标**：课程的 `generate_labels` 找不到结束标记就放弃，被 `max_length` 截断的回答完全不参与训练；在 512 长度下，6.2% 的样本因此一个目标都没有，Assistant Token 比 MiniMind（会训练不完整的回答）少 31%。这批数据建议用 `max_length 768`（MiniMind 默认值）或更长，并过滤或统计没有 Label 的样本。
- **多训练一个 Token**：MiniMind 的结束模式是 `<|im_end|>\n`，会把每个回答后的换行也一起训练；课程用的是 `<|im_end|>`。差别很小，但这解释了为什么两种 Labels 几乎从不逐字节相同。
- **样本很长**：91% 的样本带 `reasoning_content`，模板会把它渲染进 think 块，所以对话渲染后的长度中位数是 681 个 Token；这批数据的主要问题不是 Padding，而是长度。

## 下一步：[Part 3 / Phase 02 — SFT Training Loop](part3_phase02_sft_training_loop.md)

加载预训练 Checkpoint，用这个 Dataset 训练，并研究为什么 SFT 的 Learning Rate 要比 Pretraining 小。
