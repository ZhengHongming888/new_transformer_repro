**English** | [中文](../chinese/part3_phase01_sft_dataset.md)

# Part 3 / Phase 01 — SFT Dataset, Chat Template and Label Masking

> Experiment: [`part3_exp01_sft_dataset.py`](../../experiments/part3_phase1_sft_dataset/part3_exp01_sft_dataset.py), output: [`part3_exp01_sft_dataset.log`](../../result_logs/part3_exp01_sft_dataset.log).
> Shared code: [`minigpt/sft.py`](../../minigpt/sft.py) (`find_subsequence`, `generate_labels`, `SFTDataset`). Data: [`scripts/prepare_part2_data.sh`](../../scripts/prepare_part2_data.sh) also fetches the first 20,000 lines of MiniMind's `sft_t2t_mini.jsonl`.
> This phase combines two lessons: **Phase 1 — understand the SFT dataset, chat template and label masking** (sections 1–8) and **Phase 2 — implement SFTDataset from scratch** (sections 9–14).

Pretraining gave us a GPT-style base model. Supervised fine-tuning (SFT) teaches it to follow user instructions and answer like an assistant. Before writing any training loop, one question first: **why does SFT still use next-token prediction, while the data changes from plain text to User / Assistant conversations?**

## 1. Pretraining vs SFT

Pretraining text: `The Transformer is a neural network architecture.` → the model learns `The Transformer is a neural network → architecture`.

SFT conversation:

```text
User: What is a Transformer?
Assistant: A Transformer is a neural network architecture.
```

The model learns `User: What is a Transformer? Assistant: → A Transformer is a neural network architecture.`

**The training objective does not change: it is still next-token prediction. What changes is how samples are organised and which tokens count in the loss.**

## 2. The architecture does not change

```text
Chat template (user + assistant + special tokens) → Tokenizer → token IDs [B, T]
   → pretrained GPT (Transformer blocks) → LM head → logits [B, T, V]
   → masked cross-entropy loss (only the assistant reply's tokens are trained)
```

The key new piece is the last step, the **masked cross-entropy loss**.

## 3. MiniMind's SFT data

MiniMind's main SFT files are `sft_t2t_mini.jsonl` (smaller, to get the pipeline working) and `sft_t2t.jsonl` (fuller). Each record has a `conversations` array instead of `text`; the format covers multi-turn dialogue, reasoning and tool calling.

```json
{"conversations": [
  {"role": "user", "content": "What is a Transformer?"},
  {"role": "assistant", "content": "A Transformer is a neural network architecture."}
]}
```

`role` says who sent the message, `content` is the message. A multi-turn sample:

```json
{"conversations": [
  {"role": "user", "content": "What is a GPU?"},
  {"role": "assistant", "content": "A GPU is a processor optimized for parallel computation."},
  {"role": "user", "content": "Why is it useful for AI?"},
  {"role": "assistant", "content": "Neural networks perform many parallel mathematical operations, which GPUs can accelerate."}
]}
```

An SFT sample is not just user and assistant text glued together: a **chat template** turns roles, message boundaries and end markers into a token sequence the model can learn.

## 4. Chat template: conversation → token sequence

```text
<|im_start|>user
What is a Transformer?<|im_end|>
<|im_start|>assistant
A Transformer is a neural network architecture.<|im_end|>
```

| Special token | Role |
|---|---|
| `<\|im_start\|>` | a new message starts |
| `user` / `assistant` | message role |
| `<\|im_end\|>` | the current message ends |

The real template may also contain `system`, `tool`, thinking and tool-call structures. A chat template is a serializer:

$$\mathrm{Messages} \xrightarrow{\text{ChatTemplate}} \mathrm{Text} \xrightarrow{\text{Tokenizer}} \mathrm{TokenIDs}$$

```python
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
input_ids = tokenizer(prompt).input_ids
```

`tokenize=False` returns the string with special markers; `add_generation_prompt=False` because the assistant answer is already in the training sample; `tokenizer(prompt)` encodes it. **Training and inference must use a compatible template**, otherwise the model cannot recognise the user / assistant boundaries. MiniMind's `SFTDataset.create_chat_prompt()` does exactly this through `tokenizer.apply_chat_template()`.

## 5. Why not train on the user prompt?

**The attention mask and the loss mask are different things.** The attention mask decides which tokens the model may read; the loss mask decides which predictions count in the objective. The user prompt must stay in attention (the assistant has to understand the question), but the model is usually not asked to generate the user's text:

- user tokens: forward and attention, no loss;
- assistant tokens: forward, attention and loss;
- padding tokens: no loss.

This is the **assistant-only loss**.

## 6. Label masking

`-100` marks an ignored position; `CrossEntropyLoss(ignore_index=-100)` skips it, so no loss and no gradient come from it. For the sample `What is 2 + 2?` → `2 + 2 = 4.`, all tokens go into the model, but the labels keep only the reply and its end marker:

```python
labels = [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100,   # <|im_start|> user ... <|im_end|> <|im_start|> assistant
          30, 31, 32, 33, 34, 102]                                         # 2 + 2 = 4. <|im_end|>
```

`labels` has the same length as `input_ids` but different content. The assistant header `<|im_start|>assistant\n` is format information, not part of the answer, so it is not trained either; the model focuses on the reply after the header and on the end-of-message marker. MiniMind's `generate_labels()` does the same.

## 7. From the label mask to the loss

`input_ids [1, 16]`, `labels [1, 16]` → `logits [1, 16, 6400]` → shift `logits[:, :-1]` `[1, 15, 6400]` against `labels[:, 1:]` `[1, 15]`. After the shift the first reply token is still predicted correctly, from the last header position:

```text
input position:     assistant_header → 2 → + → 2 → = → 4. → im_end
prediction target:  2 → + → 2 → = → 4. → im_end
```

$$L_{\text{SFT}} = -\frac{1}{N}\sum_{t=1}^{T-1} m_{t+1}\log P_\theta(x_{t+1} \mid x_{\le t}),\qquad m_t = \begin{cases}1 & \text{assistant target token}\\ 0 & \text{ignored token}\end{cases}$$

N is the number of tokens in the loss. The PyTorch code is the same as in pretraining:

```python
loss = F.cross_entropy(shift_logits.reshape(-1, vocab_size), shift_labels.reshape(-1), ignore_index=-100)
```

Pretraining trains almost every real token; SFT trains mainly the assistant reply. **The user prompt does not disappear from the computation; it is only removed from the loss targets.**

## 8. MiniMind's SFTDataset

[`dataset/lm_dataset.py`](https://github.com/jingyaogong/minimind/blob/master/dataset/lm_dataset.py), three functions:

- **`create_chat_prompt()`**: `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, tools=tools)`.
- **`generate_labels()`**: start with `labels = [-100] * len(input_ids)`; search for the assistant header `self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids` (a token sequence, not a single BOS); from there search the end marker `self.eos_id`; copy the reply and the end marker into the labels.
- **`__getitem__()`**: `pre_processing_chat()` → `create_chat_prompt()` → `input_ids = tokenizer(prompt).input_ids[:max_length]` → pad → `generate_labels()` → tensors.

```text
JSONL conversations → pre_processing_chat() → create_chat_prompt() → tokenizer → input_ids
   → generate_labels() → labels;  input_ids [B, T], labels [B, T]
```

Two details: padding is never labelled (labels start as `-100`), and **truncation happens first**, so if it cuts through an assistant reply the last answer becomes an incomplete target.

Phase 1 exercises: SFT keeps the same Transformer and changes the dataset and loss mask; the user prompt does go through forward and attention; `-100` makes CrossEntropyLoss ignore a position; the end marker is trained so the model learns when to stop; the chat template turns structured dialogue into the model's message format and token sequence.

## 9. Implementing SFTDataset: one sample

```python
sample = {"conversations": [
    {"role": "user", "content": "What is a GPU?"},
    {"role": "assistant", "content": "A GPU is a processor for parallel computation."},
]}
```

Two steps: conversations → chat template; then input IDs and labels. The template markers must be special tokens the tokenizer recognises, not plain strings.

## 10. The label-generation algorithm

1. initialise every label to `-100`;
2. find the assistant header in `input_ids`;
3. the reply starts right after it;
4. find the end-of-message token;
5. copy the reply and the end token into the labels;
6. leave everything else at `-100`.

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

It handles ordinary multi-turn user / assistant dialogue; tool calling, `tool` messages or other end markers need extensions. `assistant_header_ids` is a sequence of tokens, not necessarily one.

## 11. Padding, truncation and the full dataset

With `max_length = 16` and `pad_token_id = 0`, padding appends `0`s to `input_ids` and `-100`s to `labels`. Even if `pad_token_id == eos_token_id`, padding must not be trained as a real EOS.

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

Check the real token IDs rather than the strings: if the template already contains BOS and the tokenizer adds another one, BOS is duplicated; MiniMind's own `bos_id` / `eos_id` definitions are the reference.

## 12. DataLoader and the loss

```python
dataset = SFTDataset(jsonl_path="sft_train.jsonl", tokenizer=tokenizer, max_length=512)
train_loader = DataLoader(dataset, batch_size=4, shuffle=True)
batch = next(iter(train_loader))
print(batch["input_ids"].shape, batch["labels"].shape)    # [4, 512] [4, 512]
logits = model(batch["input_ids"])                         # [4, 512, vocab_size]
loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), batch["labels"][:, 1:].reshape(-1), ignore_index=-100)
```

$input\_ids, labels \in \mathbb{Z}^{B \times T}$ with B = 4, T = 512. The loss code is exactly the pretraining one; the difference lives in the dataset's labels.

## 13. Tensors on the GPU/XPU

| Tensor (B 4, T 512, V 6400, d_model 256, 8 heads) | Shape |
|---|---|
| input IDs | `[4, 512]` |
| embedding output | `[4, 512, 256]` |
| Q / K / V | `[4, 8, 512, 32]` |
| attention scores | `[4, 8, 512, 512]` |
| LM-head logits | `[4, 512, 6400]` |
| labels | `[4, 512]` |

The hardware still processes every user and assistant token: embedding, causal attention between them, FFN, LM-head logits for every position; only the cross entropy is restricted to assistant labels. **Label masking changes where the loss and gradient supervise; it does not reduce the forward FLOPs.** Optimisations: dynamic padding (pad to the longest sample in the batch), length bucketing, packing, fused cross entropy (less memory for the big logits tensor), Flash Attention. On Intel XPU, QKV / FFN remain DPAS matrix work; LayerNorm and cross entropy are reductions; GRF, SLM, subgroups and memory bandwidth shape real kernel performance.

## 14. The most important debug step

Print every token with its label before training:

```python
sample = dataset[0]
for i, (token_id, label_id) in enumerate(zip(sample["input_ids"].tolist(), sample["labels"].tolist())):
    token = tokenizer.decode([token_id])
    status = "IGNORE" if label_id == -100 else "TRAIN"
    print(f"{i:3d} | {token_id:6d} | {token:30s} | {label_id:6d} | {status}")
```

If the whole assistant reply is `-100`, there is no SFT target; if the user prompt is marked TRAIN, the model also learns to predict user text. Check every sample: `assert (labels != -100).sum() > 0`.

Phase 2 exercises: `input_ids` is the model input and `labels` decides the supervised targets; padding labels are `-100` so padding never becomes a target; label masking does **not** reduce the forward compute of the user prompt; with B 4, T 512, V 6400 the logits are `[4, 512, 6400]`; counting `labels != -100` ensures every sample has a real assistant target.

Next: Part 3 Phase 3 — the SFT training loop (load the pretrained checkpoint, train on the SFT dataset; why SFT uses a smaller learning rate: pretrained weights, catastrophic forgetting, stability), then Phase 4 — SFT evaluation and chat inference against the base model.

## 15. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

| Section | Measured |
|---|---|
| §3 data | 20,000 samples, every record `{"conversations": [...]}`; 71,745 user and 71,669 assistant messages; 1–8 assistant replies per sample (89% multi-turn); **91.2% of samples contain `reasoning_content`**; no tool calls in this subset |
| §4 template | the real output is `<\|im_start\|>user\nWhat is a GPU?<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n</think>\n\nA GPU is …<\|im_end\|>\n`; the generation prompt ends with `<\|im_start\|>assistant\n<think>\n\n</think>\n\n`; `<\|im_start\|>` appears once per message, no extra BOS |
| §6 labels | the 2 + 2 example token by token: user turn and header IGNORE; the empty think block, the reply and `<\|im_end\|>` TRAIN; the `\n` after `<\|im_end\|>` IGNORE. The header is 5 tokens `<\|im_start\|>`, `ass`, `ist`, `ant`, `\n` |
| §7 loss | the first trained target is predicted from the header's last token; masked CE 8.597184 equals the formula; d loss / d logits is exactly 0 at ignored positions, while the **user tokens' input embeddings still get gradient** (2.4e+01): they feed the reply through attention |
| §8 MiniMind | MiniMind matches `<\|im_end\|>\n` (2 tokens), the lesson `<\|im_end\|>` (1 token). On 5,000 samples at max_length 512: 84.1% truncated; labels identical in 0.1%; 24.2% differ only by the trained `\n`; 75.7% by a truncated last reply (MiniMind trains the partial reply, the lesson drops it). Trainable tokens 1.45 M (lesson) vs 2.10 M (MiniMind). At MiniMind's default 768: 25.3% truncated, 2.59 M vs 2.77 M |
| §8 think | the always-present empty think block is 2.6% of the trained tokens; MiniMind's `post_processing_chat()` removes it in 80% of samples, the lesson's dataset never does |
| §12 shapes | `[4, 512]`, `[4, 512]`, logits `[4, 512, 6400]`; with GQA K is `[4, 2, 512, 32]`; random-init SFT loss 8.839 ≈ ln 6400 |
| §14 debug | `dataset[0]`: 25 IGNORE positions (user turn + header), then TRAIN from `<think>`; across all 20,000 samples valid labels per sample range 0–488 (median 319); **1,242 samples (6.2%) have no trainable label at max_length 512** and would fail the lesson's assert |
| §13 compute | at 512, real tokens 96.9% of positions, assistant targets 58.8% of the real tokens; forward + backward FLOPs are identical (79.7 G) with the real labels or with only 11 trained positions; dynamic padding saves nothing on this data (median rendered length 681), length bucketing 3% |
| base model | the Part 2 Phase 3 base model on 400 SFT samples: loss 5.119 on assistant tokens, 5.837 on the rest; asked `中国的首都是哪里？` in chat format it outputs a numbered list skeleton: it has never seen the format |

Findings:
- **The empty think block.** MiniMind's chat template inserts `<think>\n\n</think>\n\n` before every assistant reply and also pre-fills it in the generation prompt. With the lesson's dataset these tokens are always trained (2.6% of targets); MiniMind keeps them in only 20% of samples. Either way, inference must use the same template.
- **Truncation silently removes targets.** The lesson's `generate_labels` gives up when it cannot find the end marker, so a reply cut by `max_length` contributes nothing; at 512 this empties 6.2% of the samples completely and drops 31% of the assistant tokens compared with MiniMind, which trains the partial reply. Use `max_length 768` (MiniMind's default) or more for this data, and filter or count samples without labels.
- **One more token.** MiniMind's end pattern is `<|im_end|>\n`, so it also trains the newline after each reply; the lesson's is `<|im_end|>`. A small difference, but it explains why the two label tensors are almost never byte-identical.
- **Long samples.** 91% of these samples carry `reasoning_content`, which the template renders into the think block, so the median rendered conversation is 681 tokens; padding is barely an issue here, length is.

## Next: [Part 3 / Phase 02 — SFT Training Loop](part3_phase02_sft_training_loop.md)

Load the pretrained checkpoint, train with this dataset, and study why SFT uses a smaller learning rate than pretraining.
