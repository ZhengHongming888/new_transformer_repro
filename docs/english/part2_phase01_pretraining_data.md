**English** | [中文](../chinese/part2_phase01_pretraining_data.md)

# Part 2 / Phase 01 — Pretraining Our GPT on MiniMind Data

> Experiment: [`part2_exp01_pretrain.py`](../../experiments/part2_phase1_pretraining/part2_exp01_pretrain.py), output: [`part2_exp01_pretrain.log`](../../result_logs/part2_exp01_pretrain.log).
> Data: run [`scripts/prepare_part2_data.sh`](../../scripts/prepare_part2_data.sh) first (MiniMind tokenizer + the first 31,000 lines of `pretrain_t2t_mini.jsonl`).
> Shared code: [`minigpt/modern_gpt.py`](../../minigpt/modern_gpt.py) (the Part 1 Phase 10 model, unchanged) and [`minigpt/dataset.py`](../../minigpt/dataset.py) (this phase's `PretrainDataset`).

Part 2 starts here: **actually train the MiniGPT built in Part 1, let it learn language through pretraining, and make it predict the next token for a prompt.**
We follow the [MiniMind](https://github.com/jingyaogong/minimind) repository for its pretraining dataset, data pipeline and training loop, but move those designs onto our own `ModernGPT` instead of using MiniMind's model.

```text
Raw text dataset → Tokenizer → Token IDs → Training dataset → ModernGPT → Next-token prediction
      → Loss (cross entropy) → Backpropagation → Optimizer update → Trained GPT → Prompt → next token
```

**Pretraining is not memorising a text**: through a huge number of next-token predictions the model learns the statistical and semantic relations between tokens.

## 1. MiniMind's pretraining data

We use the current MiniMind-3 data, not the older `pretrain_hq.jsonl`.

| File | Size | Use | README's suggested max_seq_len |
|---|---:|---|---:|
| `pretrain_t2t_mini.jsonl` | 1.2 GB | light pretraining, quick reproduction (recommended to start) | ~768 |
| `pretrain_t2t.jsonl` | 10 GB | main pretraining data | ~380 |

Download: [Hugging Face](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main) · [ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files). Both are already in `text → next-token prediction` form, mixing general text, reorganised dialogue text and distilled supplementary text.

Advice: start with the light dataset, but **do not train on all 1.2 GB first; build a small JSONL and validate the whole pipeline.**

### 1.1 What the JSONL looks like

```json
{"text": "如何才能摆脱拖延症？治愈拖延症并不容易。"}
{"text": "Transformer 通过 Self Attention 学习 Token 之间的关系。"}
{"text": "The sun rises in the east and sets in the west."}
```

One JSON object per line with a single `text` field. Our first dataset, [`dataset/pretrain_tiny.jsonl`](../../dataset/pretrain_tiny.jsonl):

```jsonl
{"text": "The Transformer is a neural network architecture."}
{"text": "Machine learning allows computers to learn patterns from data."}
{"text": "Attention helps a model understand relationships between tokens."}
{"text": "PyTorch is a deep learning framework."}
{"text": "A language model predicts the next token based on previous tokens."}
```

## 2. Tokenizer: from raw text to model input

Part 1 used random IDs with `vocab_size = 100`. Real text needs a real tokenizer:

```text
"The Transformer is powerful."  →  ["The", " Transformer", " is", " powerful", "."]  →  [101, 305, 42, 891, 13]   (illustrative IDs)
```

**The model's `vocab_size` must equal the tokenizer's vocabulary size.** MiniMind's own tokenizer has 6400 entries. Two options:

| Option | Description |
|---|---|
| A. MiniMind tokenizer | reuse its vocabulary and rules; convenient with MiniMind data |
| B. our own tokenizer | train a vocabulary ourselves and reset the model's `vocab_size` |

We choose **A**, to focus on the training algorithm rather than tokenizer training:

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("./minimind_tokenizer")   # here: data/minimind
vocab_size = len(tokenizer)                                          # 6400

model = ModernGPT(vocab_size=vocab_size, d_model=256, d_ff=768, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=128)
```

A small configuration for quick experiments. Keeping `vocab_size=100` would let token IDs fall outside the embedding table.

## 3. Dataset: from JSONL to input / label

For `The Transformer is powerful` encoded as `[10, 20, 30, 40]` the model should learn:

| Input | Target |
|---|---|
| The | Transformer |
| The Transformer | is |
| The Transformer is | powerful |

$$X = [10, 20, 30, 40],\qquad \boxed{\mathrm{Input} = X[:-1] = [10, 20, 30]},\qquad \boxed{\mathrm{Target} = X[1:] = [20, 30, 40]}$$

This is the core of causal language modeling.

### 3.1 BOS, EOS and PAD

MiniMind's `PretrainDataset` tokenizes the text, prepends BOS, appends EOS, truncates to the maximum length, pads short samples, and sets the labels of padding to `-100` so they do not count in the loss. With BOS = 1, EOS = 2, PAD = 0:

```text
Original:            The Transformer is powerful
After tokenizer:     [10, 20, 30, 40]
Add BOS / EOS:       [1, 10, 20, 30, 40, 2]
Pad to max_length 8: [1, 10, 20, 30, 40, 2, 0, 0]

Input:   [1, 10, 20, 30, 40, 2, 0]
Target:  [10, 20, 30, 40, 2, -100, -100]
```

`-100` is the default `ignore_index` of PyTorch's `CrossEntropyLoss`, so those positions are skipped.

### 3.2 Our PretrainDataset

[`minigpt/dataset.py`](../../minigpt/dataset.py):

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

This is equivalent to MiniMind's processing but easier to follow: **the dataset returns input and target already shifted**, so `ModernGPT` needs no label shift inside.

## 4. Shapes out of the DataLoader

```python
from torch.utils.data import DataLoader
dataset = PretrainDataset("dataset/pretrain_tiny.jsonl", tokenizer, max_length=8)
loader = DataLoader(dataset, batch_size=2, shuffle=True)
input_ids, labels = next(iter(loader))
print(input_ids.shape, labels.shape)    # [2, 7] [2, 7]
logits = model(input_ids)               # [2, 7, 6400] = [B, T, V]
```

Each sample gives `input_ids [7]` and `labels [7]`; the model predicts one token per position.

## 5. Training loss

$\mathrm{Logits} \in \mathbb{R}^{B \times T \times V}$ with B = 2, T = 7, V = 6400: every position gets a 6400-dim score vector. If the right answer is token 20:

$$P(\mathrm{token} = 20) = \mathrm{Softmax}(\mathrm{Logits})_{20},\qquad \boxed{\mathrm{Loss} = -\log P(\mathrm{token} = 20)}$$

Over the batch and the sequence, where N counts only targets not masked with `-100`:

$$\mathrm{Loss} = -\frac{1}{N}\sum_{b,t}\log P(y_{b,t} \mid x_{b,\le t})$$

```python
import torch.nn.functional as F
loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
```

| Tensor | Shape |
|---|---|
| Logits | `[2,7,6400]` |
| Flattened logits | `[14,6400]` |
| Labels | `[2,7]` |
| Flattened labels | `[14]` |
| Loss | scalar `[]` |

**The dataset has already shifted input and target, so do not shift again here.**

## 6. The training loop

ModernGPT already has the token embedding, GQA, RoPE, RMSNorm, SwiGLU and LM head; no architecture change is needed, only a training pipeline:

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
        logits = model(input_ids)                                                  # forward
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               labels.reshape(-1), ignore_index=-100)             # loss
        optimizer.zero_grad()
        loss.backward()                                                            # backward
        optimizer.step()                                                           # update
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(loader):.4f}")
```

Forward → loss → backward → optimizer update → repeat. MiniMind's `train_pretrain.py` uses the same core loop and adds gradient accumulation, gradient clipping, a learning-rate schedule and checkpoints; those come in the next phase.

## 7. Predicting the next token

```python
prompt = "The Transformer"
tokens = tokenizer.encode(prompt, add_special_tokens=False)
input_ids = torch.tensor([tokens], dtype=torch.long, device=device)   # see the note on BOS below
model.eval()
with torch.no_grad():
    logits = model(input_ids)
    next_token_logits = logits[:, -1, :]          # P(x_{t+1} | x_1 ... x_t)
next_token_id = next_token_logits.argmax(dim=-1)
print(tokenizer.decode(next_token_id.tolist()))
```

The model predicts the **next token, not necessarily the next whole word**; one word can span several tokens. For full sentences, keep appending the new token and predicting again: the autoregressive generation of Part 1.

## 8. Exercises / checklist

- [x] create your own JSONL dataset (`pretrain_tiny.jsonl`, at least 5 texts)
- [x] implement `PretrainDataset` with BOS, EOS, padding and the input/label shift
- [x] check the shapes of `input_ids`, `labels` and `logits`
- [x] cross-entropy training for at least 10 epochs, watching the loss
- [x] next-token prediction for a prompt with `logits[:, -1, :]`

Three things to remember:

1. **The tokenizer's and the model's `vocab_size` must match.**
2. **Input and target are offset by one token, and must not be shifted twice.**
3. **Training means raising the probability of the correct next token through cross entropy and backpropagation.**

## 9. Measured in this repo (container new_transformer, torch 2.5.1 CPU, 16 threads)

| Section | Measured |
|---|---|
| §1 data | 31,000 lines (24 MB) of `pretrain_t2t_mini.jsonl`, every line `{"text": ...}`; median text 231 characters (8.8 M characters in total) |
| §2 tokenizer | vocab 6400, BOS / EOS / PAD = `<\|im_start\|>` 1 / `<\|im_end\|>` 2 / `<\|endoftext\|>` 0; "The Transformer is powerful." is 9 tokens (`The`, ` T`, `rans`, `form`, `er`, …); a model with `vocab_size=100` raises `IndexError` |
| §3 dataset | `[10,20,30,40]` → input `[1,10,20,30,40,2,0]`, labels `[10,20,30,40,2,-100,-100]`; a long text truncated to 16 still ends with EOS; on the same sample our pre-shifted dataset and MiniMind's own (labels = input_ids, shift in the loss) give exactly the same loss |
| §4 shapes | `[2,7]`, `[2,7]`, logits `[2,7,6400]` |
| §5 loss | the loss equals the mean over non-`-100` targets only; shifting a second time changes the targets (position t predicts t+2) |
| §6 tiny run | the lesson's loop on 5 lines, 10 epochs: 230 → 22.5 (memorisation, a pipeline check) |
| §6 MiniMind run | 30,000 training + 1,000 held-out samples, max_length 128, batch 32, 3000 steps (~3 epochs, ~9 min each run); model 4.66 M parameters |
| §6 result | held-out loss: **A (lesson's model as written)** 248.4 → 5.445 (ppl 231.5); **B (weights N(0, 0.02))** 8.80 → **3.493 (ppl 32.9)**; see the figure |
| §7 prediction | `今天天气很好，我们一起去` → `公园` with p = 0.84; `人工智能是` → `人类` 0.15; `The Transformer` → `,` 0.18; next-token accuracy on a held-out sample 51.9% |
| §7 BOS | with vs without a leading BOS the next-token distribution for `中国的首都是` differs by total variation 0.50 |

![part2 exp01 pretraining loss](../figures/part2_exp01_pretrain_loss.png)

Greedy continuations of model B (24 tokens):

```text
今天天气很好，我们一起去 → 公园散步吗？回答上面的问题。根据以上文本，我们可以得出结论：今天天气很好
人工智能是             → 人类的生理和人类的生理。人工智能是一种人类的生理和人类的生理，它可以
中国的首都是           → 古典文学的首都，并用作作作作作。中国的四大发明是中国古代
The Transformer       → , the park, and we can doing to eat pizza.这句英文句子的中文
```

The model has learned the style of the data (Chinese sentence structure, the Q&A templates in MiniMind's text, switching to Chinese after English) but not facts: 4.7 M parameters and about 3.5 M training tokens are far too little for knowledge such as capitals, and it repeats itself under greedy decoding.

Findings:
- **Initialisation with a tied embedding.** The lesson's `ModernGPT` ties the LM head to an `nn.Embedding`, whose default init is N(0, 1). The output logits are then huge: the first loss is about 248 instead of ln 6400 ≈ 8.76, and after 3000 steps run A is still at 5.45. Initialising the weights with N(0, 0.02), as MiniMind and GPT-2 do, starts at the uniform-guess loss and reaches 3.49 in the same steps. The checkpoint for the next phases (`outputs/part2_exp01_modern_gpt.pt`, git-ignored) is from run B.
- **The lesson's illustration vs its code.** The lesson's example shows the target as `[10,20,30,40,2,0,-100]`; its own code masks every PAD label, giving `[…,2,-100,-100]` (verified above).
- **BOS at inference.** Every training sample starts with BOS, but the lesson's prediction snippet encodes the prompt without it. That changes the next-token distribution a lot (total variation 0.50), so the experiment prepends `tokenizer.bos_token_id` when predicting.
- **Truncation keeps EOS.** A text longer than `max_length` is cut and still ends with EOS, so the model also sees "stop" after unfinished sentences; MiniMind does the same.

## Next: [Part 2 / Phase 02](part2_phase02_training_loop.md)

Go through MiniMind's `train_pretrain.py` section by section: gradient accumulation, AdamW settings, learning-rate warm-up, gradient clipping, checkpoints and loss curves, and upgrade our basic training loop towards real LLM pretraining.
