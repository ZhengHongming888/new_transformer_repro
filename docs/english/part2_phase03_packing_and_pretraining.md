**English** | [中文](../chinese/part2_phase03_packing_and_pretraining.md)

# Part 2 / Phase 03 — Data Pipeline & Token Packing, then Run Pretraining & Evaluate

> Experiment: [`part2_exp03_packing_pretrain.py`](../../experiments/part2_phase3_packing_pretraining/part2_exp03_packing_pretrain.py), output: [`part2_exp03_packing_pretrain.log`](../../result_logs/part2_exp03_packing_pretrain.log).
> This phase combines two lessons: **Phase 3 — Training Data Pipeline & Token Packing** (sections 1–6) and **Phase 4 — Run Pretraining & Evaluate** (sections 7–13). After it, pretraining is complete and the next part is supervised fine-tuning (SFT).

Why not go straight to SFT? SFT is not training a language model from scratch: it further trains a model that can already model language, on instruction–response data. If pretraining has not been run end to end, it is hard to tell whether a problem comes from the architecture, the data pipeline or the training.

## 1. The full data flow

```text
Raw text "The Transformer is a neural network."
   → Tokenizer → Token IDs [101, 2048, 318, 257, ...]
   → BOS / EOS / Padding / Packing → training tensors input_ids [B, T], labels [B, T]
   → GPT forward + causal LM loss → next-token prediction
```

## 2. BOS and EOS

BOS = beginning of sequence, EOS = end of sequence. `The Transformer is powerful.` becomes `[BOS, 205, 318, 900, EOS]`.

Why EOS? A language model must learn not only the next token but also **when a text ends**: after `The Transformer is` the targets are `powerful EOS`, so EOS is one of the tokens to predict.

| Token | Role |
|---|---|
| BOS | marks the start of a sequence |
| EOS | marks the end of a sequence |
| PAD | fills sequences up to the same length |

EOS is not necessarily PAD; they do different jobs. Not every GPT-style pretraining uses BOS, but EOS is usually useful for document boundaries and for stopping generation.

## 3. Padding

Three texts of lengths 5, 3, 4 become one regular tensor `[B, T] = [3, 5]`:

```python
input_ids = [
    [10, 20, 30, 40, 50],
    [11, 21, 31,  0,  0],
    [12, 22, 32, 42,  0],
]
```

The second text has 3 real tokens but the GPU processes 5 positions; that compute is wasted. With batch 32, `max_seq_len` 2048 and an average of 512 tokens per sequence, the efficiency is $512 / 2048 = 25\%$. Dense attention costs ∝ T², so padding also wastes attention compute; the real efficiency depends on the attention mask, whether the kernel skips padding, and the length distribution in the batch.

## 4. Token packing

```text
Document A: [10, 20, 30]
Document B: [40, 50]
Document C: [60, 70, 80, 90]
```

Padded to 8 each: 24 positions for 9 real tokens. Packing concatenates the documents with EOS:

```python
packed_sequence = [10, 20, 30, EOS, 40, 50, EOS, 60, 70, 80, 90, EOS]   # max_seq_len 12 -> input_ids [1, 12]
```

Almost no padding: packing raises the share of useful compute, especially in pretraining where many documents are short.

**A catch.** Packing `The cat is sleeping.` and `The GPU is fast.` gives `The cat is sleeping EOS The GPU is fast EOS`; causal attention lets the second document attend to the first. Whether that is acceptable depends on the objective:

- **Standard GPT packing**: cross-document attention is allowed and EOS marks the boundary; the common efficient pretraining setup.
- **Strict document isolation**: each document attends only to itself, which needs an extra block-diagonal attention mask.

**EOS is just a token, not an attention barrier.**

## 5. Why max_seq_len matters

| Tensor (B 4, T 1024, d_model 512, 8 heads, head_dim 64) | Shape |
|---|---|
| input X | `[4, 1024, 512]` |
| Q / K / V | `[4, 8, 1024, 64]` |
| QKᵀ | `[4, 8, 1024, 1024]` |
| attention output | `[4, 8, 1024, 64]` |

The score matrix has $B \times H \times T^2 = 4 \times 8 \times 1024^2 = 33{,}554{,}432$ elements; going from T = 1024 to 2048 multiplies it by $2048^2 / 1024^2 = 4$. So `max_seq_len` is not just a dataset setting: it drives attention FLOPs, activation memory, GPU/XPU memory and throughput. Flash Attention avoids materialising the score matrix but does not turn full attention's $O(T^2)$ into $O(T)$.

## 6. A packing function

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

This teaching version drops the last chunk if it is shorter than `max_seq_len`; a real pipeline can pad it or keep packing across more documents. The chunks become `input_ids` and `labels` with the shift inside the loss (`logits[:, :-1]`, `labels[:, 1:]`); never shift in both the dataset and the loss.

Phase 3 exercises: BOS marks the start and EOS the end; packing raises efficiency by removing padding (it does not make attention O(T)); after packing with EOS a later document **can** attend to an earlier one (causal masking only blocks the future); doubling T from 1024 to 2048 makes full attention about **4×** as expensive.

## 7. The model to train

| Parameter | Value |
|---|---:|
| vocab_size | 6400 (the tokenizer's actual size) |
| d_model | 256 |
| n_layers | 4 |
| n_heads | 8 (here with 2 KV heads, GQA) |
| d_ff | 1024 |
| max_seq_len | 512 |
| batch size | 8 |
| optimizer | AdamW |
| learning rate | 3e-4 |

**The tokenizer's vocab_size must equal the model's**: token IDs $0 \le \mathrm{id} < 6400$ need `nn.Embedding(6400, 256)` and an LM head `nn.Linear(256, 6400)`, otherwise indexing fails or tokenizer-matched weights cannot be loaded. Every Transformer block maps `[B, T, 256]` to `[B, T, 256]`; only the LM head maps 256 to 6400.

## 8. From JSONL to tensors

With a MiniMind-style dataset the DataLoader returns `input_ids [8, 512]` and `labels [8, 512]`:

```python
input_ids = token_ids
labels = input_ids.clone()
labels[input_ids == pad_token_id] = -100      # no shift here: the loss shifts
```

## 9. CrossEntropyLoss in the real loop

`logits [8, 512, 6400]` (8 sequences, 512 positions, 6400 scores each) are shifted to `[8, 511, 6400]` against `labels [8, 511]`. For `input_ids = labels = [10, 20, 30, 40]` the targets are 20, 30, 40 for positions 10, 20, 30:

$$L = -\frac{1}{N}\sum_{t=1}^{N}\log P_\theta(x_{t+1} \mid x_{\le t})$$

```python
loss = F.cross_entropy(shift_logits.reshape(-1, vocab_size), shift_labels.reshape(-1), ignore_index=-100)
```

Targets are token IDs, not one-hot vectors; PyTorch picks the log-probability of each true ID.

## 10. Training loop and evaluation

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
model.train()
for epoch in range(num_epochs):
    total_loss = 0
    for input_ids, labels in train_loader:
        logits = model(input_ids.to(device))                                         # 1. forward
        shift_logits = logits[:, :-1, :].contiguous()                                # 2. shift
        shift_labels = labels.to(device)[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.reshape(-1, vocab_size),
                               shift_labels.reshape(-1), ignore_index=-100)          # 3. cross entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                                                              # 4. backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)             # 5. clipping
        optimizer.step()                                                             # 6. update
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.4f}")
```

A falling training loss is not enough; evaluate on a validation set that never takes part in updates:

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

| Validation loss | Perplexity |
|---:|---:|
| 4.0 | 54.60 |
| 3.0 | 20.09 |
| 2.0 | 7.39 |
| 1.0 | 2.72 |

Lower PPL is better. Train and validation loss both falling: the model is learning. Train falling, validation rising: overfitting. Neither falling: check the learning rate, tokenizer, label shift, dataset and forward. PPL is not comparable across tokenizers or datasets.

## 11. Saving the model

```python
torch.save(model.state_dict(), "minigpt_pretrained.pth")
model = MiniGPT(config)
model.load_state_dict(torch.load("minigpt_pretrained.pth", map_location=device, weights_only=True))
model.eval()
```

| Type | Contents | Use |
|---|---|---|
| model checkpoint | `model.state_dict()` | inference, SFT |
| resume checkpoint | model + optimizer + scheduler + step | continue an interrupted run |

SFT needs the pretrained model checkpoint.

## 12. Predicting the next token and generating

```python
input_ids = torch.tensor([tokenizer.encode("The Transformer", add_special_tokens=True)], device=device)   # see the notes
with torch.no_grad():
    logits = model(input_ids)                         # [1, 4, 6400]
    next_token_logits = logits[:, -1, :]              # [1, 6400]
    next_token_id = torch.argmax(next_token_logits, dim=-1)   # [1]
```

The output at position t predicts position t+1, so the last position predicts the token after the prompt. Greedy autoregressive generation:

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

Each new token runs another forward; the KV cache of Part 1 Phase 7 avoids recomputing the history.

GPU/XPU view of a training step: embedding (lookup, memory access), QKV projection and FFN (GEMMs on DPAS / matrix engines), attention (QKᵀ, softmax, PV: GEMM + reduction), LayerNorm / RMSNorm (reductions on subgroups / SIMD), backward (gradient GEMMs and reductions), AdamW (elementwise, memory bandwidth). Training keeps or recomputes forward activations and stores parameters, gradients and AdamW states; decode inference cares mostly about KV-cache reads and bandwidth.

## 13. Completion checklist and what comes next

- [x] the tokenizer's vocab_size equals the model's
- [x] the dataset handles BOS / EOS / PAD
- [x] the dataset does not pre-shift labels (the loss shifts)
- [x] the training loss keeps falling
- [x] the validation loss does not get worse
- [x] the model checkpoint is saved and reloaded
- [x] a prompt generates new tokens

**Pretraining vs SFT.** Pretraining learns language and knowledge (`The capital of France is` → `Paris`, next-token prediction). SFT learns to follow instructions (`User: What is the capital of France?` → `Assistant: The capital of France is Paris.`). SFT keeps the same GPT and cross-entropy loss; what changes is the data (instruction / response), the chat template, the loss mask (usually only the assistant response is trained on), and the initialisation from the pretrained checkpoint.

## 14. Measured in this repo (container new_transformer, torch 2.5.1 CPU, 16 threads)

| Section | Measured |
|---|---|
| §2 | MiniMind tokens: BOS `<\|im_start\|>` 1, EOS `<\|im_end\|>` 2, PAD `<\|endoftext\|>` 0, all different |
| §3 | the `[3,5]` example has 12 real tokens of 15; MiniMind subset: 6.13 M text tokens, 204 per text on average (median 176, max 1756). Real-token share of a padded batch: **91.7% at max_len 128 but 73% of texts truncated and 43% of tokens dropped**; 40.1% at 512 (1.6% truncated); 10.1% at 2048 |
| §4/6 packing | `pack_documents` reproduces `[10,20,30,EOS,40,50,EOS,60,70,80,90,EOS]`; with max_seq_len 5 it drops the final `[90, EOS]`. Packing the training set (`BOS text EOS` per document) at 512: 12,093 chunks, 0% padding, 248 tokens dropped (0.004%), 2.5 document starts per chunk |
| §4 attention | packed `The cat is sleeping.` + `The GPU is fast.`: replacing document A changes document B's logits by 0.37 (cross-document attention); with a block-diagonal document mask document B's logits equal document B run alone to 2.1e-07 |
| §5 | score matrix 33,554,432 elements (128 MiB fp32) at T 1024, 512 MiB at 2048; measured attention matmul FLOPs ×4.0 per doubling of T |
| §7/8 | config above: 5.44 M parameters; `tokenizer.encode(..., add_special_tokens=True)` returns exactly the same IDs as `False` (see notes) |
| §10 training | both runs: batch 8 × 512, 3000 steps, AdamW 3e-4, wd 0.01, warm-up 5% + cosine, clip 1.0, bf16, init N(0, 0.02); held-out = 1,000 unseen documents, each evaluated on its own |
| §10 result | **padded** (one document per row, padded to 512): 4.90 M real target tokens, held-out loss 4.231 (PPL 68.8), 17.9 min. **packed**: 12.26 M real target tokens, held-out loss **3.835 (PPL 46.3)**, 19.6 min. Validation loss fell at every evaluation (5.33 → 3.84), staying close to the training loss (3.79): no overfitting after ~2 epochs |
| §10 eval | on packed held-out chunks the token-weighted loss 3.8260 and the lesson's mean of batch means 3.8259 agree, because every chunk is full |
| §11 | 20.8 MiB `minigpt_pretrained.pth`; reloaded with `weights_only=True` gives identical logits and the embedding / LM-head tie is preserved |
| §12 | the lesson's `generate()` and the KV-cached version produce the same tokens for every prompt; P(EOS) at the true end of 200 held-out texts is 0.351 on average vs 0.0026 in the middle |
| §13 | all 7 checklist items pass |

![part2 exp03 packing pretraining](../figures/part2_exp03_packing_pretrain.png)

Generations of the packed model (greedy, up to 40 tokens):

```text
今天天气很好，我们一起去 → 公园散步。我喜欢在公园里玩耍。我喜欢去海滩，享受着海滩。…
人工智能是             → 人工智能的，它是如何解决的？人工智能在医疗领域的应用，包括医疗、医疗、医疗…
中国的首都是           → “中国”的诗歌。“中国”是“中国”的诗句。…
The capital of France is → a good. 1. 什么？ 2. 你喜欢吃什么？ …
```

Findings:
- **Packing is the biggest lever so far.** At the same compute (3000 steps of 8 × 512), padding wastes 60% of the positions; packing trains on 2.5× as many real tokens and lowers the held-out loss from 4.231 to 3.835. Both runs take about the same time: the CPU kernels do not skip padding.
- **Truncation in earlier phases.** Part 2 Phases 1–2 used `max_len 128`, which looks efficient (92% real tokens) but cut 73% of the texts and threw away 43% of the data. The losses there (3.46–3.49) are not comparable with this phase's: different sequence length, evaluation on truncated documents.
- **`add_special_tokens=True` adds nothing.** The MiniMind tokenizer has no post-processor, so the lesson's `tokenizer.encode(text, add_special_tokens=True)` returns the same IDs as `False`: no BOS, no EOS. A pipeline that relies on it silently trains without boundary tokens; this experiment inserts BOS / EOS explicitly (as MiniMind's dataset does) and prepends BOS at inference.
- **EOS is not a barrier.** In standard packing documents see their predecessors; a block-diagonal mask isolates them exactly, and with RoPE the result equals running each document alone. The training here uses standard packing.
- **Still no facts.** 5.4 M parameters and 12 M tokens learn style, topics and when to stop (P(EOS) at text ends 0.35), not knowledge: `The capital of France is` → ` a`. That is expected at this scale; SFT will teach the question–answer format, not facts.
- The lesson's Phase 4 diagram shows the earlier MiniGPT (learned position embedding, LayerNorm); the model trained here is Part 1's ModernGPT (RoPE, RMSNorm, GQA, SwiGLU).

## Next: [Part 3 — Supervised Fine-Tuning (SFT)](part3_phase01_sft_dataset.md)

Start from MiniMind's SFT data: the `User → Assistant` format, the chat template, label masking, and why SFT computes the loss only on the assistant response, turning a base model that only continues text into an assistant that answers questions.
