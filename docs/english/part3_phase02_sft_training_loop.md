**English** | [中文](../chinese/part3_phase02_sft_training_loop.md)

# Part 3 / Phase 02 — The SFT Training Loop

> Experiment: [`part3_exp02_sft_training.py`](../../experiments/part3_phase2_sft_training/part3_exp02_sft_training.py), output: [`part3_exp02_sft_training.log`](../../result_logs/part3_exp02_sft_training.log).
> This is the lesson's **SFT Phase 3 — Implement the SFT Training Loop** (its Phases 1–2 are [Part 3 / Phase 01](part3_phase01_sft_dataset.md)). It starts from the Part 2 base model `outputs/minigpt_pretrained.pth` and uses `SFTDataset` from [`minigpt/sft.py`](../../minigpt/sft.py).

The real fine-tuning starts here: load the base model from pretraining and update it on the SFT dataset, turning MiniGPT from a text-completion model into an instruction-following model. Three questions:

1. Why start SFT from the pretrained checkpoint instead of random weights?
2. Why is the SFT learning rate usually smaller than in pretraining?
3. How does the SFT training loop differ from the pretraining loop?

## 1. Initialise from the pretrained model

```text
random init θ0  ──pretraining (next-token prediction)──▶  θ_pretrained (base model: language patterns, context, continuation)
                ──SFT (instruction / response)─────────▶  θ_SFT (assistant: organises and generates answers)
```

With, say, 10,000 SFT conversations, a model that already knows the language can learn how to answer, but cannot learn from scratch the structure of the language, vocabulary and semantics, long-range context and basic generation. So

$$\boxed{\theta_{\text{SFT initialization}} = \theta_{\text{pretrained}}}$$

We do not build a new model; we keep training the pretrained one.

```python
model = MiniGPT(config)
checkpoint = torch.load("minigpt_pretrained.pth", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint)
model.to(device)
```

Pretraining and SFT need a compatible architecture, tokenizer, vocabulary and parameter shapes; `vocab_size`, `d_model`, `n_layers` or the attention configuration cannot change.

## 2. Why the SFT learning rate is usually smaller

$$L_{\text{pretrain}} = -\sum_t \log P_\theta(x_{t+1} \mid x_{\le t}),\qquad L_{\text{SFT}} = -\sum_t m_t \log P_\theta(y_t \mid x, y_{<t})$$

$m_t$ is the label mask (only assistant positions count). SFT does not relearn the language; it adjusts what is already learned towards instruction following. AdamW's update is roughly $\theta_{t+1} = \theta_t - \eta \cdot \mathrm{Update}(g_t)$.

- **Too large** η: the learned language knowledge can be damaged, the model overfits the limited SFT data, the training loss falls fast but generalisation worsens (related to **catastrophic forgetting**).
- **Too small** η: parameters barely move, training is slow, and the model may not adapt to the instruction / response format.

Example: `pretrain_lr = 3e-4`, try `sft_lr = 5e-5`, i.e. $3\times10^{-4} / 5\times10^{-5} = 6$ times smaller. This is a teaching starting point, not a rule; the right value depends on the checkpoint, dataset size, batch size, number of steps, model size and fine-tuning method. **Core principle: SFT should adjust the pretrained weights gently rather than rewrite them.**

## 3. Optimizer: AdamW again

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01, betas=(0.9, 0.999))
```

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

SFT is still gradient-based optimisation. **A new SFT run from the pretrained model normally starts with a fresh AdamW state** rather than reusing pretraining's: the data distribution and objective changed, so the old gradient moments may not fit. When resuming an interrupted SFT run, restore the optimizer state as well.

## 4. One SFT training step

```python
batch = next(iter(train_loader))
input_ids = batch["input_ids"]    # [B, T]
labels = batch["labels"]          # [B, T]

logits = model(input_ids)                                  # Step 1: forward, [4, 512, 6400]
shift_logits = logits[:, :-1, :].contiguous()              # Step 2: shift, [4, 511, 6400]
shift_labels = labels[:, 1:].contiguous()                  #                [4, 511]
loss = F.cross_entropy(shift_logits.reshape(-1, V), shift_labels.reshape(-1), ignore_index=-100)   # Step 3
optimizer.zero_grad(set_to_none=True)
loss.backward()                                            # Step 4: backward
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # Step 5: gradient clipping
optimizer.step()                                           # Step 6: update
```

The dataset has already masked everything except the assistant reply but has **not** shifted; the shift happens once, in the loss. The gradient flows from the LM head ($\mathrm{logits} = hW_{\text{lm}}^T$, $h: [B,T,C]$, $W_{\text{lm}}: [V,C]$) through the Transformer blocks back to the embedding. User tokens are not targets, but they take part in attention and therefore still affect the gradient of the reply.

## 5. A complete training script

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

Load the pretrained weights, then call `train_sft(model, train_loader, val_loader, device, epochs=2, learning_rate=5e-5)`. This basic version has no warm-up, cosine schedule, accumulation or mixed precision yet.

**Loss statistics.** Averaging batch losses, $L_{\text{epoch}} = \frac{1}{N}\sum_b L_b$, is fine when batches hold similar numbers of assistant tokens. Otherwise weight by tokens:

$$L_{\text{epoch}} = \frac{\sum_b \text{loss\_sum}_b}{\sum_b \text{valid\_tokens}_b}$$

with `valid_tokens = (shift_labels != -100).sum()` and `F.cross_entropy(..., reduction="sum")`.

## 6. Gradient accumulation

`micro_batch_size = 2`, `accumulation_steps = 8` gives $B_{\text{effective}} = 16$. SFT sequences can be long, so a large batch costs a lot of activation memory; accumulation computes micro-batch gradients, accumulates them, then updates once.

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

Simplified: the last incomplete group must be normalised by its real size, and when micro-batches hold very different numbers of assistant tokens, averaging micro-batch losses is not the global token-level mean; normalise by token counts instead. Accumulation reduces the activation memory held at once, not the total compute of the effective batch; it also means fewer optimizer (AdamW) updates.

## 7. Mixed precision: BF16

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):      # "xpu" on a supported Intel XPU stack
    logits = model(input_ids)
    loss = compute_sft_loss(logits, labels)
```

BF16 uses 2 bytes per element (FP32: 4), keeps a large exponent range and is usually more stable than FP16. Autocast does not turn the parameters and AdamW states into BF16; common AMP keeps them in FP32. On Intel Xe, QKV-projection and FFN GEMMs use DPAS, BF16 matrix ops reduce data movement, GRF holds tiles and accumulators, SLM shares data within a workgroup, and subgroup reductions matter for LayerNorm and the loss.

## 8. Learning-rate schedule: warm-up + cosine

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
# after every optimizer update:
optimizer.step()
scheduler.step()
```

`0.1` keeps 10% of the initial learning rate at the end. Warm-up keeps the first updates small while the model meets the new instruction data; cosine decay makes late updates smaller.

## 9. Saving the SFT model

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

A production resume checkpoint should also hold the RNG state, the sampler state and, if used, the GradScaler state.

## 10. Pretraining vs SFT

| | Pretraining | SFT |
|---|---|---|
| Dataset | plain text | instruction / response |
| Objective | next-token prediction | next-token prediction |
| Loss mask | usually every real token | usually assistant tokens |
| Initialisation | random | pretrained parameters |
| Learning rate | relatively large | relatively small |
| Optimizer | AdamW | AdamW |
| Architecture | GPT | usually still GPT |
| Goal | learn language | learn to follow instructions |

This is **full fine-tuning**: every Transformer parameter can be updated, not only the LM head or the last layers. LoRA / QLoRA, which train a few added adapter parameters, are a different method covered later.

## 11. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | What should SFT initialise from? | the pretrained model checkpoint |
| 2 | Why is the SFT learning rate usually smaller? | to avoid damaging the pretrained knowledge |
| 3 | A new SFT run from a pretrained checkpoint: what happens to the AdamW state? | it is usually re-initialised |
| 4 | Main purpose of gradient accumulation? | lower the activation memory held at once |
| 5 | The user prompt is not in the loss; does it therefore not affect the reply's gradient? | it does affect it: user tokens take part in attention |

The lesson's following phase (its Phase 4, this repo's Part 3 / Phase 03) covers evaluation and chat inference, comparing a random model, the base model and the SFT model on the same prompts (decoding settings, the inference-time chat template, EOS and stopping, label mask vs attention mask, instruction following vs memorisation).

## 12. Measured in this repo (container new_transformer, torch 2.5.1 CPU, 16 threads)

Setup: SFT data from the lesson's `SFTDataset` at max_length 512, **samples with no trainable label dropped** (1,177 of 19,000 train, 65 of 1,000 validation: the lesson's `assert valid_tokens > 0`); every run 1500 steps × batch 8 × 512 (12,000 samples, 0.67 epoch), AdamW wd 0.01, warm-up 5% + cosine to 0.1 lr, clip 1.0, bf16 autocast. "SFT val" is the token-weighted assistant-only loss on the 935 validation conversations; "pretrain val" is the loss on 500 held-out pretraining documents, a measure of forgetting.

| Run | SFT val | Pretrain val | Time |
|---|---:|---:|---:|
| base model, no SFT | 5.078 | 3.822 | — |
| SFT from base, lr 5e-5 (lesson) | 2.631 | 4.272 | 11 min |
| SFT from base, lr 3e-4 (pretraining lr) | **1.975** | 4.803 | 12 min |
| SFT from base, lr 1e-5 (MiniMind's `train_full_sft.py` default) | 3.293 | 4.027 | 12 min |
| SFT from random init, lr 3e-4 | 2.589 | 6.709 | 12 min |

![part3 exp02 sft training](../figures/part3_exp02_sft_training.png)

Other checks:

| Section | Measured |
|---|---|
| §1 | the base checkpoint loads with `strict=True` (5.44 M parameters); a model with `n_kv_heads=8` cannot load it (size mismatch on `k_proj`) |
| §3 | a new AdamW has an empty state before the first step (0 entries): no moments carried over from pretraining |
| §4 | `[4, 512] → [4, 512, 6400] → [4, 511, 6400]`; 38/38 parameter tensors get gradient (full fine-tuning); first-step loss 5.002, gradient norm 9.2 before clipping, `q_proj` moves by 5.0e-05 (≈ lr, as Adam's first step does) |
| §5 | on the validation set the lesson's mean of batch means 1.9753 vs token-weighted 1.9749: close here, because batches of 16 long conversations average out |
| §6 | micro 2 × 8 vs batch 16: `loss / 8` differs by 1.95e-02 (relative) in gradient, summed loss / total assistant tokens by 1.55e-07 |
| §8 | `LambdaLR(lr_lambda)` makes the **first optimizer step use lr 0** (`lr_lambda(0) = 0`); past `total_steps` the curve rises again (step 3000 → 2.9e-05) |
| §9 | `minigpt_sft.pth` (20.8 MiB) reloads to identical logits; a resume checkpoint with model + optimizer + scheduler continues bit-identically (40 steps straight = 20 + save / load + 20) |
| §10 | the base model answers every chat prompt with a numbered-list skeleton; after SFT the replies are fluent Chinese in assistant style and **46 of 50 held-out first turns end with `<\|im_end\|>`** (base: 0/50) |
| memory | 16 bytes × 5,441,792 parameters = 83 MiB for weights + gradients + AdamW before activations |

Findings:
- **Pretraining matters.** At the same learning rate 3e-4, SFT from the base model reaches 1.975 against 2.589 from random init, and the random-init model has no general language left (pretrain val 6.71).
- **At this tiny scale the lesson's lr is too small.** 5e-5 (and MiniMind's 1e-5) under-fit in 0.67 epoch; 3e-4 gives the best SFT loss. The price is forgetting: pretraining val loss rises from 3.82 to 4.80 at 3e-4, 4.27 at 5e-5 and 4.03 at 1e-5. The trade-off the lesson describes is real, but with a 5 M-parameter model and a few thousand steps the balance tilts towards a larger rate; MiniMind's 1e-5 is meant for far longer runs on much larger data.
- **The LambdaLR off-by-one.** With the lesson's `lr_lambda`, PyTorch applies `lr_lambda(0) = 0` to the first update, so step 1 is wasted, and without a clamp the cosine climbs back up if training runs past `total_steps`. The experiment shifts the step by one and clamps the progress.
- **Drop samples without labels.** At max_length 512 the lesson's dataset produces 6% samples with no target (Part 3 Phase 1); they only add compute, so they are filtered here.
- **Accumulation.** As in pretraining, only token-weighted normalisation reproduces the big-batch gradient; SFT batches vary even more in the number of assistant tokens.
- **Format first, content later.** SFT teaches the format quickly: the model now answers in the assistant voice and stops with `<|im_end|>`. Content is weak: asked `中国的首都是哪里？` or `1+1等于几？`, the lr 3e-4 model answers with MiniMind's identity reply (`我是由jingyaogong创建的高效小参数AI模型…`), because the first conversations of `sft_t2t_mini.jsonl` are identity Q&A and a 5 M-parameter model falls back to the most frequent reply. The lr 5e-5 model stays on topic more often but is less fluent. Telling instruction following from memorisation is the next phase's subject.
- The model saved for the next phase, `outputs/minigpt_sft.pth` (git-ignored), is the lr 3e-4 run.

## Next: [Part 3 / Phase 03 — Evaluate & Chat Inference](part3_phase03_chat_inference.md)

Compare the random model, the base model and the SFT model on the same prompts; decoding (greedy, temperature, top-k, top-p), building the chat template at inference, EOS and stopping, and how to tell instruction following from memorising the training data.
