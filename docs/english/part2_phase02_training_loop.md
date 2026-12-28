**English** | [中文](../chinese/part2_phase02_training_loop.md)

# Part 2 / Phase 02 — Inside MiniMind's Pretraining Loop

> Experiment: [`part2_exp02_training_loop.py`](../../experiments/part2_phase2_training_loop/part2_exp02_training_loop.py), output: [`part2_exp02_training_loop.log`](../../result_logs/part2_exp02_training_loop.log).
> Shared code added in this phase: [`minigpt/train_utils.py`](../../minigpt/train_utils.py) (`compute_loss`, `get_lr`, `init_weights`, checkpoint helpers) and `AlignedPretrainDataset` in [`minigpt/dataset.py`](../../minigpt/dataset.py).

Phase 1 built the basic loop: dataset → tokenizer → input / labels → ModernGPT forward → cross-entropy loss → backward → AdamW update. This phase upgrades it towards a real LLM pretraining loop. The architecture does not change; the question is **how the training algorithm controls the parameter updates**, and why MiniMind needs gradient accumulation, learning-rate warm-up, gradient clipping and checkpoints.

## 1. MiniMind's label shift

MiniMind's `PretrainDataset` does **not** shift input and labels in the dataset. It returns the same token sequence twice and lets the model shift inside ([`dataset/lm_dataset.py`](https://github.com/jingyaogong/minimind/blob/master/dataset/lm_dataset.py)):

```python
# dataset/lm_dataset.py
input_ids = tokens + padding
input_ids = torch.tensor(input_ids)
labels = input_ids.clone()
labels[input_ids == pad_token_id] = -100
return input_ids, labels
```

Input and labels have the same shape and content; only padding labels become `-100`. Phase 1's pre-shifted dataset is a valid teaching design, but **the two conventions must not be mixed**.

## 2. MiniMind's training settings

From [`trainer/train_pretrain.py`](https://github.com/jingyaogong/minimind/blob/master/trainer/train_pretrain.py):

| Parameter | MiniMind default | Role |
|---|---:|---|
| `batch_size` | 32 | samples per micro-batch |
| `learning_rate` | 5e-4 | peak learning rate |
| `accumulation_steps` | 8 | gradient accumulation steps |
| `grad_clip` | 1.0 | gradient-clipping threshold |
| `warmup_ratio` | 0.0 | share of steps used for warm-up |
| `dtype` | bfloat16 | mixed-precision type |
| `epochs` | 2 | training epochs |
| `save_interval` | 1000 | checkpoint interval |
| `max_seq_len` | 340 | truncation length |

## 3. Gradient accumulation

If one forward + backward only fits 4 samples but we want a batch of 32, split it into 8 micro-batches and update once:

```text
Global batch = 32
Micro-batch 0..7: 4 samples each → forward → backward   (gradients add up)
                                  → optimizer step
```

### 3.1 Math

$$L(\theta) = \frac{1}{N}\sum_{i=1}^{N} L_i(\theta),\qquad N = K \times B_{\text{micro}},\qquad \boxed{\nabla L = \frac{1}{K}\sum_{k=1}^{K} \nabla L_k}$$

```python
accumulation_steps = 8
for step, (input_ids, labels) in enumerate(loader):
    logits = model(input_ids)
    loss = compute_loss(logits, labels)
    loss = loss / accumulation_steps          # average, not 8x the gradient
    loss.backward()
    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 3.2 Effective batch size

$$\boxed{B_{\text{global}} = B_{\text{micro}} \times \text{accumulation\_steps} \times \text{world\_size}}$$

e.g. 4 × 8 = 32 on one device, 4 × 8 × 4 = 128 with 4 processes. This counts samples; if samples have different numbers of valid tokens, exact loss normalisation must account for the token count.

**Gradient accumulation saves activation memory per forward/backward; it does not reduce the total compute for the same number of samples.**

## 4. AdamW

With $g_t = \nabla_\theta L(\theta_t)$, SGD would be $\theta_{t+1} = \theta_t - \eta g_t$. AdamW keeps two moving averages:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\hat m_t = \frac{m_t}{1-\beta_1^t},\qquad \hat v_t = \frac{v_t}{1-\beta_2^t},\qquad \boxed{\theta_{t+1} = \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\theta_t\right)}$$

η is the learning rate, λ the weight decay; "W" means the weight decay is decoupled from the gradient-based update.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
```

| Tensor per parameter | Use |
|---|---|
| parameter | model weight |
| gradient | current gradient |
| first moment | Adam's m |
| second moment | Adam's v |

So training memory holds weights, gradients and optimizer states, which is why it is much larger than inference memory.

## 5. Learning-rate warm-up + cosine decay

MiniMind's [`trainer_utils.py`](https://github.com/jingyaogong/minimind/blob/master/trainer/trainer_utils.py):

```python
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))
```

**Warm-up.** At random initialisation a large learning rate can make updates too big and destabilise training, so start small and ramp up: $\mathrm{LR}(t) = \mathrm{LR}_{\max}\, t / T_w$. With `learning_rate = 5e-4` and 1000 warm-up steps:

| Step | Learning rate |
|---:|---:|
| 1 | 0.0000005 |
| 100 | 0.00005 |
| 500 | 0.00025 |
| 1000 | 0.0005 |

**Cosine decay.** A constant learning rate makes late training harder to settle, so it decays:

$$\boxed{\mathrm{LR}(t) = \mathrm{LR}_{\max}\left[0.1 + 0.45\,(1 + \cos(\pi p))\right]},\qquad p = \frac{t - T_w}{T - T_w}$$

At p = 0 the rate is $\mathrm{LR}_{\max}$, at p = 1 it is $0.1\,\mathrm{LR}_{\max}$: MiniMind keeps 10% of the learning rate instead of decaying to 0.

## 6. Gradient clipping

Occasionally gradients explode (norms 0.2, 0.5, 15, 1000 …). Clipping rescales the whole gradient when its norm exceeds a threshold c:

$$g' = g \cdot \min\left(1, \frac{c}{\lVert g\rVert_2}\right)$$

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)    # MiniMind: grad_clip = 1.0
```

With mixed precision MiniMind uses a GradScaler, so the order is:

```python
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
scaler.step(optimizer)
scaler.update()
```

GradScaler multiplies the loss by s to avoid fp16 underflow, so the gradients are $s\nabla L$; clipping them before `unscale_()` would compare the wrong norm with the threshold.

## 7. Mixed precision: BF16 / FP16

An activation `[32, 512, 768]` takes $32 \times 512 \times 768 \times 4 = 48$ MiB in fp32 and 24 MiB in bf16.

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits = model(input_ids)
    loss = compute_loss(logits, labels)
```

- BF16 has a large exponent range and usually needs no loss scaling.
- FP16 has a small exponent range and may need a GradScaler.
- Autocast does not make the parameters low precision; ordinary AMP keeps fp32 parameters and optimizer states.

**Intel XPU note:** MiniMind's mixed-precision and DDP paths are written for CUDA / NCCL; setting `device="xpu"` alone does not make the whole script XPU-ready (`torch.xpu` autocast, the distributed backend and profiling need their own adaptation).

## 8. Putting it into our ModernGPT

Two design rules, matching MiniMind: the dataset returns the full sequence with aligned labels, and the loss does the shift.

### 8.1 The loss

```python
def compute_loss(logits, labels):
    # logits at position t predict labels at t+1
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
```

Logits `[2, 8, 6400]` and labels `[2, 8]` become `[2, 7, 6400]` and `[2, 7]`.

### 8.2 The full training loop

MiniMind's core design without distributed training, WandB or resume:

```python
def get_lr(step, total_steps, max_lr, warmup_ratio=0.05):
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return max_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def train(model, loader, device, epochs=10, lr=3e-4, accumulation_steps=4, grad_clip=1.0):
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(len(loader) / accumulation_steps)
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for step, (input_ids, labels) in enumerate(loader):
            input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)
            loss = compute_loss(logits, labels) / accumulation_steps
            loss.backward()
            total_loss += loss.item() * accumulation_steps
            is_update_step = (step + 1) % accumulation_steps == 0 or (step + 1) == len(loader)
            if is_update_step:
                global_step += 1
                current_lr = get_lr(global_step, total_steps, lr)
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"Epoch {epoch + 1}: Loss={total_loss / len(loader):.4f}, LR={current_lr:.7f}")
```

If the last group of an epoch has fewer than `accumulation_steps` micro-batches, it should strictly be normalised by its real size rather than the fixed `accumulation_steps`; the code above is the simplified version.

## 9. Checkpoints: two different files

**Model weights** (e.g. `out/pretrain_768.pth`) hold `model.state_dict()` for inference, SFT, evaluation and conversion.

**Resume checkpoint** (e.g. `checkpoints/pretrain_768_resume.pth`) also needs:

```python
{"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "step": step}
```

AdamW has m and v besides the weights; saving only the weights loses that history. MiniMind writes to a temporary file and then `os.replace()`s the real checkpoint, so an interruption cannot leave a half-written file.

## 10. GPU/XPU: training vs inference memory

For 100 M parameters with fp32 AdamW:

| Memory component | Bytes / parameter |
|---|---:|
| model parameters | 4 |
| gradients | 4 |
| Adam first moment | 4 |
| Adam second moment | 4 |
| total | 16 |

$100\text{M} \times 16 = 1.6$ GB, before activations, temporary tensors, attention intermediates, kernel workspace and allocator overhead. On Intel Xe, DPAS runs the GEMMs (QKV projection, FFN, LM head), GRF holds GEMM tiles and accumulators, SLM shares data within a workgroup, subgroups do the reductions (RMSNorm, softmax), and memory bandwidth limits the reads/writes of activations, gradients and optimizer states. Training keeps activations for backward and reads/writes gradients and optimizer states; inference does not run backward.

## 11. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | batch_size = 4, accumulation_steps = 8: effective batch on one device? | 32 |
| 2 | Why does MiniMind clip only after `scaler.unscale_(optimizer)`? | to clip the real gradient norm, not the scaled one |
| 3 | Which two extra states does AdamW keep? | the first and second moments (m, v) |
| 4 | Main purpose of warm-up? | ramp the learning rate up at the start to avoid unstable early updates |
| 5 | What must be saved to continue an interrupted run? | model + optimizer + training progress, plus scaler and RNG state when used |

## 12. Measured in this repo (container new_transformer, torch 2.5.1 CPU, 16 threads)

| Section | Measured |
|---|---|
| §1 | the aligned dataset + `compute_loss` gives exactly the same loss as Phase 1's pre-shifted dataset + plain CE (6.350171); feeding the pre-shifted dataset to `compute_loss` double-shifts and gives 7.4846 |
| §3 accumulation | batch 32 at once vs 8 micro-batches of 4 with loss / 8: gradients equal to 7.8e-09; without the division the gradient is exactly 8×; with real MiniMind samples (43–127 valid targets each) `loss / 8` per micro-batch differs from the big batch by 10.5% (relative), while summed loss / total valid tokens matches to 3.5e-07 |
| §3 last group | 10 micro-batches with accumulation 4: dividing the final 2-batch group by 4 halves its gradient |
| §4 AdamW | 3 steps of `torch.optim.AdamW` match the boxed formula to 1.2e-07; state per parameter is `exp_avg`, `exp_avg_sq`; MiniMind does not pass `weight_decay`, so PyTorch's default 0.01 applies |
| §5 schedule | the warm-up table is reproduced exactly; the last step is 0.1 × lr; with MiniMind's default `warmup_ratio = 0` step 1 already uses the peak lr; the lesson's `get_lr` equals MiniMind's on every step and additionally clamps past the end (0.000050 vs 0.000123 at step 25000) |
| §6 clipping | `clip_grad_norm_` returns the pre-clip norm (13.0) and leaves the norm at 1.0 with the direction unchanged; under a GradScaler with scale 1024, clipping before `unscale_` sees a 1024× norm and shrinks the update about 1000× (0.000825 vs 0.8451) |
| §7 bf16 | the activation is 48 MiB in fp32 and 24 MiB in bf16; inside autocast logits are bf16, the loss fp32 and the parameters stay fp32; loss 8.7967 vs 8.7968; 1e-8 underflows to 0 in fp16 but not in bf16; a training step (batch 32 × 128) takes 218 ms in fp32 vs 147 ms with bf16 autocast |
| §8 training | same data budget (96,000 samples ≈ 3.2 epochs, 30k training / 1k held-out), see the table below |
| §9 checkpoints | fp16 weights file 12.0 MiB, written through `.tmp` + `os.replace`; resume checkpoint keys `epoch, model, optimizer, rng_cpu, step`; 64 steps straight vs 32 + save + load + 32: parameters **bit-identical**; resuming from weights only (fresh AdamW) differs by up to 1.0e-02 |
| §10 memory | our 4,655,360-parameter model: weights 17.8 + grads 17.8 + AdamW m, v 35.5 MiB = exactly 16 bytes / parameter |
| §11 | all five questions verified in code |

| Run (all with N(0, 0.02) init) | Optimizer steps | Held-out loss | Time |
|---|---:|---:|---:|
| baseline = Phase 1 loop: batch 32, constant lr 3e-4, no clipping, no weight decay, fp32 | 3000 | 3.493 (ppl 32.9) | 11.9 min |
| this phase's loop: micro 8 × accumulation 4 = 32, lr 5e-4, warm-up 5% + cosine to 0.1, clip 1.0, wd 0.01, bf16 | 3000 | **3.464 (ppl 32.0)** | 8.5 min |
| same, MiniMind's effective batch 32 × 8 = 256 | 375 | 4.624 (ppl 101.9) | 8.5 min |

![part2 exp02 training loop](../figures/part2_exp02_training_loop.png)

Findings:
- **The upgraded loop helps, modestly.** On this small run warm-up + cosine + clipping + weight decay lower the held-out loss from 3.493 to 3.464, and bf16 autocast makes it 1.4× faster. The machinery matters more for stability on large, long runs than for a 4.7 M-parameter model.
- **Batch size vs data budget.** MiniMind's effective batch of 256 is tuned for full-dataset training; with only 96k samples it leaves 375 optimizer steps and ends at 4.62. A larger batch needs more data (or a higher learning rate) to pay off.
- **Clipping is almost always on.** Gradient norms grow to about 1.5–2 during training, so `grad_clip = 1.0` rescales 96% of the updates here; it acts as a cap on the update size, not only as protection against rare spikes.
- **Accumulation with padding.** Dividing each micro-batch's mean loss by `accumulation_steps` (the lesson and MiniMind) weights micro-batches equally, not tokens; with variable-length samples this differs from one big batch by about 10% in gradient. Summing the token losses and dividing by the total number of valid tokens is exact.
- **Two conventions, one bug.** Phase 1's dataset already shifts; this phase's `compute_loss` shifts again. Use `AlignedPretrainDataset` with `compute_loss`, or `PretrainDataset` with plain cross entropy, never the mixed pair.

## Next: [Part 2 / Phase 03 — Training Data Pipeline & Token Packing](part2_phase03_packing_and_pretraining.md)

Look closely at MiniMind's dataset design: why each text needs BOS / EOS, why padding wastes GPU/XPU compute, what document concatenation and token packing are, how `max_seq_len` affects attention FLOPs and memory, how to turn the JSONL into an efficient tokenized dataset, and how to avoid unwanted attention across concatenated documents.
