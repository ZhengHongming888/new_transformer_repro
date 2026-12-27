**English** | [中文](../chinese/phase05_training.md)

# Phase 05 — Next Token Prediction Training

> Adapted from Phase 5 of the ChatGPT conversation "How to write a Transformer". Experiment: [`exp05_training.py`](../../experiments/phase5_training/exp05_training.py), output: [`exp05_training.log`](../../result_logs/exp05_training.log).

So far we only built the GPT model; now it has to learn to predict. This phase answers: **how does GPT learn to predict the next token from a piece of text?**
Path: training data → input/target shift → logits → CrossEntropyLoss → backpropagation → optimizer update.

## 1. From GPT forward to training

```text
Input IDs ────────> GPT Model ────────> Logits [B, T, V]
                                           │
Targets ───────────────────────────> CrossEntropyLoss
                                           │
                                         Loss
                                           │
                                       backward()
                                           │
                                       Optimizer
                                           │
                                   Update Parameters
```

GPT's training objective is **next-token prediction** (causal language modeling), i.e. maximise:

$$P(x_1, x_2, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \ldots, x_{t-1})$$

Every position uses the earlier tokens to predict the next one:

```text
Input:   I       love    AI
Target:  love    AI      !
```

Input and target are offset by one token; this is the key to building training data.

## 2. Why input and target are shifted by one

```python
tokens    = [10, 20, 30, 40, 50]
input_ids = [10, 20, 30, 40]
targets   = [20, 30, 40, 50]
```

| Input token | Target to predict |
|---:|---:|
| 10 | 20 |
| 20 | 30 |
| 30 | 40 |
| 40 | 50 |

At position $t$ GPT sees the current and earlier tokens and predicts the token at $t+1$:

$$\mathrm{Input} = [x_1, \ldots, x_T],\qquad \mathrm{Target} = [x_2, \ldots, x_{T+1}]$$

Both have the same length; the target is shifted left by one. Real training usually cuts random windows of length `T+1` from a long token stream and splits them into input and target:

```python
def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y
```

With `batch_size = 2` and `block_size = 4`, `x.shape = y.shape = [2, 4]`. `block_size` is the training sequence length, the `T` from before.

## 3. Aligning logits with targets

B = 2, T = 4, C = 8, V = 100:

```text
input_ids [2, 4] ──MiniGPT──> logits [2, 4, 100]
targets   [2, 4]
```

For every batch and position the logits hold 100 scores and the target is one integer (the ID of the correct token). E.g. `logits[0, 0, :]` holds 100 scores and `targets[0, 0] = 20`; the goal is to make the score for ID 20 as high as possible. That leads to cross-entropy loss.

## 4. How CrossEntropyLoss works

Suppose one position outputs $z = [2.0, 1.0, 0.1]$ and the right answer is token 0. Softmax first:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\qquad p = [0.659, 0.242, 0.099]$$

Only the probability of the correct token matters, $p_{correct} = 0.659$:

$$L = -\log(p_{correct}) = -\log(0.659) \approx 0.417$$

The higher the probability of the correct token, the smaller the loss; the lower, the larger.

**PyTorch's `CrossEntropyLoss` already combines LogSoftmax and negative log-likelihood; do not apply softmax yourself first.**

`CrossEntropyLoss` expects the class dimension second, but the logits are `[B, T, V]`, so flatten first:

```python
loss_fn = nn.CrossEntropyLoss()
B, T, V = logits.shape
loss = loss_fn(logits.view(B * T, V), targets.view(B * T))
```

| | Before | After |
|---|---|---|
| Logits | `[2, 4, 100]` | `[8, 100]` |
| Targets | `[2, 4]` | `[8]` |
| Loss | | scalar |

Flattening treats every token position as an independent classification task; the loss is the average over all batches and positions:

$$L = -\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T} \log P(y_{b,t} \mid x_{b,1:t})$$

## 5. Backpropagation: how the loss updates parameters

```python
loss.backward()
```

The chain rule gives every parameter's gradient $\frac{\partial L}{\partial \theta}$, flowing backwards:

```text
Loss → LM Head → Final LayerNorm → Transformer Block 2 → Transformer Block 1 → Embedding
```

The optimizer uses the gradients to update the parameters. Plain SGD:

$$\theta_{new} = \theta_{old} - \eta \frac{\partial L}{\partial \theta}$$

θ is a parameter, η the learning rate. This phase uses AdamW, which adapts the step size from running first- and second-moment estimates of the gradient and applies decoupled weight decay.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

Each training step:

```python
optimizer.zero_grad()
logits = model(input_ids)
loss = loss_fn(...)
loss.backward()
optimizer.step()
```

**Why `optimizer.zero_grad()` every step?** PyTorch accumulates gradients instead of overwriting them; without clearing, this step's gradients are added to the previous ones.

## 6. GPU/XPU view: what training adds over inference

| Operation | Forward | Backward |
|---|---|---|
| Embedding | lookup | embedding gradient accumulation |
| Linear / GEMM | matrix multiply | two GEMMs: input gradient + weight gradient |
| Attention | QKᵀ, softmax, PV | the corresponding backward ops |
| LayerNorm | reduction | reduction + elementwise |
| GELU | elementwise | elementwise |
| CrossEntropy | compute loss | logits gradient |

Inference is mostly forward; training is forward → loss → backward → update, and forward intermediates must be stored (or recomputed) for the backward pass, one reason training uses more memory than inference.

On Intel XPU: Linear / GEMM forward and backward can both use the matrix engines (e.g. DPAS); LayerNorm and softmax contain reductions; embedding backward must sum the gradients of all tokens that share a row; autograd schedules the backward ops. For now, get the training pipeline working without optimising kernels.

## 7. The full training loop

No real corpus yet; use a cyclic token sequence:

```python
pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200, dtype=torch.long)   # 10 → 20 → 30 → 40 → 50 → 10 → ...
```

### Step A: get a batch

```python
x, y = get_batch(data, 2, 4)
# e.g. x = [[10, 20, 30, 40], [20, 30, 40, 50]]
#      y = [[20, 30, 40, 50], [30, 40, 50, 10]]
```

### Step B: model and optimizer (reusing Phase 4's `MiniGPT`)

```python
device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
model = MiniGPT(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

### Step C: train

```python
batch_size, block_size, num_steps = 8, 4, 300
model.train()
for step in range(num_steps):
    input_ids, targets = get_batch(data, batch_size, block_size, device)   # see section 9
    optimizer.zero_grad()
    logits = model(input_ids)
    B, T, V = logits.shape
    loss = loss_fn(logits.reshape(B * T, V), targets.reshape(B * T))
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"Step {step}: Loss = {loss.item():.4f}")
```

The lesson shows an illustrative trend (4.8 → 2.1 → 1.2 → 0.7 → 0.4 → 0.3); exact values depend on the random initialisation and batches. **What matters is that the loss goes down overall.**

Measured curves (left: the lesson's setting, 300 steps, 5 random seeds; right: the same setting trained to 2000 steps, log scale):

![exp05 training loss](../figures/exp05_training_loss.png)

This is only a toy dataset; the model learns a periodic pattern, not natural language.

## 8. Checking the trained model

```python
model.eval()
with torch.no_grad():
    logits = model(torch.tensor([[10, 20, 30, 40]], device=device))
    predicted_token = torch.argmax(logits[:, -1, :], dim=-1)
print(predicted_token)    # ideally tensor([50])
```

Given 10 → 20 → 30 → 40, the training data says the next token is 50. `argmax` simply takes the highest score; temperature, top-k and top-p come later.

## 9. A note for XPU

To run the same code safely on CPU and XPU, keep the raw `data` on the CPU and move only each batch to the device; do not run `data = data.to(device)`.

```python
def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
```

## 10. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | Why is the target shifted one token left of the input? | B: the model uses the current and earlier tokens to predict the next one | the output at position t corresponds to the token at t+1 |
| 2 | Why reshape `[B,T,V]` to `[B*T,V]` before CrossEntropyLoss? | A: CrossEntropyLoss treats each row as one classification sample and needs the class dimension second | `[B*T, V]` or `[B, V, T]` both work; `[B, T, V]` raises an error |
| 3 | Why call `optimizer.zero_grad()` every step? | B: clear the gradients accumulated last time so they do not add up | `.grad` accumulates by default |

Completion checklist:
- [x] training loop runs
- [x] loss goes down overall
- [x] input `[10,20,30,40]` predicts `50`
- [x] understand the input/target shift, CrossEntropyLoss and backpropagation

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp05 turns every section into an `assert`; all pass:

| Section | Measured |
|---|---|
| §1 | on a random joint distribution over 3 tokens, $P(x_1)P(x_2 \mid x_1)P(x_3 \mid x_1, x_2)$ equals the joint probability exactly (0.021082) |
| §2 | `[10,20,30,40] → [20,30,40,50]`; `get_batch` returns `[2,4]` and `y` is exactly `x` shifted left by one; every (x, y) pair follows 10→20→30→40→50→10 |
| §3 | `[2,4] → logits [2,4,100]`, targets `[2,4]` |
| §4 | `softmax([2,1,0.1]) = [0.6590, 0.2424, 0.0986]`, $-\log 0.659 = 0.417$; `CrossEntropyLoss`, hand-written $-\mathrm{mean}(\log\mathrm{softmax}[target])$ and LogSoftmax + NLLLoss agree; `[B,V,T]` without flattening gives the same value, passing `[B,T,V]` raises an error; untrained loss 4.639 ≈ ln 100 = 4.605; applying softmax before CE gives 0.802 (softmax twice, wrong) |
| §5 | after `backward()` all 37/37 parameter tensors have gradients; only position rows 0–3 get gradient (T = 4); one SGD step matches the formula; the first AdamW step matches a hand computation (including decoupled weight decay); two backward passes without clearing exactly double the gradient |
| §6 | embedding input `[1,2,1,1]`: row 1 gets gradient 3 (accumulated three times), row 2 gets 1, unused rows get 0 |
| §7 | the lesson's loop (300 steps, AdamW lr 1e-3): loss 4.70 → 3.58 → 2.47 → 1.59 → 1.05 → 0.72 → 0.51, see the figure in section 7 (`docs/figures/exp05_training_loss.png`, generated by exp05) |
| §8 | `[10,20,30,40] → 50` with P(50) = 0.664; per-position argmax `[20,30,40,50]`; all 5 rotations of the cycle predicted correctly; 5 random seeds 5/5 correct, final loss 0.38–0.56; 2000 steps bring the loss to 0.005 |
| §9 | `data` stays on the CPU, batches go to the target device |
| §10 | all three questions verified in code |

Notes:
- The lesson's trend (0.3 at step 300) is a bit lower than measured (0.51); convergence speed differs, and more steps keep driving the loss towards 0 (the toy data is fully deterministic).
- In `get_batch`, `torch.randint(len(data) - block_size - 1, ...)` has an exclusive upper bound, so the last valid start (995) is never sampled (the measured maximum is 994). Harmless for training, it just skips one window; `len(data) - block_size` covers every window.

## Next: Phase 06 — Autoregressive Inference

Token-by-token generation with GPT:

```text
Prompt [10, 20, 30] → GPT → predict 40 → append → [10, 20, 30, 40] → GPT → predict 50 → ...
```

This is also the basis for understanding prefill, decode, KV cache and sampling.
