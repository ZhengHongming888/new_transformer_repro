**English** | [中文](../chinese/part5_phase02_lora.md)

# Part 5 / Phase 02 — MiniGPT + LoRA

> Experiment: [`part5_exp02_lora.py`](../../experiments/part5_phase2_lora/part5_exp02_lora.py), output: [`part5_exp02_lora.log`](../../result_logs/part5_exp02_lora.log).
> Starts from the Part 2 base model and trains with [`minigpt/sft_runner.py`](../../minigpt/sft_runner.py) (the Part 3 SFT setup). Writes `outputs/part5_lora_adapter.pth` and the merged `outputs/part5_lora_merged.pth` for [Phase 05](part5_phase05_evaluation.md). [Part 4 / Phase 01](part4_phase01_lora.md) covered the theory; here LoRA goes into the MiniGPT built from scratch and becomes a trainable LoRA fine-tuning model.

## 1. What LoRA changes

Attention computes $Q = XW_Q$, $K = XW_K$, $V = XW_V$; with $X: [B, T, 256]$ and $W_Q: [256, 256]$, $Q: [B, T, 256]$. Full fine-tuning updates all of $W_Q$. LoRA freezes it and adds two small matrices:

$$W'_Q = W_Q + \Delta W_Q,\qquad \Delta W_Q = \frac{\alpha}{r}BA,\qquad A: [r, 256],\ B: [256, r]$$

```text
original:     X [B, T, 256] → frozen W_Q [256, 256] → Q [B, T, 256]
LoRA branch:  X [B, T, 256] → A [8, 256] → B [256, 8] → ΔQ [B, T, 256]
add:          Q + ΔQ
```

LoRA does not change the Transformer's input or output shapes, only the computation path of the linear projection.

## 2. Parameter count

The Q projection has $256 \times 256 = 65{,}536$ parameters; LoRA r 8 adds $8 \times 256 + 256 \times 8 = 4{,}096$, about 6.25%. With LoRA on all of Q, K, V, O: $4 \times 4096 = 16{,}384$ per layer. The real memory saving also depends on optimizer states, gradients and activations.

## 3. LoRALinear from scratch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank=8, alpha=16, dropout=0.0, bias=False):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)   # original linear layer
        self.base.requires_grad_(False)                               # freeze original weights
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)   # LoRA A and B
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        base_output = self.base(x)                                    # original projection
        lora_output = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)   # LoRA branch
        return base_output + self.scaling * lora_output
```

$$Y_{\text{base}} = XW^T,\qquad Y_{\text{lora}} = (XA^T)B^T,\qquad Y = XW^T + \frac{\alpha}{r}(XA^T)B^T$$

Multiplying by A first, then B, never builds the full $\Delta W$. For $X: [8, 512, 256]$, $A: [8, 256]$, $B: [256, 8]$: $XA^T: [8, 512, 8]$, then $(XA^T)B^T: [8, 512, 256]$; the branch's intermediate tensor has 8 features, not 256.

**Why B starts at zero**: $B = 0$ gives $\Delta W = BA = 0$ and $W' = W$, so right after inserting LoRA the model behaves exactly like the base model. Training then updates B and the branch learns the new task. At the start A's gradient is zero because B is zero, while B gets a non-zero gradient; that is expected.

## 4. LoRA in MiniGPT's attention

```python
self.q_proj = nn.Linear(d_model, d_model)          # before
self.k_proj = nn.Linear(d_model, d_model)
self.v_proj = nn.Linear(d_model, d_model)
self.o_proj = nn.Linear(d_model, d_model)

self.q_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)   # after: LoRA on Q / K / V / O
self.k_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)
self.v_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)
self.o_proj = LoRALinear(d_model, d_model, rank=8, alpha=16)
```

If the model is already trained, the pretrained weights must be loaded into `base.weight` (and `base.bias`) before or after inserting LoRA, with the original linear weights mapped correctly; they must not be lost.

## 5. Freeze the base model, train only LoRA

```python
for name, param in model.named_parameters():
    if "lora_A" in name or "lora_B" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4)
```

The filter keeps AdamW from creating and maintaining optimizer states for the frozen base parameters.

## 6. GPU / Intel XPU: is LoRA faster?

LoRA reduces trainable parameters, gradient memory, optimizer states and weight-gradient computation, but **not necessarily the forward FLOPs**. The Q projection's GEMM $[BT, 256] \times [256, 256]$ gains two more, $[BT, 256] \times [256, 8]$ and $[BT, 8] \times [8, 256]$, so an unmerged LoRA forward computes more. On Intel Xe the base GEMM can use DPAS, but the two small LoRA GEMMs may not reach its hardware utilisation; GRF holds the intermediate tensor and accumulators; small GEMMs can be dominated by kernel-launch overhead; fusion can avoid global-memory traffic for the intermediate. For inference LoRA can be merged, $W_{\text{merged}} = W + \frac{\alpha}{r}BA$, and the model runs plain linear GEMMs again; serving several adapters at once cannot simply merge them all into one weight.

## 7. Exercise

```python
layer = LoRALinear(in_features=256, out_features=256, rank=8, alpha=16)
x = torch.randn(8, 512, 256)
y = layer(x)
print("Input:", x.shape)
print("Output:", y.shape)
trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
total = sum(p.numel() for p in layer.parameters())
print("Trainable:", trainable)
print("Total:", total)
```

| # | Question | Answer |
|---|---|---|
| 1 | With `rank=8`, the shape of `[8, 512, 256]` after LoRA A? | `[8, 512, 8]`: A compresses the last dimension from 256 to the rank |
| 2 | Why is B usually initialised to 0? | so the initial weight update $BA$ is 0 and the base model is unchanged |
| 3 | Does LoRA always reduce inference FLOPs? | no: unmerged it adds two GEMMs; merged it is a plain linear layer again |

## 8. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Setup: from the Part 2 base model, `sft_runner.train_sft`: the 17,823 SFT conversations in the Part 3 order, 1500 steps × batch 8 × 512, AdamW wd 0.01, warm-up 5% + cosine to 0.1, clip 1.0, bf16, α = 16. LoRA is inserted with the lesson's `LoRALinear` (W copied into `base.weight`) and frozen with the lesson's name filter.

| Run | Trainable | SFT val | Pretrain val | Time |
|---|---:|---:|---:|---:|
| base model, no SFT | — | 5.078 | 3.822 | — |
| full fine-tuning lr 3e-4 (Part 3) | 5,441,792 | **1.975** | 4.803 | 12 min |
| LoRA q, k, v, o, r 8, lr 5e-4, lesson A init (the lesson's setting) | 53,248 | 3.882 | 4.217 | 8.2 min |
| LoRA q, k, v, o, r 8, lr 2e-3, lesson A init | 53,248 | 3.682 | 4.330 | 8.7 min |
| LoRA q, k, v, o, r 8, lr 2e-3, Kaiming A init | 53,248 | 3.688 | 4.339 | 7.3 min |
| LoRA all 7 linears, r 16, lr 2e-3, Kaiming A | 352,256 | **2.949** | 4.636 | 8.9 min |

| Section | Measured |
|---|---|
| §1 | `X [8, 512, 256] → X Aᵀ [8, 512, 8] → ΔQ [8, 512, 256]`; Q + ΔQ has the same shape as Q |
| §2 | 65,536 vs 4,096 (6.25%) per 256 × 256 projection; with this repo's GQA `k_proj` / `v_proj` are 256 → 64, so q, k, v, o add 4,096 + 2,560 + 2,560 + 4,096 = **13,312** per layer (not 16,384), 53,248 for the model |
| §3 / §7 | the lesson's exercise prints `Input (8, 512, 256)`, `Output (8, 512, 256)`, `Trainable 4096`, `Total 69632`; with B = 0 the output equals the base output exactly; first backward: grad A = 0, grad B ≠ 0. The lesson's A init (0.01·N(0, 1), std 0.010) is 3.6× smaller than Kaiming uniform (std 0.036, Part 4 / PEFT) |
| §4 | `self.q_proj = LoRALinear(d_model, d_model)` as written creates a **new random base**: pretraining val loss 7.919 instead of 3.739; copying W into `base.weight` keeps 3.739 exactly. 16 `LoRALinear` (q, k, v, o × 4 layers); k_proj base `[64, 256]`, A `[8, 256]`, B `[64, 8]` |
| §5 | after the name filter: total 5,495,040, trainable 53,248, frozen 5,441,792; AdamW after one step holds 32 tensors, 106,496 values (= 2 × trainable); no frozen parameter gets a `.grad` |
| §6 | unmerged forward [8, 512]: 53.59 vs 53.15 GFLOP (+0.82%); training step 0.28 s vs 0.34 s for full fine-tuning (timed while other runs shared the machine; clean latencies are in Phase 05) |
| §8 merge | merged vs unmerged logits 1.5e-05; merged SFT val 2.949; saved `outputs/part5_lora_merged.pth` (a plain ModernGPT) and the adapter (1,376 KiB) |
| §8 adapters | one frozen base, two q, k, v, o adapters swapped in: SFT val 3.670 and 3.674; merging both into one weight $W + \Delta W_1 + \Delta W_2$: **6.209**, worse than the base model |

Findings:
- **The lesson's setting works but is weak at this scale.** q, k, v, o r 8 at lr 5e-4 reaches 3.882 (better than Part 4's q, v r 8: 4.157). A 4× larger lr helps (3.682); covering the FFN too with r 16 helps most (2.949), still 1.0 above full fine-tuning, the same gap Part 4 traced to the frozen embedding / LM head.
- **The A initialisation hardly matters here.** 0.01·N(0, 1) and Kaiming give 3.682 vs 3.688: Adam's per-parameter normalisation removes most of the 3.6× scale difference after the first steps.
- **The lesson's insertion code drops the pretrained weights.** Replacing `nn.Linear` by a freshly constructed `LoRALinear` silently fine-tunes adapters on top of a random base; copy W into `base.weight` (or wrap the existing layer, as `minigpt.lora` does).
- **Adapters cannot simply be stacked by merging.** Two adapters trained separately on the same base each work when swapped in, but their sum overshoots badly (6.209): multi-adapter serving keeps them separate.
- **Trainable state, not compute, is what LoRA saves.** AdamW holds 106,496 values instead of 10.9 M; the forward does 0.8% more FLOPs until the adapter is merged.

## Next: [Part 5 / Phase 03 — MiniGPT + MoE](part5_phase03_moe.md)

The lesson's `MoEFeedForward` inside the Transformer block: router, top-k, token dispatch and combine, the load-balancing loss, and fine-tuning a dense checkpoint converted to MoE.
