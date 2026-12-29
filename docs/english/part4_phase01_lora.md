**English** | [中文](../chinese/part4_phase01_lora.md)

# Part 4 / Phase 01 — LoRA: Low-Rank Adaptation

> Experiment: [`part4_exp01_lora.py`](../../experiments/part4_phase1_lora/part4_exp01_lora.py), output: [`part4_exp01_lora.log`](../../result_logs/part4_exp01_lora.log).
> Shared code: [`minigpt/lora.py`](../../minigpt/lora.py) (the lesson's `LoRALinear` plus `apply_lora`, `merge_lora`, adapter save / load). Starts from the Part 2 base model and uses the SFT data of [Part 3](part3_phase02_sft_training_loop.md).

Part 3 (SFT) is complete. Part 4 moves to advanced LLM training techniques, starting from MiniGPT: their purpose, the math, a PyTorch implementation and how they run on a GPU / XPU.

| Phase | Topic | |
|---|---|---|
| 1 | **LoRA (Low-Rank Adaptation)**: learn the parameter update through low-rank matrices instead of updating every weight | parameter-efficient fine-tuning |
| 2 | **MoE (Mixture of Experts)**: split one big FFN into experts, and let a router pick a few per token | sparse computation |
| 3 | **Knowledge Distillation**: a student model learns from a teacher model, not only from ground-truth labels | model compression |
| 4 | **Advanced training integration**: connect LoRA, MoE and distillation to the MiniGPT pretraining / SFT pipeline | |

| Technique | Main question |
|---|---|
| LoRA | how to fine-tune a large model cheaply? |
| MoE | how to grow model capacity while keeping the compute per token under control? |
| Distillation | how to transfer a large model's knowledge into a small one? |

They combine: an MoE model can be fine-tuned with LoRA, then distilled into a smaller student.

## 1. Why LoRA?

A linear layer of the pretrained model computes $Y = XW$. With $d_{\text{in}} = d_{\text{out}} = 4096$, $W \in \mathbb{R}^{4096\times4096}$ has $4096 \times 4096 = 16{,}777{,}216$ parameters (about 16.8 M). Full fine-tuning updates the whole matrix,

$$W_{\text{new}} = W_{\text{pretrained}} + \Delta W,\qquad \Delta W \in \mathbb{R}^{4096\times4096},$$

so gradients and AdamW states must be computed and stored for all of them. **LoRA's idea: fine-tuning may only need a low-rank weight update, not a full-matrix update.**

## 2. The math: low-rank decomposition

LoRA does not train $\Delta W$ directly; it factors it into two small matrices:

$$\boxed{\Delta W = BA},\qquad A \in \mathbb{R}^{r\times4096},\quad B \in \mathbb{R}^{4096\times r}$$

$r$ is the **LoRA rank**. With $r = 8$: $A: [8, 4096]$, $B: [4096, 8]$, and $BA: [4096, 4096]$. The update still has shape `[4096, 4096]`, but only A and B are trained.

| | Shape | Trainable parameters |
|---|---|---:|
| Full fine-tuning, $\Delta W$ | 4096 × 4096 | 16,777,216 |
| LoRA, A | 8 × 4096 | 32,768 |
| LoRA, B | 4096 × 8 | 32,768 |

$$N_{\text{Full}} = 4096^2 = 16{,}777{,}216,\qquad N_{\text{LoRA}} = 2 \times 4096 \times 8 = 65{,}536,\qquad \frac{N_{\text{Full}}}{N_{\text{LoRA}}} = 256$$

**In this example LoRA trains 256 times fewer parameters.** This compares one linear layer; it does not mean training memory or compute fall 256-fold, because the base model's forward pass, activations and part of the backward pass remain.

## 3. How LoRA changes the forward pass

```python
self.q_proj = nn.Linear(d_model, d_model, bias=False)
```

PyTorch stores $W: [d_{\text{out}}, d_{\text{in}}]$ and computes $Y = XW^T$. LoRA adds a low-rank branch beside the original layer:

$$\boxed{Y = XW^T + \frac{\alpha}{r} X A^T B^T}$$

- $W$: the pretrained weight, frozen.
- $A, B$: the trainable LoRA parameters.
- $r$: the rank; $\alpha$: the LoRA scaling factor.

$\alpha / r$ exists because the rank changes the numeric scale of the update; the factor controls how much the branch affects the output. Variants use other scalings, e.g. rank-stabilised LoRA (rsLoRA); this phase uses standard LoRA.

Shapes with `B = 2, T = 128, d_model = 256, r = 8`: $X: [2, 128, 256]$, $W: [256, 256]$, $A: [8, 256]$, $B_{\text{lora}}: [256, 8]$.

```text
input X [2, 128, 256]
├── base path:  X @ W.T                     -> [2, 128, 256]
└── LoRA path:  X @ A.T -> [2, 128, 8] -> @ B.T -> [2, 128, 256]
add the two paths                           -> [2, 128, 256]
```

The key point: the LoRA branch's middle dimension is only 8. It compresses the 256-dim feature to 8 dims and maps it back to 256; that is the low-rank adaptation.

## 4. Why can two small matrices work?

$$\mathrm{rank}(BA) \le \min(\mathrm{rank}(B), \mathrm{rank}(A)) \le r$$

So with $r = 8$, $\mathrm{rank}(\Delta W) \le 8$: LoRA can only learn an update of rank at most 8, not an arbitrary 256 × 256 update. It still works because many fine-tuning tasks do not need to relearn all pretrained parameters; pretraining already learned general features and fine-tuning may only need to adjust part of the representation, which LoRA expresses in a low-dimensional space.

- **Fact**: LoRA restricts the update to a low-rank factorisation.
- **Empirical observation**: for many models and tasks a fairly low rank already fine-tunes well.
- **Not a mathematical guarantee**: a lower rank is not always better; task, model and target modules have to be tested.

## 5. Initialisation: why B usually starts at zero

Standard LoRA uses A: random (e.g. Kaiming uniform), B: zero. So at the start $\Delta W = BA = 0$ and $Y = XW^T$: right after LoRA is inserted the model's output equals the pretrained model's. Once training starts B receives gradient first, then both A and B learn. If both A and B started at zero, both gradients would be zero and learning could not start.

## 6. From the algorithm to PyTorch

We write our own LoRA linear layer instead of using Hugging Face PEFT, to see the low-level implementation.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=16):
        super().__init__()
        self.base = base_layer
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.rank = rank
        self.scaling = alpha / rank
        # Freeze original pretrained weight
        for p in self.base.parameters():
            p.requires_grad = False
        # Low-rank matrices
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_output = self.base(x)                       # original linear path
        lora_hidden = F.linear(x, self.lora_A)           # LoRA path
        lora_output = F.linear(lora_hidden, self.lora_B)
        return base_output + (self.scaling * lora_output)
```

1. **Freeze the base model**: `p.requires_grad = False`. The original weight is not updated, but the base forward still runs.
2. **Two small matrices**: with `in_features = 256, out_features = 256, rank = 8`, A is `[8, 256]` and B `[256, 8]`.
3. **The LoRA branch**: `lora_hidden = F.linear(x, self.lora_A)`, `lora_output = F.linear(lora_hidden, self.lora_B)`; shapes `x [2, 128, 256]`, `lora_hidden [2, 128, 8]`, `lora_output [2, 128, 256]`.
4. **Add the branches**: `return base_output + scaling * lora_output`. That is the complete LoRA forward.

## 7. LoRA in the MiniGPT Transformer

```text
TransformerBlock
├── SelfAttention
│   ├── q_proj
│   ├── k_proj
│   ├── v_proj
│   └── o_proj            (out_proj in this repo)
└── FeedForward
    ├── gate_proj / up_proj
    └── down_proj
```

LoRA can go into some or all of these linear layers:

```python
self.q_proj = nn.Linear(256, 256)                       # original
self.q_proj = LoRALinear(self.q_proj, rank=8, alpha=16)  # replaced with LoRA
```

| Target module | Adjusts |
|---|---|
| `q_proj` | the query representation |
| `k_proj` | the key representation |
| `v_proj` | the value representation |
| `o_proj` | the attention output |
| FFN projections | the feature transformation |

A common starting point is `q_proj` + `v_proj`, but not every model should use only these two.

LoRA training pipeline for instruction fine-tuning after MiniGPT pretraining:

```text
Pretrained MiniGPT → load pretrained weights → freeze the base model → insert LoRA into linear layers
→ train LoRA A and B → save the LoRA adapter → load base model + adapter → instruction following
```

The optimizer only receives the LoRA parameters:

```python
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
```

`5e-4` is a teaching starting point, not the best value for every LoRA task.

## 8. GPU / XPU execution: why LoRA lowers training cost

With `X [B, T, 256]`, `W [256, 256]`, `A [8, 256]`, `B_lora [256, 8]`: the base path $XW^T$ scales with $B \times T \times 256 \times 256$; the LoRA path $(XA^T)B^T$ is two products scaling with $B \times T \times 256 \times 8$ and $B \times T \times 8 \times 256$, far smaller than the full projection. On an Intel Xe GPU / XPU, kernel launches, tile utilisation and memory traffic also matter:

- **DPAS**: the base model's large GEMMs can use DPAS; whether the small-rank LoRA GEMMs run efficiently depends on the kernel's tile shape and the supported data types.
- **GRF**: holds matrix tiles, accumulators and intermediates.
- **SLM**: data reused within a workgroup can be shared in SLM, but a small LoRA GEMM may not be worth it.
- **Subgroup**: matrix compute and reductions.
- **Memory bandwidth**: the frozen base weights are still read; LoRA does not remove the base weight reads.

LoRA's main benefit is fewer trainable parameters, less gradient storage and less optimizer state, not making the model's forward computation disappear.

## 9. LoRA inference: merge the adapter into the base model

Training uses $W_{\text{effective}} = W + \frac{\alpha}{r}BA$. For inference compute once

$$\boxed{W' = W + \frac{\alpha}{r}BA}$$

and use $Y = XW'^T$; the LoRA branch no longer runs. This is **merging LoRA weights**: no extra LoRA GEMMs, no extra kernel launches, and the original linear-layer structure at inference. To serve several different adapters at once, do not merge them permanently into one base weight; multi-adapter serving usually keeps the adapters separate.

## 10. Exercises

Use MiniGPT's `d_model = 256`.

- **Exercise A — parameter calculator.** A 256 × 256 layer: full fine-tuning trains 65,536 parameters; LoRA trains $2 \times 256 \times r$, so a larger rank trains more parameters (reduction $65{,}536 / (512 r)$).
- **Exercise B — which layers get LoRA?** (a) only `q_proj` and `v_proj`; (b) every attention and FFN linear; (c) only the embedding. Reference: `q_proj + v_proj` is a reasonable first experiment with fewer modules to train; covering all linear layers may adapt more, at the cost of more adapter parameters and compute. Try both and compare validation loss and instruction-following quality.

Core knowledge of this phase: why two low-rank matrices A and B; why $\Delta W = BA$; why the base is frozen and A / B are trainable; the LoRA forward shapes; why B starts at zero; how LoRA reduces gradient and optimizer-state memory; how LoRA merges back into the base model.

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Setup: exactly the Part 3 Phase 02 SFT run (same 17,823 training conversations, sample order, 1500 steps × batch 8 × 512, warm-up 5% + cosine to 0.1, clip 1.0, bf16 autocast, AdamW wd 0.01), starting from the base model, with $\alpha = 16$. The full fine-tuning reference is `outputs/minigpt_sft.pth` (lr 3e-4) from that phase. "Pretrain val" is the loss on 500 held-out pretraining documents (forgetting).

| Run | Trainable | SFT val | Pretrain val | s / step |
|---|---:|---:|---:|---:|
| base model, no SFT | — | 5.078 | 3.822 | — |
| full fine-tuning, lr 3e-4 | 5,441,792 | **1.975** | 4.803 | 0.25 |
| LoRA q, v, r 8, lr 5e-4 (lesson) | 26,624 | 4.157 | 4.122 | 0.18 |
| LoRA all 7 linears, r 8, lr 5e-4 | 176,128 | 3.311 | 4.405 | 0.29 |
| LoRA q, v, r 8, lr 2e-3 | 26,624 | 4.000 | 4.257 | 0.22 |
| LoRA all, r 8, lr 2e-3 | 176,128 | 3.135 | 4.608 | 0.32 |
| LoRA all, r 32, lr 2e-3 | 704,512 | 2.804 | 4.640 | 0.27 |
| LoRA all, r 8, lr 2e-3 **+ trainable embedding** | 1,814,528 | 2.054 | 5.373 | 0.28 |

![part4 exp01 lora](../figures/part4_exp01_lora.png)

| Section | Measured |
|---|---|
| §1 | 4096²: 16,777,216 vs 65,536 (256×); MiniGPT 256²: 65,536 vs 4,096 at r 8 (16×); exercise A: r 1 / 4 / 8 / 16 / 32 / 64 → 512 / 2,048 / 4,096 / 8,192 / 16,384 / 32,768. Whole model: q, v r 8 = 0.49% of 5.44 M, all linears r 8 = 3.24%, r 32 = 12.95% |
| §2–3 | `[2, 128, 256] → [2, 128, 8] → [2, 128, 256]`; with a random B, $\Delta W$ is 256 × 256 but rank 8; forward equals $XW^T + \frac{\alpha}{r}XA^TB^T$ exactly |
| §5 | B = 0: LoRA logits == base logits (diff 0); first backward: grad A = 0, grad B ≠ 0 (B learns first); A = B = 0: still exactly 0 after 5 AdamW steps |
| §6 pitfall | wrapping `q_proj` / `v_proj` with the lesson's `LoRALinear` only freezes those two layers: the filter `requires_grad` then hands **5,140,736** parameters to AdamW (embedding / LM head, the other linears, RMSNorm), not 26,624. Freeze the whole model first (`apply_lora(freeze_base=True)`) |
| §4 | SVD of the full fine-tuning update $W_{\text{sft}} - W_{\text{base}}$: the top 8 singular values hold 27.4% of the update energy on average over the 28 matrices (attention q / k / v 32–62%, FFN 10–16%), against 7–24% for a random matrix of the same shape; `blocks.0 q_proj` needs rank 32 for 73% and 128 for 98% |
| memory | fp32 weights + gradients + AdamW: full 83.0 MiB; LoRA q, v r 8 21.1; all r 8 22.8; all r 32 28.8; + embedding 41.5 MiB. Step time is **not** lower on this CPU (0.18–0.32 s vs 0.25 s): the frozen forward, the activation gradients and the extra small GEMMs remain |
| §9 merge | merged vs unmerged logits differ by 1.6e-05; the merged `state_dict` loads into a plain `ModernGPT` with `strict=True`; base + saved adapter reproduces it; forward [8, 512] 203 ms unmerged vs 203 ms merged on CPU |
| adapter | r 32 adapter (56 tensors) 2,768 KiB vs 20.8 MiB for the model; r 8 adapter 704 KiB; one base can swap adapters: q, v adapter → zeroed (== base) → q, v again (bit-identical) |
| §8 compute | one 256 × 256 projection on [8, 512]: LoRA branch 6.2% of the base FLOPs at r 8, 25% at r 32; but on CPU `LoRALinear` r 8 takes 364 µs vs 160 µs for `nn.Linear` (two extra small kernels) |
| chat | 50 held-out first turns ending with `<\|im_end\|>`: full fine-tuning 46, LoRA all r 32 40, LoRA + embedding 44 |

Loss by label class on 320 validation conversations (the empty think block is the first 6 label tokens of every reply):

| Model | think block | reply text | `<\|im_end\|>` |
|---|---:|---:|---:|
| base model | 7.061 | 5.012 | 5.335 |
| full fine-tuning lr 3e-4 | 0.119 | 2.032 | 0.390 |
| LoRA all r 8 lr 2e-3 | 0.449 | 3.204 | 0.533 |
| LoRA all r 32 lr 2e-3 | 0.430 | 2.870 | 0.476 |
| LoRA all r 8 lr 2e-3 + embedding | 0.119 | 2.116 | 0.496 |

Findings:
- **At this scale LoRA does not reach full fine-tuning.** The lesson's setting (q, v, r 8, lr 5e-4) gets 4.157 against 1.975; more target modules (3.311), a larger lr (3.135) and a larger rank (2.804) each help, but none reaches it. A 5 M-parameter base model has little general skill to "steer"; SFT here must change a lot, and only 27% of the actual update's energy lies in rank 8, so a rank-8 adapter cannot express most of it.
- **The missing piece is the embedding / LM head.** Most of the gap is in the reply text (3.20 vs 2.03), not the template tokens. MiniGPT ties the LM head to the embedding, which LoRA on the 7 linear layers leaves frozen; making just the embedding trainable (still LoRA everywhere else) closes most of the gap (2.054 vs 1.975). Real recipes do the same for new chat tokens (train `embed_tokens` / `lm_head` as "modules to save").
- **LoRA forgets less, but not "nothing".** Pure LoRA ends at 4.12–4.64 pretraining loss vs 4.80 for full fine-tuning; the trade-off follows SFT fit: the runs that fit SFT better forget more. Training the tied embedding forgets the most of all (5.37), because every output logit depends on it.
- **The rank of the real update matters more than the method.** The full fine-tuning update is far more concentrated than random (27% vs 7–24% energy in rank 8), so the low-rank hypothesis is partly true here; attention matrices are lower-rank than the FFN.
- **LoRA saves memory, not time, on CPU.** Trainable state drops from 83 to 21–29 MiB, but step time does not improve: the forward and backward through the frozen model are still needed. After merging, inference is exactly the base model's cost.
- **Freeze the whole model.** The lesson's `LoRALinear` only freezes the layer it wraps; with the lesson's optimizer filter, inserting it into q / v leaves 5.1 M parameters trainable.
- Adapters are saved as `outputs/part4_exp01_*.pth` (git-ignored); `outputs/minigpt_lora_adapter.pth` is the best pure-LoRA run (all linears, r 32).

## Next: [Part 4 / Phase 02 — MoE (Mixture of Experts)](part4_phase02_moe.md)

Starting from MiniMind's `MOEFeedForward`: the router, top-k expert selection, expert computation, load balancing, and how MoE runs on a GPU / XPU; why MoE can have a large parameter count while each token activates only a few experts.
