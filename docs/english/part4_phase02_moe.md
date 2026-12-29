**English** | [中文](../chinese/part4_phase02_moe.md)

# Part 4 / Phase 02 — MoE: Mixture of Experts

> Experiment: [`part4_exp02_moe.py`](../../experiments/part4_phase2_moe/part4_exp02_moe.py), output: [`part4_exp02_moe.log`](../../result_logs/part4_exp02_moe.log).
> Shared code: [`minigpt/moe.py`](../../minigpt/moe.py) (`MoEFFN` with SwiGLU experts, sorted token dispatch, auxiliary load-balancing loss; `make_moe_gpt` swaps it into ModernGPT). Data: the Part 2 pretraining subset.

This phase links to MiniMind's `MOEFeedForward` and the MoE layers of Qwen, DeepSeek and others. It starts from the dense FFN and builds up the router, top-k selection, expert parallelism and GPU / XPU kernel execution.

## 1. Why MoE?

A Transformer block is self-attention followed by a feed-forward network:

$$\mathrm{FFN}(x) = W_2\,\mathrm{GELU}(W_1 x + b_1) + b_2$$

With `d_model = 256, d_ff = 1024`: $W_1: [1024, 256]$, $W_2: [256, 1024]$. Every token (`"What"`, `"is"`, `"Transformer"`, `"?"`) goes through the same FFN parameters: a **dense model**.

To make the model more expressive we could widen the FFN, e.g. `d_model = 4096, d_ff = 16384`:

$$N = 4096 \times 16384 + 16384 \times 4096 = 134{,}217{,}728$$

about 134 M parameters (without bias) for one layer; with 32 layers $32 \times 134\text{M} \approx 4.3\text{B}$. And every token has to run the whole FFN. Can the model have more FFN parameters while each token uses only part of them? That is the core idea of MoE.

## 2. Architecture: experts + router

MoE replaces one large FFN with several independent FFNs, the **experts**:

```text
Input token → Router / Gate → select top-k experts → Expert 1 | Expert 2 | Expert 3 ... → weighted sum → output
```

With `num_experts = 8, top_k = 2`: 8 experts in total, 2 active per token, each expert with its own FFN parameters, and the router decides which experts each token uses. This is **sparse activation**. Dense: token → one FFN, always active. MoE: token → router → e.g. 2 of 4 experts.

Experts are not hand-assigned "math" or "coding" experts. Their parameters and division of labour are learned; whether clear semantic specialisation emerges has to be analysed separately and cannot be inferred from the expert ID.

## 3. The router

With `d_model = 256, num_experts = 8`, the router is a linear layer $W_{\text{router}} \in \mathbb{R}^{8\times256}$. For a token's hidden state $x \in \mathbb{R}^{256}$:

$$z = xW_{\text{router}}^T \in \mathbb{R}^8,\qquad p_i = \frac{e^{z_i}}{\sum_{j=1}^8 e^{z_j}}$$

| Expert | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| router probability | 0.05 | 0.30 | 0.08 | 0.25 | 0.10 | 0.07 | 0.10 | 0.05 |

With `top_k = 2` the token goes to expert 1 (0.30) and expert 3 (0.25); the others do not run this token. The selected weights are renormalised:

$$\tilde p_i = \frac{p_i}{\sum_{j\in\text{TopK}} p_j},\qquad \tilde p_1 = \frac{0.30}{0.55} \approx 0.545,\qquad \tilde p_3 = \frac{0.25}{0.55} \approx 0.455$$

$$\boxed{y = 0.545\,E_1(x) + 0.455\,E_3(x)}$$

$E_i(x)$ is expert $i$'s FFN output for the token.

## 4. What an expert is

An expert is just an independent feed-forward network:

```python
class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = F.gelu(self.up_proj(x))
        return self.down_proj(x)
```

With `d_model = 256, d_ff = 1024, num_experts = 8, top_k = 2`:

$$N_{\text{expert}} = 256\times1024 + 1024\times256 = 524{,}288,\qquad N_{\text{total}} = 8 \times 524{,}288 = 4{,}194{,}304,\qquad N_{\text{active}} = 2 \times 524{,}288 = 1{,}048{,}576$$

Total expert parameters 4.19 M, active per token 1.05 M: 25% (2 of 8 experts). **The model can hold more expert parameters while each token runs only part of the FFN.** Inference still has to store all expert weights; only the computation per token is partial.

## 5. Tensor shapes for a batch

With `B = 2, T = 4, d_model = 256, num_experts = 8, top_k = 2, d_ff = 1024`: $X: [2, 4, 256]$; `router_logits = self.gate(x)` is $[2, 4, 8]$, the softmax probabilities $[2, 4, 8]$, and

```python
topk_weights, topk_indices = torch.topk(router_probs, k=2, dim=-1)   # [2, 4, 2] each
```

```text
Token 0 -> Expert 1, Expert 3
Token 1 -> Expert 0, Expert 5
Token 2 -> Expert 1, Expert 7
Token 3 -> Expert 2, Expert 3
```

8 tokens (2 × 4), 2 experts each: $N_{\text{assignments}} = 8 \times 2 = 16$. **Routing tokens to experts is a dynamic assignment**: tokens can pick the same expert, so expert 1 may receive 100 tokens while expert 7 receives 3. That leads to load balancing.

## 6. PyTorch: MoEFeedForward

A teaching version of the core structure of MiniMind's `MOEFeedForward`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class MoEFeedForward(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)                       # router
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x):
        B, T, C = x.shape                                    # x: [B, T, d_model]
        logits = self.gate(x)                                # 1. router
        probs = F.softmax(logits, dim=-1)                    # [B, T, num_experts]
        weights, indices = torch.topk(probs, self.top_k, dim=-1)       # 2. top-k
        weights = weights / weights.sum(dim=-1, keepdim=True)          # normalise selected weights
        output = torch.zeros_like(x)                         # 3. expert computation
        for expert_id, expert in enumerate(self.experts):
            token_mask = (indices == expert_id)              # token assignments for this expert
            token_positions = token_mask.any(dim=-1)
            if not token_positions.any():
                continue
            selected_x = x[token_positions]                  # select tokens
            expert_output = expert(selected_x)               # expert forward
            selected_weights = (weights[token_mask])         # routing weights for this expert
            weighted_output = (expert_output * selected_weights.unsqueeze(-1))
            output[token_positions] += weighted_output       # add back at the original positions
        return output
```

The point is the data flow, not performance.

1. **Router**: `logits = self.gate(x)`, `probs = F.softmax(logits, dim=-1)`; shapes `x [2, 4, 256]`, `logits [2, 4, 8]`, `probs [2, 4, 8]`: 8 expert scores per token.
2. **Top-k**: `weights, indices = torch.topk(probs, self.top_k, dim=-1)`; `weights [2, 4, 2]`, `indices [2, 4, 2]`.
3. **Expert execution**: `selected_x = x[token_positions]`, `expert_output = expert(selected_x)`; if expert 1 is chosen by 5 tokens, `selected_x [5, 256]`, `expert_output [5, 256]`. Each expert receives a different number of tokens.
4. **Weighted sum**: `output[token_positions] += weighted_output` multiplies each expert's output by its routing weight and accumulates it at the token's position; `Output: [2, 4, 256]` then goes to the residual connection.

This is a teaching implementation, not a production MoE kernel: the Python loop over experts and boolean indexing cause dynamic shapes, extra allocations and many kernel launches. High-performance MoE usually (1) counts the tokens per expert, (2) groups tokens by expert (token dispatch / permutation), (3) runs the experts with batched or grouped GEMM, and (4) restores the original token order (token combine). That is the main direction of MoE kernel optimisation.

## 7. Load balancing

Ideally every expert gets a similar number of tokens. In practice training can drift to e.g. expert 0: 90%, expert 1: 5%, expert 2: 2%, experts 3–5: 1% each, experts 6–7: 0%. This **expert load imbalance** means a few overloaded experts, many under-used ones, uneven GPU / XPU utilisation, the hottest expert becoming the bottleneck of the layer, and some experts not getting enough training.

**Auxiliary load-balancing loss.** With $T$ tokens in the statistic:

$$f_i = \frac{1}{T}\sum_{t=1}^T \mathbf{1}(\text{Expert}_i \in \mathrm{TopK}(t)),\qquad P_i = \frac{1}{T}\sum_{t=1}^T p_{t,i}$$

$f_i$ is the fraction of tokens that selected expert $i$, $P_i$ its mean router probability. A common Switch-Transformer-style loss, with $E$ the number of experts:

$$\boxed{L_{\text{aux}} = E\sum_{i=1}^E f_i P_i},\qquad L_{\text{total}} = L_{\text{LM}} + \lambda L_{\text{aux}}$$

It discourages the router from concentrating tokens on a few experts. This is one classic design; models also use other balancing losses, a router z-loss, expert capacity, or different routing strategies altogether.

## 8. Expert capacity: why tokens are sometimes dropped

`num_experts = 8, top_k = 2, num_tokens = 1024` gives $1024 \times 2 = 2048$ token-to-expert assignments, $2048 / 8 = 256$ per expert on average. With capacity factor 1.25, $\text{Capacity} = 256 \times 1.25 = 320$ assignments per expert; an expert that receives 400 overflows. Depending on the implementation the overflow is **dropped**, **re-routed** to other experts, or there is no fixed cap at all (**dropless MoE**), which handles every assignment but has to cope with irregular expert workloads and dynamic shapes. MoE is a scheduling problem as well as a routing one.

## 9. GPU / XPU execution

```text
input tokens [B, T, d_model] → router GEMM + top-k (each token picks experts)
→ token dispatch / permutation (group tokens by expert id) → Expert 0 | Expert 1 | ... grouped GEMM
→ token combine (routing weight × expert output) → output [B, T, d_model]
```

### 9.1 Token dispatch

For the example above the tokens are regrouped as: expert 0: token 1; expert 1: tokens 0, 2; expert 2: token 3; expert 3: tokens 0, 3; expert 5: token 1; expert 7: token 2. This needs counting (histogram), prefix sums, scatter / gather, token permutation and index mapping. With expert token counts `[1, 2, 1, 2, 0, 1, 0, 1]` the prefix sum `[0, 1, 3, 4, 6, 6, 7, 7]` gives each expert's start offset in the packed token buffer; the original token index and routing slot are kept to restore the output.

### 9.2 Grouped GEMM

Each expert has its own $W_{1,i}: [d_{ff}, d_{\text{model}}]$, $W_{2,i}: [d_{\text{model}}, d_{ff}]$. With 128, 256 and 64 tokens on experts 0, 1, 2, the GEMMs have different M: `[128, 256] @ [256, 1024]`, `[256, 256] @ [256, 1024]`, `[64, 256] @ [256, 1024]`. One kernel per expert means many launches; a grouped GEMM schedules GEMMs of different shapes together, though irregular M can leave tiles under-used.

### 9.3 Intel Xe mapping

| Hardware | Role in MoE |
|---|---|
| DPAS | the expert FFN matrix products |
| GRF | GEMM tiles, accumulators, intermediates |
| SLM | dispatch / intermediate data shared within a workgroup |
| Subgroup | cooperative matrix compute, reductions |
| Workgroup | an expert tile or a group of expert tasks |
| Global memory | expert weights, token buffers, routing metadata |

**An expert is not necessarily one workgroup**: one expert may need several workgroups for different GEMM tiles, and one kernel may serve several experts. The mapping depends on kernel design, expert size, token counts and hardware resources.

## 10. Expert parallelism

With many experts one device may not hold all expert weights: **expert parallelism (EP)**. E.g. 8 experts on 2 XPUs: experts 0–3 on XPU 0, 4–7 on XPU 1. A token routed on XPU 0 to experts 1 and 6 runs expert 1 locally and expert 6 remotely:

```text
XPU 0: router → dispatch token for expert 6 → communication → XPU 1: expert 6 GEMM → communication → XPU 0: combine → output
```

The communication is typically an all-to-all collective. MoE performance therefore depends on all-to-all latency, network bandwidth, token distribution, expert placement, load balancing and dispatch / combine overhead, not only on the expert GEMMs. This is why some MoE models with few active parameters are still not especially fast at inference.

## 11. MoE vs dense: an easy confusion

Dense FFN `d_model = 256, d_ff = 1024` vs MoE with 8 experts, top-2, each expert `d_ff = 1024`:

| | Dense | MoE |
|---|---:|---:|
| FFN parameters | 0.52 M | 4.19 M |
| active FFN parameters / token | 0.52 M | 1.05 M |
| experts | 1 | 8 |
| active experts | 1 | 2 |

Here the MoE's active FFN parameters are twice the dense model's, so MoE does not automatically compute less. **Its value is a larger total parameter capacity for a given active compute budget.** The router, dispatch, combine and communication add their own cost.

## 12. MiniMind's MOEFeedForward

```python
self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
self.experts = nn.ModuleList([
    FeedForward(config, intermediate_size=config.moe_intermediate_size)
    for _ in range(config.num_experts)
])
```

`gate` is the router and `experts` the independent expert FFNs. `topk_idx = torch.topk(scores, self.num_experts_per_tok, dim=-1)` picks the experts per token, and `norm_topk_prob` decides whether the selected probabilities are renormalised. Different MiniMind versions differ in router scores, normalisation and auxiliary loss; the teaching code is not a line-by-line copy of any version.

## 13. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | 16 experts, top-k = 2: what does it mean? | each token runs at most 2 experts (all 16 are still stored) |
| 2 | Router output shape for input `[B, T, 256]` and 8 experts? | `[B, T, 8]`; after top-k `[B, T, 2]` |
| 3 | Why does MoE need load balancing? | to stop tokens concentrating on a few experts |
| 4 | Main communication in expert parallelism? | all-to-all token dispatch / combine |
| 5 | Total vs active parameters? | total = all experts, active = what the current token actually uses |

## 14. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Setup for §7/8: every model is ModernGPT (d_model 256, 4 layers, GQA, RoPE) trained from N(0, 0.02) on the packed Part 2 pretraining data, 1500 steps × batch 8 × 512 (6.1 M tokens), AdamW 3e-4, warm-up 5% + cosine, clip 1.0, bf16. MoE runs replace the SwiGLU FFN of every block with `MoEFFN`; "aux" is λ in $L_{\text{LM}} + \lambda L_{\text{aux}}$. Held-out loss on 300 unseen documents; routing statistics on 32 held-out chunks (per batch of 4,096 tokens).

| Run | FFN params | Active / token | Held-out | Max expert share | Experts < 2% | Dropped at CF 1.0 / 1.25 / 2.0 | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense SwiGLU d_ff 1024 | 3.15 M | 3.15 M | 4.481 | — | — | — | 7.9 min |
| MoE 8 × d_ff 512, top-2, aux 0.01 | 12.6 M | 3.15 M | **4.305** | 15.0% | 0 / 32 | 4.7% / 0.2% / 0.0% | 15.0 min |
| MoE 8 × d_ff 512, top-2, no aux | 12.6 M | 3.15 M | 4.355 | 36.0% | 5 / 32 | 37.8% / 29.8% / 12.7% | 14.9 min |
| MoE 8 × d_ff 1024, top-1, no router gradient | 25.2 M | 3.15 M | 4.512 | 30.6% | 0 / 32 | 17.5% / 8.2% / 1.4% | 15.5 min |
| MoE 8 × d_ff 1024, top-1, straight-through + aux 0.01 | 25.2 M | 3.15 M | 4.495 | 18.7% | 0 / 32 | 7.5% / 1.7% / 0.0% | 14.7 min |

![part4 exp02 moe](../figures/part4_exp02_moe.png)

| Section | Measured |
|---|---|
| §1 | 4096 × 16384 × 2 = 134,217,728 per layer, × 32 = 4.29 B |
| §3 | the lesson's router example: top-2 = experts [1, 3], renormalised [0.545, 0.455] |
| §4 | the lesson's `Expert` uses `nn.Linear` with bias: **525,568** parameters, not 524,288; 8 experts 4,204,544, active with top-2 1,051,136, router 2,048 |
| §5/6 | `[2, 4, 256] → [2, 4, 8] → [2, 4, 2]`, 16 assignments; the lesson's loop equals a reference that runs every expert on every token (6.0e-08); the lesson's dispatch example: counts `[1, 2, 1, 2, 0, 1, 0, 1]`, prefix sum `[0, 1, 3, 4, 6, 6, 7, 7]`; the sorted dispatch of `minigpt/moe.py` gives the same output (0.0 diff) |
| router gradient | from the output alone: top-2 renormalised 75.8, **top-1 renormalised 3e-05** (the lesson's code with `top_k=1`: $w / w = 1$, only rounding noise), top-1 with MiniMind's straight-through 166 |
| speed (CPU, [8, 512, 256], 8 experts) | the lesson's boolean-mask loop 11.9 ms, sorted dispatch 14.2 ms, all experts on every token 20.9 ms |
| §9 grouped GEMM | layer 0, one batch: per-expert M `[976, 991, 976, 1246, 987, 1030, 1093, 893]`; padding to tiles of 16 / 32 / 128 rows leaves 99.6% / 98.8% / 95.5% useful work |
| §10 EP, 2 devices | 53.4% of the assignments cross devices, 59.5% of the tokens have their two experts on different devices; dispatch + combine 4.3 MiB per layer per batch in bf16 |
| §12 MiniMind | on the same routing MiniMind's aux loss is exactly **top_k ×** the Switch form (2.0006 vs 1.0003): it builds `load` from a one-hot of shape [N, k, E] averaged over N only; defaults 4 experts, top-1 with straight-through, coefficient 5e-4 |

Findings:
- **MoE helps at equal active compute.** With the same 3.15 M active FFN parameters per token, 8 experts × top-2 reach 4.305 against 4.481 for the dense model (−0.18), with 4× the FFN parameters. Top-1 with 8 full-width experts (8× the parameters) gives no gain (4.495 – 4.512): each token sees one expert and every expert gets only 1/8 of the data.
- **Without the auxiliary loss the load collapses.** The top-2 run without aux puts up to 36% of a layer's assignments on one expert (ideal 12.5%), leaves 5 of 32 expert slots under 2%, and would drop 30% of the assignments at capacity factor 1.25; with λ = 0.01 the largest share is 15.0% and the drop rate 0.2%. It also trains better (4.305 vs 4.355).
- **Top-1 + renormalisation kills the router gradient.** The lesson's code with `top_k = 1` multiplies by $p/p = 1$, so the router weight moved by only 0.38% in 1500 steps (weight decay); routing stays the random-init routing, which happens to be fairly balanced here. MiniMind avoids this with `w - w.detach() + 1.0`; with that and the aux loss the router learns and drops fall to 1.7%.
- **Experts are not topics.** In layer 0 routing is nearly a function of the token id (most frequent tokens go to one expert 100% of the time), i.e. specialisation by token, not by subject.
- **On CPU MoE is slower.** Training time is 1.9× the dense model at the same active parameters (router, dispatch, 8 small GEMMs instead of one). The sorted dispatch is not faster than the lesson's masks at this size; its value is the contiguous per-expert slices that a grouped-GEMM kernel needs.
- `minigpt/moe.py` (`MoEFFN`, `make_moe_gpt`) is the shared implementation for the following phases.

## Next: [Part 4 / Phase 03 — Knowledge Distillation](part4_phase03_distillation.md)

A teacher model's soft probabilities as the training signal for a smaller student: temperature, KL divergence, the τ² factor, `F.kl_div`, hidden-state distillation and the memory cost of running both models.
