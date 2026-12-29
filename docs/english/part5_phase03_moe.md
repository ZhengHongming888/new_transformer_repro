**English** | [中文](../chinese/part5_phase03_moe.md)

# Part 5 / Phase 03 — MiniGPT + MoE

> Experiment: [`part5_exp03_moe.py`](../../experiments/part5_phase3_moe/part5_exp03_moe.py), output: [`part5_exp03_moe.log`](../../result_logs/part5_exp03_moe.log).
> Uses `MoEFFN` and `upcycle_dense_to_moe` from [`minigpt/moe.py`](../../minigpt/moe.py) and the Part 3 SFT setup of [`minigpt/sft_runner.py`](../../minigpt/sft_runner.py). Writes `outputs/part5_moe_sft.pth` for [Phase 05](part5_phase05_evaluation.md). The MoE concepts are in [Part 4 / Phase 02](part4_phase02_moe.md); here `MoEFeedForward` goes into MiniGPT's Transformer block and is fine-tuned, from token routing to expert computation.

## 1. Dense FFN vs MoE FFN

```text
input X → LayerNorm → self-attention → residual add → LayerNorm → dense FFN (Linear → GELU → Linear) → residual add → output
```

Only the FFN is replaced; attention, embedding and LM head stay. The dense FFN $\mathrm{FFN}(X) = W_2\,\mathrm{GELU}(W_1X + b_1) + b_2$ runs the same FFN for every token. MoE becomes:

```text
input X [B, T, 256] → router (each token's preference for each expert) → top-k selection (e.g. experts 0 and 2 of 4)
→ weighted expert outputs → output [B, T, 256]
```

**MoE does not run a token through all experts; each token selects its top-k experts.**

## 2. How the router works

With `d_model = 256, num_experts = 8, top_k = 2`, a token $x \in \mathbb{R}^{256}$ and $W_r \in \mathbb{R}^{8\times256}$: $z = xW_r^T \in \mathbb{R}^8$, $p_i = \frac{e^{z_i}}{\sum_{j=1}^8 e^{z_j}}$.

| Expert | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| probability | 0.05 | 0.10 | 0.35 | 0.08 | 0.20 | 0.07 | 0.10 | 0.05 |

Top-2 picks expert 2 (0.35) and expert 4 (0.20); renormalised $\tilde p_2 = \frac{0.35}{0.35 + 0.20} = 0.636$, $\tilde p_4 = 0.364$, so

$$y = 0.636\,E_2(x) + 0.364\,E_4(x)$$

That is one token's complete MoE forward.

## 3. Tensor shapes: from the batch to the experts

With `B = 8, T = 512, d_model = 256, num_experts = 8, top_k = 2, d_ff = 1024`, $N = B \times T = 4096$:

| Operation | Shape |
|---|---|
| input X | `[8, 512, 256]` |
| flatten tokens | `[4096, 256]` |
| router logits | `[4096, 8]` |
| router top-k / selected expert IDs | `[4096, 2]` |
| expert input | `[N_i, 256]` |
| expert hidden | `[N_i, 1024]` |
| expert output | `[N_i, 256]` |
| final output / reshaped | `[4096, 256]` / `[8, 512, 256]` |

Each token picks 2 experts, so $4096 \times 2 = 8192$ token-expert assignments; with even routing $N_i = 8192 / 8 = 1024$. Real routing is not guaranteed to be even; $N_i$ follows the router.

## 4. Implementing MoEFeedForward

A teaching version with a Python loop over experts: it shows the data flow, it is not a high-performance MoE kernel.

```python
class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MoEFeedForward(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)                                            # flatten tokens
        logits = self.router(x_flat)                                         # router
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, self.top_k, dim=-1)     # top-k
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)       # normalise selected probabilities
        output = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):                    # dispatch to experts
            token_idx, slot_idx = torch.where(topk_indices == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_input = x_flat[token_idx]
            expert_output = expert(expert_input)
            weights = topk_probs[token_idx, slot_idx].unsqueeze(-1)
            output.index_add_(0, token_idx, expert_output * weights)
        return output.reshape(B, T, C)
```

The key line is `token_idx, slot_idx = torch.where(topk_indices == expert_id)`: it finds the tokens that chose this expert. With token 0 → experts 2, 4; token 1 → 1, 2; token 2 → 4, 7, the experts get expert 1: token 1; expert 2: tokens 0, 1; expert 4: tokens 0, 2; expert 7: token 2. Each expert computes only its tokens, and `index_add_` multiplies the outputs by the router weights and adds them back at the original token positions: token dispatch and combine.

## 5. MoE in the Transformer block

```python
self.ffn = FeedForward(d_model, d_ff)                                        # before
self.ffn = MoEFeedForward(d_model=256, d_ff=1024, num_experts=8, top_k=2)    # after

def forward(self, x):
    x = x + self.attention(self.ln1(x))
    x = x + self.ffn(self.ln2(x))
    return x
```

Attention, residual connections, LayerNorm and LM head are unchanged; only the FFN becomes MoE. In training the router's auxiliary loss must be added to the total loss.

## 6. Load-balancing loss

Ideally every expert handles a similar number of tokens, but the router can produce e.g. expert 0: 3000, 1: 2000, 2: 1000, 3: 100, 4: 50, 5: 20, 6: 10, 7: 0 tokens. Expert load imbalance leaves some experts overloaded and others idle, and lowers GPU / XPU efficiency because the experts' workloads differ so much. A classic auxiliary loss:

$$f_i = \frac{1}{N}\sum_{t=1}^N \mathbf{1}(\text{Expert}_i \in \mathrm{TopK}(t)),\qquad P_i = \frac{1}{N}\sum_{t=1}^N p_{t,i},\qquad L_{\text{aux}} = E\sum_{i=1}^E f_iP_i,\qquad L_{\text{total}} = L_{\text{LM}} + \lambda L_{\text{aux}}$$

This is one form of the Switch-style balancing objective; other MoE architectures use different ones.

## 7. GPU / Intel XPU execution

```text
dense:  input tokens → one GEMM → one GEMM → output
MoE:    input tokens → router GEMM → top-k → token dispatch → expert 0 GEMM | expert 1 GEMM | ... → token combine → output
```

| Hardware | Role in MoE |
|---|---|
| DPAS | the expert FFN matrix multiplications |
| GRF | GEMM tiles, accumulators, intermediates |
| SLM | data shared within a workgroup, for specific cooperative designs |
| Subgroup | cooperative compute, reductions |
| Global memory | expert weights, token buffers, routing metadata |

**The MoE bottleneck is not necessarily the GEMM**: it can be the scatter / gather of token dispatch, expert load imbalance, under-used small GEMMs, kernel-launch overhead, or the all-to-all communication of expert parallelism. On XPU, optimising an MoE kernel means optimising routing and token reordering too, not only DPAS.

## 8. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | 4096 tokens, top-2, 8 experts: how many token-expert assignments? | 8192 |
| 2 | Replacing the dense FFN with MoE, which part of the block must change? | the FFN |
| 3 | Why does MoE need token dispatch? | to send each token to the experts it selected |
| 4 | Is MoE guaranteed to be faster than the dense FFN? | no: routing and dispatch cost time too |

## 9. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Setup: from the Part 2 base model, `sft_runner.train_sft` with exactly the Part 3 full fine-tuning recipe (17,823 conversations in the same order, 1500 steps × batch 8 × 512, lr 3e-4, warm-up 5% + cosine, clip 1.0, bf16). The MoE model is `build_model(ffn="moe", d_ff_expert=1024, top_k=2)`: 8 SwiGLU experts of the dense FFN's size in every block, aux coefficient 0.01 per layer (added to the loss by the runner). "Max share" is the largest expert load in any layer on 64 validation conversations; "spread" the mean distance of each expert from the mean expert relative to its norm (0 = identical).

| Run | Total | Active FFN | SFT val | Pretrain val | Max share | Spread | s / step |
|---|---:|---:|---:|---:|---:|---:|---:|
| base model, no SFT | 5.44 M | — | 5.078 | 3.822 | — | — | — |
| dense full fine-tuning (Part 3) | 5.44 M | 3.15 M | 1.975 | 4.803 | — | — | 0.28 |
| **MoE upcycled + 1% noise** | 27.47 M | 6.29 M | **1.848** | **4.790** | 17.8% | 0.251 | 0.78 |
| MoE upcycled, identical experts | 27.47 M | 6.29 M | 1.850 | 4.792 | 15.6% | 0.250 | 0.79 |
| MoE, pretrained attention + random experts | 27.47 M | 6.29 M | 1.870 | 5.467 | 16.4% | 2.644 | 0.80 |

| Section | Measured |
|---|---|
| §1 | dense 39 keys, MoE 127, 27 shared (embedding, attention, norms, LM head); every key that differs is under `.mlp` (12 dense, 100 MoE) |
| §2 | the lesson's router example: top-2 = experts [2, 4], renormalised [0.636, 0.364] |
| §3 | `[8, 512, 256] → [4096, 256] → router [4096, 8] → top-k [4096, 2]`, 8,192 assignments; a random router on random inputs gives N_i = 967–1,078 (ideal 1,024); expert 0: `[978, 256] → [978, 1024] → [978, 256]` |
| §4 | the lesson's `MoEFeedForward` (torch.where + index_add_) equals a reference that runs every expert on every token (6.0e-08); `minigpt.moe.MoEFFN` with the same router and experts gives the identical output (0.0); the lesson's dispatch example: expert 1 → token 1; expert 2 → tokens 0, 1; expert 4 → tokens 0, 2; expert 7 → token 2 |
| §5 | in the block only the FFN type changes (`GroupedQueryAttention`, `RMSNorm`, `MoEFFN`); the aux loss of 4 layers at init 0.0408 |
| §6 | the lesson's imbalance example: max share 48.5%, $E\sum f_iP_i$ = 2.935 (with P = f) against 1.000 when balanced |
| §8 | after SFT the per-expert M of layer 0 is `[1367, 916, 970, 629, 1022, 1010, 922, 1356]`; one MoE layer on [8, 512] takes 11.5 ms = router 0.41 + sort / count 0.22 + gather 0.10 + experts 8.3 + combine 0.29 ms, against 2.8 ms for the dense SwiGLU (2× the FLOPs at top-2). Eight GEMMs on slices of one buffer (1.77 ms) were faster than one [8192, 256] GEMM (5.93 ms) here: on this CPU the slices stay in cache, so the small-GEMM penalty of a GPU / XPU does not show |

Findings:
- **Upcycled MoE beats dense full fine-tuning.** Same data, steps and lr: 1.848 vs 1.975 SFT val, with the same pretraining loss (4.790 vs 4.803). It has 5× the parameters and 2× the active FFN compute, so the gain is capacity, paid for in memory and time (0.78 vs 0.28 s per step).
- **Upcycling is what preserves the base model.** Copying the dense FFN into the experts keeps the pretraining loss at 4.79; with random experts the SFT loss is almost as good (1.870) but the pretraining loss is 5.47: the FFN knowledge of the base model is lost and has to be relearned from SFT data.
- **The noise is not needed.** Identical experts diverge on their own because each receives different tokens (spread 0.250 vs 0.251 after 1500 steps; 1.850 vs 1.848).
- **Load stays balanced with the aux loss** (max share 15.6–17.8%, ideal 12.5%).
- **MoE is slower here.** At top-2 with full-size experts the experts alone take 3× the dense FFN; routing, sorting and combining add only ~1 ms of the 11.5 ms. MoE pays off when experts are smaller than the dense FFN (Part 4 Phase 02: 8 × d_ff 512, equal active FLOPs).
- The saved model `outputs/part5_moe_sft.pth` is the "upcycled + 1% noise" run.

## Next: [Part 5 / Phase 04 — Teacher-Student Distillation](part5_phase04_distillation.md)

Two MiniGPTs, a frozen teacher and a smaller student: the shifted distillation loss, `eval()` vs `no_grad()`, the memory of a distillation step and hidden-state distillation.
