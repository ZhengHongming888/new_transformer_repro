**English** | [中文](../chinese/part7_phase06_mtp_speculative.md)

# Part 7 / Phase 06 — Multi-Token Prediction and Speculative Decoding

> Experiment: [`part7_exp06_mtp.py`](../../experiments/part7_phase6_mtp/part7_exp06_mtp.py), output: [`part7_exp06_mtp.log`](../../result_logs/part7_exp06_mtp.log).
> The **MTP** half of the lesson's "Part 7 Phase 6: Advanced MoE + MTP Architecture" (§5–10); the MoE half is [Phase 05](part7_phase05_advanced_moe.md). New shared code: [`minigpt/mtp.py`](../../minigpt/mtp.py): `MTPModule` (sequential DeepSeek-V3-style module with `[h; Emb]` projection, or a parallel head), `mtp_forward`, `mtp_loss`; the main model's embedding and LM head are shared. The projection at DeepSeek-V3's and Qwen3.6's sizes has exactly the shape of their checkpoints' `eh_proj` / `mtp.fc`.

MoE allocates compute; **MTP** makes prediction more efficient: during training the model learns to predict several future tokens, and at inference that ability can drive speculative decoding.

## 5. What multi-token prediction is

An autoregressive model predicts one token per step, $P(x_{t+1} \mid x_1, \dots, x_t)$: `I love` → `machine` → `learning` → `very` → `much`, one full decode of the main model per token; for a large model that is a lot of repeated compute and memory access. MTP: **while predicting the next token, also learn to predict tokens further ahead**, $P(x_{t+2} \mid x_{\le t})$, $P(x_{t+3} \mid x_{\le t})$. Two designs must be kept apart.

**Parallel multi-token prediction.** Several independent heads on the same hidden state $h_t$: head 1 → $x_{t+1}$, head 2 → $x_{t+2}$, head 3 → $x_{t+3}$. Parallel, but the causal dependency between depths is not modelled by a chain.

**DeepSeek's sequential MTP.** DeepSeek-V3 chains several MTP modules and keeps the causal relation between depths; each module has the shared embedding, the shared output head, its own Transformer block and projection matrix: main hidden state $h_t^0$ → MTP module 1 (hidden state + embedding of the next ground-truth token) → predicts $x_{t+2}$ → MTP module 2 (previous MTP representation + next ground-truth token embedding) → predicts $x_{t+3}$. **Using ground-truth future embeddings in training does not mean the model knows the future at inference**: training has the full text; inference has no ground truth and must use tokens the model generated itself, or use the MTP modules as a draft model.

**The math.** $u_t^1 = M_1[h_t^0; \text{Emb}(x_{t+1})]$, $M_1 \in \mathbb{R}^{d \times 2d}$; $h_t^1 = \text{TRM}_1(u_t^1)$; $P_1(x_{t+2}) = \text{softmax}(W_\text{out} h_t^1)$; then $u_t^2 = M_2[h_t^1; \text{Emb}(x_{t+2})]$, $h_t^2 = \text{TRM}_2(u_t^2)$, $P_2(x_{t+3}) = \text{softmax}(W_\text{out} h_t^2)$.

**The loss.** $L_\text{main} = -\sum_t \log P(x_{t+1} \mid x_{\le t})$, $L_\text{MTP} = -\sum_t \sum_{k=1}^{D} \log P_k(x_{t+k+1})$, $L = L_\text{main} + \lambda L_\text{MTP}$ ($D$ the extra prediction depth, $\lambda$ its weight). $D$ is not the number of draft tokens that will be accepted at inference. DeepSeek-V3 argues that MTP adds training signal and may help the model plan its representations.

## 6. Tensor shapes and PyTorch

$B = 2, T = 4, d = 256, V = 6400$, depth 2: $H$ `[2, 4, 256]`, $X$ `[2, 4]`, $\text{Emb}(X)$ `[2, 4, 256]`. Module 1: $H$ and $\text{Emb}(X_{t+1})$ → concat $U^1$ `[2, 4, 512]` → $M_1$ `[512, 256]` → `[2, 4, 256]` → Transformer → $H^1$ `[2, 4, 256]` → LM head `[2, 4, 6400]`, target $X_{t+2}$. Module 2 likewise, $H^2$ `[2, 4, 256]`, logits `[2, 4, 6400]`, target $X_{t+3}$.

```python
class MTPModule(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.proj = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.transformer = TransformerBlock(d_model)
        self.lm_head = None            # inject the main model's shared LM head

    def forward(self, hidden, future_embedding):
        x = torch.cat([hidden, future_embedding], dim=-1)
        return self.transformer(self.norm(self.proj(x)))
```

The future-token embedding must come from the correct shift; the current token's embedding is not the future token's.

## 7. How MTP speeds up decode: speculative decoding

MTP is a training objective; to accelerate inference it must feed **speculative decoding**. Plain decode runs the full main model once per token. Speculative decoding splits the work: a **draft** proposes several tokens fast, the **target** verifies them in one pass (context `I love`, draft `machine learning very much`, the target checks all four at once; if all pass, several tokens are accepted with one target call). The MTP modules can be the draft: from `I love` they propose $\hat x_{t+1}, \hat x_{t+2}, \hat x_{t+3}$; the target verifies; accepted tokens are committed, a rejected one is corrected and decoding continues.

**Why can the target verify in parallel?** For drafts $[\hat x_1, \hat x_2, \hat x_3]$ one causal forward gives $P(x_1 \mid \text{context})$, $P(x_2 \mid \text{context}, x_1)$, $P(x_3 \mid \text{context}, x_1, x_2)$: the causal mask lets every position see only what precedes it. Parallel verification does not mean every draft is accepted; a correct speculative sampling / verification algorithm is needed to keep the target's distribution. MTP teaches prediction further ahead; speculative decoding verifies and accepts. Qwen3.5's model card says its MTP is trained multi-step, which alone says nothing about its draft / verification implementation or acceptance length.

## 8. GPU / XPU: what MTP and MoE do to the kernels

MTP adds prediction depth and MoE routes every token, so MTP's cost is more than a few LM heads. With $B = 8, T = 128, d = 256, V = 6400$: $H$ `[8, 128, 256]`, logits `[8, 128, 6400]`; two MTP modules add $H^1, H^2$ and two more logits tensors: $3 \times 8 \times 128 \times 6400 = 19{,}660{,}800$ elements, about 37.5 MiB in BF16, before backward, activations and optimiser memory.

| Kernel | XPU focus |
|---|---|
| MTP projection | DPAS GEMM |
| MTP Transformer | attention / FFN kernels |
| shared LM head | GEMM |
| router | GEMM + top-k |
| token dispatch | gather / scatter |
| grouped expert GEMM | DPAS |
| combine | weighted reduction |

Share the LM head across MTP modules (a copy per module costs parameters and memory; sharing still computes the extra predictions). Consider MTP and MoE dispatch together: verifying several drafts sends more positions through every router, so more expert assignments: router batch size, expert token counts, grouped-GEMM tiles, token-buffer capacity, dispatch / combine traffic.

| | Prefill / training | Decode |
|---|---|---|
| MoE routing | many tokens at once | few new tokens per step |
| expert GEMM | large, efficient | possibly tiny |
| MTP | loss over several depths | draft candidates |
| attention | many tokens in parallel | reads the history cache |
| XPU focus | throughput | latency, memory traffic |

At small-batch decode the expert GEMMs may be too small for DPAS, moving the MoE bottleneck from compute to dispatch, memory access and launches.

## 9. The final MiniDeepSeek and MiniQwen

**MiniDeepSeek**: token embedding → MLA → DeepSeekMoE (shared + fine-grained routed experts) → repeated blocks → MTP modules → LM head. **MiniQwen**: token embedding → 3 : 1 hybrid of GDN and gated attention → sparse MoE (shared + routed) → repeated blocks → multi-step prediction → LM head. Training for both: pretraining → reasoning SFT → GRPO → MTP training.

## 10. Development order

| Version | Change | Verifies |
|---|---|---|
| v0 | dense MiniGPT | baseline |
| v1 | standard MoE | router / top-k |
| v2 | shared + fine-grained experts | DeepSeekMoE |
| v3 | MLA + DeepSeekMoE | MiniDeepSeek |
| v4 | GDN + gated attention | MiniQwen |
| v5 | hybrid + sparse MoE | the full Qwen-style backbone |
| v6 | MTP training | multi-step prediction |
| v7 | speculative decoding | inference acceleration |
| v8 | reasoning SFT + GRPO | advanced reasoning model |

The three experiments to do first: **MiniMoE** (8 experts, top-2, 1 shared: router, dispatch, combine; [Phase 05](part7_phase05_advanced_moe.md)), **MiniMTP** (depth 2: the sequential MTP loss and the shift), **MiniSpeculative** (MTP proposes, the target verifies); correctness on CPU first, then XPU.

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Joint pretraining: the Part 4 Phase 2 / Part 7 setup (MiniMind text, packed 512-token chunks, 1,500 steps × batch 8, AdamW 3e-4), the dense MiniGPT (GQA, 4 layers) plus MTP modules of one ModernGPT block each, $\lambda = 0.3$ (loss = main + λ × mean over depths), held-out: 300 documents. Speculative decoding: greedy, 40 held-out prompts of 32 tokens, 64 new tokens each, KV cache, rejected positions cut from the cache.

| Run | Parameters | Main-head CE | Depth CE | Main top-1 | Depth top-1 | Train time |
|---|---:|---:|---|---:|---|---:|
| no MTP | 5.44 M | **4.455** | — | 26.3% | — | 7.8 min |
| sequential MTP, depth 1 | 6.52 M | 4.468 | 4.649 | 26.0% | 24.1% | 9.2 min |
| sequential MTP, depth 2 | 7.61 M | 4.473 | 4.747 / 4.671 | 25.8% | 22.7% / 23.9% | 12.9 min |
| parallel heads, depth 2 | 7.34 M | 4.486 | 5.846 / 6.238 | 25.9% | 11.8% / 8.4% | 13.0 min |

| Draft | Identical to greedy | Main-model forwards (40 × 64 tokens) | Accepted at depth 1 / 2 | Tokens per verification | CPU time (greedy → speculative) |
|---|---:|---:|---|---:|---:|
| sequential, depth 1 | 40 / 40 | 2,600 → 1,523 (**1.71×** fewer) | 73.7% | 1.73 | 3.7 → 4.4 s |
| sequential, depth 2 | 40 / 40 | 2,600 → 1,203 (**2.16×**) | 73.0% / 49.7% | 2.20 | 3.7 → 4.9 s |
| parallel, depth 2 | 40 / 40 | 2,600 → 1,771 (1.47×) | 40.6% / 7.7% | 1.48 | 3.8 → 6.9 s |

![part7 exp06 MTP](../figures/part7_exp06_mtp.png)

| Section | Measured |
|---|---|
| §5 | our $M_k$ = `Linear(2d, d)` has weight `[7168, 14336]` at DeepSeek-V3's size (checkpoint `eh_proj` `[7168, 14336]`) and `[2048, 4096]` at Qwen3.6's (`mtp.fc` `[2048, 4096]`); DeepSeek stores `enorm` / `hnorm` `[7168]`, one MoE block and `shared_head.norm`; Qwen `pre_fc_norm_embedding` / `pre_fc_norm_hidden` `[2048]` and one full-attention + MoE layer |
| §6 | for B 2, T 4: H `[2, 4, 256]`, Emb(X_t+1) `[2, 3, 256]`, U¹ `[2, 3, 512]`, M₁ maps 512 → 256, logits¹ `[2, 3, 6400]`, logits² `[2, 2, 6400]`: depth k has T − k positions (the last k have no future token to embed), not the lesson's `[2, 4, …]`; the lesson's 3 × `[8, 128, 6400]` logits = 19,660,800 elements = 37.5 MiB bf16 |
| §6 shift | a depth-1 module on the frozen Part 2 model, 300 steps, held-out CE for $x_{t+2}$: correct input Emb($x_{t+1}$) **4.592**; the current token Emb($x_t$) 5.710 (no information beyond $h_t$); the target itself Emb($x_{t+2}$) **0.155**: a leak that looks like a great MTP module |
| §7 | speculative sampling on a 10-token toy: accept $x \sim q$ with $\min(1, p/q)$, else resample from $(p - q)^+$: TV(output, target) 0.0024 (Monte-Carlo noise) while TV(draft, target) is 0.641; acceptance 0.360 = $\sum \min(p, q)$ = 0.359 |
| §8 | verifying through one MoE layer (Part 5 model): 1 / 2 / 3 / 8 / 24 tokens 225 / 339 / 456 / 985 / 1,313 µs, experts touched 2 / 3 / 4 / 8 / 8: every extra draft token routes to new experts, so verification cost grows almost linearly at small token counts |
| §9 | MiniDeepSeek (MLA + DeepSeekMoE + MTP depth 1 with an MLA + MoE block): 27.45 M + 6.59 M MTP parameters; MiniQwen (`GGGAGGGA` + MoE + MTP depth 1 with a gated-attention + MoE block): 28.30 M + 3.51 M; both run `mtp_loss`, initial loss 8.8 ≈ ln 6400 |

Findings:
- **Sequential MTP drafts well, parallel heads do not.** The depth-1 module is right 24.1% of the time on held-out text, almost as often as the main head (26.3%), because it sees $x_{t+1}$; parallel heads, which must guess $x_{t+2}$ from $h_t$ alone, reach 11.8% and 8.4%. As drafts, the sequential depth-2 chain is accepted 73% / 50% of the time and cuts main-model forwards 2.16×; parallel heads only 1.47×.
- **Speculative decoding is exact.** All 40 × 3 greedy speculative outputs equal plain greedy decoding token for token, and speculative sampling reproduces the target distribution (TV 0.002) from a draft that is far from it (TV 0.64): acceptance does not change what the model generates, only how often it runs.
- **MTP costs the main head a little here**: main CE 4.455 → 4.468 / 4.473 / 4.486 with depth 1 / 2 / parallel. At 5 M parameters and 1,500 steps the extra objective competes with next-token prediction; the benefit DeepSeek reports for large models is not visible at this size.
- **Fewer forwards is not less time on this CPU.** The main model has 4 layers and each MTP module is one more block, so drafting costs about a quarter of a main forward per depth, and verifying 2–3 tokens costs more than 1; with a 61-layer model and bandwidth-bound decode the balance is the opposite, which is where MTP speculation pays.
- **The shift is the one thing to get right.** Feeding the target token itself gives a held-out CE of 0.155, a module that looks nearly perfect and is useless at inference; feeding the current token loses the extra information (5.710 vs 4.592).
- **MoE makes verification proportionally expensive**: each extra verified token touches new experts (2 → 4 experts for 1 → 3 tokens), so the 1 → 3 token verification costs 2× in one MoE layer.

## Next: [Part 7 / Phase 07 — Reasoning Post-training](part7_phase07_reasoning_posttraining.md)

Part 7's next step is reasoning post-training: SFT on reasoning data, DPO on preferred trajectories, PPO, GRPO and CISPO applied to MiniDeepSeek and MiniQwen, DeepSeek-R1-style reasoning RL, and which of the two backbones suits reasoning RL better.
