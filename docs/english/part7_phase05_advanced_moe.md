**English** | [中文](../chinese/part7_phase05_advanced_moe.md)

# Part 7 / Phase 05 — Advanced MoE: Router, Dispatch, Grouped GEMM, Expert Parallelism

> Experiment: [`part7_exp05_advanced_moe.py`](../../experiments/part7_phase5_advanced_moe/part7_exp05_advanced_moe.py), output: [`part7_exp05_advanced_moe.log`](../../result_logs/part7_exp05_advanced_moe.log).
> The lesson's "Part 7 Phase 6: Advanced MoE + MTP Architecture" is split in this repo into two phases: this one is the **MoE** half (§1–4 of the lesson), Phase 06 the **MTP** half. The measurements use the Part 5 MoE model (`outputs/part5_moe_sft.pth`: 8 experts × 1024, top-2, upcycled from the SFT model) and the MoE modules of [Part 4](part4_phase02_moe.md) and [Phase 02](part7_phase02_deepseek_architecture.md).

This stage upgrades MiniDeepSeek and MiniQwen from hybrid-attention models to real **sparse MoE + multi-token prediction (MTP)** models. Two separate problems: **MoE is about compute allocation**: a model can have many parameters while each token activates only a small part of them. **MTP is about prediction efficiency**: the model learns to predict several future tokens during training and can use that for speculative decoding, reducing the cost of token-by-token decode. They solve different problems and combine in one model. Two tracks: MiniDeepSeek = MLA + DeepSeekMoE (fine-grained and shared experts) + MTP; MiniQwen = GDN + gated attention (hybrid) + sparse MoE + MTP.

## 1. Why MoE?

MiniGPT's dense FFN, $X$ `[B, T, d_model]`, $\text{FFN}(x) = W_2\sigma(W_1x)$, $d_\text{model} = 256, d_\text{ff} = 1024$: every token runs the same $256 \to 1024 \to 256$, $P_\text{FFN} = 2 d_\text{model} d_\text{ff} = 2 \times 256 \times 1024 = 524{,}288$ parameters (no bias), the same for every token. But tokens may need different kinds of computation: math tokens, code tokens, natural language. MoE prepares several FFN experts, **and a router decides which experts the current token uses.**

## 2. How the router chooses experts

Eight experts $E_0, \dots, E_7$, each an independent FFN $E_i(x) = W_{2,i}\sigma(W_{1,i}x)$.

**The router.** For $x \in \mathbb{R}^{d_\text{model}}$ it computes a score per expert, $s = xW_r^\top$, $W_r \in \mathbb{R}^{N \times d_\text{model}}$ (here `[8, 256]`, $s$ `[8]`), then $p_i = e^{s_i}/\sum_j e^{s_j}$. With $p = [0.05, 0.10, 0.30, 0.08, 0.20, 0.12, 0.10, 0.05]$ and top-2, the router picks $E_2$ and $E_4$ with renormalised weights $\tilde p_2 = 0.30/(0.30 + 0.20) = 0.6$, $\tilde p_4 = 0.4$: $y = 0.6E_2(x) + 0.4E_4(x)$. This is the core of a sparse MoE.

**Shapes from batch to experts.** $B = 2, T = 4$: $X$ `[2, 4, 256]` → $X_\text{flat}$ `[8, 256]`; every token gets its own scores $S = X_\text{flat}W_r^\top$ `[8, 8]`; top-2 $I$ `[8, 2]`; $8 \times 2 = 16$ token-to-expert assignments: not 16 tokens, but 8 tokens with 2 experts each. Then three steps: **dispatch** (send the tokens to their experts), **expert compute** (each expert runs its FFN), **combine** (sum the expert outputs with the router weights): input `[8, 256]` → router top-2 `[8, 2]` → dispatch / permute → experts → combine → output `[8, 256]`. Experts usually receive different numbers of tokens (expert 2 may get 1,000, expert 4 only 200), so MoE performance depends not only on the FFN GEMMs but on routing, dispatch, load balance and grouped GEMM.

## 3. DeepSeekMoE: shared and fine-grained experts

Ordinary MoE has only routed experts; DeepSeekMoE adds **fine-grained expert segmentation** and **shared experts**; DeepSeek-V3 has 256 routed experts, 8 chosen per token, plus a shared-expert path.

**Fine-grained.** 8 experts of width 1024 ($8 \times 1024 = 8192$ total, top-2 activates $2 \times 1024 = 2048$) become 32 experts of width 256 with top-8: still $8 \times 256 = 2048$ active, about the same compute, but many more combinations: $\binom{8}{2} = 28$ vs $\binom{32}{8} = 10{,}518{,}300$. More combinations do not guarantee proportionally better models; training and routing behaviour still decide.

**Shared experts.**

| Shared expert | Routed expert |
|---|---|
| runs for every token | chosen by the router |
| handles shared, general features | learns different specialised features |
| no top-k routing | needs top-k routing |

$y = E_\text{shared}(x) + \sum_{i \in \text{TopK}} \tilde p_i E_i(x)$; "shared" means it does not depend on the per-token top-k choice, not that it necessarily learns only general knowledge.

**Qwen3.5's MoE configuration.** The notes found the public model card of **Qwen3.5-35B-A3B** and warned not to assume Qwen3.6 has the same parameters: 35 B total, 3 B activated, 256 routed experts, 8 activated, 1 shared, expert width 512, hidden size 2048; each token activates 8 routed + 1 shared expert, hence 35 B stored and about 3 B active.

## 4. GPU / XPU: where the MoE bottleneck really is

An MoE layer is not `output = expert[router(x)](x)` but router GEMM → top-k selection → token dispatch → expert grouping → grouped GEMM → token combine.

**Grouped GEMM.** With per-expert token counts E0 128, E1 64, E2 256, E3 32, E4 192, E5 64, E6 128, E7 160, expert $i$ gets $X_i$ `[N_i, 256]` and $W_{1,i}$ `[256, 1024]`, $H_i = X_iW_{1,i}$. One GEMM call per expert (`for expert in experts: output = expert(tokens[expert])`) means many small GEMMs: launch overhead, under-used compute units, uneven efficiency across sizes, data rearrangement and memory traffic. Grouped GEMM schedules $\{X_0W_{1,0}, \dots, X_7W_{1,7}\}$ together: not one mathematical big GEMM, but one kernel (or scheduling system) handling several different GEMM problems.

**Expert parallelism (EP).** On several GPUs the experts can be spread over the devices, e.g. EP = 4: XPU 0 holds E0–E1, XPU 1 E2–E3, XPU 2 E4–E5, XPU 3 E6–E7. A token routed to an expert on another device must travel: the router assigns experts; dispatch sends tokens to the devices holding them; each device runs its local expert GEMMs; combine returns the outputs; the outputs are weighted and summed. Usually all-to-all: input → all-to-all → expert compute → all-to-all → combine. **MoE may reduce compute, but communication can become the new bottleneck**; EP design must consider compute and network topology together.

**Intel Xe.**

| Unit | Role in MoE |
|---|---|
| DPAS | expert FFN matrix multiplications |
| GRF | GEMM tiles, accumulators, temporaries |
| SLM | sharing token / expert tiles in a workgroup |
| subgroup | reductions, routing helpers, data exchange |
| global memory | expert weights, token buffers, dispatch buffers |
| XPU interconnect | multi-device EP communication |

Expert FFNs are large enough matrix products to study DPAS tiles; router top-k, token permutation and dispatch are not DPAS work and need their own SIMD, reduction and memory-access paths.

**What to measure.** Not only tokens/s: router latency, top-k latency, dispatch / combine latency, grouped-GEMM throughput, expert load balance, all-to-all time, expert padding / capacity waste, end-to-end decode latency. A hot expert that receives far more tokens causes imbalance. DeepSeek-V3 adds an **auxiliary-loss-free load-balancing strategy** to avoid the interference a traditional auxiliary loss can cause to the training objective.

## 5. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

**Router and dispatch.** The lesson's $p$ picks experts `[2, 4]` with weights `[0.6, 0.4]`; with the router forced to these scores the MoE module returns $0.6E_2(x) + 0.4E_4(x)$ to 1.5e-8. For `[2, 4, 256]`: `[8, 256]` → $S$ `[8, 8]` → $I$ `[8, 2]` → 16 assignments (counts per expert `[2, 3, 1, 2, 2, 2, 3, 1]`); dispatch (sort by expert, gather a `[16, 256]` buffer) → per-expert FFN → combine (weighted `index_add`) equals the module exactly (0.0).

**Qwen3.5 vs Qwen3.6.** Their `config.json` files differ only in `bos_token_id`, `mlp_only_layers`, `output_router_logits`, a duplicated `partial_rotary_factor` and `tie_word_embeddings`; all 15 architecture keys (layout, experts, widths, heads, vocabulary, context, MTP) are identical: the Qwen3.5 model card describes Qwen3.6's architecture too. Per token and layer 9 × 3 × 2048 × 512 = 28.3 M active expert weights of 808 M.

**Grouped GEMM** (expert up-projection 256 → 1024, CPU, median):

| Tokens per expert | 8 separate GEMMs | padded batched GEMM (padding) | one dense GEMM of all tokens |
|---|---:|---:|---:|
| decode-like `[4, 2, 8, 1, 6, 2, 4, 5]` | 88 µs | 15 µs (50%) | 15 µs |
| the lesson's `[128, 64, 256, 32, 192, 64, 128, 160]` | 401 µs | 301 µs (50%) | 167 µs |
| prefill-like (× 16) | **7,086 µs** | 20,323 µs (50%) | 10,240 µs |

**One MoE layer by stage** (Part 5 model layer 0, instrumented forward == the module):

| Tokens | Total | router GEMM | softmax + top-k | dispatch | expert FFNs | combine |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (decode, B 1) | 206 µs | 2% | 3% | 10% | 50% | 34% |
| 8 | 862 µs | 1% | 3% | 5% | 46% | 45% |
| 512 | 3,946 µs | 1% | 2% | 4% | 65% | 28% |
| 4,096 (prefill) | 9,636 µs | 0% | 4% | 5% | 73% | 16% |

**Real routing and EP = 4** (300 held-out documents, 59,501 tokens, 119,002 assignments per layer):

| Layer | Expert load (uniform 12.5%) | Hot / mean | Remote assignments | Device load | Dropped at capacity 1.0 / 1.25 / 2.0 |
|---:|---|---:|---:|---|---|
| 0 | 20.3 13.6 18.7 4.7 7.9 12.4 7.2 15.1 | 1.63× | 75.1% | 34 / 23 / 20 / 22% | 18.4 / 8.1 / 0.0% |
| 1 | 9.6 12.0 10.7 7.5 15.8 16.0 13.0 15.5 | 1.28× | 74.8% | 22 / 18 / 32 / 28% | 11.0 / 1.8 / 0.0% |
| 2 | 7.9 18.2 13.2 12.5 10.7 7.9 10.7 19.0 | 1.52× | 75.1% | 26 / 26 / 19 / 30% | 13.6 / 6.1 / 0.0% |
| 3 | 15.1 11.6 12.0 10.1 7.2 12.8 16.2 14.8 | 1.30× | 75.0% | 27 / 22 / 20 / 31% | 10.3 / 2.0 / 0.0% |

All-to-all per token and MoE layer: 2 assignments × 75% remote × 256 × 2 bytes × 2 (dispatch + combine) = 1,536 bytes here; for Qwen3.6 with EP 4 (top-8, d 2048, bf16): 48 KiB per token per layer, 1.88 MiB over 40 layers.

**Auxiliary-loss-free balancing** on the trained layer-0 router (sigmoid of its scores, bias +1e-3 · sign(mean load − load) per update, the bias used only for selection): load max / min 20.3% / 4.7% → 15.0% / 9.6% after 50 updates → **12.6% / 12.4%** after 100; bias within ±0.073; 40.5% of the tokens change one of their two experts; the gating weights still come from the unbiased scores.

![part7 exp05 advanced MoE](../figures/part7_exp05_advanced_moe.png)

Findings:
- **Dispatch → compute → combine is the whole MoE**, and written out by hand it reproduces the module exactly; the lesson's router example (0.6 / 0.4 on experts 2 and 4) holds to 1e-8.
- **At decode, the experts are not the bottleneck.** With 1–8 tokens, combine and dispatch take 44–50% of the layer's time and the expert FFNs only about half; at 4,096 tokens the FFNs take 73%. Small-batch MoE decode is bound by data movement and launches, as the lesson expects.
- **Grouped GEMM has no single winner.** For decode-sized groups one padded batched GEMM is 6× faster than 8 separate calls despite 50% padding; for prefill-sized groups the 8 separate GEMMs win (7.1 vs 20.3 ms) because padding doubles the work. A real grouped-GEMM kernel avoids both the launches and the padding.
- **Real routing is uneven**: the hottest expert gets 1.3–1.6× the mean, a device under EP 4 up to 34% of the work instead of 25%, and capacity factor 1.0 drops 10–18% of the assignments (1.25 still drops 2–8%; 2.0 none).
- **EP sends most tokens away**: with 4 devices 75% of the assignments are remote, as for uniform placement; for a Qwen3.6-sized model that is about 1.9 MiB of all-to-all traffic per token across the 40 layers, the "new bottleneck" of the lesson.
- **Bias-based balancing works in about 100 updates** and needs no loss term, but it works by re-routing: 40% of the tokens change an expert, so in real training the model adapts to the bias over time.
- **Qwen3.5 and Qwen3.6 share one architecture**: the lesson's caution was warranted, and the configs settle it.

## Next: [Part 7 / Phase 06 — MTP and Speculative Decoding](part7_phase06_mtp_speculative.md)

[Phase 06](part7_phase06_mtp_speculative.md): the MTP half: sequential vs parallel multi-token prediction, the MTP loss and its shifts, joint training, and MTP as the draft model of speculative decoding.
