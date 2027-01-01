**English** | [中文](../chinese/part7_phase02_deepseek_architecture.md)

# Part 7 / Phase 02 — DeepSeek Architecture Deep Dive: DeepSeekMoE and MLA

> Experiment: [`part7_exp02_deepseek.py`](../../experiments/part7_phase2_deepseek/part7_exp02_deepseek.py), output: [`part7_exp02_deepseek.log`](../../result_logs/part7_exp02_deepseek.log).
> This is the lesson's **Part 7 Phase 2**, the first phase of Track A (MiniDeepSeek). New shared code: [`minigpt/deepseek.py`](../../minigpt/deepseek.py): `MLA` (latent KV cache, decoupled RoPE, an `absorb` switch), `DeepSeekMoE` (fine-grained routed experts, shared experts, softmax + aux-loss or DeepSeek-V3's sigmoid + bias routing) and `make_minideepseek`, which swaps them into ModernGPT's blocks with the same interfaces as GQA and SwiGLU.

Goal: evolve MiniGPT's dense Transformer step by step into a DeepSeek-style architecture. [Phase 01](part7_phase01_architecture_evolution.md) fixed the two tracks: MiniDeepSeek (MLA + DeepSeekMoE + reasoning RL) and MiniQwen (GDN + hybrid attention + MoE + reasoning training). This phase is about MiniDeepSeek: why DeepSeek changes the standard Transformer and which problem each change solves. **When a model grows from hundreds of millions to hundreds of billions of parameters, which parts of the standard Transformer become bottlenecks, and how does DeepSeek remove them?**

## 1. From MiniGPT to DeepSeek: the limits of a standard Transformer

MiniGPT: token embedding (+ position) → 4 × [norm → attention → residual; norm → dense FFN → residual] → final norm → LM head, with `vocab_size 6400, d_model 256, n_layers 4, n_heads 8, d_ff 1024, max_seq_len 512`. Ideal for learning, but at scale three problems appear.

**A. The cost of a dense FFN.** $\text{FFN}(x) = W_2\,\text{GELU}(W_1 x + b_1) + b_2$ has about $P_\text{FFN} = 2 d_\text{model} d_\text{ff}$ parameters; with $d_\text{model} = 4096$, $d_\text{ff} = 14336$ that is $2 \times 4096 \times 14336 = 117.4$ M per layer, and every token goes through all of them.

**B. The KV cache of MHA.** $M_{KV} = 2 L B T H_{kv} D S$ ($L$ layers, $B$ batch, $T$ length, $H_{kv}$ KV heads, $D$ head dim, $S$ bytes per element) grows with context and batch.

**C. Capacity is tied to compute.** In a dense Transformer every FFN parameter works for every token; more capacity means more compute per token.

DeepSeek's two answers: **DeepSeekMoE** raises total capacity while each token activates only part of the experts; **MLA** changes how attention represents K / V, shrinking the KV cache.

## 2. DeepSeekMoE: one huge dense FFN split into selectable experts

**Dense vs MoE.** A dense FFN $y = W_2\,\text{SwiGLU}(W_1 x)$ with $d_\text{model} = 256, d_\text{ff} = 1024$ has $2 \times 256 \times 1024 = 524{,}288$ parameters (no bias) and runs the same weights for every token. An MoE has experts $E_1, \dots, E_8$, each with its own FFN, and a router: $p(x) = \text{softmax}(x W_r^\top)$, $I(x) = \text{TopK}(p(x), k)$, $y = \sum_{i \in I(x)} \tilde p_i(x) E_i(x)$. Each token runs only the chosen experts, so total parameters grow without the same growth in active compute.

**Why not ordinary top-k MoE?** DeepSeekMoE adds two designs:

1. **Fine-grained expert segmentation**: cut the experts smaller so the router has more combinations.
2. **Shared experts**: some experts are not routed; every token passes through them, and they learn common knowledge.

Fine-grained: instead of picking 2 of 8 large experts, split them into more small ones and activate more, keeping the expert compute budget about the same:

| Design | Experts | Active | FFN width per expert |
|---|---:|---:|---:|
| ordinary MoE | 8 | 2 | 1024 |
| fine-grained MoE | 32 | 8 | 256 |

With $d_\text{model} = 256$: ordinary $2 \times (2 \times 256 \times 1024) = 1{,}048{,}576$ active FFN parameters, fine-grained $8 \times (2 \times 256 \times 256) = 1{,}048{,}576$: the same, but combined from more, finer experts (a teaching configuration, not DeepSeek-V3's).

**Shared experts.** A token like "Explain how matrix multiplication works." mixes general language and math knowledge; if all knowledge goes through routed experts, several of them relearn the general part. DeepSeekMoE adds shared experts:

$$y = \underbrace{\sum_{i \in \text{Shared}} E_i(x)}_{\text{shared experts}} + \underbrace{\sum_{j \in \text{Routed}} \tilde p_j E_j(x)}_{\text{routed experts}}$$

Shared experts learn general representations, routed experts finer, selectable knowledge; less pressure on the routed experts to duplicate common knowledge. The goal is better expert specialisation, not human-interpretable domains per expert. **DeepSeek-V3**: 1 shared expert, 256 routed, 8 routed active per token, so 9 expert FFN paths per token, very different from the teaching `num_experts=8, top_k=2`.

## 3. MLA: why DeepSeek does not just use GQA

MHA gives every query head its own K / V head, GQA lets several query heads share K / V heads, MQA shares one; GQA's goal is a smaller KV cache. DeepSeek does more than reduce KV heads: **it compresses the K / V information into a low-dimensional latent representation**, Multi-head Latent Attention.

**The MHA cache.** With $B = 2, T = 512, H = 8, D = 32$: $K, V$ are `[2, 8, 512, 32]`; per token $2 \times H \times D = 512$ elements, 1,024 bytes per layer in BF16, 4,096 bytes over 4 layers (example model only).

**Compress, then recover.** Instead of $K = XW_K$, $V = XW_V$: $c_t^{KV} = W^{DKV} h_t$ (down-projection to the KV latent), $k_t^C = W^{UK} c_t^{KV}$, $v_t^C = W^{UV} c_t^{KV}$ (key and value up-projections). **At inference the cache holds $c_t^{KV}$, not every head's expanded K and V.** Two paths: the cache path (hidden state → KV down-projection → latent cache) and the attention path (latent cache → K / V up-projection → attention). The cached width goes from $2HD$ to about $d_c^{KV} + d_\text{rope}$, with $d_\text{rope}$ a separately stored RoPE key.

**Why RoPE is handled separately.** Standard attention rotates Q and K: $Q' = \text{RoPE}(Q)$, $K' = \text{RoPE}(K)$. If the rotated K were compressed into the latent, position encoding and low-rank compression would interact. DeepSeek uses **decoupled RoPE**: $q_i = [q_i^C; q_i^R]$, $k_i = [k_i^C; k^R]$, content parts plus RoPE parts, with

$$s_{ij} = \frac{(q_i^C)^\top k_j^C + (q_i^R)^\top k_j^R}{\sqrt{d_h + d_h^R}}$$

Each head has its own content query / key; the RoPE key can be shared by all heads. The model keeps both the latent-cache saving and RoPE's relative position.

**Tensor shapes.** Teaching MiniDeepSeek (our choice, not DeepSeek-V3's): `d_model 256, n_heads 8, head_dim 32, kv_lora_rank 64, q_lora_rank 64, rope_dim 8`, $X$ `[2, 512, 256]`:

| Step | Computation | Shape |
|---|---|---|
| 1 KV down-projection | $c^{KV} = XW^{DKV}$, `[2, 512, 256] × [256, 64]` | `[2, 512, 64]`, **cached** |
| 2 KV up-projection | $K^C = c^{KV}W^{UK}$, $V^C = c^{KV}W^{UV}$ | `[2, 512, 8, 32]` each, recovered, not cached |
| 3 RoPE key | $K^R = \text{RoPE}(XW^{KR})$ | `[2, 512, 8]`, shared by the heads |
| 4 query | $c^Q = XW^{DQ}$ `[2, 512, 64]` → $Q^C$ `[2, 512, 8, 32]`, $Q^R$ `[2, 512, 8, 8]` | $Q = [Q^C; Q^R]$, $K = [K^C; K^R]$: `[2, 512, 8, 40]` |
| 5 attention | heads first: $Q, K$ `[2, 8, 512, 40]` | scores `[2, 8, 512, 512]`, $O$ `[2, 8, 512, 32]` → `[2, 512, 256]` → output projection |

**How much smaller?** MHA caches $2 \times 8 \times 32 = 512$ elements per token, MLA $64 + 8 = 72$: $72 / 512 = 14.06\%$, 7.11× fewer, 85.9% saved. This counts cached elements; it does not mean decode latency improves 7.11×.

**Absorption.** If every decode step re-expanded the whole latent cache into K / V, MLA would add a lot of compute. DeepSeek's key optimisation reorders the products by associativity. With $K^C = c^{KV} W^{UK}$:

$$Q^C (K^C)^\top = Q^C (W^{UK})^\top (c^{KV})^\top = \underbrace{Q^C (W^{UK})^\top}_{\widetilde Q} (c^{KV})^\top, \qquad A V^C = A (c^{KV} W^{UV}) = (A c^{KV}) W^{UV}$$

Project the query into the latent space, score it against the latent cache, and apply $W^{UV}$ after the weighted sum: K and V need not be expanded. The actual kernel order, fusion and speed depend on layout, batch, length and hardware; a valid reordering is not automatically faster.

## 4. One DeepSeek-style block

```text
input hidden state X
  → RMSNorm → Multi-head Latent Attention (KV compression + decoupled RoPE + absorption) → residual add
  → RMSNorm → DeepSeekMoE (shared experts + fine-grained routed experts)                 → residual add
  → output hidden state
```

**MLA solves attention's memory-representation problem; MoE solves the FFN's parameter / compute-allocation problem.** They are not alternatives; they combine in one block.

## 5. GPU / XPU execution

**DeepSeekMoE.** With $B = 8, T = 512, d = 256$: $X$ `[8, 512, 256]` → `[4096, 256]`, router `[4096, E]`, top-k indices `[4096, k]`, then router GEMM → top-k selection → token dispatch → expert grouping → grouped GEMM → token combine.

| Resource | MoE kernel concern |
|---|---|
| DPAS | expert FFN GEMMs |
| GRF | expert tiles and accumulators |
| SLM | data sharing within a workgroup |
| subgroup | router, reductions, index cooperation |
| global memory | expert weights, token buffers |
| memory bandwidth | dispatch and gather / combine |

An expert is not a workgroup: one expert can be computed by many workgroups, and one kernel can serve several experts.

**MLA** changes the decode workload, not just the cache size. MHA decode: $Q_\text{new}$ `[B, H, 1, D]`, $K_\text{cache}, V_\text{cache}$ `[B, H, T, D]`. MLA decode: $c^{KV}_\text{new}$ `[B, d_c]`, $C^{KV}_\text{cache}$ `[B, T, d_c]`, $K^R_\text{cache}$ `[B, T, d_rope]`; the new latent is appended and the query attends over the latent cache. Possible kernel directions: contiguous latent-cache reads, fusing the query projection with absorption, a separate RoPE branch, online softmax for the scores, fewer decompression intermediates, controlled GRF pressure. These are directions to study; not every Xe MLA kernel works this way.

## 6. How to build MiniDeepSeek

Do not add MLA and DeepSeekMoE at once; three versions, each answering one question:

| Version | Attention | FFN | Question |
|---|---|---|---|
| MiniDeepSeek-v0 | MHA | dense | baseline |
| MiniDeepSeek-v1 | MHA | DeepSeekMoE | expert specialisation |
| MiniDeepSeek-v2 | MLA | DeepSeekMoE | KV compression + MoE |

The lesson's first config: `vocab_size 6400, max_seq_len 1024, d_model 256, n_layers 4, n_heads 8, d_ff 1024`, DeepSeekMoE `num_routed_experts 8, num_shared_experts 1, top_k 2`, MLA `kv_lora_rank 64, q_lora_rank 64, rope_dim 8`: a mini model for studying the design principles, not a scaled-down DeepSeek-V3. Suggested layout `models/minideepseek/{config, model, transformer_block, attention/{mha, mla, rope}, moe/{router, expert, shared_expert, deepseek_moe}, cache/mla_cache}.py` (here: one module, [`minigpt/deepseek.py`](../../minigpt/deepseek.py)). Three checks: **correctness** (MLA equals a reference that expands K / V), **memory** (KV cache per token for MHA, GQA, MLA), **performance** (prefill and decode measured separately, not just theoretical FLOPs).

## 7. Summary

**DeepSeekMoE, parameter-capacity optimisation**: fine-grained experts + shared experts + top-k routing: how to raise total parameters while controlling the compute each token activates. **MLA, KV-cache optimisation**: low-rank KV compression + decoupled RoPE + absorption: how to keep multi-head attention's expressiveness while cutting the decode KV-cache memory.

## 8. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Pretraining runs: the Part 4 Phase 2 setup (12,093 packed chunks of 512 tokens of MiniMind text, 1,500 steps × batch 8, AdamW 3e-4 with warm-up and cosine, bf16 autocast, aux coefficient 0.01, held-out loss on 300 unseen documents). All runs keep MiniGPT's embedding, norms and 4 layers; MHA = 8 KV heads. MoE designs keep the total and active expert width equal: 8 × 1024 = 32 × 256 = (1 + 31) × 256 in total, 2 × 1024 = 8 × 256 = (1 + 7) × 256 active.

| Run | Parameters | Active | KV bytes / token | Held-out loss | Expert load max / min (uniform) | Time |
|---|---:|---:|---:|---:|---|---:|
| v0: MHA + dense SwiGLU 1024 | 5.84 M | 5.84 M | 4,096 | 4.455 | — | 9.4 min |
| MHA + dense 2048 (same active FFN as the MoEs) | 8.98 M | 8.98 M | 4,096 | 4.346 | — | 7.0 min |
| MHA + MoE 8 × 1024, top-2 | 27.86 M | 8.99 M | 4,096 | 4.229 | 14.9% / 10.5% (12.5%) | 19.2 min |
| MHA + fine-grained 32 × 256, top-8 | 27.89 M | 9.01 M | 4,096 | **4.221** | 4.7% / 2.0% (3.1%) | 29.4 min |
| **v1**: MHA + DeepSeekMoE, 1 shared + 31 × 256, top-7 | 27.89 M | 9.01 M | 4,096 | 4.282 | 5.2% / 2.1% (3.2%) | 29.0 min |
| v1 with V3 routing: sigmoid + bias, no aux loss | 27.89 M | 9.01 M | 4,096 | 4.298 | **3.8% / 2.7%** (3.2%) | 25.7 min |
| MLA + dense 1024 | 5.40 M | 5.40 M | **576** | 4.544 | — | 12.6 min |
| **v2**: MLA + DeepSeekMoE | 27.45 M | 8.58 M | **576** | 4.281 | 4.7% / 2.3% (3.2%) | 32.9 min |

Ablations on the trained models (held-out loss increase):

| Model | Disable the busiest 1/8 of routed experts | Disable the busiest 1/4 | Remove the shared expert | Remove the busiest single routed expert |
|---|---:|---:|---:|---:|
| MoE 8 × 1024, top-2 | +0.332 | +0.499 | — | — |
| fine-grained 32 × 256, top-8 | +0.062 | +0.192 | — | — |
| v1 DeepSeekMoE | +0.050 | +0.145 | **+0.177** | +0.007 |

![part7 exp02 DeepSeek](../figures/part7_exp02_deepseek.png)

| Section | Measured |
|---|---|
| §1 | the lesson's 2 × 4096 × 14336 = 117,440,512 = 117.4 M (SwiGLU: 176.2 M); MiniGPT KV cache 4,096 B / token with MHA, 1,024 with GQA 2 |
| §2 | 2 × (2 × 256 × 1024) = 8 × (2 × 256 × 256) = 1,048,576 active; with SwiGLU experts all three designs have 6.29 M expert parameters and 1.58 M active per layer, but 28 vs 10,518,300 vs 2,629,575 possible expert combinations. Two shared experts summed equal one SwiGLU of twice the width (3.0e-8), so shared experts are one wide MLP. The lesson's config (1 shared + 8 × 1024, top-2) activates 2.36 M, 50% more than the others. DeepSeek-V3: 1 + 8 of 256 experts, sigmoid scores, 8 groups / top-4, `noaux_tc`, routed scaling 2.5 |
| §3 | every shape of the lesson's walk-through, measured: c_KV `[2, 512, 64]`, K^C / V^C `[2, 8, 512, 32]`, K^R `[2, 512, 8]`, c^Q `[2, 512, 64]`, Q^C `[2, 8, 512, 32]`, Q^R `[2, 8, 512, 8]`, scores `[2, 8, 512, 512]`, O `[2, 8, 512, 32]` → `[2, 512, 256]`; cache tensors `[2, 512, 64]` + `[2, 512, 8]` = 72 elements per token (14.06%, 7.11×). In float64 the absorbed form and 24-token prefill + 16 decode steps on the latent cache equal the expanded reference to **5.6e-16**. Rotating the content key instead (coupled RoPE) makes the absorbed scores **88.8%** wrong; unrotated, they match to 5.3e-15. One layer, one decode step: absorption cuts FLOPs 28–31× (547 → 18 MFLOP at 8,192 tokens) but time only 1.05–1.32× on this CPU. MLA has 153,728 attention parameters per layer vs 262,144 (MHA) and 163,840 (GQA 2) |
| §4 | MiniDeepSeek-v2 (teaching config): 27.45 M parameters, 8.58 M active per token (31%) |
| §5 | DeepSeekMoE dispatch of `[4096, 256]`: router `[4096, 31]`, indices `[4096, 7]`, 28,672 assignments, per-expert GEMM M between 852 and 1,015 (random init); the shared expert is one GEMM with M = 4,096 |
| §7 | decode at batch 1, fp32, dense FFN: TPOT at 2,048 cached tokens MHA 3.13 ms, GQA 4.11 ms, MLA expanded 4.58 ms, MLA absorbed 4.08 ms; TTFT at 2,048 tokens MHA 288 ms, MLA 516–564 ms |

Findings:
- **MoE buys loss at equal active compute.** With the same 1.57 M active FFN parameters per layer, every MoE beats the dense 2048 model (4.221–4.298 vs 4.346) and the v0 baseline (4.455), for 3× the stored parameters and 2–5× the CPU time of this Python dispatch loop.
- **Fine-grained experts spread the knowledge.** Disabling the busiest eighth of the routed experts costs +0.332 with 8 large experts but only +0.062 with 32 small ones (+0.050 with a shared expert): no single expert is critical, as DeepSeekMoE argues. At this size and length, however, finer experts are only marginally better in loss (4.221 vs 4.229).
- **The shared expert carries common knowledge**: removing it (1/32 of the expert weights) costs +0.177, removing the busiest routed expert +0.007. Yet with 1,500 steps on a 5 M-scale model, 1 shared + 31 routed is slightly worse (4.282) than 32 routed (4.221): the benefit reported for DeepSeekMoE is not visible at this scale.
- **DeepSeek-V3's aux-loss-free routing balances best**: sigmoid scores with a per-expert bias nudged by ±1e-3 every step keep all 31 experts between 2.7% and 3.8% (uniform 3.2%) without any auxiliary loss, at the same loss (4.298 vs 4.282).
- **MLA trades a little quality for a 7.1× smaller cache.** With a dense FFN MLA costs +0.089 (4.544 vs 4.455) for 576 instead of 4,096 cache bytes per token; with DeepSeekMoE the difference vanishes (v2 4.281 vs v1 4.282).
- **Absorption is exact but not free here.** It removes 97% of the decode FLOPs, yet on a CPU with tiny matrices the step time barely changes, and both MLA forms are slower than MHA at prefill and decode: the cache saving pays off where decode is bandwidth-bound (large caches, batches, GPUs / XPUs), not on this toy setup.
- **Decoupled RoPE is a necessity, not a detail**: with a rotated content key the reordering $Q^C (W^{UK})^\top (c^{KV})^\top$ is wrong by 89%, because the rotation depends on the key position and sits between $W^{UK}$ and the cached latent.

## Next: [Part 7 / Phase 03 — DeepSeek Reasoning Training](part7_phase03_deepseek_reasoning.md)

Phase 03: DeepSeek reasoning training: why DeepSeek-R1-Zero can start RL directly from a base model, what the cold-start SFT solves, how GRPO improves reasoning trajectories, verifiable rewards (math and code verifiers), rejection sampling that turns RL trajectories back into an SFT dataset, and plugging Part 6's GRPO / CISPO into MiniDeepSeek.
