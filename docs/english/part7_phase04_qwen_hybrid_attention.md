**English** | [中文](../chinese/part7_phase04_qwen_hybrid_attention.md)

# Part 7 / Phase 04 — Qwen Hybrid Attention: Gated DeltaNet + Gated Attention

> Experiment: [`part7_exp04_qwen_hybrid.py`](../../experiments/part7_phase4_qwen_hybrid/part7_exp04_qwen_hybrid.py), output: [`part7_exp04_qwen_hybrid.log`](../../result_logs/part7_exp04_qwen_hybrid.log).
> The first phase of Track B (MiniQwen). It follows the lesson's "Part 7 Phase 5: Qwen Hybrid Attention Architecture": the source notes went from Phase 3 directly to Phase 5, so the Gated DeltaNet deep dive announced as Phase 4 was never given; this repo phase therefore also implements and verifies the Gated DeltaNet that the hybrid architecture needs. New shared code: [`minigpt/qwen.py`](../../minigpt/qwen.py): `GatedDeltaNet` (short convolution, gated delta rule in a recurrent and a chunkwise form, gated output norm), `GatedAttention` (GQA + q / k norm + partial RoPE + output gate) and `MiniQwen` (any `G` / `A` layout, one cache for KV and recurrent states). Both modules, built at Qwen3.6's size, have exactly the tensor shapes of the Qwen3.6-35B-A3B checkpoint ([Phase 01](part7_phase01_architecture_evolution.md)).

The previous stage of the notes introduced **Gated DeltaNet (GDN)**: it compresses the history into a fixed-size matrix state instead of keeping every token's K / V. The key question now: **if GDN handles the history with a fixed-size state, why does Qwen still need full attention? Why not replace every attention block with GDN?** Because the two process information differently: GDN accumulates and updates history efficiently; full attention can directly access the representation of any earlier token. A hybrid architecture balances computational efficiency against long-range retrieval.

## 1. Why hybrid, and not all GDN?

**Full attention keeps the history and retrieves on demand**: every earlier token has its own K / V; the current query compares with all earlier keys; it can access a token from long ago exactly; at decode it reads an ever longer KV cache. **Gated DeltaNet compresses the history into a recurrent state**: no per-token K / V; the delta rule keeps updating a matrix state; decode reads and updates a fixed-size state; but the history is compressed and individual tokens cannot be accessed arbitrarily.

Two kinds of memory: full attention is a database that keeps every original record and can look up any of them; GDN is a continuously updated, compressed memory matrix that stores what it learned from the history but cannot guarantee to reproduce every record. Hence the hybrid: **GDN processes the long history cheaply, full attention periodically provides direct global token-to-token retrieval.**

## 2. Qwen3.6-35B-A3B's block layout

35 B total, 3 B activated parameters, 40 decoder layers, hidden size 2048; every 4 layers form a group, repeated 10 times: GDN, GDN, GDN, full attention, each block followed by its own MoE FFN:

```python
for group in range(10):
    for _ in range(3):
        h = gated_delta_net(h)
        h = moe(h)
    h = gated_attention(h)
    h = moe(h)
```

$40 = 30\ \text{GDN} + 10\ \text{full attention}$. "Gated attention" here is full softmax attention with an output gate, not GDN, despite the similar name.

## 3. The full-attention block: GQA + output gate

| Parameter | Value |
|---|---:|
| query heads | 16 |
| KV heads | 2 |
| head dimension | 256 |
| RoPE dimension | 64 |
| GQA ratio | 8 : 1 |

**GQA.** $X \in \mathbb{R}^{B \times T \times 2048}$ with $B = 2, T = 128$: $Q$ `[2, 128, 16, 256]`, $K, V$ `[2, 128, 2, 256]`; 16 / 2 = 8 query heads share one KV head (Q0–Q7 use KV0, Q8–Q15 KV1): a smaller KV cache with the expressiveness of 16 query heads.

**Attention.** $\text{Attention}(Q, K, V) = \text{softmax}(QK^\top/\sqrt{d_h})V$, $d_h = 256$; each query head has its own scores, logically `[B, H_q, T, T]` = `[2, 16, 128, 128]`; output $O$ `[2, 128, 16, 256]`.

**The output gate.** Qwen also produces a gate, $Z = W_z X$, $O_\text{gated} = O \odot \sigma(Z)$, then $Y = W_o O_\text{gated}$. Attention decides what to read from the history; the gate decides how much of it passes on, adaptively per token. GDN's gates take part in forgetting and updating the state; gated attention's output gate scales the attention result: different concepts.

## 4. State / cache: GDN block vs full-attention block

**Full attention, KV cache.** Elements per token per layer $M_{KV/\text{token}} = 2 H_{kv} D_h = 2 \times 2 \times 256 = 1024$; 10 layers: 10,240; BF16: 20,480 bytes, about 20 KB per token per sequence (without metadata and alignment); at 262,144 tokens $20\,\text{KB} \times 262144 \approx 5$ GB (an order-of-magnitude estimate for one sequence, all KV in BF16).

**GDN, recurrent state.** Head configuration: 16 Q / K heads, 32 V heads, Q / K head dim 128, V head dim 128. One state per V head $S_h \in \mathbb{R}^{128 \times 128}$; 32 heads $S \in \mathbb{R}^{32 \times 128 \times 128}$, $524{,}288$ elements, 2 MB in FP32 per layer and sequence; 30 layers: 60 MB, plus the short-convolution state and runtime overhead.

| | Full attention | GDN |
|---|---|---|
| history | K / V of every token | fixed-size matrix state |
| growth with context | linear | recurrent state does not grow with T |
| retrieval | direct access to earlier K / V | read from a compressed state |
| decode | read the earlier KV | read and update the state |
| cache type | KV cache | recurrent state + conv state |

A state that does not grow with the context still needs memory, and does not keep all the history.

## 5. Prefill vs decode

**Prefill**, e.g. $X$ `[2, 4096, 2048]`: a GDN layer runs Q / K / V projection → short conv → chunkwise delta rule → recurrent state update; a gated-attention layer Q / K / V projection → $QK^\top$ → causal softmax → KV-cache update; then MoE → next block. Full attention can use FlashAttention-style tiling without materialising the $T \times T$ matrix. GDN cannot treat the tokens as independent matrix products, because the state update depends on time, $S_t = f(S_{t-1}, q_t, k_t, v_t)$; running it token by token is a serial bottleneck. Hence the **chunkwise parallel algorithm**: split the sequence into chunks, compute the local token interactions inside a chunk, compute each chunk's transformation of the incoming state, pass the state to the next chunk, and use in-chunk matrix products for parallelism. GDN is not a simple PyTorch for-loop; fast implementations need a dedicated chunkwise kernel.

**Decode**, after 4,096 prompt tokens, one new token ($q_\text{len} = 1$): full attention $Q$ `[B, 1, 16, 256]` reads $K, V$ `[B, 4096, 2, 256]` and appends to the cache; GDN takes $S_{t-1}$ `[B, 32, 128, 128]` and the current token's Q / K / V, performs one delta update $S_t = f(S_{t-1}, q_t, k_t, v_t)$, and the state does not grow from 4,096 to 4,097. Full attention reads an ever longer KV cache per token; GDN updates a fixed-size state; the hybrid does both and keeps two kinds of cache.

## 6. GPU / XPU execution

| Kernel | Main work | Possible mapping |
|---|---|---|
| QKV projection | GEMM | DPAS / matrix engine |
| short conv | depthwise conv | SIMD / vector |
| Q / K normalisation | reduction | subgroup |
| delta state update | matrix-vector + rank-1 update | SIMD / DPAS depending on the tile |
| gated attention | $QK^\top$ + softmax + $PV$ | DPAS + online softmax |
| output gate | elementwise | SIMD |
| MoE routing | top-k | reduction / sort / selection |
| expert GEMM | grouped GEMM | DPAS |

(A mapping by kind of computation, not a statement about Qwen's actual kernels.)

**The GDN decode kernel** for one head, $S$ `[128, 128]`, $k, v, q$ `[128]`: read the state, $\hat v = S^\top k$ (`[128, 128]ᵀ [128] → [128]`); error $e = v - \hat v$; rank-1 update $S' = \alpha S + \beta k e^\top$ ($ke^\top$: `[128, 1] × [1, 128]`); output $o = S'^\top q$ `[128]`. Matrix-vector, rank-1 update, matrix-vector, and no softmax over the history.

**GRF, SLM, subgroups, DPAS.** Keeping a whole `[128, 128]` state in registers may cause high register pressure: tile the state, decide how many rows or columns a subgroup owns, whether a tile stays in registers, and watch for spilling. SLM can share state tiles between subgroups of a workgroup, but copies, barriers and occupancy cost. Subgroups can compute $S^\top k$ cooperatively, each lane owning matrix elements, then reduce. DPAS suits large enough matrix products; the decode update is matrix-vector and rank-1 work, so not everything belongs on DPAS: projections and large tiles → DPAS; small vector work → SIMD; state tiles → GRF use, reuse and memory traffic; prefill → chunkwise matrices for more parallelism. An important difference between GDN kernels and FlashAttention kernels.

## 7. MiniGPT → MiniQwen

Start with a dense MiniQwen to verify GDN and full attention, then add MoE.

**Stage 1, the hybrid block.** Two attention modules, `MiniGDN.forward(x, state) -> (output, new_state)` (Q / K / V projection, short convolution, gated delta rule) and `MiniGatedAttention.forward(x, kv_cache) -> (output, new_kv_cache)` (Q / K / V, GQA, causal softmax, output gate), and `MiniQwenBlock` choosing `MiniGatedAttention` when `(layer_idx + 1) % 4 == 0`, else `MiniGDN`, each with an FFN / MoE.

**Stage 2, the teaching config** (not Qwen's): `vocab_size 6400, max_seq_len 1024, d_model 256, n_layers 8`, hybrid 3 : 1, GDN `4 Q/K heads, 4 V heads, head_dim 32`, full attention `8 Q heads, 2 KV heads, head_dim 32`, dense FFN `d_ff 1024`: layers 0–2 GDN, 3 full attention, 4–6 GDN, 7 full attention.

**Stage 3, MoE FFN** once the hybrid attention works: `attn_out, state = self.attention(x, state)` for GDN or `attn_out, kv_cache = self.attention(x, kv_cache)` for attention; `x = x + attn_out`; `x = x + self.moe(self.ffn_norm(x))`. A real implementation also handles attention norm, residuals, batch / sequence dimensions, cache slots, padding and continuous batching.

## 8. Tests for this phase

| Test | Goal |
|---|---|
| GDN reference | the sequential recurrence matches a PyTorch reference |
| GDN prefill | chunkwise equals token by token |
| attention | GQA equals an ordinary attention reference |
| hybrid | 3 GDN + 1 attention update states and caches correctly |

Two inference scenarios: **prefill** a 1,024-token prompt through all 8 layers and check the GDN recurrent states, the GDN convolution states and the full-attention KV cache; **decode** one token and check that the GDN states are updated in place, the KV length grows by 1, and the logits are `[B, 1, vocab_size]`. Above all, check that the state after the last prefill token hands over correctly to the first decode token, one of the easiest places for a hybrid model to go wrong.

## 9. Summary

| | MiniDeepSeek | MiniQwen |
|---|---|---|
| attention | MLA | GDN + gated attention |
| memory | compressed KV latent | recurrent state + KV cache |
| FFN | DeepSeekMoE | MoE |
| attention compute | compressed full attention | linear + full attention |
| decode | read the compressed KV | state update + KV read |
| main optimisation | KV-cache compression | hybrid-attention efficiency |

## 10. What `minigpt/qwen.py` implements

Following Qwen's layer structure (tensor names as in its checkpoint):

- **Gated DeltaNet**: `q, k, v = SiLU(causal depthwise conv1d(x W_qkv))` (kernel 4, with a conv state for decode); q and k L2-normalised per head, q scaled by $1/\sqrt{d_k}$; $\beta_t = \sigma(x W_b)$; decay $\alpha_t = e^{g_t}$, $g_t = -e^{A_\text{log}}\,\text{softplus}(x W_a + b_{dt})$; $S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - \alpha_t S_{t-1}^\top k_t)^\top$, $o_t = S_t^\top q_t$; $y = W_o(\text{RMSNorm}(o) \odot \text{SiLU}(x W_z))$. The state is computed in fp32.
- **Chunkwise form** (prefill): with $\gamma_t$ the decay product since the chunk start and $u_t$ the value actually written, $S_t = \gamma_t S_0 + \sum_{s \le t} (\gamma_t/\gamma_s) k_s u_s^\top$; the written values of a chunk solve the unit lower-triangular system $(I + A)U = \beta V - (\beta\gamma) K S_0$ with $A_{ts} = \beta_t (\gamma_t/\gamma_s)\, k_t \cdot k_s$ for $s < t$; outputs $o_t = \gamma_t S_0^\top q_t + \sum_{s \le t} (\gamma_t/\gamma_s)(q_t \cdot k_s) u_s$; the state passes to the next chunk.
- **Gated attention**: `q_proj` returns query and gate per head, per-head RMSNorm on q and k, RoPE on the first 64 of 256 dims, GQA, $y = W_o(\text{attention} \odot \sigma(\text{gate}))$.

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Pretraining: the setup of [Phase 02](part7_phase02_deepseek_architecture.md) (MiniMind text, packed 512-token chunks, 1,500 steps × batch 8, AdamW 3e-4, held-out loss on 300 documents). All three models have the teaching config (8 layers, d 256, dense SwiGLU 1024, tied embedding) and differ only in the layout. Decode: batch 1, fp32, median of 20; cache bytes at 2 bytes per element.

| Model | Parameters | Held-out loss | Train time | TPOT at 512 / 4,096 | Cache at 512 / 4,096 tokens |
|---|---:|---:|---:|---:|---:|
| all gated attention `AAAAAAAA` | 9.77 M | **4.311** | 11.7 min | 4.55 / 7.88 ms | 1,024 / 8,192 KiB |
| **MiniQwen hybrid `GGGAGGGA`** | 9.40 M | 4.397 | 16.0 min | 4.85 / **5.29 ms** | 318 / **2,110 KiB** (KV 2,048 + state 62) |
| all GDN `GGGGGGGG` | 9.27 M | 4.520 | 16.4 min | 4.11 / 4.10 ms | 82 / 82 KiB |

Qwen3.6-35B-A3B, from its config and checkpoint:

| | Value |
|---|---|
| layout | `GGGA` × 10: 30 GDN + 10 gated attention, MoE in all 40 layers |
| our `GatedAttention(2048, 16, 2, 256, rotary 64)` | `q_proj [8192, 2048]`, `k_proj` / `v_proj [512, 2048]`, `o_proj [2048, 4096]`, `q_norm` / `k_norm [256]` = checkpoint; 27,263,488 parameters |
| our `GatedDeltaNet(2048, 16, 32, 128, 128)` | `in_proj_qkv [8192, 2048]`, `in_proj_z [4096, 2048]`, `in_proj_b` / `in_proj_a [32, 2048]`, `conv1d [8192, 1, 4]`, `A_log` / `dt_bias [32]`, `norm [128]`, `out_proj [2048, 4096]` = checkpoint; 33,718,464 parameters |
| KV cache | 1,024 elements per token per layer; 20,480 B per token; 5.00 GiB at 262,144 tokens (20 GiB if all 40 layers were full attention) |
| GDN state | S `[32, 128, 128]` = 2.0 MiB fp32 per layer, 60 MiB for 30 layers, + conv state `[8192, 3]` 48 KiB per layer (1.41 MiB) |
| per generated token | 30 GDN layers move 120 MiB of state (read + write); the KV read of the 10 attention layers is larger only beyond **6,144** cached tokens |

![part7 exp04 Qwen hybrid](../figures/part7_exp04_qwen_hybrid.png)

| Section | Measured |
|---|---|
| §1 | N key / value pairs written into one 32 × 32 delta-rule state and read back: relative error 0.267 / 0.484 / 0.718 / 0.954 / 1.189 for N 8 / 16 / 32 / 64 / 128 with random unit keys; with orthogonal keys (N ≤ 32) exact (4e-16); the state's rank is min(N, 32). Softmax attention over the cached pairs: error ≤ 0.001 for every N |
| §3 | X `[2, 128, 2048]` → q_proj `[2, 128, 16, 512]` = query + gate `[2, 128, 16, 256]`; K, V `[2, 128, 2, 256]`; scores `[2, 16, 128, 128]`; O `[2, 128, 16, 256]`; query head → KV head `[0]*8 + [1]*8`; RoPE on 64 of 256 dims |
| §5 | chunkwise (chunk 16 / 64 / 128) vs token by token, float64, T 512: outputs ≤ 3.9e-16, final state ≤ 2.0e-15; chunkwise prefill 12–15× faster (T 4,096: 289.5 → 24.0 ms); MiniQwen: 64-token chunkwise prefill + 16 recurrent decode steps = one forward of 80 tokens to 1.7e-13 |
| §6 | our recurrent kernel equals Qwen's order ($e = v - \alpha S^\top k$) exactly; the lesson's order ($e = v - S^\top k$, then $\alpha S + \beta k e^\top$) differs unless $\alpha = 1$. Per head and token 131,072 FLOPs for 128 KiB of state traffic: 1.0 FLOP / byte, bandwidth-bound |
| §7 | MoE FFN (1 shared + 15 routed × 256, top-3) swapped into MiniQwen: 28.3 M parameters, forward `[2, 32, 6400]`, attention unchanged |
| §8 | the four tests: GDN recurrence vs the explicit one-head kernel 0.0; chunkwise vs token by token 2.2e-16; gated GQA vs `scaled_dot_product_attention` 1.9e-16; trained hybrid, prefill 1,024 tokens: 6 states `[1, 4, 32, 32]` + conv states `[1, 384, 3]`, KV caches of length 1,024; decode 1: all states changed, same shapes, KV length 1,025, logits `[1, 1, 6400]`; hand-off vs one forward of 1,025 tokens 4.8e-6 (fp32) |

Findings:
- **A state has a hard capacity; a cache does not.** A 32 × 32 delta-rule state stores at most 32 independent associations (its rank), exactly when the keys are orthogonal, with growing interference otherwise (0.27 relative error already at 8 random keys); softmax attention over the cached pairs retrieves every one of 128 almost exactly. This is the lesson's "database vs compressed memory".
- **Quality follows the share of full attention.** On the same data all-attention reaches 4.311, the 3 : 1 hybrid 4.397, all-GDN 4.520: two attention layers out of eight recover 59% of the gap between GDN and full attention.
- **The cache follows the other way.** At 4,096 tokens the hybrid needs 2,110 KiB (3.9× less than all-attention, 8,192 KiB), all-GDN a constant 82 KiB; decode TPOT 5.29 vs 7.88 ms for all-attention, 4.10 ms for all-GDN, and GDN's TPOT does not grow with the context. For Qwen3.6 the hybrid layout means 5 GiB instead of 20 GiB of KV at 262 K tokens.
- **Our modules are Qwen's layers.** At Qwen3.6's size both modules have every tensor shape of the checkpoint, and their parameter counts equal Phase 01's formulas (27.26 M and 33.72 M).
- **Chunkwise prefill is exact and much faster.** The triangular-solve chunk form equals the token-by-token recurrence to 1e-15 and is 12–15× faster on CPU; the prefill → decode hand-off of states and KV caches is exact.
- **GDN decode is a memory-bound kernel.** 1 FLOP per byte of state: it needs tiling and register / SLM management, not DPAS. For Qwen3.6 the 120 MiB of state traffic per token cost more than reading the KV cache up to about 6 K tokens of context; the hybrid pays off at long contexts.
- **The lesson's decode formula puts the decay in the wrong place**: it computes the error against the undecayed state; Qwen / the Gated DeltaNet paper decay first. The two agree only without forgetting ($\alpha = 1$).
- **Training is slower on this CPU**: 16 min for the GDN models vs 11.7 min for all-attention at T = 512, because the chunk loop and triangular solves are Python-level; on GPUs / XPUs this is what dedicated chunkwise kernels are for.

## Next: [Part 7 / Phase 05 — Advanced MoE](part7_phase05_advanced_moe.md)

Phase 05 and 06: advanced MoE, then MTP: routers (top-k, expert selection, routing weights), shared vs routed experts, fine-grained experts and grouped GEMM, expert parallelism and token dispatch / combine, multi-token prediction, speculative decoding with MTP, and MoE dispatch, grouped GEMM and communication on Intel XPU.
