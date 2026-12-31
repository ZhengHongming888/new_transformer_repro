**English** | [中文](../chinese/part7_phase01_architecture_evolution.md)

# Part 7 / Phase 01 — Architecture Evolution: MiniGPT vs DeepSeek-R1 vs Qwen3.6

> Experiment: [`part7_exp01_architecture.py`](../../experiments/part7_phase1_architecture/part7_exp01_architecture.py), output: [`part7_exp01_architecture.log`](../../result_logs/part7_exp01_architecture.log).
> This is the lesson's **Part 7 Phase 1**. The real models are read from their published `config.json` files and from the tensor shapes in their safetensors headers (fetched by [`scripts/fetch_part7_model_shapes.py`](../../scripts/fetch_part7_model_shapes.py), no weights downloaded), stored in [`configs/`](../../experiments/part7_phase1_architecture/configs/).

Part 7 turns MiniGPT into the starting point of **two separate evolution tracks of an advanced reasoning model**:

- **Track A, a DeepSeek-style reasoning model**: DeepSeek-R1's reasoning recipe: long chain-of-thought, reinforcement learning, GRPO, and how RL gradually teaches a model to reason.
- **Track B, a Qwen-style advanced model**: Qwen3.6's architecture: hybrid attention, Gated DeltaNet (GDN), GQA, MoE, long context and efficient inference, combined with reasoning training.

Three questions: what do DeepSeek-R1 and Qwen3.6 add to and change in our MiniGPT? Which changes belong to the model architecture, which to the training algorithm, which to the inference system? Can we really evolve two models, `MiniDeepSeek` and `MiniQwen`, from our MiniGPT? Yes, at teaching and research scale, and it is worth doing; but scaling the 256-wide, 4-layer MiniGPT up does not make it DeepSeek-R1 or Qwen3.6. Real evolution changes the architecture, the data, the objective, the RL algorithm and the inference system together.

## 1. A reasoning model is not a new kind of Transformer

Parts 1–5 built, trained and deployed the model; Part 6 added preference alignment and RL. Part 7 asks how an ordinary autoregressive language model, by evolving its architecture and its training, becomes a model that reasons. Two independent but combinable dimensions:

| Dimension A: model architecture | Dimension B: reasoning capability |
|---|---|
| how the model represents, stores and processes context, and how much compute each token gets | which behaviour the model learns, and how its reasoning improves |
| dense Transformer, GQA / MLA, Gated DeltaNet, MoE, multi-token prediction | reasoning SFT, long CoT, verifiable rewards, GRPO / PPO / CISPO, rejection sampling / distillation |

**A MiniGPT can become an elementary reasoning model without any architecture change**: MiniGPT → reasoning SFT → GRPO → reasoning MiniGPT (exactly what Part 6 Phase 05 did). Learning Qwen3.6's GDN, hybrid attention and MoE, however, means changing the architecture; hence the two tracks.

## 2. DeepSeek-R1: the point is how reasoning is trained

DeepSeek-R1 is not a newly designed "reasoning Transformer". Its base is **DeepSeek-V3**: V3 provides a strong MoE backbone, and R1 gives it stronger reasoning through dedicated multi-stage training.

| Component | DeepSeek-V3 / R1 backbone |
|---|---|
| model type | decoder-only Transformer |
| architecture | MoE |
| total parameters | 671 B |
| activated parameters | 37 B per token |
| attention | Multi-head Latent Attention (MLA) |
| FFN | DeepSeekMoE |
| experts | 256 routed + shared expert |
| context | up to 128 K |
| extra objective | multi-token prediction |

**MLA.** Standard MHA / GQA caches the K / V tensors computed from $Q = XW_Q$, $K = XW_K$, $V = XW_V$. MLA compresses the K / V information into a small latent representation and recovers what attention needs from it, which cuts the KV-cache storage: the same goal as GQA, different mathematics (Phase 02).

**DeepSeekMoE.** Part 4's MoE is $y = \sum_{i \in \text{TopK}} \tilde p_i E_i(x)$. DeepSeekMoE adds fine-grained experts, finer routing and shared experts; it is more than replacing one FFN by several independent experts.

**Training.** Two versions: **DeepSeek-R1-Zero** starts from DeepSeek-V3-Base and runs large-scale RL directly, without a conventional SFT cold start. **DeepSeek-R1** adds cold-start data, reasoning RL, rejection sampling, SFT and further RL for better reasoning and output quality:

```text
DeepSeek-V3 base model (pretrained MoE backbone)
  → cold-start reasoning SFT (readable, coherent reasoning format)
  → reasoning RL with GRPO (math / coding / verifiable rewards)
  → rejection sampling + SFT (filter high-quality reasoning trajectories)
  → final RL (reasoning quality + helpfulness + alignment)
  → DeepSeek-R1-style reasoning model
```

What GRPO gradually teaches: not to rush to an answer but to try several paths, to find mistakes in the current reasoning, to re-check a calculation or code, and, once an answer is right, which trajectories were valuable. This does not mean self-awareness; the training objective shifts the generation policy towards more effective reasoning behaviour. The R1 paper reports reflection and verification behaviour emerging during RL.

## 3. Qwen3.6: the point is how the architecture evolves

Qwen3.6 is the other route: an architecture that keeps the model's ability while lowering the cost of long contexts and inference. The object of study is **Qwen3.6-35B-A3B**, an MoE model with 35 B total and about 3 B activated parameters.

| Component | MiniGPT (lesson) | Qwen3.6-35B-A3B |
|---|---|---|
| backbone | dense Transformer | hybrid Transformer |
| hidden size | 256 | 2048 |
| layers | 4 | 40 |
| attention | standard MHA | GDN + gated attention |
| KV strategy | full KV cache | hybrid state + KV cache |
| attention heads | 8 Q heads | 16 Q / 2 KV in full attention |
| FFN | dense FFN | MoE |
| experts | none | 256 routed + 1 shared |
| active experts | — | 8 routed + 1 shared |
| context | 512 | 262,144 native |
| MTP | no | yes |

Layout: $10 \times [\,3 \times (\text{GDN} \to \text{MoE}) + 1 \times (\text{GatedAttention} \to \text{MoE})\,]$: in every 4 blocks, 3 use Gated DeltaNet, 1 uses gated attention, each followed by an MoE FFN. Gated attention uses GQA with 16 query heads, 2 KV heads, head dimension 256; GDN uses its own Q/K and V head configuration.

**Why GDN + gated attention?** Standard attention $O = \text{softmax}(QK^\top/\sqrt{d_k})V$ costs about $O(T^2 D)$ for a sequence of length $T$, which explodes from 512 to 128 K tokens. Gated DeltaNet belongs to the linear-attention / recurrent sequence-modelling family: it keeps a state updated token by token instead of attending over the full K / V history, roughly $S_t = f(S_{t-1}, k_t, v_t, \text{gate}_t)$, $o_t = g(S_t, q_t)$ (the exact delta rule, gates and multi-head form come in Phase 04). GDN handles the long history efficiently; gated attention keeps explicit token-to-token interaction; the hybrid gets both. **GDN is not softmax attention, and its state is not just a smaller KV cache**: it has its own state layout, update rule and kernels.

**Execution.** For a sequence of 8,192 tokens a full-attention block attends over the historical K / V and needs a KV cache; a GDN block mainly updates and reads a recurrent state:

| | Full attention | GDN |
|---|---|---|
| history | KV cache | recurrent state |
| main compute | $QK^\top$ + $PV$ | state update + read |
| long sequence | quadratic attention work | linear recurrent work |
| decode | reads the historical KV | updates / reads the state |
| kernel challenge | attention tiling, online softmax | state update, memory layout |

On Intel Xe: DPAS for the attention and expert GEMMs; GRF for Q / K / V, state and accumulators; SLM for sharing and local reductions within a workgroup; subgroups for cooperative attention, state update and reductions; global memory for the KV cache, GDN state, expert weights and token dispatch. Whether a kernel actually uses DPAS or SLM depends on its implementation and data types, not on the architecture alone.

## 4. Three models side by side

| | Our MiniGPT | DeepSeek-R1 | Qwen3.6-35B-A3B |
|---|---|---|---|
| core goal | learn the basic LLM | strengthen complex reasoning | efficient general model + reasoning |
| backbone | dense Transformer | DeepSeek-V3 MoE | hybrid Transformer |
| attention | MHA | MLA | GDN + GQA |
| FFN | dense FFN | DeepSeekMoE | MoE |
| routing | none | fine-grained MoE routing | top-k MoE |
| position | learned / RoPE, depending on the implementation | RoPE variants with MLA | RoPE in gated attention |
| KV cache | standard | MLA compressed KV representation | full-attention KV + GDN state |
| training | pretraining | pretraining + multi-stage SFT / RL | pretraining + post-training |
| reasoning RL | DPO / PPO / GRPO / CISPO exercises | GRPO | post-training pipeline |
| MTP | no | yes | yes |
| context | 512 | 128 K | 262 K native |

DeepSeek and Qwen differ not only in attention but in the whole architecture, memory representation and compute allocation: DeepSeek centres on MLA + DeepSeekMoE + reasoning RL, Qwen3.6 on GDN + gated attention + MoE + multi-token prediction.

## 5. Can our MiniGPT evolve into these two models?

Yes, if we treat it as an evolvable research backbone rather than inflating it. Current MiniGPT: `vocab_size 6400, max_seq_len 512, d_model 256, n_layers 4, n_heads 8, d_ff 1024`. The goal is not 35 B or 671 B parameters but their core design principles: one shared base model, two independent branches in the same repository, sharing data, tokenizer and training infrastructure, with separate architectures and weights.

```text
                      MiniGPT base (dense Transformer, PyTorch)
               ┌────────────────────────┴────────────────────────┐
  Track A: MiniDeepSeek (DeepSeek-style)            Track B: MiniQwen (Qwen-style)
  dense → MLA → MoE                                 MHA → GDN + GQA
  reasoning SFT → GRPO, rejection sampling          dense FFN → MoE, MTP + reasoning RL
```

**Track A, MiniDeepSeek: how can reinforcement learning teach a language model to reason?**

| Stage | Evolution | What we implement |
|---|---|---|
| A0 | MiniGPT base | the current 4-layer dense Transformer |
| A1 | reasoning SFT | math, coding, step-by-step reasoning |
| A2 | GRPO | group sampling + reward + advantage |
| A3 | reasoning RL | multi-round RL, long CoT, verifier |
| A4 | rejection sampling | sample many answers, keep correct trajectories |
| A5 | reasoning SFT v2 | retrain on the filtered data |
| A6 | advanced RL | GRPO vs CISPO |
| A7 | DeepSeek architecture | DeepSeekMoE + MLA |

A1–A6 should first use the current dense MiniGPT, to keep architecture and training algorithm apart: if MLA, MoE, GRPO and long CoT arrive together and the loss diverges, the reward stalls or the outputs break, the cause is hard to find. **A1** extends `{"instruction": "What is 17 * 23?", "response": "17 * 23 = 391."}` to `{"prompt": ..., "reasoning": "17 * 20 = 340. 17 * 3 = 51. 340 + 51 = 391.", "answer": "391"}`, still with $L_\text{SFT} = -\sum_t \log P_\theta(y_t \mid x, y_{<t})$, but $y$ now contains the reasoning trajectory. **A2**: four answers to `What is 17 × 23?` (391, 381, 391, 371) with rewards $[1, 0, 1, 0]$ from a final-answer verifier: $\mu = 0.5$, $\sigma = 0.5$, $A = [1, -1, 1, -1]$; GRPO raises the probability of the right answers. A verifier that checks only the final answer can reward lucky guesses, so verifier and reward design and trajectory quality matter.

**Track B, MiniQwen: how can we redesign the Transformer for long-context efficiency and capacity?**

| Stage | Evolution | What we implement |
|---|---|---|
| B0 | MiniGPT base | dense MHA + dense FFN |
| B1 | GQA | fewer KV heads, smaller KV cache |
| B2 | RoPE | position encoding |
| B3 | GDN | the Gated DeltaNet state update |
| B4 | hybrid attention | 3 GDN : 1 gated attention |
| B5 | MoE | router + experts + top-k |
| B6 | MTP | multi-token prediction |
| B7 | reasoning post-training | SFT + GRPO / preference alignment |
| B8 | XPU optimisation | prefill / decode / state update / MoE kernels |

B3–B4 are the core. **B1**: from $H_q = 8, H_{kv} = 8$ to $H_q = 8, H_{kv} = 2$, $G = H_q / H_{kv} = 4$: Q0–Q3 share KV0, Q4–Q7 share KV1. **B3**: Q / K / V projections, head grouping, gates, the delta rule, the recurrent state update, a parallel prefill path, an incremental decode path; with $B = 2, T = 128, H = 4, D = 32$ and one $D_k \times D_v$ matrix per head the state is $S \in \mathbb{R}^{B \times H \times D_k \times D_v}$ = `[2, 4, 32, 32]`, updated once per generated token without re-reading the history. **B5**: `d_model 256, d_ff 1024, 8 experts, top-2`: $X$ `[8, 512, 256]` → `[4096, 256]` → router `[4096, 8]` → indices `[4096, 2]` → 4,096 × 2 = 8,192 token-expert assignments; then grouped GEMM, token dispatch, scatter / gather, load balancing and expert parallelism.

## 6. Two goals

**MiniDeepSeek, a reasoning-first model**: the DeepSeek-R1 training pipeline, long CoT, GRPO / CISPO, reward verifiers, rejection sampling, DeepSeekMoE / MLA. Question: how does RL produce better reasoning behaviour? **MiniQwen, architecture + reasoning**: Gated DeltaNet, hybrid attention, GQA, MoE, MTP, long-context inference, reasoning post-training. Question: how can a new architecture and training improve ability and efficiency together? Both will support reasoning SFT, GRPO and CISPO; one puts training first, the other the architecture.

## 7. Project structure

```text
models/{minigpt, minideepseek (mla, moe), miniqwen (gqa, gdn, hybrid_attention, moe, mtp)}
datasets/{pretrain, sft, reasoning, preference}   trainers/{pretrain, sft, dpo, ppo, grpo, cispo}
verifiers/{math, code}   evaluation/{reasoning_eval, performance_eval}   experiments/{deepseek_track, qwen_track}
```

The key engineering principle: **separate model architecture from training algorithm.** A GRPO trainer must not be hard-wired to MiniDeepSeek; any model that provides `logits = model(input_ids)` and correct log-probabilities of the generated tokens can reuse it; generation, KV cache, GDN state and reward interfaces can be unified later. (This repo keeps its flat `minigpt/` package; new architectures are added as modules there.)

## 8. The Part 7 roadmap

| Phase | Topic | Track |
|---|---|---|
| 1 | Architecture evolution: MiniGPT vs DeepSeek-V3 / R1 vs Qwen3.6, history, differences, parameters and compute | shared |
| 2 | DeepSeek architecture: DeepSeekMoE, MLA, expert routing, KV compression, MTP | MiniDeepSeek |
| 3 | DeepSeek reasoning training: cold start, reasoning SFT, GRPO, verifier, rejection sampling, multi-stage RL | MiniDeepSeek |
| 4 | Qwen GDN architecture: Gated DeltaNet derivation, delta rule, gates, state update, prefill / decode | MiniQwen |
| 5 | Qwen hybrid attention: GDN + gated attention + GQA, the 3:1 layout, hybrid KV cache / state | MiniQwen |
| 6 | Advanced MoE + MTP: routing, grouped GEMM, load balancing, multi-token prediction | MiniQwen |
| 7 | Reasoning post-training: Part 6's DPO / PPO / GRPO / CISPO on both models | both |
| 8 | GPU / XPU execution & benchmark: prefill / decode, KV cache, GDN state, DPAS, GRF, SLM, subgroups, MoE kernels | both |

The planned deliverables: both models get MoE, reasoning SFT, GRPO, CISPO and an XPU kernel analysis; MLA only MiniDeepSeek; GDN and hybrid attention only MiniQwen. Keep the two evolutions apart: architecture MiniGPT → dense → GQA / RoPE → MoE → MLA (DeepSeek) or GDN + hybrid attention (Qwen); training pretraining → SFT → preference alignment → reasoning SFT → GRPO / CISPO.

## 9. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

The DeepSeek-V3, DeepSeek-R1 and Qwen3.6-35B-A3B numbers below are computed from their `config.json` with explicit per-tensor formulas and then checked **exactly** against the parameter count of every tensor in their checkpoints (from the safetensors headers; DeepSeek's FP8 scale tensors excluded).

| | MiniGPT (this repo) | DeepSeek-V3 / R1 | Qwen3.6-35B-A3B (text) |
|---|---:|---:|---:|
| total parameters | 5.44 M | **671.03 B** (+ 11.61 B MTP) | **34.66 B** (+ 0.84 B MTP, + 0.45 B vision) |
| active per token (incl. input embedding) | 5.44 M | **37.55 B** (5.6%) | **3.45 B** (10.0%) |
| active, weight matmuls only | 5.44 M | 36.63 B | 2.95 B |
| hidden × layers | 256 × 4 | 7168 × 61 (3 dense + 58 MoE) | 2048 × 40 (`GGGA` × 10) |
| attention | GQA 8 / 2, head 32, RoPE | MLA: 128 heads, q-rank 1536, kv-rank 512, nope 128 + rope 64, v 128 | 30 GDN (16 K heads, 32 V heads × 128) + 10 gated GQA 16 / 2 × 256, RoPE on 64 of 256 dims |
| FFN | dense SwiGLU 1024 | 256 routed + 1 shared × 2048, top-8, sigmoid scores, 8 groups / top-4, aux-loss-free | 256 + 1 shared × 512, top-8 |
| vocabulary / context | 6,400 / 512 | 129,280 / 163,840 (4,096 × YaRN 40) | 248,320 / 262,144 |
| KV cache per token (bf16) | 1.00 KiB | 68.62 KiB (MLA) | 20.00 KiB + 61.4 MiB GDN state per sequence |
| KV cache at 128 K tokens | 0.12 GiB | 8.58 GiB (610 GiB if per-head K / V were cached) | 2.56 GiB + 0.06 GiB |
| matmul FLOPs per token | 0.011 G | 73.25 G (6,730×) | 5.89 G (541×) |

![part7 exp01 architecture](../figures/part7_exp01_architecture.png)

| Section | Measured |
|---|---|
| §1 | DeepSeek-R1's `config.json` equals DeepSeek-V3's in all 43 keys except `transformers_version`; both checkpoints have 91,991 tensors with an identical md5 over all (name, shape, dtype): **R1 is V3's architecture with different weights**, i.e. the difference is training |
| §2 | MLA 187.1 M per layer, dense FFN 396.4 M, one expert 44.04 M, an MoE layer 11.32 B; the main model 671,026,419,200 parameters; with the MTP module (11.61 B) and its stored copies of the embedding and head (1.85 B) the formulas give 684,489,845,504 = the checkpoint exactly |
| §3 | `layer_types` is `GGGA` × 10 (30 GDN + 10 gated attention); gated attention 27.3 M per layer (its `q_proj` is 8,192 wide: query + output gate); GDN 33.7 M per layer, state 32 × 128 × 128 = 524,288 values per layer; MoE 809 M per layer; formulas = checkpoint, 35,505,251,456 text parameters |
| §4 | our MiniGPT is already GQA 8 / 2 + RoPE + RMSNorm + SwiGLU with a tied embedding (the lesson's table says "standard MHA, learned position"); MLA caches 1.41% of DeepSeek-V3's expanded K / V (71× less); Qwen's GDN layers keep a 61.4 MiB state per sequence that does not grow with T |
| §5 | toy gated delta rule, `S [2, 4, 32, 32]` = 8,192 values for 128 tokens vs 65,536 in a KV cache. Linear attention's recurrence equals causal $(QK^\top \odot M)V$ (1.9e-5); writing v1 then v2 under one key, the delta rule returns v2 (2.4e-7), plain linear attention v1 + v2; gate 0.9 for 10 steps keeps 0.349 = 0.9¹⁰. One decode step: attention 28 → 765 µs from T 512 to 32,768, the GDN step a constant 66 µs (attention is faster below ~3 K tokens) |
| §6 | GRPO on `[1, 0, 1, 0]` → `[0.9998, −0.9998, 0.9998, −0.9998]` (ε 1e-4); GQA query → KV head `[0, 0, 0, 0, 1, 1, 1, 1]`; MoE `[8, 512, 256]` → `[4096, 256]` → router `[4096, 8]` → indices `[4096, 2]`, 8,192 assignments |
| §7 | the Part 6 RL pipeline runs MHA 8 / 8, GQA 8 / 2 and an MoE model unchanged: rollouts `[16, 16]`, rewards `[4, 4]`, GRPO gradients 2.5 / 2.8 / 2.3; in the MoE model 117 of 126 tensors change (experts that received no token get no gradient) |

Findings:
- **R1 and V3 are the same network.** Identical configs (but for the library version) and identical tensor shapes in both checkpoints: everything that makes R1 a reasoning model lives in its weights, i.e. in its training. This is the strongest argument for Track A's order: learn reasoning on an unchanged architecture first.
- **The lesson's headline numbers hold.** DeepSeek-V3: 671.03 B total, 37.55 B active (the "37 B" counts the input embedding too); Qwen3.6-35B-A3B: 35.95 B with MTP and the vision encoder, 3.45 B active. Only 5.6% and 10.0% of the weights work for each token.
- **Two different answers to the KV cache.** MLA caches a 576-wide latent per layer (1.41% of per-head K / V), so at 128 K tokens 8.58 GiB instead of 610 GiB; Qwen keeps a full KV cache in only 10 of 40 layers (GQA 2 × 256) and a constant 61.4 MiB recurrent state in the other 30. Our MiniGPT (GQA) needs 1 KiB per token.
- **A recurrent state wins only at long contexts.** On this CPU one toy attention decode step grows linearly with T while a GDN step stays at 66 µs; below about 3 K tokens attention is faster. Whole-sequence FLOPs: attention / GDN ≈ 11× at 512, 2,731× at 128 K.
- **Several details are missing from the lesson's tables**: DeepSeek-V3 routes with sigmoid scores, group-limited top-k (8 groups, 4 chosen) and an aux-loss-free bias; its context is 4,096 × YaRN 40 = 163,840; Qwen's gated attention rotates only 64 of 256 dims and has an output gate; and our MiniGPT already has GQA and RoPE.

## Next: [Part 7 / Phase 02 — DeepSeek Architecture](part7_phase02_deepseek_architecture.md)

Phase 02: the DeepSeek architecture in depth: DeepSeekMoE (fine-grained and shared experts), MLA (latent KV cache, decoupled RoPE, absorption), implemented in MiniDeepSeek and verified against an expanded reference.
