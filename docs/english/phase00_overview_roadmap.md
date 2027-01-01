**English** | [中文](../chinese/phase00_overview_roadmap.md)

# Phase 00 — Overview and Roadmap

> Choices: version = basic, stack = PyTorch, goal = understand.
> Method: **understand the math → derive tensor shapes by hand → write the code → verify the result → analyse GPU/XPU execution**. Every stage must run and be verifiable on its own.

## 1. What we are building

Instead of reproducing Qwen3.6, DeepSeek or GPT-4 right away, we first implement a **GPT-style decoder-only Transformer (MiniGPT)** from scratch in PyTorch.
That way we can see how every tensor changes, how attention is computed, how the GPU executes it, and how the model produces the next token.

```
Input Tokens            [I, love, AI]
      │
Token Embedding + Position Embedding      [B, T, d_model]
      │
┌──────────── Transformer Block × N ─────────────┐
│  Masked Multi-Head Self-Attention              │
│  Feed Forward Network (MLP)                    │
│  Residual Connection + LayerNorm               │
└────────────────────────────────────────────────┘
      │
Final LayerNorm + LM Head                  [B, T, vocab_size]
      │
Logits → Softmax → Sampling                predict the next token
```

Stage 1 implements: decoder-only, causal self-attention, multi-head attention, FFN, residual connections, LayerNorm, next-token prediction.
Not yet: GQA, MoE, RoPE, KV cache (left for Stage 2).

## 2. Model configuration

| Parameter | Value | Meaning |
|---|---:|---|
| vocab_size | 10000 | vocabulary size |
| d_model | 256 | hidden dimension |
| n_heads | 8 | attention heads |
| head_dim | 32 | dimension per head |
| n_layers | 4 | Transformer blocks |
| max_seq_len | 512 | maximum sequence length |
| batch_size | 2 | batch size |

$$d_{model} = n_{heads} \times head_{dim} = 8 \times 32 = 256$$

Input `input_ids.shape = [2, 128]` (batch 2, sequence length 128) becomes `x.shape = [2, 128, 256]` after the embedding.
**`[B, T, C]` is the key to understanding the Transformer.**

## 3. Preview of the full model (implemented and verified phase by phase)

### 3.1 Causal self-attention

$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V$$

$$\mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

M is the causal mask: GPT is autoregressive, so when predicting `love` it may only see `I`, never the words after it.

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
```

| Tensor | Shape |
|---|---|
| Input X | [2, 128, 256] |
| Q / K / V | [2, 8, 128, 32] |
| Attention output | [2, 8, 128, 32] |
| Merged output | [2, 128, 256] |

Each token's 256 features are split into 8 heads of 32 dimensions, computed separately, then merged back.

### 3.2 Feed forward network

Attention exchanges information between tokens; the FFN transforms the features of **each token independently** (no mixing across tokens).

$$\mathrm{FFN}(x) = W_2 \cdot \mathrm{GELU}(W_1 x + b_1) + b_2,\qquad 256 \rightarrow 1024 \rightarrow 256$$

```python
class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        return self.net(x)
```

### 3.3 Transformer block (Pre-LN)

$$x' = x + \mathrm{Attention}(\mathrm{LN}(x)),\qquad y = x' + \mathrm{FFN}(\mathrm{LN}(x'))$$

The residual connection provides an identity path, so gradients still flow back through very deep stacks.

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
```

### 3.4 MiniGPT

```python
class MiniGPT(nn.Module):
    def __init__(self, vocab_size=10000, d_model=256, n_heads=8, n_layers=4, max_seq_len=512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
```

`MiniGPT()(torch.randint(0, 10000, (2, 128)))` returns logits `[2, 128, 10000]`: every position scores the whole vocabulary.

## 4. Training: next-token prediction

| Input | Target |
|---|---|
| I | love |
| I love | machine |
| I love machine | learning |

```python
input_ids = tokens[:, :-1]
targets   = tokens[:, 1:]
logits, loss = model(input_ids, targets)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Loop: forward → cross entropy → backward → AdamW step → repeat.
Note: **writing the Transformer architecture ≠ training an LLM**; the latter also needs a tokenizer, a dataset, a learning-rate schedule and a lot of compute.

## 5. GPU/XPU execution view

| Operation | Main GPU work |
|---|---|
| Q/K/V projection | GEMM |
| QKᵀ | GEMM, `[B,H,T,D] × [B,H,D,T] → [B,H,T,T]` |
| Scale + mask | elementwise |
| Softmax | reduction |
| PV | GEMM |
| Output projection | GEMM |

Intel XPU terms: DPAS (matrix-multiply instruction), GRF (general register file), SLM (shared local memory within a workgroup), subgroup, workgroup.
A high-performance Flash Attention kernel never writes the full `[B,H,T,T]` matrix to global memory; it tiles the work as `QKᵀ → online softmax → PV` to cut memory traffic.

## 6. Roadmap

### Stage 1 — Basic Transformer (current)

| Phase | Content | Doc | Experiment |
|---|---|---|---|
| 1 | PyTorch & tensor fundamentals: tensors, `nn.Linear`, `nn.Embedding`, matmul, transpose / reshape | [phase01](phase01_tensor_fundamentals.md) | exp01 ✅ |
| 2 | Multi-Head Self-Attention (MHA): Q/K/V, QKᵀ, scaling, softmax, mask, splitting and merging heads | [phase02](phase02_multi_head_self_attention.md) | exp02 ✅ |
| 3 | Transformer block: FFN, residual, LayerNorm, Pre-LN | [phase03](phase03_transformer_block.md) | exp03 ✅ |
| 4 | Complete GPT: embeddings + blocks + LM head → logits | [phase04](phase04_complete_minigpt.md) | exp04 ✅ |
| 5 | Training: next token, cross entropy, backprop, AdamW, training loop | [phase05](phase05_minigpt_training.md) | exp05 ✅ |
| 6 | Inference: autoregressive generation, argmax / sampling / temperature, prefill / decode, KV cache | [phase06](phase06_inference_generate.md) | exp06 ✅ |
| 7 | KV cache from scratch: cached MHA, per-layer caches, incremental decode, cache memory | [phase07](phase07_kv_cache.md) | exp07 ✅ |
| 8 | GQA from scratch: MHA / GQA / MQA, repeat_kv, compact KV cache, direct GQA kernels | [phase08](phase08_gqa.md) | exp08 ✅ |
| 9 | RoPE: rotation math, relative position, apply_rope, RoPE with GQA + KV cache | [phase09](phase09_rope.md) | exp09 ✅ |
| 10 | Modern GPT: RMSNorm, SwiGLU, GQA + RoPE + KV cache in one model | [phase10](phase10_modern_gpt.md) | exp10 ✅ |

### Part 2 — Pretraining a GPT from Scratch

| Phase | Content | Doc | Experiment |
|---|---|---|---|
| 1 | Pretraining on MiniMind data: tokenizer, PretrainDataset, cross entropy with ignore_index, training loop, next-token prediction | [part2_phase01](part2_phase01_pretraining_data.md) | part2_exp01 ✅ |
| 2 | Training loop: label shift in the loss, gradient accumulation, AdamW, warm-up + cosine, clipping, bf16, checkpoints | [part2_phase02](part2_phase02_training_loop.md) | part2_exp02 ✅ |
| 3+4 | Data pipeline & token packing, then a full pretraining run with validation loss / perplexity, checkpoint and generation | [part2_phase03](part2_phase03_packing_and_pretraining.md) | part2_exp03 ✅ |

### Part 3 — Supervised Fine-Tuning (SFT)

| Phase | Content | Doc | Experiment |
|---|---|---|---|
| 1+2 | SFT dataset: chat template, assistant-only label masking, SFTDataset | [part3_phase01](part3_phase01_sft_dataset.md) | part3_exp01 ✅ |
| 3 | SFT training loop: pretrained init, smaller lr, AdamW, accumulation, BF16, warm-up + cosine, checkpoint / resume | [part3_phase02](part3_phase02_sft_training_loop.md) | part3_exp02 ✅ |
| 4 | Evaluate & chat inference: generation prompt, greedy / temperature / top-k / top-p, KV cache, memorisation check | [part3_phase03](part3_phase03_chat_inference.md) | part3_exp03 ✅ |

### Part 4 — Advanced LLM Training: LoRA, MoE & Knowledge Distillation

| Phase | Content | Doc | Experiment |
|---|---|---|---|
| 1 | LoRA: ΔW = BA, α/r scaling, B = 0 init, LoRALinear in MiniGPT, merge and adapters, LoRA vs full fine-tuning | [part4_phase01](part4_phase01_lora.md) | part4_exp01 ✅ |
| 2 | MoE: router, top-k, load-balancing loss, capacity, token dispatch, grouped GEMM, expert parallelism | [part4_phase02](part4_phase02_moe.md) | part4_exp02 ✅ |
| 3 | Knowledge distillation: soft labels, temperature, KL, τ², label masks, teacher → student, hidden-state KD, logit caches | [part4_phase03](part4_phase03_distillation.md) | part4_exp03 ✅ |

### Part 5 — Build an Advanced MiniGPT: Integrate LoRA, MoE & Distillation

| Phase | Content | Doc | Experiment |
|---|---|---|---|
| 1 | Project setup: one config and model factory, tensor shapes, checkpoint compatibility, dense → MoE upcycling, component costs | [part5_phase01](part5_phase01_project_setup.md) | part5_exp01 ✅ |
| 2 | MiniGPT + LoRA: the lesson's LoRALinear in attention, freezing, optimizer state, LoRA SFT runs, merge, multiple adapters | [part5_phase02](part5_phase02_lora.md) | part5_exp02 ✅ |
| 3 | MiniGPT + MoE: the lesson's MoEFeedForward in the block, aux loss, dense → MoE upcycling, MoE SFT vs dense, execution split | [part5_phase03](part5_phase03_moe.md) | part5_exp03 ✅ |
| 4 | Teacher-student distillation: shifted loss, eval vs no_grad, memory, hidden-state KD, five student runs | [part5_phase04](part5_phase04_distillation.md) | part5_exp04 ✅ |
| 5 | Evaluation & comparison: parameters, memory, perplexity, FLOPs, prefill / decode latency, operator counts of dense, LoRA, MoE and the student | [part5_phase05](part5_phase05_evaluation.md) | part5_exp05 ✅ |

### Part 6 — Preference Alignment & Reinforcement Learning

| Phase | Content | Doc | Experiment |
|---|---|---|---|
| 1+2 | Preference alignment fundamentals and DPO: reward model, reference and KL, DPO derivation, get_batch_log_probs, DPO runs vs SFT on chosen | [part6_phase01](part6_phase01_preference_dpo.md) | part6_exp01 ✅ |
| 3 | PPO: reward models, KL shaping, GAE, clipped surrogate, critic, PPO runs with a verifiable and a learned reward, reward hacking | [part6_phase02](part6_phase02_ppo.md) | part6_exp02 ✅ |
| 4 | GRPO: group-relative advantage, k3 KL, group sampling, verifier vs reward model, group size and zero-signal groups | [part6_phase03](part6_phase03_grpo.md) | part6_exp03 ✅ |
| 5 | CISPO: clipped importance weight under stop-gradient, GRPO vs CISPO gradients, which tokens GRPO silences, GRPO vs CISPO runs | [part6_phase04](part6_phase04_cispo.md) | part6_exp04 ✅ |
| 6 | Reasoning / thinking training: CoT cold-start SFT, outcome vs process rewards, a learned PRM, RL with step-level advantages, the four challenges | [part6_phase05](part6_phase05_reasoning.md) | part6_exp05 ✅ |
| 7 | Integrate & benchmark: one rollout / update pipeline for PPO, GRPO and CISPO, DPO from rollouts, five training-loop pitfalls, Pass@k, rollout vs training time, TTFT / TPOT, tokens per correct answer | [part6_phase06](part6_phase06_integrate_benchmark.md) | part6_exp06 ✅ |

### Part 7 — Advanced Reasoning Model Architecture & Training

| Phase | Content | Doc | Experiment |
|---|---|---|---|
| 1 | Architecture evolution: MiniGPT vs DeepSeek-V3 / R1 vs Qwen3.6 from real configs and checkpoint shapes, parameters, KV cache vs recurrent state, the two tracks | [part7_phase01](part7_phase01_architecture_evolution.md) | part7_exp01 ✅ |
| 2 | DeepSeek architecture: DeepSeekMoE (fine-grained, shared experts, V3 sigmoid + bias routing) and MLA (latent cache, decoupled RoPE, absorption), MiniDeepSeek v0 / v1 / v2 pretraining and ablations | [part7_phase02](part7_phase02_deepseek_architecture.md) | part7_exp02 ✅ |
| 3 | DeepSeek reasoning training: verifiers, R1-Zero direct RL and reward hacking, cold start → GRPO → rejection sampling → SFT v2 → final RL (MiniDeepSeek-R1), monitoring, rollout cost | [part7_phase03](part7_phase03_deepseek_reasoning.md) | part7_exp03 ✅ |
| 4 | Qwen hybrid attention: Gated DeltaNet (recurrent and chunkwise) + gated attention at Qwen3.6's tensor shapes, state capacity vs KV cache, prefill / decode hand-off, MiniQwen GGGAGGGA vs all-attention vs all-GDN | [part7_phase04](part7_phase04_qwen_hybrid_attention.md) | part7_exp04 ✅ |
| 5 | Advanced MoE: router and dispatch / compute / combine, grouped GEMM, MoE stage latency from decode to prefill, expert parallelism on real routing, capacity, aux-loss-free balancing | [part7_phase05](part7_phase05_advanced_moe.md) | part7_exp05 ✅ |
| 6 | MTP and speculative decoding: sequential vs parallel MTP at DeepSeek / Qwen shapes, the shift, joint MTP pretraining, exact greedy speculative decoding and speculative sampling, MTP + MoE verification cost | [part7_phase06](part7_phase06_mtp_speculative.md) | part7_exp06 ✅ |
| 7 | Reasoning post-training: MiniGPT / MiniDeepSeek / MiniQwen pretrained alike, reasoning SFT, then DPO, PPO, GRPO, CISPO on each; accuracy, pass@k, mixed groups, clip, cost per backbone | [part7_phase07](part7_phase07_reasoning_posttraining.md) | part7_exp07 ✅ |

### Later stages

- **Stage 2 Modern Transformer**: RMSNorm, RoPE, SwiGLU, GQA / MQA, KV cache
- **Stage 3 Advanced LLM**: MoE router, expert parallelism, prefill / decode, continuous batching, speculative decoding
- **Stage 4 GPU/XPU kernels**: Flash Attention, Flash Decoding, KV tiles / split-KV, DPAS / GRF / SLM, workgroup / subgroup optimisation

Suggested order: finish a complete basic GPT first, then swap MHA for GQA, position embeddings for RoPE and the FFN for SwiGLU, and finally study Flash Attention and XPU kernels.
