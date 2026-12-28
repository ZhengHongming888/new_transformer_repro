# new_transformer_repro

**English** | [中文](README_zh.md)

Build a decoder-only Transformer (MiniGPT) from scratch in PyTorch, with the goal of understanding the math, tensor shapes and execution behind every line of code.

One document per phase:

| Doc | Content |
|---|---|
| [`phase00_overview_roadmap.md`](docs/english/phase00_overview_roadmap.md) | Overview: MiniGPT architecture, model configuration, full code preview, training, GPU view, roadmap |
| [`phase01_tensor_fundamentals.md`](docs/english/phase01_tensor_fundamentals.md) | Phase 1: Embedding, nn.Linear, the first experiment and exercises |
| [`phase02_multi_head_self_attention.md`](docs/english/phase02_multi_head_self_attention.md) | Phase 2 Multi-Head Self-Attention (MHA): Q/K/V, QKᵀ, √d_k, softmax, causal mask, hand-written MHA, experiments A/B/C |
| [`phase03_transformer_block.md`](docs/english/phase03_transformer_block.md) | Phase 3 Transformer Block: residual, LayerNorm, Pre-LN vs Post-LN, FFN / GELU, full block, FLOPs comparison |
| [`phase04_complete_minigpt.md`](docs/english/phase04_complete_minigpt.md) | Phase 4 Complete GPT: token / position embedding, ModuleList, final LN, LM head, full MiniGPT, weight tying |
| [`phase05_minigpt_training.md`](docs/english/phase05_minigpt_training.md) | Phase 5 Training: input/target shift, CrossEntropyLoss, backprop, AdamW, zero_grad, training loop |
| [`phase06_inference_generate.md`](docs/english/phase06_inference_generate.md) | Phase 6 Autoregressive Inference: generate(), argmax / sampling / temperature, context window, prefill vs decode, KV cache, GQA shapes |
| [`phase07_kv_cache.md`](docs/english/phase07_kv_cache.md) | Phase 7 KV Cache From Scratch: cache-capable MHA / block / MiniGPT, past_len mask and positions, generate_with_cache(), cost and memory model, paged KV |
| [`phase08_gqa.md`](docs/english/phase08_gqa.md) | Phase 8 GQA From Scratch: MHA / GQA / MQA, head mapping, repeat_kv(), GroupedQueryAttention with KV cache, KV-cache memory, direct GQA kernels |
| [`phase09_rope.md`](docs/english/phase09_rope.md) | Phase 9 RoPE: 2D rotation, relative-position proof, D/2 frequency pairs, apply_rope(), RoPE with GQA + KV cache, kernel view |
| [`phase10_modern_gpt.md`](docs/english/phase10_modern_gpt.md) | Phase 10 Modern GPT: RMSNorm, SwiGLU, GQA + RoPE block, ModernGPT with weight tying, shape walk-through, hardware mapping, integration tests |

## Environment

All experiments run inside one long-lived Docker container `new_transformer` (CPU, PyTorch 2.5.1); the repo is mounted at `/work` in the container.

```bash
./container.sh build      # build the image new-transformer:cpu
./container.sh start      # start the container (reused if it exists, --restart unless-stopped)
./container.sh exec python experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py
./container.sh shell      # interactive shell
./container.sh status
```

## Experiments

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| 01 | 1 Tensor fundamentals | [`exp01_embedding_linear.py`](experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py) | Embedding is a lookup `x[b,t]=E[id]`; Linear is `y = xWᵀ + b` with W shaped `[out, in]`; 3 shape exercises | ✅ [log](result_logs/exp01_embedding_linear.log) |
| 02 | 2 Multi-Head Self-Attention (MHA) | [`exp02_multi_head_attention.py`](experiments/phase2_multi_head_self_attention/exp02_multi_head_attention.py) | Reproduces the Phase 2 lesson: every worked example of sections 4–8, the hand-written `MultiHeadAttention` (9.3), the shape table (9.2), the run test (9.4) and experiments A/B/C (11); 1.2e-7 from SDPA | ✅ [log](result_logs/exp02_multi_head_attention.log) |
| 03 | 3 Transformer Block | [`exp03_transformer_block.py`](experiments/phase3_transformer_block/exp03_transformer_block.py) | Pre-LN block matches all three formulas; residual Jacobian = I + ∂F/∂x, gradients vanish in 50 layers without residuals; LayerNorm by hand; Pre/Post-LN comparison; FFN is per-token, GELU = xΦ(x); FlopCounter shows the attention/FFN crossover at T = 2C | ✅ [log](result_logs/exp03_transformer_block.log) |
| 04 | 4 Complete GPT | [`exp04_minigpt.py`](experiments/phase4_complete_gpt/exp04_minigpt.py) | Lesson's MiniGPT `[2,4]→[2,4,100]`; embedding lookup and broadcasting; without positions one layer cannot see order; ModuleList vs list; 3488 parameters; causal end to end; weight tying saves 800 parameters | ✅ [log](result_logs/exp04_minigpt.log) |
| 05 | 5 Training | [`exp05_training.py`](experiments/phase5_training/exp05_training.py) | CE by hand 0.417 matches three implementations; first AdamW step matches by hand; gradients double without zero_grad; lesson's loop loss 4.70→0.51, `[10,20,30,40]→50` (5/5 seeds); loss 0.005 after 2000 steps | ✅ [log](result_logs/exp05_training.log) · [loss figure](docs/figures/exp05_training_loss.png) |
| 06 | 6 Autoregressive Inference | [`exp06_generate.py`](experiments/phase6_autoregressive_inference/exp06_generate.py) | Lesson's `generate()`; sampling frequencies and temperature entropy; sliding context window; KV-cached decode equals full recompute (7.2e-7), 25→7 K/V projections; GQA shapes; finding: Phase 5's block_size 4 leaves position rows ≥ 4 untrained, two fixes verified | ✅ [log](result_logs/exp06_generate.log) |
| 07 | 7 KV Cache | [`exp07_kv_cache.py`](experiments/phase7_kv_cache/exp07_kv_cache.py) | Lesson's cached MHA/Block/MiniGPT reuse Phase 4–6 weights; decode shapes; `diagonal=past_len+1` mask incl. chunked prefill; full vs cached max diff 1.4e-6; `generate_with_cache` == `generate()`; k_proj tokens 75→12; 1 GiB cache formula; 12.8× faster on CPU | ✅ [log](result_logs/exp07_kv_cache.log) |
| 08 | 8 GQA | [`exp08_gqa.py`](experiments/phase8_gqa/exp08_gqa.py) | `repeat_kv` mapping and copy; lesson's `GroupedQueryAttention` equals SDPA `enable_gqa` and reproduces Phase 7 MHA at Hkv = Hq; compact cache `[1,1,5,4]`; cached decode diff 9.5e-7; KV memory ∝ Hkv (lesson's table off by 2×); direct GQA 1.44 ms vs `repeat_kv` 47.85 ms | ✅ [log](result_logs/exp08_gqa.log) |
| 09 | 9 RoPE | [`exp09_rope.py`](experiments/phase9_rope/exp09_rope.py) | $R_m^TR_n = R_{n-m}$, equal scores for (5,8)/(10,13)/(100,103); `apply_rope` == block-diagonal rotation == complex multiply; interleaved vs rotate_half layouts; RoPE + GQA + KV cache diff 2.4e-7, two classic bugs caught; shift invariant; trained on length 4, generates 23 tokens (5/5 seeds) | ✅ [log](result_logs/exp09_rope.log) |
| 10 | 10 Modern GPT | [`exp10_modern_gpt.py`](experiments/phase10_modern_gpt/exp10_modern_gpt.py) | RMSNorm == `torch.nn.RMSNorm`; SwiGLU shapes and 1.5× params; 13-row shape table; FLOPs split (SwiGLU 62% of prefill); full vs cached decode at every split ≤ 1.9e-6; finding: the Phase 7/8 return convention silently corrupts batch-2 outputs | ✅ [log](result_logs/exp10_modern_gpt.log) |

Every experiment self-checks with `assert`s and must print `EXPnn PASS` on its last line before it is committed.

## Layout

```
Dockerfile          python:3.12-slim + torch 2.5.1 (CPU) + numpy + pytest + matplotlib
container.sh        build / start / exec / shell / status
experiments/        experiment scripts, one directory per phase
result_logs/        output of every experiment run
docs/english/       one doc per phase in English (phaseNN_*.md)
docs/chinese/       the same docs in Chinese
docs/figures/       figures generated by the experiments (shared by both languages)
```
