# new_transformer_repro

**English** | [中文](README_zh.md)

Learn modern LLMs by doing, in seven parts:

1. **[Part 1 — Build a New Transformer From Scratch](#part-1--build-a-new-transformer-from-scratch)**: write a decoder-only Transformer in PyTorch step by step (tensors → attention → block → GPT → training → inference → KV cache → GQA → RoPE → a modern Qwen/Llama-style GPT), understanding the math, tensor shapes and execution behind every line.
2. **[Part 2 — Pretraining a GPT from Scratch](#part-2--pretraining-a-gpt-from-scratch)**: take the Part 1 model unchanged and pretrain it on real data (MiniMind), until it predicts the next token for a prompt.
3. **[Part 3 — Supervised Fine-Tuning (SFT)](#part-3--supervised-fine-tuning-sft)**: turn the pretrained base model into an assistant with MiniMind's conversation data, chat template and assistant-only loss.
4. **[Part 4 — Advanced LLM Training: LoRA, MoE & Knowledge Distillation](#part-4--advanced-llm-training-lora-moe--knowledge-distillation)**: parameter-efficient fine-tuning with LoRA, sparse experts and distillation on top of the same MiniGPT.
5. **[Part 5 — Build an Advanced MiniGPT: Integrate LoRA, MoE & Distillation](#part-5--build-an-advanced-minigpt-integrate-lora-moe--distillation)**: one project that builds, fine-tunes and benchmarks dense, LoRA, MoE and distilled MiniGPT side by side.
6. **[Part 6 — Preference Alignment & Reinforcement Learning](#part-6--preference-alignment--reinforcement-learning)**: DPO, PPO, GRPO and CISPO on top of the SFT model, towards reasoning / thinking models.
7. **[Part 7 — Advanced Reasoning Model Architecture & Training](#part-7--advanced-reasoning-model-architecture--training)**: evolve MiniGPT along two tracks, a DeepSeek-style (MLA, DeepSeekMoE, reasoning RL) and a Qwen-style (Gated DeltaNet, hybrid attention, MoE, MTP) reasoning model.

**The book.** All six parts are also written up as a 210-page textbook, *Build a Modern LLM From Scratch: From Tensors to Reasoning Models* ([PDF](book/Build_a_Modern_LLM_From_Scratch.pdf), LaTeX sources in [`book/`](book/), build with `book/build.sh`). Every number and figure in it comes from the logs in `result_logs/`.

## Part 1 — Build a New Transformer From Scratch

| Doc | Content |
|---|---|
| [`phase00_overview_roadmap.md`](docs/english/phase00_overview_roadmap.md) | <sub>Overview: MiniGPT architecture, model configuration, full code preview, training, GPU view, roadmap</sub> |
| [`phase01_tensor_fundamentals.md`](docs/english/phase01_tensor_fundamentals.md) | <sub>Phase 1: Embedding, nn.Linear, the first experiment and exercises</sub> |
| [`phase02_multi_head_self_attention.md`](docs/english/phase02_multi_head_self_attention.md) | <sub>Phase 2 Multi-Head Self-Attention (MHA): Q/K/V, QKᵀ, √d_k, softmax, causal mask, hand-written MHA, experiments A/B/C</sub> |
| [`phase03_transformer_block.md`](docs/english/phase03_transformer_block.md) | <sub>Phase 3 Transformer Block: residual, LayerNorm, Pre-LN vs Post-LN, FFN / GELU, full block, FLOPs comparison</sub> |
| [`phase04_complete_minigpt.md`](docs/english/phase04_complete_minigpt.md) | <sub>Phase 4 Complete GPT: token / position embedding, ModuleList, final LN, LM head, full MiniGPT, weight tying</sub> |
| [`phase05_minigpt_training.md`](docs/english/phase05_minigpt_training.md) | <sub>Phase 5 Training: input/target shift, CrossEntropyLoss, backprop, AdamW, zero_grad, training loop</sub> |
| [`phase06_inference_generate.md`](docs/english/phase06_inference_generate.md) | <sub>Phase 6 Autoregressive Inference: generate(), argmax / sampling / temperature, context window, prefill vs decode, KV cache, GQA shapes</sub> |
| [`phase07_kv_cache.md`](docs/english/phase07_kv_cache.md) | <sub>Phase 7 KV Cache From Scratch: cache-capable MHA / block / MiniGPT, past_len mask and positions, generate_with_cache(), cost and memory model, paged KV</sub> |
| [`phase08_gqa.md`](docs/english/phase08_gqa.md) | <sub>Phase 8 GQA From Scratch: MHA / GQA / MQA, head mapping, repeat_kv(), GroupedQueryAttention with KV cache, KV-cache memory, direct GQA kernels</sub> |
| [`phase09_rope.md`](docs/english/phase09_rope.md) | <sub>Phase 9 RoPE: 2D rotation, relative-position proof, D/2 frequency pairs, apply_rope(), RoPE with GQA + KV cache, kernel view</sub> |
| [`phase10_modern_gpt.md`](docs/english/phase10_modern_gpt.md) | <sub>Phase 10 Modern GPT: RMSNorm, SwiGLU, GQA + RoPE block, ModernGPT with weight tying, shape walk-through, hardware mapping, integration tests</sub> |

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| 01 | 1 Tensor fundamentals | [`exp01_embedding_linear.py`](experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py) | <sub>Embedding is a lookup `x[b,t]=E[id]`; Linear is `y = xWᵀ + b` with W shaped `[out, in]`; 3 shape exercises</sub> | ✅ [log](result_logs/exp01_embedding_linear.log) |
| 02 | 2 Multi-Head Self-Attention (MHA) | [`exp02_multi_head_attention.py`](experiments/phase2_multi_head_self_attention/exp02_multi_head_attention.py) | <sub>Reproduces the Phase 2 lesson: every worked example of sections 4–8, the hand-written `MultiHeadAttention` (9.3), the shape table (9.2), the run test (9.4) and experiments A/B/C (11); 1.2e-7 from SDPA</sub> | ✅ [log](result_logs/exp02_multi_head_attention.log) |
| 03 | 3 Transformer Block | [`exp03_transformer_block.py`](experiments/phase3_transformer_block/exp03_transformer_block.py) | <sub>Pre-LN block matches all three formulas; residual Jacobian = I + ∂F/∂x, gradients vanish in 50 layers without residuals; LayerNorm by hand; Pre/Post-LN comparison; FFN is per-token, GELU = xΦ(x); FlopCounter shows the attention/FFN crossover at T = 2C</sub> | ✅ [log](result_logs/exp03_transformer_block.log) |
| 04 | 4 Complete GPT | [`exp04_minigpt.py`](experiments/phase4_complete_gpt/exp04_minigpt.py) | <sub>Lesson's MiniGPT `[2,4]→[2,4,100]`; embedding lookup and broadcasting; without positions one layer cannot see order; ModuleList vs list; 3488 parameters; causal end to end; weight tying saves 800 parameters</sub> | ✅ [log](result_logs/exp04_minigpt.log) |
| 05 | 5 Training | [`exp05_training.py`](experiments/phase5_training/exp05_training.py) | <sub>CE by hand 0.417 matches three implementations; first AdamW step matches by hand; gradients double without zero_grad; lesson's loop loss 4.70→0.51, `[10,20,30,40]→50` (5/5 seeds); loss 0.005 after 2000 steps</sub> | ✅ [log](result_logs/exp05_training.log) · [loss figure](docs/figures/exp05_training_loss.png) |
| 06 | 6 Autoregressive Inference | [`exp06_generate.py`](experiments/phase6_autoregressive_inference/exp06_generate.py) | <sub>Lesson's `generate()`; sampling frequencies and temperature entropy; sliding context window; KV-cached decode equals full recompute (7.2e-7), 25→7 K/V projections; GQA shapes; finding: Phase 5's block_size 4 leaves position rows ≥ 4 untrained, two fixes verified</sub> | ✅ [log](result_logs/exp06_generate.log) |
| 07 | 7 KV Cache | [`exp07_kv_cache.py`](experiments/phase7_kv_cache/exp07_kv_cache.py) | <sub>Lesson's cached MHA/Block/MiniGPT reuse Phase 4–6 weights; decode shapes; `diagonal=past_len+1` mask incl. chunked prefill; full vs cached max diff 1.4e-6; `generate_with_cache` == `generate()`; k_proj tokens 75→12; 1 GiB cache formula; 12.8× faster on CPU</sub> | ✅ [log](result_logs/exp07_kv_cache.log) |
| 08 | 8 GQA | [`exp08_gqa.py`](experiments/phase8_gqa/exp08_gqa.py) | <sub>`repeat_kv` mapping and copy; lesson's `GroupedQueryAttention` equals SDPA `enable_gqa` and reproduces Phase 7 MHA at Hkv = Hq; compact cache `[1,1,5,4]`; cached decode diff 9.5e-7; KV memory ∝ Hkv (lesson's table off by 2×); direct GQA 1.44 ms vs `repeat_kv` 47.85 ms</sub> | ✅ [log](result_logs/exp08_gqa.log) |
| 09 | 9 RoPE | [`exp09_rope.py`](experiments/phase9_rope/exp09_rope.py) | <sub>$R_m^TR_n = R_{n-m}$, equal scores for (5,8)/(10,13)/(100,103); `apply_rope` == block-diagonal rotation == complex multiply; interleaved vs rotate_half layouts; RoPE + GQA + KV cache diff 2.4e-7, two classic bugs caught; shift invariant; trained on length 4, generates 23 tokens (5/5 seeds)</sub> | ✅ [log](result_logs/exp09_rope.log) |
| 10 | 10 Modern GPT | [`exp10_modern_gpt.py`](experiments/phase10_modern_gpt/exp10_modern_gpt.py) | <sub>RMSNorm == `torch.nn.RMSNorm`; SwiGLU shapes and 1.5× params; 13-row shape table; FLOPs split (SwiGLU 62% of prefill); full vs cached decode at every split ≤ 1.9e-6; finding: the Phase 7/8 return convention silently corrupts batch-2 outputs</sub> | ✅ [log](result_logs/exp10_modern_gpt.log) |

## Part 2 — Pretraining a GPT from Scratch

The model is Part 1's `ModernGPT`, kept in [`minigpt/`](minigpt/) and reused by every Part 2 phase. Data: run [`scripts/prepare_part2_data.sh`](scripts/prepare_part2_data.sh) once (MiniMind tokenizer + the first 31k lines of `pretrain_t2t_mini.jsonl`, into the git-ignored `data/`).

| Doc | Content |
|---|---|
| [`part2_phase01_pretraining_data.md`](docs/english/part2_phase01_pretraining_data.md) | <sub>Part 2 Phase 1 Pretraining: MiniMind JSONL data, MiniMind tokenizer (vocab 6400), PretrainDataset with BOS / EOS / PAD and shift, cross entropy with ignore_index, training loop, next-token prediction</sub> |
| [`part2_phase02_training_loop.md`](docs/english/part2_phase02_training_loop.md) | <sub>Part 2 Phase 2 Training loop: MiniMind's label shift, gradient accumulation, AdamW, warm-up + cosine LR, gradient clipping with GradScaler, bf16, checkpoints and resume, training memory</sub> |
| [`part2_phase03_packing_and_pretraining.md`](docs/english/part2_phase03_packing_and_pretraining.md) | <sub>Part 2 Phase 3+4 Data pipeline & packing, then run pretraining & evaluate: BOS / EOS / PAD, padding waste, token packing, cross-document attention and document masks, max_seq_len cost, validation loss and perplexity, checkpoint, generation</sub> |

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| P2-01 | 1 Pretraining | [`part2_exp01_pretrain.py`](experiments/part2_phase1_pretraining/part2_exp01_pretrain.py) | <sub>Lesson's `PretrainDataset` == MiniMind's (same loss); shapes `[2,7]→[2,7,6400]`; 4.66 M-param ModernGPT pretrained 3000 steps on 30k MiniMind samples: held-out loss 3.49 (ppl 32.9) with N(0, 0.02) init vs 5.45 with the lesson's N(0,1) tied embedding (first loss 248); `今天天气很好，我们一起去 → 公园` (p 0.84); BOS needed at inference</sub> | ✅ [log](result_logs/part2_exp01_pretrain.log) · [loss figure](docs/figures/part2_exp01_pretrain_loss.png) |
| P2-02 | 2 Training loop | [`part2_exp02_training_loop.py`](experiments/part2_phase2_training_loop/part2_exp02_training_loop.py) | <sub>Aligned labels + shifted loss == Phase 1 (double shift caught); accumulation == big batch (7.8e-9) but 10% off with padding unless token-weighted; AdamW and MiniMind `get_lr` by hand; unscale-before-clip shown with GradScaler; bf16 1.48× faster; upgraded loop 3.464 vs 3.493 held-out, batch 256 needs more data; bit-exact resume</sub> | ✅ [log](result_logs/part2_exp02_training_loop.log) · [figure](docs/figures/part2_exp02_training_loop.png) |
| P2-03 | 3+4 Packing & pretraining | [`part2_exp03_packing_pretrain.py`](experiments/part2_phase3_packing_pretraining/part2_exp03_packing_pretrain.py) | <sub>Padding at 512 keeps only 40% real tokens (max_len 128 truncated 73% of texts); lesson's `pack_documents`; EOS does not block attention, a document mask equals running alone (2.1e-7); attention ×4 per 2× T; same compute: packed 12.3 M vs padded 4.9 M real tokens, held-out 3.835 vs 4.231; `add_special_tokens=True` adds no BOS/EOS; checkpoint reload exact; 7/7 checklist</sub> | ✅ [log](result_logs/part2_exp03_packing_pretrain.log) · [figure](docs/figures/part2_exp03_packing_pretrain.png) |

## Part 3 — Supervised Fine-Tuning (SFT)

Starts from the Part 2 base model (`outputs/minigpt_pretrained.pth`, produced by `part2_exp03`). Shared code: [`minigpt/sft.py`](minigpt/sft.py). Data: the same [`scripts/prepare_part2_data.sh`](scripts/prepare_part2_data.sh) also fetches the first 20k lines of MiniMind's `sft_t2t_mini.jsonl`.

| Doc | Content |
|---|---|
| [`part3_phase01_sft_dataset.md`](docs/english/part3_phase01_sft_dataset.md) | <sub>Part 3 Phase 1+2 SFT dataset: pretraining vs SFT, MiniMind conversations, chat template, attention mask vs loss mask, assistant-only labels with -100, MiniMind's SFTDataset, implementing SFTDataset, debug table, compute view</sub> |
| [`part3_phase02_sft_training_loop.md`](docs/english/part3_phase02_sft_training_loop.md) | <sub>Part 3 Phase 3 SFT training loop: initialise from the pretrained model, why a smaller lr, fresh AdamW, one SFT step, full script, token-weighted loss, gradient accumulation, BF16, warm-up + cosine LambdaLR, checkpoint / resume, pretraining vs SFT, full fine-tuning</sub> |
| [`part3_phase03_chat_inference.md`](docs/english/part3_phase03_chat_inference.md) | <sub>Part 3 Phase 4 evaluate & chat inference: random vs base vs SFT model, chat template with the generation prompt, autoregressive generation, greedy, temperature, top-k / top-p, the lesson's generate(), KV cache on GPU / XPU</sub> |

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| P3-01 | 1+2 SFT dataset | [`part3_exp01_sft_dataset.py`](experiments/part3_phase1_sft_dataset/part3_exp01_sft_dataset.py) | <sub>Real chat template (always inserts an empty think block); token-by-token labels; masked CE formula, zero grad at ignored logits but user embeddings still get gradient; lesson vs MiniMind `generate_labels` on 5k samples (`<\|im_end\|>\n`, truncated replies: 6.2% of samples lose all labels at 512); `[4,512]→[4,512,6400]`; masking leaves FLOPs unchanged; base model before SFT</sub> | ✅ [log](result_logs/part3_exp01_sft_dataset.log) |
| P3-02 | 3 SFT training loop | [`part3_exp02_sft_training.py`](experiments/part3_phase2_sft_training/part3_exp02_sft_training.py) | <sub>4 runs × 1500 steps: base lr 5e-5 / 3e-4 / 1e-5 and random init lr 3e-4, SFT val vs pretraining val (forgetting): 2.63 / 1.98 / 3.29 / 2.59, pretrain val 3.82 → 4.27 / 4.80 / 4.03; fresh AdamW; 38/38 tensors get grad; token-weighted accumulation 1.55e-07 vs 1.95e-02; lesson's LambdaLR gives lr 0 on step 1 and rises past the end; bit-exact resume with scheduler; chat before/after, 46/50 replies end with `<\|im_end\|>`</sub> | ✅ [log](result_logs/part3_exp02_sft_training.log) |
| P3-03 | 4 Evaluate & chat inference | [`part3_exp03_chat_inference.py`](experiments/part3_phase3_chat_inference/part3_exp03_chat_inference.py) | <sub>SFT val loss random 8.81 / base 5.04 / SFT 1.98; real template vs bare header vs no generation prompt (EOS 46 / 39 / 41 of 50); full forward == KV cache; greedy loops in 50/100; temperature table; top-p 0.9 keeps 1–450 candidates; the lesson's generate() returns the prompt too; KV cache 4.0× faster; memorisation: 39.5% vs 30.2% shared 8-grams, identity reply 6/96</sub> | ✅ [log](result_logs/part3_exp03_chat_inference.log) |

## Part 4 — Advanced LLM Training: LoRA, MoE & Knowledge Distillation

Starts from the Part 2 base model and the Part 3 SFT data. Shared code: [`minigpt/lora.py`](minigpt/lora.py), [`minigpt/moe.py`](minigpt/moe.py).

| Doc | Content |
|---|---|
| [`part4_phase01_lora.md`](docs/english/part4_phase01_lora.md) | <sub>Part 4 roadmap; Phase 1 LoRA: why LoRA, ΔW = BA and the 256× parameter cut, the forward with α/r, rank(BA) ≤ r, B = 0 initialisation, the lesson's LoRALinear, target modules in MiniGPT, training pipeline, GPU / XPU cost, merging adapters, exercises</sub> |
| [`part4_phase02_moe.md`](docs/english/part4_phase02_moe.md) | <sub>Phase 2 MoE: why MoE, experts + router, softmax / top-k / renormalisation, total vs active parameters, shapes, the lesson's MoEFeedForward, load balancing and the auxiliary loss, expert capacity, token dispatch with prefix sums, grouped GEMM, Intel Xe mapping, expert parallelism, MoE vs dense, MiniMind's MOEFeedForward</sub> |
| [`part4_phase03_distillation.md`](docs/english/part4_phase03_distillation.md) | <sub>Phase 3 knowledge distillation: why distil, hard vs soft labels, shared vocabulary, temperature, KL divergence = CE to soft targets, the τ² factor, F.kl_div order and batchmean, soft + hard loss with -100 masks, training loop, hidden-state distillation, GPU / XPU memory and offline logit caches</sub> |

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| P4-01 | 1 LoRA | [`part4_exp01_lora.py`](experiments/part4_phase1_lora/part4_exp01_lora.py) | <sub>Parameter math (256× / 16×); shapes, rank(ΔW) = 8; B = 0 gives base logits, grad A = 0 first, A = B = 0 never learns; lesson's LoRALinear leaves 5.1 M params trainable unless the whole base is frozen; SVD of the full-FT update: 27% energy in rank 8; 6 LoRA SFT runs vs full FT (1.975): q,v r8 4.16, all r8 3.31 / 3.14, all r32 2.80, + embedding 2.05; forgetting 4.12–4.64 vs 4.80; loss by label class; memory 83 → 21–29 MiB, no CPU speed-up; merge exact (1.6e-05), adapter 704 KiB–2.7 MiB, adapter swap</sub> | ✅ [log](result_logs/part4_exp01_lora.log) · [figure](docs/figures/part4_exp01_lora.png) |
| P4-02 | 2 MoE | [`part4_exp02_moe.py`](experiments/part4_phase2_moe/part4_exp02_moe.py) | <sub>Router example; the lesson's Expert has 525,568 params (bias); lesson loop == all-experts reference, dispatch counts / prefix sum, sorted dispatch identical; top-1 + renormalisation gives the router no gradient (MiniMind's straight-through fixes it); 5 pretraining runs at equal active params: dense 4.481, 8×top-2 + aux 4.305, no aux 4.355 with max expert share 36% and 30% drops at CF 1.25 (aux: 15%, 0.2%); top-1 no gain; grouped-GEMM tile padding; 2-device EP 53% remote; MiniMind aux = top_k × Switch</sub> | ✅ [log](result_logs/part4_exp02_moe.log) · [figure](docs/figures/part4_exp02_moe.png) |
| P4-03 | 3 Distillation | [`part4_exp03_distillation.py`](experiments/part4_phase3_distillation/part4_exp03_distillation.py) | <sub>Teacher = SFT model 5.4 M, student 1.3 M; lesson's softmax / KL 0.0915 examples; gradient = (1/τ)(p_S − p_T), τ²·\|grad\| constant only for τ ≫ logit spread; kl_div order, batchmean = 512× per token; lesson's loss with unshifted labels: CE 8.5 vs 2.4; 9 student runs: CE 2.605, KD τ1 2.502 (agree 69%), τ2 2.552, τ4 2.614, pure KD 2.698, top-32 cache 3.076 (keeps 23% of mass at τ2), + hidden 2.575; 1k data CE 4.252 vs KD 3.406; memory and cache sizes</sub> | ✅ [log](result_logs/part4_exp03_distillation.log) · [figure](docs/figures/part4_exp03_distillation.png) |

## Part 5 — Build an Advanced MiniGPT: Integrate LoRA, MoE & Distillation

One project instead of separate concepts: every model is built by [`minigpt/config.py`](minigpt/config.py) and trained / evaluated with [`minigpt/sft_runner.py`](minigpt/sft_runner.py) on the same SFT data, order and schedule as Part 3.

| Doc | Content |
|---|---|
| [`part5_phase01_project_setup.md`](docs/english/part5_phase01_project_setup.md) | <sub>Part 5 roadmap; Phase 1 project architecture: the pipeline, one MiniGPTConfig and its tensor shapes, checkpoint compatibility for LoRA and MoE, the project layout, the GPU / XPU view of each component</sub> |
| [`part5_phase02_lora.md`](docs/english/part5_phase02_lora.md) | <sub>Phase 2 MiniGPT + LoRA: what LoRA changes, parameter count, the lesson's LoRALinear (own base, 0.01·N(0,1) A, dropout), B = 0, insertion into attention, freeze by name, optimizer filter, XPU cost, merge and multiple adapters, exercise</sub> |
| [`part5_phase03_moe.md`](docs/english/part5_phase03_moe.md) | <sub>Phase 3 MiniGPT + MoE: dense vs MoE FFN, the router, shapes from batch to experts, the lesson's MoEFeedForward with torch.where + index_add_, MoE in the block, load-balancing loss, XPU execution, exercises</sub> |
| [`part5_phase04_distillation.md`](docs/english/part5_phase04_distillation.md) | <sub>Phase 4 teacher-student distillation: teacher / student configs and aligned vocabularies, soft targets vs CE, temperature, KL and its PyTorch order, τ², the shifted distillation_loss, training loop, eval() vs no_grad(), shape trace, memory cost, hidden-state distillation, exercises</sub> |
| [`part5_phase05_evaluation.md`](docs/english/part5_phase05_evaluation.md) | <sub>Phase 5 evaluation & comparison: one benchmark setup, parameters (total / trainable / active), memory (16 B per parameter, LoRA, MoE), perplexity with evaluate_perplexity, prefill vs decode, throughput and benchmark_forward with synchronize, Intel Xe view, the comparison framework, benchmark report, exercises</sub> |

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| P5-01 | 1 Project setup | [`part5_exp01_project_setup.py`](experiments/part5_phase1_project_setup/part5_exp01_project_setup.py) | <sub>One factory for dense / LoRA / MoE / LoRA+MoE / student; shapes by hooks (GQA K/V `[8,2,512,32]`); LoRA built before loading with strict=False leaves the base random (loss 7.83 vs 3.74), load-then-wrap is exact; dense ckpt into MoE: strict fails, strict=False silently random (8.51); upcycling dense FFN into 8 experts reproduces dense logits (8e-6); per-component CPU cost (attention core 152 GFLOP/s, KD softmax/KL 57 ms)</sub> | ✅ [log](result_logs/part5_exp01_project_setup.log) |
| P5-02 | 2 MiniGPT + LoRA | [`part5_exp02_lora.py`](experiments/part5_phase2_lora/part5_exp02_lora.py) | <sub>Lesson exercise (4,096 / 69,632); GQA q,k,v,o add 13,312 per layer; lesson's insertion builds a random base (loss 7.92 vs 3.74) unless W is copied; AdamW state = 2 × 53,248; +0.82% FLOPs unmerged; 4 LoRA SFT runs vs full FT 1.975: lesson q,k,v,o r8 lr 5e-4 3.882, lr 2e-3 3.682, Kaiming A 3.688, all 7 linears r16 2.949; merged exact (1.5e-5); two adapters swapped 3.67 each, merged together 6.21</sub> | ✅ [log](result_logs/part5_exp02_lora.log) |
| P5-03 | 3 MiniGPT + MoE | [`part5_exp03_moe.py`](experiments/part5_phase3_moe/part5_exp03_moe.py) | <sub>Only .mlp keys differ; lesson's router 0.636/0.364; shapes [4096,8]→[4096,2], 8,192 assignments; lesson MoE == all-experts reference == MoEFFN; imbalance aux 2.94 vs 1.00; SFT with the Part 3 recipe: dense 1.975 vs upcycled MoE 1.848 (pretrain 4.79 kept), identical experts 1.850 (diverge alone), random experts 1.870 but pretrain 5.47; 0.78 vs 0.28 s/step; layer time split router 0.4 / experts 8.3 / combine 0.3 ms</sub> | ✅ [log](result_logs/part5_exp03_moe.log) |
| P5-04 | 4 Distillation | [`part5_exp04_distillation.py`](experiments/part5_phase4_distillation/part5_exp04_distillation.py) | <sub>Teacher 5.44 M → student 1.77 M; cat/dog KL 0.0787; the lesson's temperature chart vs real softmax; the shifted lesson loss == masked loss, teacher vs itself CE 1.67; dropout teacher noisy in train(), eval() alone still saves 279 MiB, no_grad 0; KD step saves 638 vs 488 MiB (SFT); 5 students (3000 steps): CE 2.074, KD τ2 2.162 / τ1 2.118 / α0.3 2.070 / + hidden 2.113; KD halves KL to the teacher (0.51 → 0.28) and lowers pretrain loss 6.42 → 5.89 without pretraining data</sub> | ✅ [log](result_logs/part5_exp04_distillation.log) |
| P5-05 | 5 Evaluation & comparison | [`part5_exp05_evaluation.py`](experiments/part5_phase5_evaluation/part5_exp05_evaluation.py) | <sub>Dense / LoRA / MoE / student on the same data, run alone: params 5.44 / 5.44 (0.35 trained) / 27.47 (8.60 active) / 1.77 M; training state 83 / 26 / 419 / 37 MiB; SFT PPL 7.21 / 19.08 / 6.35 / 7.93; EOS 83 / 85 / 88 / 80 of 100; TPOT b1 1.49 / 1.53 / 2.60 / 1.08 ms, batch-8 tok/s 3402 / 3403 / 1281 / 4058; LoRA unmerged +29% TPOT, 93 vs 37 matmuls; MoE decode has 48 host .item() reads; lesson's evaluate_perplexity and benchmark_forward</sub> | ✅ [log](result_logs/part5_exp05_evaluation.log) · [figure](docs/figures/part5_exp05_evaluation.png) |

## Part 6 — Preference Alignment & Reinforcement Learning

From SFT to preference alignment and RL (DPO, PPO, GRPO, CISPO, reasoning), starting from the Part 3 SFT model. Shared code: [`minigpt/dpo.py`](minigpt/dpo.py), [`minigpt/ppo.py`](minigpt/ppo.py), [`minigpt/grpo.py`](minigpt/grpo.py), [`minigpt/cispo.py`](minigpt/cispo.py), [`minigpt/reasoning.py`](minigpt/reasoning.py), [`minigpt/rl_pipeline.py`](minigpt/rl_pipeline.py). Data: MiniMind's `dpo.jsonl`, fetched by [`scripts/prepare_part2_data.sh`](scripts/prepare_part2_data.sh).

| Doc | Content |
|---|---|
| [`part6_phase01_preference_dpo.md`](docs/english/part6_phase01_preference_dpo.md) | <sub>Part 6 roadmap; Phase 1+2 preference alignment and DPO: DPO / PPO / GRPO / CISPO compared, the policy's sequence log-prob, Bradley-Terry reward model, reference model and the KL-regularised objective, shapes for DPO and GRPO, derivation of the optimal policy, implicit reward and DPO loss, get_batch_log_probs, compute_dpo_loss, training architecture, GPU / XPU cost</sub> |
| [`part6_phase02_ppo.md`](docs/english/part6_phase02_ppo.md) | <sub>Phase 3 PPO: actor / reference / reward / critic, generation as an RL episode, reward model and reward hacking, KL reward shaping, value model and advantage, GAE, importance sampling and the clipped surrogate, rollout and update shapes, policy / value / entropy losses, training loop, GPU / XPU cost, DPO vs PPO</sub> |
| [`part6_phase03_grpo.md`](docs/english/part6_phase03_grpo.md) | <sub>Phase 4 GRPO: why drop the critic, group sampling architecture, group-relative advantage, sequence reward broadcast to tokens, the clipped GRPO objective, the r − log r − 1 KL, shapes for B × G rollouts, compute_group_advantages and compute_grpo_loss, the pipeline, GPU / XPU bottlenecks, limitations, DPO vs PPO vs GRPO</sub> |
| [`part6_phase04_cispo.md`](docs/english/part6_phase04_cispo.md) | <sub>Phase 5 CISPO: GRPO's zero-gradient clipped tokens, clipping the importance weight under stop-gradient, the gradient derivation of GRPO vs CISPO, a worked example, shapes, compute_cispo_loss and why .detach(), GPU / XPU kernel view, where CISPO applies and its limits</sub> |
| [`part6_phase05_reasoning.md`](docs/english/part6_phase05_reasoning.md) | <sub>Phase 6 reasoning / thinking models: P(z, a \| x), same architecture, cold-start SFT, outcome-based RL and its credit-assignment limit, process reward models and step segmentation, outcome vs process shapes, PRM + GRPO / CISPO, the pipeline code, rollout cost on GPU / XPU, four challenges, how the Part 6 algorithms fit together</sub> |
| [`part6_phase06_integrate_benchmark.md`](docs/english/part6_phase06_integrate_benchmark.md) | <sub>Phase 7 integrate & benchmark: the system and its roles (policy, π_old, π_ref, reward model, verifier, critic), one model architecture, a unified rollout batch and response-only log-probs, DPO / PPO / GRPO / CISPO in one pipeline, the training loop and its five pitfalls, quality / stability / inference metrics, Pass@k, tokens and latency per correct answer, Intel XPU execution of rollout, reward and training, kernel fusion, benchmark design A / B / C, synchronised timing, the capstone</sub> |

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| P6-01 | 1+2 Preference & DPO | [`part6_exp01_preference_dpo.py`](experiments/part6_phase1_preference_dpo/part6_exp01_preference_dpo.py) | <sub>Token-by-token log-prob == one forward; Bradley-Terry numbers; closed-form π* = π_ref e^{r/β}/Z matches gradient ascent, β sweep; derivation checked (r recovered to 1e-7, C(x) cancels); dpo.jsonl: 82% of replies cut at 512, an EOS-requiring labeller would drop 53% of pairs; loss ln 2 at start; BT reward model 63.0% vs DPO implicit reward 67.8% (β 0.1, lr 1e-5); SFT on chosen 51.4% with 11× the KL; MiniMind's lr 4e-8 barely moves; reference 0 MiB activations, cached once</sub> | ✅ [log](result_logs/part6_exp01_preference_dpo.log) · [figure](docs/figures/part6_exp01_preference_dpo.png) |
| P6-02 | 3 PPO | [`part6_exp02_ppo.py`](experiments/part6_phase2_ppo/part6_exp02_ppo.py) | <sub>One-forward action log-probs == decode; lesson's shaping and GAE examples exact, batched GAE == direct sum; clipping gradients zero only in cases A / D; two reward models on disjoint halves (63.9% each, corr +0.87); 5 PPO runs × 300 iters: verifiable length reward −0.15 → +0.77 (40/40 EOS); RM reward β 0.1 +0.15 → +0.22, KL 0.9; β 0 reward hacking (KL 89, degenerate text, 0/40 EOS) that also fools the second RM; no clipping ratio 7.05; no critic +0.19; rollout = 71% of time</sub> | ✅ [log](result_logs/part6_exp02_ppo.log) · [figure](docs/figures/part6_exp02_ppo.png) |
| P6-03 | 4 GRPO | [`part6_exp03_grpo.py`](experiments/part6_phase3_grpo/part6_exp03_grpo.py) | <sub>Lesson's group-advantage test exact, all-equal groups give 0, dim=1 vs global; GRPO loss == PPO loss with broadcast A; k3 KL ≥ 0, unbiased, 22× less noisy near the reference; real B 8 × G 4 shapes; repeat vs repeat_interleave ordering bug; per-response mean weights short answers 10×; verifier 12.5% → 88% (G 4) / 92.5% (G 8) / 80% (G 2), all-equal groups ≈ p^G + (1−p)^G; with RM-A the std normalisation drives KL to 21 (PPO: 0.9); group sampling with a shared prefill 4.1× faster</sub> | ✅ [log](result_logs/part6_exp03_grpo.log) · [figure](docs/figures/part6_exp03_grpo.png) |
| P6-04 | 5 CISPO | [`part6_exp04_cispo.py`](experiments/part6_phase4_cispo/part6_exp04_cispo.py) | <sub>GRPO r 1.5, A 1: J 1.2 with zero gradient, CISPO 1.2; gradient grid: GRPO 0 only for (A>0, r>1.2), (A<0, r<0.8), CISPO always clip(r)·A, identical on-policy; without .detach() a positive advantage pushes tokens down; tokens GRPO silences are the low-probability ones (17.5% of p<0.01 vs 0% of p>0.5); verifier runs: 2 epochs GRPO 89% / CISPO 84%, 8 epochs GRPO 93% / CISPO 78% with more drift (KL 13.3 vs 9.9); no-detach 3%; RM-A alike</sub> | ✅ [log](result_logs/part6_exp04_cispo.log) · [figure](docs/figures/part6_exp04_cispo.png) |
| P6-05 | 6 Reasoning | [`part6_exp05_reasoning.py`](experiments/part6_phase5_reasoning/part6_exp05_reasoning.py) | <sub>3-digit addition with a digit-step CoT: log P(z,a\|x) = log P(z\|x) + log P(a\|x,z) exact; same SFT budget CoT 100% vs direct 80.3% (9× tokens), both 0% on 4 digits; outcome reward 1 for a wrong-step reply, rule and learned PRM (84.3% step acc); RL from a 41% start: outcome GRPO 37.3%, outcome + step-level process advantage 53.0%, CISPO 23.0%, T 1.0 sampling 33.7% (3% correct samples); a lenient verifier and a format-only PRM hacked; lesson's 8 GiB KV-cache example</sub> | ✅ [log](result_logs/part6_exp05_reasoning.log) · [figure](docs/figures/part6_exp05_reasoning.png) |
| P6-06 | 7 Integrate & Benchmark | [`part6_exp06_integrate_benchmark.py`](experiments/part6_phase6_integrate_benchmark/part6_exp06_integrate_benchmark.py) | <sub>One rollout / update pipeline (`rl_pipeline.py`) gives bit-identical weights to Phase 05 and reproduces its runs (37.3 / 53.0 / 23.0%); roles: PPO 207.6 MiB of models vs GRPO 103.8; real batch shapes, response-only log-probs = slices of the full log-softmax at 1/10,382 of the memory; five pitfalls measured: non-detached old_logps → GRPO grad norm 4.8e-9, π_old recomputed per epoch → 0% clipping, KL to π_old ≈ no KL (1.66 vs 1.57), mask, staleness (4.1% clipped at k 32); benchmark A: process GRPO 53.0% / Pass@8 78%, DPO lr 1e-5 collapses to 1.7%, lr 1e-6 44.7%, CoT 43.6 vs direct 5.8 tokens per correct answer; B: rollout decode 55% of each iteration, PPO critic +19%; C: TTFT / TPOT median and P95 vs context, KV cache 2 KiB / token</sub> | ✅ [log](result_logs/part6_exp06_integrate_benchmark.log) · [figure](docs/figures/part6_exp06_integrate_benchmark.png) |

## Part 7 — Advanced Reasoning Model Architecture & Training

MiniGPT as the root of two evolution tracks: **MiniDeepSeek** (MLA + DeepSeekMoE + reasoning RL) and **MiniQwen** (Gated DeltaNet + hybrid attention + MoE + MTP). The real models are read from their published `config.json` and safetensors headers (no weights), fetched by [`scripts/fetch_part7_model_shapes.py`](scripts/fetch_part7_model_shapes.py).

| Doc | Content |
|---|---|
| [`part7_phase01_architecture_evolution.md`](docs/english/part7_phase01_architecture_evolution.md) | <sub>Part 7 roadmap; Phase 1 architecture evolution: architecture vs reasoning capability, DeepSeek-R1 = DeepSeek-V3 backbone + multi-stage training (R1-Zero, cold start, GRPO, rejection sampling), MLA and DeepSeekMoE in brief, Qwen3.6-35B-A3B's 3 GDN : 1 gated-attention layout, why a recurrent state, full attention vs GDN on GPU / XPU, the three models side by side, Track A (MiniDeepSeek) and Track B (MiniQwen) stages, project structure, the 8-phase plan</sub> |

| # | Phase | Experiment | What it verifies | Status |
|---|---|---|---|---|
| P7-01 | 1 Architecture evolution | [`part7_exp01_architecture.py`](experiments/part7_phase1_architecture/part7_exp01_architecture.py) | <sub>DeepSeek-R1's config and all 91,991 tensor shapes equal DeepSeek-V3's (R1 differs only in training); parameter counts from config formulas == checkpoint headers exactly: V3 671.03 B total / 37.55 B active (5.6%), Qwen3.6-35B-A3B 34.66 B text + MTP + vision = 35.95 B / 3.45 B active, `GGGA` × 10; KV cache per token MiniGPT 1 KiB, V3 MLA 68.6 KiB (1.41% of per-head K/V: 8.6 vs 610 GiB at 128K), Qwen 20 KiB + 61.4 MiB constant GDN state; toy gated delta rule: linear-attention recurrence == masked QKᵀV, delta rule overwrites, decode 66 µs constant vs attention 28 → 765 µs (T 512 → 32K); one RL pipeline trains MHA / GQA / MoE unchanged; lesson table corrections (sigmoid group routing, YaRN 163,840, partial RoPE, our MiniGPT already GQA + RoPE)</sub> | ✅ [log](result_logs/part7_exp01_architecture.log) · [figure](docs/figures/part7_exp01_architecture.png) |

## Environment

All experiments run inside one long-lived Docker container `new_transformer` (CPU, PyTorch 2.5.1); the repo is mounted at `/work` in the container.

```bash
./container.sh build      # build the image new-transformer:cpu
./container.sh start      # start the container (reused if it exists, --restart unless-stopped)
./container.sh exec python experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py
./container.sh shell      # interactive shell
./container.sh status
```

Every experiment self-checks with `assert`s and must print `EXPnn PASS` (Parts 2–6: `PARTn EXPnn PASS`) on its last line before it is committed.

## Layout

```
Dockerfile          python:3.12-slim + torch 2.5.1 (CPU) + numpy + pytest + matplotlib + transformers
container.sh        build / start / exec / shell / status
minigpt/            Part 1's ModernGPT, Part 2 datasets and training utilities, Part 3 SFT dataset, Part 4 LoRA and MoE, Part 5 config and SFT runner, Part 6 DPO, PPO, GRPO and CISPO (shared by Parts 2–6)
experiments/        experiment scripts, one directory per phase (Part 2: part2_phaseN_*)
result_logs/        output of every experiment run
dataset/            small datasets that are committed (pretrain_tiny.jsonl)
scripts/            data preparation (prepare_part2_data.sh)
docs/english/       one doc per phase in English (Part 1: phaseNN_*.md, Part 2: part2_phaseNN_*.md)
docs/chinese/       the same docs in Chinese
docs/figures/       figures generated by the experiments (shared by both languages)
data/, outputs/     downloaded data and checkpoints (git-ignored)
```
