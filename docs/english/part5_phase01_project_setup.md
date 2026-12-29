**English** | [中文](../chinese/part5_phase01_project_setup.md)

# Part 5 / Phase 01 — Project Architecture & Experiment Setup

> Experiment: [`part5_exp01_project_setup.py`](../../experiments/part5_phase1_project_setup/part5_exp01_project_setup.py), output: [`part5_exp01_project_setup.log`](../../result_logs/part5_exp01_project_setup.log).
> Shared code added in this phase: [`minigpt/config.py`](../../minigpt/config.py) (`MiniGPTConfig`, `build_model`, `count_parameters`, checkpoint paths), [`minigpt/sft_runner.py`](../../minigpt/sft_runner.py) (one SFT data / training / evaluation setup for all of Part 5) and `upcycle_dense_to_moe` in [`minigpt/moe.py`](../../minigpt/moe.py).

Parts 1–4 covered the Transformer, pretraining, SFT, LoRA, MoE and knowledge distillation one at a time. Part 5 **integrates them into one MiniGPT project, so they become models that can be run, trained and compared** rather than separate concepts.

| Phase | Content |
|---|---|
| 1 — Project architecture & experiment setup | unify the model, tokenizer, checkpoints, dataset and training pipeline (this phase) |
| 2 — MiniGPT + LoRA | load the base model, freeze the original weights, insert LoRA adapters, run SFT |
| 3 — MiniGPT + MoE | replace the dense FFN with router + experts, add the load-balancing loss |
| 4 — Teacher-student distillation | train a smaller student with a larger teacher |
| 5 — Evaluation & performance comparison | compare dense, LoRA, MoE and distilled models: parameters, memory, latency, perplexity |

This phase writes no kernels and trains nothing yet: it gets the project design right first.

## 1. What the project looks like

```text
MiniMind dataset (pretraining / SFT / distillation)
  → tokenizer (text → input_ids → [B, T])
  → MiniGPT backbone: embedding → Transformer blocks → norm
       FFN: dense FFN | MoE FFN;  optional LoRA adapters on the linear layers
  → LM head ([B, T, d_model] → [B, T, vocab_size])
  → next-token prediction / chat response
```

LoRA and MoE are two different model modifications: LoRA changes how a linear layer's parameters are trained, MoE changes the computation of the FFN. They can be combined, e.g. LoRA on the linear layers inside the MoE experts.

## 2. One model configuration

```python
class MiniGPTConfig:
    vocab_size = 6400
    max_seq_len = 512
    d_model = 256
    n_layers = 4
    n_heads = 8
    d_ff = 1024
    dropout = 0.1
```

Every tensor shape depends on these values, $X \in \mathbb{R}^{B\times T\times d_{\text{model}}}$. With B = 8, T = 512, d_model = 256, vocab_size = 6400 and `head_dim = 256 / 8 = 32`:

| Tensor | Shape |
|---|---|
| input IDs | `[8, 512]` |
| embedding | `[8, 512, 256]` |
| Q / K / V | `[8, 8, 512, 32]` |
| attention scores | `[8, 8, 512, 512]` |
| FFN hidden | `[8, 512, 1024]` |
| LM logits | `[8, 512, 6400]` |

## 3. Checkpoint compatibility

```python
pretrained_model = MiniGPT(config)
checkpoint = torch.load("pretrained_model.pth", map_location="cpu")
pretrained_model.load_state_dict(checkpoint)
```

**The pretrained model and the fine-tuning model must keep compatible parameter shapes.** The Q projection $W_Q \in \mathbb{R}^{256\times256}$ with LoRA becomes $W'_Q = W_Q + \frac{\alpha}{r}BA$ with $A \in \mathbb{R}^{r\times256}$, $B \in \mathbb{R}^{256\times r}$, so $BA \in \mathbb{R}^{256\times256}$: the original weight keeps its shape and LoRA only adds two low-rank matrices.

MoE is different. The dense FFN has one $W_1 \in \mathbb{R}^{1024\times256}$; an MoE layer has several experts with their own FFN weights. **A dense checkpoint cannot be loaded losslessly as an MoE checkpoint**; it needs a designed weight initialisation or conversion.

## 4. Project layout

```text
MiniGPT/
├── config.py, model.py, tokenizer.py
├── dataset/        pretrain_dataset.py, sft_dataset.py
├── modules/        attention.py, feedforward.py, lora.py, moe.py
├── trainers/       pretrain.py, sft.py, train_lora.py, train_moe.py, distillation.py
├── checkpoints/
└── evaluation/     perplexity.py, benchmark.py
```

## 5. The GPU / Intel XPU view

| Component | Main computation | XPU focus |
|---|---|---|
| QKV projection | GEMM | DPAS, GRF |
| attention | QKᵀ, PV | GRF, SLM, subgroup |
| dense FFN | GEMM | DPAS, memory bandwidth |
| MoE router | GEMM + top-k | reduction, gather, scatter |
| MoE experts | grouped GEMM | DPAS, workgroup scheduling |
| LoRA | two small GEMMs | kernel launches, fusion opportunities |
| distillation | softmax + KL | memory bandwidth, reduction |

The goal is not only to compare parameter counts but to see how each architecture change alters the execution pattern on a GPU / XPU.

## 6. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | The core property of LoRA? | it freezes the base model and trains only a low-rank adapter |
| 2 | Why can a dense FFN checkpoint not be loaded directly into an MoE model? | the experts change the parameter layout and count |
| 3 | Can LoRA and MoE be used together? | yes: LoRA adapts parameters, MoE changes the FFN architecture |

## 7. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

**One factory for every model** (`build_model` in `minigpt/config.py`):

| Model | Total | Trainable | Frozen |
|---|---:|---:|---:|
| dense (the Part 2 / 3 model) | 5,441,792 | 5,441,792 | 0 |
| dense + LoRA q, k, v, o r 8 | 5,495,040 | 53,248 | 5,441,792 |
| MoE 8 × d_ff 512, top-2 | 14,887,168 | 14,887,168 | 0 |
| MoE + LoRA r 8 in every expert (96 `LoRALinear`) | 15,476,992 | 589,824 | 14,887,168 |
| student d_model 128, 4 layers | 1,770,624 | 1,770,624 | 0 |

| Section | Measured |
|---|---|
| §2 config | this repo's backbone is the Part 1 ModernGPT: **GQA** with 2 KV heads and no dropout, where the lesson's config is MHA with dropout 0.1. Hooks on a real forward of 8 × 512 SFT samples give the lesson's table except **K / V `[8, 2, 512, 32]`** (4× smaller than MHA's `[8, 8, 512, 32]`); attention scores of one layer are 64 MiB in fp32, logits 100 MiB |
| §3 LoRA | building the LoRA model first and then loading the dense checkpoint with `strict=False` reports 48 missing (`*.lora_A`, `*.base.weight`) and 16 unexpected (`*.q_proj.weight`) keys and **leaves the base weights random**: pretraining val loss 7.827 instead of 3.739. Remapping the keys to `*.base.weight`, or simply loading the dense checkpoint and then wrapping (`apply_lora`), gives 3.739 exactly; after `merge_lora` the state_dict loads into the plain model with `strict=True` |
| §3 MoE | loading the dense checkpoint into the MoE model fails with `strict=True` (missing `mlp.gate`, `mlp.experts.*`, unexpected `mlp.gate_proj`); with `strict=False` 100 keys stay at random init and the loss is **8.511**, a silent failure. **Upcycling** (copy each block's dense SwiGLU into all 8 experts) reproduces the dense logits to 8.1e-06 for top-2 and 9.4e-06 for top-1, because the renormalised routing weights sum to 1; 1% weight noise still gives 3.739 |
| §4 layout | every directory of the lesson's layout maps to a file of this repo (table below) |
| §5 costs | one layer on [8, 512], fp32, 16 threads (table below) |

| Lesson's layout | This repo |
|---|---|
| `config.py` | `minigpt/config.py` |
| `model.py`, `modules/attention.py`, `feedforward.py` | `minigpt/modern_gpt.py` |
| `tokenizer.py` | `data/minimind` (the MiniMind tokenizer) |
| `dataset/pretrain_dataset.py`, `sft_dataset.py` | `minigpt/dataset.py`, `minigpt/sft.py` |
| `modules/lora.py`, `moe.py` | `minigpt/lora.py`, `minigpt/moe.py` |
| `trainers/*.py` | `minigpt/train_utils.py`, `minigpt/sft_runner.py`, `experiments/` |
| `checkpoints/` | `outputs/` (git-ignored) |
| `evaluation/perplexity.py`, `benchmark.py` | `experiments/part5_phase5_evaluation/` |

| Component (one layer, [8, 512]) | ms | GFLOP | GFLOP/s |
|---|---:|---:|---:|
| QKV projections | 0.50 | 0.81 | 1,619 |
| attention core QKᵀ, softmax, PV | 14.1 | 2.15 | 152 |
| whole attention module (with RoPE, mask, GQA repeat) | 31.1 | | |
| dense SwiGLU FFN d_ff 1024 | 8.6 | 6.44 | 750 |
| MoE router GEMM + softmax + top-2 | 0.35 | 0.02 | 48 |
| MoE FFN 8 × d_ff 512, top-2 | 6.1 | 6.44 | 1,057 |
| q_proj with LoRA r 8, unmerged | 0.29 | 0.57 | 1,992 |
| plain q_proj | 0.15 | 0.54 | 3,484 |
| KD: softmax + log_softmax + KL over 6,400 (4,096 positions) | 57.1 | | |

Findings:
- **Use one factory and one data setup.** All later Part 5 experiments build their models with `build_model` and train with `sft_runner.train_sft` (same 17,823 conversations, sample order, schedule and evaluation as Part 3 Phase 02), so their numbers are directly comparable.
- **Checkpoint mistakes fail silently.** `strict=False` is the usual way to load a base model into an adapted model, and here it leaves either the LoRA base weights (loss 7.8) or the MoE experts (loss 8.5) random without an error. Load the dense checkpoint first and then wrap, and check the loss right after loading.
- **Dense → MoE has a lossless conversion.** Copying the dense FFN into every expert gives exactly the dense function at step 0; Phase 3 fine-tunes from it.
- **FLOPs are not time on CPU either.** The attention core runs at 152 GFLOP/s against 1,600–3,500 for the projections (softmax, masking, small batched GEMMs); the KD softmax / KL over the vocabulary takes longer than a whole FFN layer; an unmerged LoRA branch doubles the time of a projection for +6% FLOPs.

## Next: [Part 5 / Phase 02 — MiniGPT + LoRA](part5_phase02_lora.md)

The lesson's `LoRALinear` in MiniGPT's attention: freezing the base weights, counting trainable parameters and a complete LoRA SFT training loop.
