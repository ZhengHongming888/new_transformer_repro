**English** | [中文](../chinese/part5_phase05_evaluation.md)

# Part 5 / Phase 05 — Model Evaluation & Performance Comparison

> Experiment: [`part5_exp05_evaluation.py`](../../experiments/part5_phase5_evaluation/part5_exp05_evaluation.py), output: [`part5_exp05_evaluation.log`](../../result_logs/part5_exp05_evaluation.log).
> Compares the four models built in this part: dense (the Part 3 full fine-tuning), LoRA ([Phase 02](part5_phase02_lora.md)), MoE ([Phase 03](part5_phase03_moe.md)) and the distilled student ([Phase 04](part5_phase04_distillation.md)), all on the same 935 validation conversations, tokenizer, prompts and sequence lengths, run alone on the CPU.

The last phase of the MiniGPT project answers a central LLM-engineering question: **on the same dataset, hardware and evaluation conditions, which is better: dense, LoRA, MoE or distillation?** Neither the parameter count nor the training loss alone decides it; quality, memory, compute, latency and hardware efficiency all count.

## 1. One benchmark setup

```text
same evaluation dataset (same tokenizer / prompts / sequence length)
  → dense (standard FFN) | LoRA (base + adapter) | MoE (router + experts) | distilled (small student)
  → benchmark & evaluation: quality · memory · latency · throughput · hardware utilisation
```

All models must be tested under the same conditions; e.g. comparing dense at batch 1 with MoE at batch 16 says nothing.

## 2. Metric 1 — parameters

With `d_model = 256, d_ff = 1024, n_layers = 4, vocab_size = 6400`, MHA and a dense FFN (no bias):

$$P_{FFN} = d_{\text{model}}d_{ff} + d_{ff}d_{\text{model}} = 2 \times 256 \times 1024 = 524{,}288,\qquad P_{FFN,\text{total}} = 4 \times 524{,}288 = 2{,}097{,}152$$

With `num_experts = 8, top_k = 2`: $P_{\text{experts}} = 8 \times 524{,}288 = 4{,}194{,}304$ per layer, $16{,}777{,}216$ for four layers, but only $P_{\text{active}} = 2 \times 524{,}288 = 1{,}048{,}576$ per token. **An MoE can have far more total parameters than the dense model while each token activates only some experts.** The router parameters also count towards the total.

```python
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}
```

For LoRA look at total (base + adapter), trainable (usually only the adapter) and frozen (the base). For MoE look at total expert parameters, active expert parameters per token and router parameters. Active parameters are not the weight memory: all experts normally stay stored even if a token uses two.

## 3. Metric 2 — memory

Parameter count is not training memory: weights, gradients, optimizer states, activations, temporary workspace and communication buffers all count. With FP32 weights and gradients and AdamW:

| Component | Bytes / parameter |
|---|---:|
| FP32 weights | 4 |
| FP32 gradients | 4 |
| Adam first moment | 4 |
| Adam second moment | 4 |
| total | 16 |

$M_{\text{training}} \approx 16P$ bytes; 100 M parameters ≈ 1.6 GB before activations, workspace and framework overhead (BF16 mixed precision lays memory out differently). LoRA saves training memory because the base needs no weight gradients and no AdamW states, but the frozen weights still sit in memory and part of the activations is kept to compute the LoRA gradients. For MoE $M_{\text{weights}} \propto P_{\text{total}}$: top-2 lowers the active compute per token, not the stored weights.

## 4. Metric 3 — perplexity

$$PPL = e^{\text{Loss}}$$

| Model | Validation loss | Perplexity |
|---|---:|---:|
| Dense | 2.00 | 7.39 |
| LoRA | 1.75 | 5.75 |
| MoE | 1.60 | 4.95 |
| Distilled | 1.85 | 6.36 |

(hypothetical numbers illustrating the computation, e.g. $e^{2.00} = 7.39$, $e^{1.60} = 4.95$; lower is better). Perplexity is only interpretable on a comparable evaluation set and tokenizer; an SFT model's perplexity should be computed on assistant-response validation data; lower perplexity does not mean better instruction following; a distilled model is not necessarily better than its teacher.

```python
@torch.no_grad()
def evaluate_perplexity(model, loader, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for input_ids, labels in loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        logits = model(input_ids)
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        loss_sum = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
                                   ignore_index=-100, reduction="sum")
        valid_tokens = (shift_labels != -100).sum()
        total_loss += loss_sum.item()
        total_tokens += valid_tokens.item()
    mean_loss = total_loss / max(total_tokens, 1)
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss)}
```

`reduction="sum"` matters: batches hold different numbers of valid tokens, and averaging batch losses would weight short and long sequences equally. The token-level average is $L = \frac{\sum_b \text{Loss}_b^{\text{sum}}}{\sum_b N_b^{\text{valid}}}$.

## 5. Metric 4 — prefill vs decode latency

- **Prefill** processes the whole prompt at once and builds the KV cache: `[B, T_prompt, d_model]` → attention + FFN → KV cache. With $B = 8, T = 512$ the dense FFN costs about $\text{FLOPs}_{FFN} \approx 4BTd_{\text{model}}d_{ff}$ (2 FLOPs per multiply-add, no bias or activation).
- **Decode** processes one new token per step and reads the cached history: `[B, 1, d_model]`, $\text{FLOPs}_{FFN} \approx 4Bd_{\text{model}}d_{ff}$; the real latency also depends on memory bandwidth, batch size and kernel efficiency.

| Model | Main decode effect |
|---|---|
| Dense | regular GEMMs |
| LoRA | two extra small GEMMs if not merged |
| MoE | router, dispatch, expert GEMMs, combine |
| Distilled | a smaller student, usually less weight and compute |

Even with fewer active FLOPs, MoE may not get the expected latency gain because of dispatch, small GEMMs and expert imbalance.

## 6. Metric 5 — throughput

Measure prefill throughput (prompt tokens / s), decode throughput (generated tokens / s), end-to-end latency, TTFT (time to first token) and TPOT (time per output token). For serving also fix batch size, prompt length, output length, number of concurrent requests, KV-cache configuration, precision and warm-up iterations.

```python
@torch.no_grad()
def benchmark_forward(model, input_ids, device, warmup=10, iterations=50):
    model.eval()
    for _ in range(warmup):
        _ = model(input_ids)
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        _ = model(input_ids)
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {"avg_latency_ms": elapsed * 1000 / iterations}
```

`synchronize()` is needed because GPU / XPU execution is asynchronous: after Python launches a kernel the CPU continues while the device is still working, so without synchronisation the measured time is not the device execution time. This example measures a fixed-input forward, not full autoregressive decode or the serving scheduler.

## 7. Intel Xe: analysing the four models

| Component | Dense | LoRA | MoE | Distilled |
|---|---|---|---|---|
| DPAS | dense GEMM | base + small GEMMs | expert GEMMs | smaller GEMMs |
| GRF | tiles / accumulators | extra LoRA intermediates | routing / expert tiles | smaller working set |
| SLM | specific tile sharing | depends on the kernel | token / expert cooperation | depends on the kernel |
| Subgroup | GEMM / softmax | GEMM / element-wise | top-k / reduction | GEMM / softmax |
| Memory bandwidth | weights / KV | base weights / adapter | expert weights / dispatch | fewer weights |

**Fewer FLOPs do not necessarily mean lower kernel latency.** A dense FFN is one large GEMM, `[4096, 256] × [256, 1024]`, which DPAS runs with large tiles; MoE splits the tokens into 8 smaller, uneven GEMMs (`[1024, 256]`, `[900, 256]`, `[800, 256]`, …), which affects DPAS tile utilisation, workgroup scheduling, memory access patterns, GRF pressure and kernel-launch overhead. MoE optimisation is therefore also token permutation, grouped GEMM and load balancing. These are architecture-level directions; whether a given Xe kernel uses a particular SLM or DPAS mapping must be checked against its source and a profiler.

## 8. The comparison framework

| Evaluation | Dense | LoRA | MoE | Distilled |
|---|---|---|---|---|
| total parameters | baseline | close to the base | usually larger | smaller |
| trainable parameters | all | a small adapter | depends on training | the whole student |
| weight memory | baseline | close to the base | possibly larger | usually smaller |
| training cost | higher | usually lower | depends on the experts | teacher + student |
| inference compute | baseline | close to the base once merged | active compute can drop | usually lower |
| routing overhead | none | none | yes | none |
| deployment complexity | low | adapter management | higher | low |

There is no absolute winner: LoRA for cheap adaptation of an existing model, MoE to grow capacity while controlling active compute, distillation to deploy a smaller model, and the dense Transformer as the simple, stable baseline.

## 9. The benchmark report

| Metric | Dense | LoRA | MoE | Student |
|---|---:|---:|---:|---:|
| total params, trainable params, weight memory, validation loss, perplexity, prefill latency, decode TPOT, tokens / s | — | — | — | — |

(the lesson's template; first test all models with the same BF16 precision, batch size and sequence length, then each at its best configuration). Section 11 fills it in.

## 10. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | 8 experts, top-2: does the weight memory only hold 2 experts? | no: all experts are usually stored |
| 2 | After merging LoRA, does inference still run a separate LoRA branch? | no: $W_{\text{merged}} = W + \frac{\alpha}{r}BA$ is a plain linear layer |
| 3 | Why synchronise in a GPU / XPU benchmark? | asynchronous execution would make the timing wrong |
| 4 | Fewer active FLOPs: is MoE always faster than dense? | no: dispatch, grouped GEMM, memory access and imbalance can cancel it |
| 5 | Does a lower perplexity always mean better instruction following? | no |

The lesson closes the roadmap: Part 1 MiniGPT from scratch (Transformer, MHA, GQA, RoPE, KV cache, inference), Part 2 pretraining, Part 3 SFT, Part 4 LoRA / MoE / distillation, Part 5 integration and evaluation; and notes that a design is not a verified project until training, checkpoints and benchmarks actually run. In this repo every part has been run; the suggested next step is the same pipeline end to end on an Intel XPU with the PyTorch profiler (DPAS, memory bandwidth, kernel latency, utilisation).

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU, 16 threads, machine otherwise idle)

Models: **dense** = the Part 3 full fine-tuning (`outputs/minigpt_sft.pth`); **LoRA** = Phase 02's best adapter (all 7 linears, r 16), merged (`part5_lora_merged.pth`) and unmerged (base + adapter); **MoE** = Phase 03's upcycled 8 × d_ff 1024 top-2 (`part5_moe_sft.pth`); **student** = Phase 04's distilled d_model 128 student (`part5_student.pth`). Quality on the 935 validation conversations (assistant tokens) and 500 pretraining documents; greedy chat on 100 held-out first turns (≤ 160 tokens); latency in fp32 with the KV cache, prompt 128 for TTFT / TPOT, best of 3, 64 decode steps.

| Metric | Dense | LoRA | MoE | Student |
|---|---:|---:|---:|---:|
| total params | 5.44 M | 5.44 M (merged) | 27.47 M | 1.77 M |
| trainable params (its training) | 5.44 M | 0.35 M | 27.47 M | 1.77 M |
| active params / token | 5.44 M | 5.44 M | 8.60 M | 1.77 M |
| weight memory bf16 (deployed) | 10.4 MiB | 10.4 MiB | 52.4 MiB | 3.4 MiB |
| training state (16 B / trained param + 4 B / frozen) | 83.0 MiB | 26.1 MiB | 419.2 MiB | 37.4 MiB (+ bf16 teacher) |
| activations saved per step (8 × 512, bf16) | 778 MiB | 736 MiB | 1,022 MiB | 488 MiB |
| SFT val loss / **perplexity** | 1.975 / 7.21 | 2.949 / 19.08 | **1.848 / 6.35** | 2.070 / 7.93 |
| pretraining perplexity | 121.9 | 103.1 | 120.3 | 511.9 |
| greedy replies ending with EOS / 100 | 83 | 85 | **88** | 80 |
| replies with a repeated 8-gram / 100 | 52 | 61 | **39** | 49 |
| identity reply (jingyaogong) / 100 | 6 | 7 | 1 | 0 |
| prefill 1 × 512 / 8 × 512 | 9.9 / 214 ms | 10.2 / 227 ms | 24.6 / 231 ms | **6.9 / 57 ms** |
| TTFT, 1 × 128 prompt | 5.5 ms | 5.5 ms | 12.8 ms | **3.3 ms** |
| decode TPOT batch 1 / batch 8 | 1.49 / 2.35 ms | 1.53 / 2.35 ms | 2.60 / 6.25 ms | **1.08 / 1.97 ms** |
| decode tokens / s, batch 8 | 3,402 | 3,403 | 1,281 | **4,058** |
| prefill GFLOP, 8 × 512 | 53.2 | 53.2 | 79.0 | 18.8 |

![part5 exp05 evaluation](../figures/part5_exp05_evaluation.png)

| Section | Measured |
|---|---|
| §2 | the lesson's arithmetic reproduces: 524,288 / 2,097,152 / 4,194,304 / 16,777,216 / 1,048,576; this repo's SwiGLU FFN has 786,432 per layer. Unmerged LoRA: total 5,794,048, trainable 352,256, frozen 5,441,792; MoE router 8,192 parameters |
| §4 | the lesson's `evaluate_perplexity` (token sum / valid tokens) vs a mean of batch means: 1.975 vs 1.975, 2.949 vs 2.948, 1.848 vs 1.848: identical here, because each batch of 4 long conversations holds a similar number of assistant tokens; `PPL = e^loss` as in the lesson (e^2.00 = 7.39) |
| §5 FLOPs | the lesson's dense-FFN prefill estimate $4BTd\,d_{ff}$ = 4.29 GFLOP per layer is for a 2-matrix FFN; SwiGLU's 3 matrices give 6.44, which `FlopCounterMode` confirms. MoE: 12.90 GFLOP per FFN layer (top-2 of full-size experts = 2×). Unmerged LoRA +5.4% prefill FLOPs |
| §6 | `benchmark_forward` with warm-up: the first forward of a fresh model takes 11.8 ms vs 10.0 ms steady; on CPU `synchronize` is not needed (execution is synchronous) |
| LoRA merged vs not | identical quality (2.949); unmerged TPOT 1.98 vs 1.53 ms (+29%), prefill 8 × 512 265 vs 227 ms, 93 vs 37 matrix products and 806 vs 526 aten ops per decode step |
| operators per decode step (batch 1) | dense 526 aten ops / 37 matrix products; MoE 770 / 53, including **48 `_local_scalar_dense`** (`.item()` in `MoEFFN.forward`: 8 expert counts plus 2 offsets for each of the 2 selected experts = 12 per layer), host round-trips that on a GPU / XPU would synchronise the device every step; student 518 / 37 |

Findings:
- **There is no single winner, as the lesson says, and the measurements show where each one stands.** MoE gives the best quality (perplexity 6.35 vs 7.21, fewest loops, most EOS stops) at 5× the weights and 1.7–2.7× the latency; the distilled student is the fastest and smallest (3.1× fewer weights, 1.4× faster decode, 3.8× faster batch prefill) at a perplexity 10% worse than dense; LoRA trained only 6.5% of the parameters with 3.2× less training state but is clearly the weakest model here (19.08); dense remains the balanced baseline.
- **Latency follows bytes and kernel count more than FLOPs at small batch.** At batch 1 the student has 2.8× fewer FLOPs than dense but decodes only 1.4× faster; MoE has 1.5× the FLOPs of dense but decodes 1.7× slower (batch 8: 2.7×), because its decode step runs 53 instead of 37 matrix products plus 48 host-side `.item()` reads. Only at 8 × 512 prefill does MoE approach dense (231 vs 214 ms), when its expert GEMMs are big enough.
- **Merge LoRA for deployment.** Merged, it costs exactly the dense model; unmerged, the extra 56 small GEMMs per decode step add 29% to TPOT for 0.8–5% more FLOPs.
- **Perplexity is not the whole story.** The student's SFT perplexity (7.93) is close to dense, but its pretraining perplexity is 512 (it never saw general text beyond what the teacher's soft targets carried), and all models still loop in 39–61% of greedy replies: instruction-following quality needs its own evaluation.
- **On a GPU / XPU the MoE result would change most.** The host reads of the expert counts become device synchronisations, and the uneven per-expert M (629–1,367 tokens) meets DPAS tile utilisation; a grouped-GEMM, sync-free dispatch is the first optimisation to profile.

## Next: [Part 6 / Phase 01 — Preference Alignment Fundamentals & DPO](part6_phase01_preference_dpo.md)

The lesson ends the roadmap here: Parts 1–5 are complete, from a Transformer written from scratch to pretraining, SFT, LoRA, MoE, distillation and a benchmark of all of them. The suggested capstone is to run the same pipeline end to end on an Intel XPU and analyse it with the PyTorch profiler (DPAS, memory bandwidth, kernel latency, utilisation).
