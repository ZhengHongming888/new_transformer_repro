**English** | [中文](../chinese/part5_phase04_distillation.md)

# Part 5 / Phase 04 — Teacher-Student Knowledge Distillation

> Experiment: [`part5_exp04_distillation.py`](../../experiments/part5_phase4_distillation/part5_exp04_distillation.py), output: [`part5_exp04_distillation.log`](../../result_logs/part5_exp04_distillation.log).
> Teacher: the Part 3 SFT model. Student: `STUDENT` of [`minigpt/config.py`](../../minigpt/config.py) (d_model 128, 4 layers, 1.77 M parameters), trained with [`minigpt/sft_runner.py`](../../minigpt/sft_runner.py). Writes `outputs/part5_student.pth` for [Phase 05](part5_phase05_evaluation.md). The theory is in [Part 4 / Phase 03](part4_phase03_distillation.md); here two MiniGPTs are built and a distillation training loop is written for the project.

With LoRA and MoE integrated, the next question: **can a small model learn a large model's knowledge and give a smaller LLM that is easier to deploy?**

## 1. Teacher and student

| Configuration | Teacher | Student |
|---|---:|---:|
| d_model | 512 | 256 |
| n_layers | 8 | 4 |
| n_heads | 8 | 8 |
| d_ff | 2048 | 1024 |
| vocab_size | 6400 | 6400 |

The teacher is larger (frozen), the student smaller (trainable). Both read the same input tokens `[B, T]` and produce $\text{Logits}_T: [B, T, 6400]$ and $\text{Logits}_S: [B, T, 6400]$, compared by the distillation loss (KL divergence + optional cross entropy) along the vocabulary dimension. The hidden sizes differ, but **the vocabularies must be aligned** to compare logits directly. With different tokenizers, even two vocabularies of size 6400 do not share token-ID meanings, and this logit distillation is not possible.

## 2. Why not just cross entropy?

Pretraining uses $L_{CE} = -\log P_S(y_{\text{true}})$. If the true next token is `cat`:

| Token | Student probability | Teacher probability |
|---|---:|---:|
| cat | 0.60 | 0.55 |
| dog | 0.20 | 0.35 |
| apple | 0.10 | 0.05 |
| car | 0.10 | 0.05 |

CE only says "the answer is cat". The teacher also says that dog is closer to the right answer than apple: the value of soft targets.

**Temperature**: $P_i^{(\tau)} = \frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}$; τ = 1 normal softmax, τ > 1 smoother, τ < 1 sharper. The lesson's illustration: cat / dog / apple / car = 0.70 / 0.20 / 0.07 / 0.03 at τ 1 and 0.40 / 0.30 / 0.18 / 0.12 at τ 3; a higher temperature lets the student learn the relations between the runner-up tokens.

## 3. KL divergence

$$D_{KL}(P_T \parallel P_S) = \sum_i P_T(i)\log\frac{P_T(i)}{P_S(i)},\qquad L_{KD} = D_{KL}(P_T \parallel P_S)$$

```python
F.kl_div(student_log_probs, teacher_probs)
```

The first argument is the student's log probability, the second the teacher's probability: this is KL(teacher ‖ student), not the reverse. The standard loss is

$$\boxed{L_{KD} = \tau^2 D_{KL}(P_T^{(\tau)} \parallel P_S^{(\tau)})}$$

because a higher temperature usually makes the softmax gradient smaller; $\tau^2$ is the classic gradient-scale compensation: a smoother teacher distribution without letting the distillation gradient shrink just because τ grew.

## 4. The complete distillation loss

```python
def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7):
    """student_logits: [B, T, V], teacher_logits: [B, T, V], labels: [B, T]"""
    student_logits = student_logits[:, :-1, :]               # causal LM shift
    teacher_logits = teacher_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)    # temperature-scaled distributions
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    kd_per_token = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)   # KL per token
    valid_mask = (shift_labels != -100)                      # ignore padding / masked positions
    kd_loss = (kd_per_token * valid_mask).sum() / valid_mask.sum().clamp_min(1)
    kd_loss = kd_loss * (temperature ** 2)
    ce_loss = F.cross_entropy(student_logits.reshape(-1, student_logits.size(-1)),   # hard-label CE
                              shift_labels.reshape(-1), ignore_index=-100)
    total_loss = (alpha * kd_loss + (1 - alpha) * ce_loss)  # combined loss
    return total_loss, kd_loss, ce_loss
```

$$\boxed{L_{\text{total}} = \alpha L_{KD} + (1-\alpha) L_{CE}}$$

| Loss | What the student learns |
|---|---|
| KD loss | the teacher's soft distribution |
| CE loss | the dataset's true next token |
| total loss | both the teacher and the ground truth |

$\alpha = 0.7$ weights KD 70% and CE 30%: a teaching starting point, not the best setting for every model.

## 5. Training the student

```python
teacher = MiniGPT(teacher_config)
student = MiniGPT(student_config)
teacher.load_state_dict(torch.load("teacher.pth"))       # load pretrained weights
teacher.eval()                                            # the teacher is frozen
for param in teacher.parameters():
    param.requires_grad = False
student.train()                                           # the student is trainable
optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)

for input_ids, labels in train_loader:
    input_ids, labels = input_ids.to(device), labels.to(device)
    with torch.no_grad():
        teacher_logits = teacher(input_ids)               # teacher forward
    student_logits = student(input_ids)                   # student forward
    loss, kd_loss, ce_loss = distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
    optimizer.step()
```

Both models use the same tokenizer, and each checkpoint matches its architecture. **The teacher takes no part in backward; only the student updates its parameters.** `teacher.eval()` and `torch.no_grad()` are different and both needed: `eval()` switches off dropout and other training behaviour, `no_grad()` records no gradient graph for the teacher's forward.

## 6. Shape trace

With `B = 8, T = 512, V = 6400`:

| Tensor | Shape |
|---|---|
| input IDs | `[8, 512]` |
| teacher hidden | `[8, 512, 512]` |
| student hidden | `[8, 512, 256]` |
| teacher / student logits | `[8, 512, 6400]` |

After the causal shift $[B, T, V] \rightarrow [B, T-1, V]$: teacher and student logits `[8, 511, 6400]`, labels `[8, 511]`. The KL is taken over the vocabulary, $[8, 511, 6400] \rightarrow [8, 511]$, then averaged over valid tokens:

$$L_{KD} = \frac{\sum_{b,t} m_{b,t}\,KL_{b,t}}{\sum_{b,t} m_{b,t}},\qquad m_{b,t} = \mathbf{1}(\text{label}_{b,t} \ne -100)$$

so padding and masked labels do not enter the loss.

## 7. GPU / Intel XPU: the memory cost of distillation

One BF16 logits tensor: $M = B \times T \times V \times 2 = 8 \times 512 \times 6400 \times 2 = 52{,}428{,}800$ bytes ≈ 50 MiB, for each of teacher and student, plus the softmax intermediates, student activations, gradients and workspace.

```text
SFT:           student forward → student logits → cross entropy → backward
distillation:  teacher forward (no grad) → teacher logits ─┐
               student forward → student logits ───────────┴→ KL loss → student backward
```

The teacher has no backward but its weights must be loaded and its forward run. On Intel Xe: DPAS runs both models' QKV and FFN GEMMs; GRF holds tiles, accumulators and local data; SLM shares data within a workgroup depending on the kernel design; subgroups do softmax, reductions and element-wise work; global-memory bandwidth carries teacher weights, student activations, logits and intermediate probability tensors. If the teacher is too large: put teacher and student on different devices, cache teacher logits for offline distillation, chunk over the sequence or vocabulary, store teacher logits in a suitable low precision. Offline distillation must keep the tokenizer, input sequences, positions and targets exactly aligned.

## 8. Hidden-state distillation

The student can also learn the teacher's hidden representations. $H_T: [B, T, 512]$ and $H_S: [B, T, 256]$ have different shapes, so a projection $W_P: [256, 512]$ maps the student, $H'_S = H_S W_P: [B, T, 512]$, and $L_{\text{hidden}} = \mathrm{MSE}(H_T, H'_S)$:

$$L = \lambda_1 L_{KD} + \lambda_2 L_{CE} + \lambda_3 L_{\text{hidden}}$$

With different layer counts a layer mapping has to be designed, and not every layer needs hidden-state distillation.

## 9. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | Teacher and student have different d_model: is logit distillation possible? | yes, as long as the output vocabulary and token IDs are aligned |
| 2 | Why `torch.no_grad()` for the teacher forward? | the teacher needs no gradient |
| 3 | The PyTorch argument order of the KL divergence? | `kl_div(student_log_probs, teacher_probs)` |
| 4 | Effect of a higher temperature? | a smoother distribution |

## 10. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Teacher: the Part 3 SFT model (d_model 256, 4 layers, 5,441,792 parameters, SFT val 1.975). Student: `STUDENT` (d_model 128, 4 layers, 4 heads, 1 KV head, d_ff 512, 1,770,624 parameters, 3.1× smaller), N(0, 0.02) init, no pretraining. Every student run: `sft_runner.train_sft`, 3000 steps × batch 8 × 512 (1.35 epochs of the 17,823 SFT conversations), AdamW 1e-3, warm-up 5% + cosine, clip 1.0, bf16; KD only at assistant positions. "KL(T ‖ S)" and "agree" (top-1 equals the teacher's) on 320 validation conversations at τ 1; "EOS 50" = greedy replies to 50 held-out first turns that end with `<|im_end|>`.

| Model | SFT val | Pretrain val | KL(T ‖ S) | Agree | EOS / 50 | Time |
|---|---:|---:|---:|---:|---:|---:|
| teacher (Part 3 SFT) | 1.975 | 4.803 | — | — | 46 | — |
| student, CE only | 2.074 | 6.417 | 0.511 | 70.6% | 45 | 10 min |
| student, KD α 0.7 τ 2 (lesson) | 2.162 | **5.887** | **0.275** | 74.6% | 43 | 20 min |
| student, KD α 0.7 τ 1 | 2.118 | 5.969 | 0.289 | 77.1% | 44 | 16 min |
| student, KD α 0.3 τ 1 | **2.070** | 6.238 | 0.405 | 73.4% | 44 | 16 min |
| student, KD α 0.7 τ 1 + hidden-state MSE | 2.113 | 5.947 | 0.282 | **77.3%** | 45 | 15 min |

| Section | Measured |
|---|---|
| §1 | teacher hidden `[8, 512, 256]`, student `[8, 512, 128]`; both logits `[8, 512, 6400]` |
| §2 | the lesson's cat / dog example: CE −log 0.60 = 0.511; KL(teacher ‖ student) = 0.0787, pushing dog from 0.20 to 0.35. Its temperature chart is illustrative: the real softmax(log p / 3) of [0.70, 0.20, 0.07, 0.03] is [0.40, 0.27, 0.19, 0.14] (drawn as [0.40, 0.30, 0.18, 0.12]) |
| §3 | `F.kl_div(student_log_probs, teacher_probs)` = KL(T ‖ S) = 0.0787; swapped 0.0789 |
| §4 | the lesson's Part 5 `distillation_loss` (with the causal shift) equals this repo's masked loss to 1e-3 (total 7.2830, KD 6.6438, CE 8.7745 for an untrained student); the teacher against itself: KD 2e-08, CE 1.674. The shift fixes the Part 4 version (CE 8.5) |
| §5 | a dropout-0.1 teacher in train mode gives logits that differ by up to 5.45 between two calls; in eval mode they are identical. `eval()` alone still saves **279 MiB** of activations for backward on [2, 512] (the parameters require grad); with `torch.no_grad()` 0 MiB |
| §6 | `[8, 512, 6400] → [8, 511, 6400]`, labels `[8, 511]`, KL per token `[8, 511]`; 2,803 of 4,088 positions are valid assistant targets |
| §7 | activations saved for backward ([8, 512], bf16): SFT step 488 MiB, distillation with the lesson's loss over all positions 638 MiB, distillation computing the KL only at assistant positions 562 MiB; forward + loss 77 ms (SFT) vs 324–329 ms (KD, incl. the teacher forward) |
| §8 | $W_P$ `[256, 128]` maps $H_S$ `[8, 512, 128]` to `[8, 512, 256]`; teacher block i → student block i |
| sample | `请写一句关于春天的诗。` teacher: `阳光真的，阳光明媚的，阳光明媚，…`; KD student: `你是不是能像鸟飞的书…`; CE student: `我最想过最喜欢的书…` (neither student writes a poem) |

Findings:
- **KD makes the student more like the teacher, not better on the data.** With α 0.7 the student's KL to the teacher halves (0.511 → 0.275–0.289) and top-1 agreement rises from 70.6% to 77%, but its ground-truth CE gets slightly worse (2.074 → 2.118 / 2.162). The teacher is itself only 0.10 better than a from-scratch student here (1.975 vs 2.074), so matching it also copies its errors; with α 0.3 (more CE) the student is as good as CE only (2.070) and still closer to the teacher.
- **The teacher passes on general language.** The students never saw pretraining text, yet the KD students reach 5.89–5.97 pretraining loss against 6.42 for CE only: the teacher's soft targets carry the base model's language knowledge.
- **τ 2 (lesson) vs τ 1.** τ 2 gives the lowest KL but the highest CE; as in Part 4, this teacher's long flat tail makes τ 2 targets very soft.
- **Hidden-state MSE adds little** (2.113 vs 2.118, agreement 77.3% vs 77.1%).
- **`eval()` is not `no_grad()`.** `eval()` fixes dropout (deterministic targets); only `no_grad()` stops the teacher's forward from storing 279 MiB of activations per [2, 512].
- **Distillation costs memory and time.** +150 MiB of saved activations per step with the lesson's full-sequence KL (+74 MiB when restricted to assistant positions), and a step about 4× slower than SFT on CPU (teacher forward plus the 6,400-way softmax / KL).
- The saved student `outputs/part5_student.pth` is the run with the lowest SFT val (KD α 0.3 τ 1).

## Next: [Part 5 / Phase 05 — Model Evaluation & Performance Comparison](part5_phase05_evaluation.md)

Dense, LoRA, MoE and the distilled student side by side: parameters, memory, perplexity, prefill and decode latency, throughput and what changes on the hardware.
