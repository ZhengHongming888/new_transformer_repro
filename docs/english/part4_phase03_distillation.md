**English** | [中文](../chinese/part4_phase03_distillation.md)

# Part 4 / Phase 03 — Knowledge Distillation

> Experiment: [`part4_exp03_distillation.py`](../../experiments/part4_phase3_distillation/part4_exp03_distillation.py), output: [`part4_exp03_distillation.log`](../../result_logs/part4_exp03_distillation.log).
> Teacher: the Part 3 SFT model `outputs/minigpt_sft.pth` (5.44 M parameters). Student: a 1.29 M-parameter ModernGPT (d_model 128, 2 layers) with the same tokenizer, trained on the [Part 3](part3_phase02_sft_training_loop.md) SFT data.

This is the last core technique of Part 4. LoRA reduces the parameters fine-tuning has to train; MoE grows capacity while each token activates only some experts; **knowledge distillation transfers what a large model learned into a small one.** The key question here: why can a student learn more from the teacher's output distribution than from the ground truth alone?

## 1. Why knowledge distillation?

A teacher model (e.g. 32 B parameters, strong language understanding and generation) and a student (e.g. 1 B) that should learn better output behaviour from the teacher's guidance. We could train the 1 B model directly, but a small model has limited capacity and the data and supervision may not be enough.

Ordinary supervised learning uses the ground truth: input `What is the capital of France?`, target `Paris`, so the model learns $P(\text{Paris} \mid x) \rightarrow 1$ and pushes every other answer towards 0. The teacher, however, might output:

| Candidate | Teacher probability |
|---|---:|
| Paris | 0.85 |
| Lyon | 0.05 |
| Marseille | 0.03 |
| London | 0.02 |
| Other | 0.05 |

This carries more than the single right answer: Paris is the most likely; Lyon and Marseille are also French cities; London is a city but not in France. The teacher's distribution encodes its relative judgement of the candidates. Learning only the ground truth shows the student just the right answer; learning the teacher's distribution also shows it the teacher's view of the alternatives. That is the basic motivation.

## 2. Hard labels vs soft labels

- **Hard label**: ordinary cross entropy, `target = torch.tensor([0])`; with a vocabulary of 4, $y = [1, 0, 0, 0]$: exactly one correct class.
- **Soft label**: the teacher outputs $P_T = [0.85, 0.05, 0.03, 0.07]$, the student $P_S = [0.60, 0.20, 0.10, 0.10]$.

The student no longer only learns which class is right but the teacher's whole distribution, $P_S \approx P_T$. The teacher provides a richer training signal.

## 3. The architecture view

Teacher and student are both GPT-style decoder-only Transformers (embedding → Transformer blocks → final norm → LM head → logits). For example:

| | Teacher | Student |
|---|---:|---:|
| layers | 32 | 8 |
| d_model | 4096 | 1024 |
| attention heads | 32 | 16 |
| vocab size | 6400 | 6400 |

Hidden sizes differ but the vocabulary is the same, so $\text{Logits}_T: [B, T, 6400]$ and $\text{Logits}_S: [B, T, 6400]$ can be compared directly. **Logit distillation requires teacher and student to share the vocabulary token IDs.** With different tokenizers the logits at the same position are not comparable; a vocabulary mapping or another distillation method is needed.

## 4. Temperature

$$P_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\qquad \boxed{P_i^{(\tau)} = \frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}} = \mathrm{Softmax}\!\left(\frac{z_i}{\tau}\right)}$$

($\tau$ is the temperature, not the sequence length $T$.)

| τ | softmax | result |
|---:|---|---|
| 1 | Softmax([4, 2, 1]) | [0.84, 0.11, 0.04] |
| 2 | Softmax([2, 1, 0.5]) | [0.63, 0.23, 0.14] |
| 0.5 | Softmax([8, 4, 2]) | [0.98, 0.02, 0.00] |

τ > 1 makes the distribution smoother, τ < 1 sharper, τ = 1 is the original softmax. Distillation often uses a higher temperature because the teacher's raw distribution may be very peaked, with the other tokens near 0; raising τ lets the student see the relations between more candidates.

## 5. KL divergence

$$\boxed{D_{KL}(P_T \parallel P_S) = \sum_i P_T(i)\log\frac{P_T(i)}{P_S(i)}} = \sum_i P_T(i)\log P_T(i) - \sum_i P_T(i)\log P_S(i)$$

The first term is constant for the student (the teacher is fixed), so minimising KL is minimising

$$\boxed{H(P_T, P_S) = -\sum_i P_T(i)\log P_S(i)}$$

**Knowledge distillation is cross entropy against the teacher's soft distribution.** Example: $P_T = [0.8, 0.2]$, $P_S = [0.6, 0.4]$:

$$D_{KL} = 0.8\log\frac{0.8}{0.6} + 0.2\log\frac{0.2}{0.4} \approx 0.0915$$

and $D_{KL} = 0$ once $P_S = [0.8, 0.2]$. KL is not symmetric, $D_{KL}(P_T \parallel P_S) \ne D_{KL}(P_S \parallel P_T)$; the teacher → student direction is used because the student should fit the teacher.

## 6. Why multiply by τ²?

With $P_T^{(\tau)} = \mathrm{Softmax}(z_T/\tau)$, $P_S^{(\tau)} = \mathrm{Softmax}(z_S/\tau)$, the classic Hinton loss is

$$\boxed{L_{KD} = \tau^2 D_{KL}(P_T^{(\tau)} \parallel P_S^{(\tau)})}$$

The reason is the gradient scale. For $p_i^S = \mathrm{Softmax}(z_i^S/\tau)$,

$$\frac{\partial D_{KL}}{\partial z_i^S} = \frac{1}{\tau}(p_i^S - p_i^T)$$

and for a bounded logit difference $p_i^S - p_i^T$ itself shrinks roughly like $1/\tau$, so the gradient shrinks roughly like $1/\tau^2$. Multiplying by $\tau^2$ keeps the distillation gradient on a comparable scale at higher temperatures. It is a compensation, not a guarantee that the gradient is the same for every task and temperature.

## 7. PyTorch: teacher → student

With `B = 2, T_seq = 128, vocab_size = 6400`, $\text{Logits}_T$ and $\text{Logits}_S$ are $[2, 128, 6400]$; the KL is computed at every token position.

```python
with torch.no_grad():                      # step 1: teacher forward
    teacher_logits = teacher(input_ids)
student_logits = student(input_ids)        # step 2: student forward (needs gradients)

temperature = 2.0                          # step 3: soft probabilities
teacher_probs = torch.softmax(teacher_logits / temperature, dim=-1)
student_log_probs = torch.log_softmax(student_logits / temperature, dim=-1)

kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")   # step 4
kd_loss = kd_loss * temperature**2
```

- The teacher is not updated, so `torch.no_grad()`: no teacher gradients and no activations saved for its backward pass, less memory.
- The student uses `log_softmax` because KL needs $\log P_S$, and it is more stable than softmax followed by log.
- `F.kl_div(input, target)`: `input` is the student's log probability, `target` the teacher's probability, so `F.kl_div(student_log_probs, teacher_probs)` computes $D_{KL}(P_T \parallel P_S)$, not the reverse.

## 8. The full loss: soft + hard labels

$$\boxed{L_{\text{total}} = \lambda L_{KD} + (1-\lambda) L_{CE}}$$

$L_{KD}$ is the teacher soft-label loss, $L_{CE}$ the ground-truth loss, $\lambda$ the distillation weight; e.g. `alpha = 0.7, temperature = 2.0` gives $L_{\text{total}} = 0.7L_{KD} + 0.3L_{CE}$.

```python
def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7):
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)                 # 1. teacher soft probabilities
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)         # 2. student log probabilities
    kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)   # 3. soft-label KD loss
    valid_mask = labels != -100                                                    # labels == -100 are ignored
    kd_loss = (kd_loss * valid_mask).sum() / valid_mask.sum().clamp_min(1)
    kd_loss = kd_loss * temperature**2
    ce_loss = F.cross_entropy(student_logits.reshape(-1, student_logits.size(-1)),   # 4. hard-label CE loss
                              labels.reshape(-1), ignore_index=-100)
    total_loss = alpha * kd_loss + (1 - alpha) * ce_loss                           # 5. combined loss
    return total_loss, kd_loss, ce_loss
```

`valid_mask = labels != -100` ties this to SFT: if the dataset set the user-prompt labels to -100, the KD loss is also only computed at assistant target positions, so the student is not asked to match the teacher on the prompt. Distilling on every position is possible but must be a deliberate choice. **The code assumes the same tokenizer and positions for teacher and student, and labels that have already been shifted for causal LM.** Different tokenizers or chat templates require token alignment first.

**About `reduction="batchmean"`**: on `[B, T, V]` logits PyTorch sums every non-batch dimension and divides by the batch size, which is not a mean over valid tokens. With a `-100` mask the code above therefore uses `reduction="none"`, sums over the vocabulary, filters with the mask and divides by the number of valid tokens, matching the token-average of the SFT cross entropy.

## 9. The training loop

```python
teacher.eval()
student.train()
for p in teacher.parameters():           # the teacher must not be trained
    p.requires_grad = False
optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)

for input_ids, labels in train_loader:
    input_ids, labels = input_ids.to(device), labels.to(device)
    with torch.no_grad():
        teacher_logits = teacher(input_ids)              # teacher forward
    student_logits = student(input_ids)                  # student forward
    loss, kd_loss, ce_loss = distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    optimizer.step()
```

Both models run forward, only the student runs backward: teacher = forward, no gradient, no optimizer; student = forward, backward, optimizer update. The teacher can be a trained base or SFT model and the student a smaller MiniGPT; an instruction-following teacher can pass instruction following on to the student.

## 10. Hidden-state distillation

Logit distillation asks for $\text{Logits}_S \approx \text{Logits}_T$; **hidden-state distillation** also asks the intermediate representations to match, $H_S \approx H_T$. With a 32-layer, 4096-wide teacher and an 8-layer, 1024-wide student, $H_T: [B, T, 4096]$ and $H_S: [B, T, 1024]$ cannot be compared directly, so a projection $W_P \in \mathbb{R}^{1024\times4096}$ maps the teacher: $H_{T,\text{projected}} = H_T W_P^T: [B, T, 1024]$, and $L_{\text{hidden}} = \mathrm{MSE}(H_{T,\text{projected}}, H_S)$.

```python
projection = nn.Linear(4096, 1024, bias=False)
projected_teacher = projection(teacher_hidden)
hidden_loss = F.mse_loss(student_hidden, projected_teacher)
```

The projection is trained too. Which teacher layer maps to which student layer is a design choice, e.g. teacher layers 4 / 8 / 12 / 16 → student layers 1 / 2 / 3 / 4; real methods use other mappings, several teacher layers, attention maps or feature relations. The loss becomes

$$L = \lambda_1 L_{KD} + \lambda_2 L_{CE} + \lambda_3 L_{\text{hidden}}$$

## 11. GPU / XPU execution

Example: teacher 32 layers, d_model 4096, BF16; student 8 layers, d_model 1024, BF16; batch 8, sequence 512, vocab 6400. The teacher runs embedding, 32 blocks, final norm and LM head but no backward, so it keeps no backward graph; the student runs its 8 blocks forward and backward plus the optimizer update.

| Component | Teacher | Student |
|---|---|---|
| parameters | needed | needed |
| gradients | not needed | needed |
| optimizer states | not needed | needed |
| forward activations | can be freed early | kept for backward |
| logits | needed for KD | needed for KD |

Teacher logits can be turned into soft probabilities and the intermediates freed early, but the logits themselves are large:

$$\text{Memory}_{\text{logits}} = B \times T \times V \times S = 8 \times 512 \times 6400 \times 2 = 52{,}428{,}800\ \text{bytes} \approx 50\ \text{MiB}$$

for each of teacher and student. On an Intel XPU, DPAS runs both models' attention / FFN GEMMs, GRF holds tiles and accumulators, SLM may help within a workgroup, subgroups do softmax, reductions and element-wise work, and memory bandwidth is consumed by teacher weights, student activations, logits and gradients. Keeping both models resident can create a lot of memory pressure; options: BF16 teacher, a lower-precision teacher if accuracy allows, chunked teacher logits, teacher and student on different devices, or an **offline teacher logits cache** (dataset → teacher forward → save logits / soft targets → student training, no repeated teacher forward). The cache costs storage and must stay aligned if augmentation, packing or tokenization change.

## 12. Three kinds of distillation

| Method | Teacher provides | Student learns |
|---|---|---|
| Logit distillation | final logits | output probabilities |
| Hidden-state distillation | intermediate hidden states | internal representations |
| Attention distillation | attention maps | attention patterns |

Logit distillation is the easiest start; the MiniGPT project should implement it first and add hidden-state distillation afterwards.

## 13. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | The teacher's main role? | to provide knowledge signals such as soft probability distributions |
| 2 | Why do soft labels carry more information than hard labels? | they contain the relative probabilities of the other candidates |
| 3 | In `F.kl_div(input, target)`, which is the teacher? | `target`, the teacher probability |
| 4 | Why the τ² in the classic KD loss? | to compensate the shrinking gradient at higher temperature |
| 5 | Why `torch.no_grad()` for the teacher? | no teacher gradients and no saved backward graph |

With LoRA, MoE and distillation done, the Part 4 core concepts are complete. The lesson suggests a next stage that integrates them into one MiniGPT project (MiniGPT + LoRA, + MoE with load balancing, + logit distillation) and compares parameter count, trainable parameters, memory, latency and perplexity.

## 14. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Teacher: Part 3 SFT model (5.44 M, SFT val CE 1.976). Student: ModernGPT d_model 128, d_ff 512, 4 / 1 heads, 2 layers, 1.29 M parameters (4.2× smaller), N(0, 0.02) init. Every run: 1500 steps × batch 8 × 512 on the 17,823 SFT conversations (0.67 epoch; "1k data" = the first 1,000 conversations, 12 epochs), AdamW 1e-3, warm-up 5% + cosine, clip 1.0, bf16; KD and CE only at assistant target positions, labels shifted once. Metrics on 400 validation conversations: CE against the ground truth, KL(teacher ‖ student) at τ = 1, and how often the student's top-1 token equals the teacher's.

| Student run | Val CE | KL(T ‖ S) | Top-1 agrees with teacher | Time |
|---|---:|---:|---:|---:|
| CE only (α = 0) | 2.605 | 0.637 | 64.3% | 3.4 min |
| KD α 0.7, τ 2 (lesson) | 2.552 | 0.494 | 65.2% | 7.1 min |
| KD α 0.7, τ 1 | **2.502** | **0.482** | **69.1%** | 7.9 min |
| KD α 0.7, τ 4 | 2.614 | 0.544 | 64.0% | 8.4 min |
| pure KD α 1, τ 2 | 2.698 | 0.571 | 61.2% | 8.5 min |
| KD τ 2, only the teacher's top-32 logits | 3.076 | 1.156 | 62.2% | 6.7 min |
| KD τ 2 + hidden-state MSE (teacher L2, L4 → student L1, L2) | 2.575 | 0.516 | 64.6% | 8.1 min |
| 1k data: CE only | 4.252 | 2.129 | 40.6% | 3.7 min |
| 1k data: KD α 0.7, τ 2 | **3.406** | 1.272 | 47.5% | 10.3 min |

![part4 exp03 distillation](../figures/part4_exp03_distillation.png)

| Section | Measured |
|---|---|
| §1/2 | after `中国的首都是` the teacher spreads its probability: 现代 0.063, 经典 0.063, 传统 0.042, 古 0.041 … (top-6 hold 0.27): far from a one-hot target |
| §4 | the lesson's softmax examples reproduce: [0.84, 0.11, 0.04], [0.63, 0.23, 0.14], [0.98, 0.02, 0.00]. Teacher at assistant targets: entropy 2.40 nats at τ 1, **7.23 at τ 2**, 8.54 at τ 4 (ln 6400 = 8.76); top-1 probability 0.549 → 0.100 → 0.005 |
| §5 | D_KL([0.8, 0.2] ‖ [0.6, 0.4]) = 0.0915 = H(P_T, P_S) 0.5919 − H(P_T) 0.5004; the reverse direction 0.1046 |
| §6 | autograd equals $(1/\tau)(p_S - p_T)$ (7e-10); the KL gradient norm at τ 1 / 2 / 4 / 8 / 32 / 128 / 512 is 0.585 / 5.7e-02 / 2.8e-03 / 5.2e-04 / 3.0e-05 / 1.8e-06 / 1.2e-07; × τ² it becomes 0.585 / 0.228 / 0.044 / 0.033 / 0.031 / 0.030 / 0.030: constant only once τ ≫ the logit spread (max − median ≈ 13.6) |
| §7 | `F.kl_div(student_log_probs, teacher_probs)` = manual D_KL(P_T ‖ P_S) = 8.2924; swapped arguments give 8.8813 (the reverse KL); on `[2, 512, 6400]` `batchmean` is 512× the per-token mean (sum / B) |
| §8 | the lesson's `distillation_loss` with this repo's unshifted labels scores the teacher against itself at CE **8.515** instead of 2.371: it compares position t with label t, not t + 1 |
| §9 | teacher no_grad forward [8, 512] 0.14 s vs forward + backward 0.58 s; the teacher forward is 18% of a KD step, and the full-vocabulary softmax / KL roughly doubles the step time vs CE only |
| §11 | teacher bf16 weights 10.4 MiB; student fp32 weights + grads + AdamW 19.8 MiB; each `[8, 512, 6400]` bf16 logits tensor 50 MiB; an offline cache for the 5.48 M assistant targets: full logits 65.3 GiB (109 GiB at every position), top-32 0.65 GiB |

Findings:
- **Distillation helps, most of all with little data.** On the full data KD (τ 1) improves the student from 2.605 to 2.502 val CE and from 64% to 69% top-1 agreement with the teacher; with only 1,000 conversations it is 4.252 → 3.406. The teacher's soft targets act as a regulariser when hard labels are scarce.
- **The lesson's τ = 2 is too hot for this teacher.** Its logits have a long, flat tail over 6,400 tokens, so at τ 2 the target is nearly uniform (entropy 7.23 of 8.76 nats, top-1 0.10) and τ 4 is worse still; τ 1 is best here. The right temperature depends on how peaked the teacher is.
- **τ² is a high-temperature approximation.** The KL gradient shrinks much faster than 1/τ² at τ 2–8 for this teacher; τ²·|grad| only levels off past τ ≈ 32.
- **Keep some hard-label CE.** Pure KD (α = 1) is worse than α 0.7 on every metric: a 1.3 M student cannot match the teacher's whole distribution and benefits from the ground truth.
- **Top-k caches must keep the tail mass.** At τ 2 the teacher's top-32 tokens hold only 23% of its probability (85% at τ 1, 4% at τ 4; measured separately on 16 validation conversations), so renormalising them throws away 77% of the target, and the student trained on it is the worst full-data run (3.076). A top-k cache works only with low temperature or with an explicit "rest" bucket.
- **Hidden-state distillation gave nothing extra here** (2.575 vs 2.552) with a 2-layer student and an MSE on raw hidden states; the projection and the layer mapping need tuning.
- **Mind the label convention.** The lesson's loss assumes shifted labels; with Part 3's `SFTDataset` (and MiniMind's) it silently trains position t on token t. MiniMind's own loss is $\alpha \cdot CE + (1-\alpha) \cdot KD$ (α 0.5, τ 1.5), the opposite meaning of the lesson's α.

## Next: [Part 5 / Phase 01 — Project Architecture & Experiment Setup](part5_phase01_project_setup.md)

Part 4's three techniques (LoRA, MoE, distillation) are done. The lesson's next step is to integrate them into one MiniGPT project and compare dense, MoE, LoRA and distilled models on parameters, trainable parameters, memory, latency and perplexity.
