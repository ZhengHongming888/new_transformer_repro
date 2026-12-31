**English** | [中文](../chinese/part6_phase06_integrate_benchmark.md)

# Part 6 / Phase 06 — Integrate & Benchmark

> Experiment: [`part6_exp06_integrate_benchmark.py`](../../experiments/part6_phase6_integrate_benchmark/part6_exp06_integrate_benchmark.py), output: [`part6_exp06_integrate_benchmark.log`](../../result_logs/part6_exp06_integrate_benchmark.log).
> This is the lesson's **Part 6 Phase 7**, the last phase of Part 6. New shared code: [`minigpt/rl_pipeline.py`](../../minigpt/rl_pipeline.py) (one rollout / reward / advantage / update path for PPO, GRPO and CISPO) and [`minigpt/reasoning.py`](../../minigpt/reasoning.py) (the verifiable 3-digit-addition task of [Phase 05](part6_phase05_reasoning.md) as a module). The models start from the Part 3 SFT checkpoint and from Phase 05's 160-step CoT model.

This phase no longer studies DPO, PPO, GRPO and CISPO one at a time; it connects them into one **reasoning-model training system** and asks three engineering questions:

1. How do the modules connect into a system that trains?
2. How should the training data and the tensor pipeline be designed?
3. How do we show that the trained model really got better, and where does the time go on the hardware (Intel XPU)?

## 1. The system and its roles

```text
base model (pretrained Transformer / MoE)
  → SFT / LoRA (instruction + reasoning data)
  → policy model: samples several responses per prompt
  → reward model (preference score)  |  verifier / PRM (correctness / step score)
  → reward and advantage construction (group normalisation, token-level credit)
  → policy optimisation: DPO / PPO / GRPO / CISPO
  → updated reasoning model → evaluation + benchmark
```

**Policy, old policy, reference policy, reward model and verifier are logical roles, not necessarily separate full models.** The policy is trained; the reference is usually frozen; the reward model is frozen and only scores; a verifier can be a Python program, unit tests or math rules; a PRM can be its own model or share part of the backbone. This decides the memory and compute of training.

| Model | Updated? | Purpose |
|---|---|---|
| policy $\pi_\theta$ | yes | the model being optimised |
| old policy $\pi_{\theta_\text{old}}$ | no (within one rollout batch) | the probabilities at the time the data was generated |
| reference $\pi_\text{ref}$ | no | the KL / preference reference |

The old policy and the reference are **different concepts**: $\pi_{\theta_\text{old}}$ is the denominator of the importance-sampling ratio $\rho_t = \pi_\theta(y_t \mid s_t) / \pi_{\theta_\text{old}}(y_t \mid s_t)$, while $\pi_\text{ref}$ appears in the KL constraint $D_\text{KL}(\pi_\theta \,\|\, \pi_\text{ref})$ that keeps the policy near the initial (or a chosen) baseline policy.

## 2. One model architecture

The same MiniGPT configuration as before: `vocab_size 6400, max_seq_len 512, d_model 256, n_layers 4, n_heads 8, d_ff 1024`, $X \to$ embedding $\to$ Transformer $\to$ LM head $\to$ logits.

| Stage | Tensor shape (lesson, MHA) |
|---|---|
| input IDs | `[B, T]` |
| embedding | `[B, T, 256]` |
| QKV projection | `[B, T, 768]` |
| attention output | `[B, T, 256]` |
| FFN hidden | `[B, T, 1024]` |
| Transformer output | `[B, T, 256]` |
| LM head | `[B, T, 6400]` |

The lesson uses a dense FFN for teaching; replacing it by MoE does not change the RL pipeline.

## 3. A unified training-data pipeline

For the prompt `Solve this problem: What is 17 × 23?` the policy samples four responses (`17 × 23 = 391.`, `17 × 23 = 381.`, `17 × 20 + 17 × 3 = 391.`, `17 × 20 + 17 × 3 = 371.`). One data structure holds a rollout:

```python
rollout_batch = {
    "prompt_ids":   ...,   # [B, T_prompt]
    "response_ids": ...,   # [B, G, T_response]
    "old_logps":    ...,   # [B, G, T_response]
    "ref_logps":    ...,   # [B, G, T_response]
    "action_mask":  ...,   # [B, G, T_response]
    "rewards":      ...,   # [B, G]
    "advantages":   ...,   # [B, G] or [B, G, T_response]
}
```

With `B = 8, G = 4, T_prompt = 128, T_response = 384`: $N = B \times G = 32$; `response_ids.reshape(32, 384)`; `input_ids = torch.cat([prompt_ids_repeated, response_ids], dim=1)` is `[32, 512]` and the policy forward gives logits `[32, 512, 6400]`. The policy loss only needs the log-probs of the **response** tokens, `new_logps: [32, 384]`, which shrinks the ratio, advantage and loss work; the forward still needs the prompt as context, so the prompt cannot be dropped just because it carries no loss.

## 4. Four optimisers in one pipeline

They share rollout, log-prob and reward infrastructure; the losses differ.

- **DPO, no online rollout.** A fixed preference dataset `{prompt_ids, chosen_ids, rejected_ids}`; $\Delta = \log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}$, $L_\text{DPO} = -\log\sigma(\beta\Delta)$. No sampling, no separate reward model; policy and reference log-probs of chosen and rejected replies; the reference is frozen.
- **PPO, policy + value model.** Rollout → reward model → value model → GAE advantage → clipped objective → policy and value update; $L_\text{PPO} = -\min(\rho_t A_t, \text{clip}(\rho_t) A_t)$ plus $L_V = (V_\psi(s_t) - R_t)^2$. The extra cost is the critic and the advantage estimation.
- **GRPO, group sampling + group advantage, no critic.** `rewards [B, G]` → `(rewards - mean) / (std + eps)` along `dim=1` → flatten to `[B·G]` and broadcast to the response tokens; $J_\text{GRPO} = \mathbb{E}[\min(\rho_t A_i, \text{clip}(\rho_t) A_i)]$.
- **CISPO, a clipped, detached importance weight.** $J_\text{CISPO} = \mathbb{E}[\text{sg}(\text{clip}(\rho_t)) A_t \log\pi_\theta]$: clip the weight first, then detach it, keep the gradient of the log-prob.

| | DPO | PPO | GRPO | CISPO |
|---|---|---|---|---|
| online rollout | usually not | yes | yes | yes |
| preference pairs | yes | not directly | not directly | not directly |
| reward model | no | common | optional | optional |
| critic | no | yes | no | no |
| group sampling | no | not necessarily | common | common |
| IS ratio | no | yes | yes | yes |
| clipping | no PPO clip | yes | yes | clips the weight |

The reward of GRPO and CISPO can come from a verifier, a reward model or both.

## 5. The training loop

A simplified GRPO / CISPO loop (the lesson's):

```python
for batch in train_loader:
    with torch.no_grad():                                     # 1. several responses per prompt
        responses = policy.generate(batch["prompt_ids"], num_return_sequences=4)
    old_logps = compute_log_probs(policy, batch["prompt_ids"], responses)          # 2. old policy
    with torch.no_grad():                                     # 3. reference
        ref_logps = compute_log_probs(reference_policy, batch["prompt_ids"], responses)
    with torch.no_grad():                                     # 4. evaluate the responses
        rewards = verifier_or_reward_model(batch["prompt_ids"], responses)
    advantages = compute_group_advantages(rewards)            # 5. group advantages
    new_logps = compute_log_probs(policy, batch["prompt_ids"], responses)          # 6. current policy
    loss = compute_policy_loss(new_logps, old_logps, advantages)                   # 7. GRPO or CISPO loss
    optimizer.zero_grad(); loss.backward()                    # 8. update
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); optimizer.step()
```

It is a teaching flow, not a production RL trainer. Five things to watch:

1. **The old policy must be the policy that actually generated the responses.** If the rollout used policy version 10 and `old_logps` is computed with version 11, the ratio's denominator is wrong. Safer: record the log-probs at rollout time, or keep an old-policy snapshot that matches the rollout version.
2. **Do not mix up reference and old log-probs**: old log-probs → importance sampling; reference log-probs → KL regularisation.
3. **Handle EOS, padding and truncation.** A response `Token 1, Token 2, Token 3, EOS, PAD, PAD` has the action mask `[1, 1, 1, 1, 0, 0]`; without it padding tokens enter the advantage, the KL and the policy loss.
4. **With several optimisation epochs, the old policy must not silently become the current policy.** It is fixed at rollout time; every mini-batch / epoch computes the ratio against that rollout policy.
5. **Rollout and training must be synchronised.** With asynchronous rollout workers the policy may change while a worker is still generating; record the policy version, monitor staleness, and design the importance sampling or a data-dropping rule.

In code ([`rl_pipeline.py`](../../minigpt/rl_pipeline.py)): `rollout()` samples with a frozen snapshot, records `old_logps` under `no_grad` together with `ref_logps`, the rewards `[B, G]`, the group advantages `[N]`, the action mask and the policy version in a `RolloutBatch`; `update()` runs several epochs against that fixed `old_logps`, and `policy_loss()` switches between the clipped surrogate (PPO / GRPO) and CISPO.

## 6. Benchmark: did the reasoning model really get better?

Training loss is not enough: a lower SFT loss does not guarantee higher reasoning accuracy, a higher reward not a better real task, a longer response not better reasoning, a larger KL not a smarter policy. Four levels of evaluation:

**Model quality.** Accuracy (final answer), Pass@1, Pass@k (at least one of k samples right), reward, format accuracy, self-correction rate, generalisation to unseen problems. With 8 samples of which 3 are right, Pass@8 = 1; Pass@1 depends on the first sample. Pass@k grows with k, so model comparisons must fix the number of samples, the temperature and the other sampling parameters.

**Training stability.** Policy loss, reward mean and std, KL to the reference, entropy, clip fraction, gradient norm, response length. For GRPO / CISPO watch reward mean, reward std, KL, entropy, clip fraction and response length together: a rising reward with a fast-falling entropy may mean the model collapses onto a few fixed outputs; not necessarily bad, but check for policy collapse.

**Inference performance.** TTFT, TPOT, prefill throughput (prompt tokens/s), decode throughput (output tokens/s), end-to-end latency, peak KV cache, concurrent requests. **A reasoning model writes far more output tokens than a chat model, so decode tokens/s alone is the wrong comparison.** Model A: 90% accuracy with 2,000 output tokens; model B: 92% with 5,000 (2.5×): in a cost-sensitive system A may have the better accuracy per token. Report **accuracy**, **tokens per correct answer** and **latency per correct answer**.

## 7. Intel XPU: execution of the training system

Three stages: rollout (generate reasoning responses), reward evaluation (verifier / RM / PRM), policy training (loss, backward, optimiser).

**Rollout is an inference bottleneck.** Every generated token computes $Q_t = X_t W_Q$, $K_t = X_t W_K$, $V_t = X_t W_V$, reads the KV cache in $\text{Attention}(Q_t, K_\text{cache}, V_\text{cache})$, runs FFN / MoE and produces the next token. On Intel Xe: DPAS runs the Transformer GEMMs; GRF holds Q / K / V tiles and accumulators; subgroups cooperate on attention; SLM shares data inside a workgroup; global memory holds the weights and the KV cache. Long CoT grows the KV cache token by token, so the levers are GQA / MQA, a paged KV cache, continuous batching, flash decoding and speculative decoding.

**Reward evaluation.** For `responses [64, 4096]` a separate reward model gives `reward_logits [64, 1]`; a PRM `step_hidden [64, 6, 256]` → `step_rewards [64, 6]`, with an extra Transformer forward or only a small reward head. **If a verifier can check the answer in code, no reward-model forward is needed**: compare with the reference answer or verify symbolically (math), run unit tests (code), validate a JSON schema (format), apply executable rules (logic). This saves compute and avoids the mistakes of a learned reward model.

**Policy training.** Logits → log-prob → loss → backward → gradients; the main work is the attention, FFN / MoE, LM-head and gradient GEMMs plus the optimiser update. DPAS accelerates the suitable matrix multiplications, but not every RL operation is a GEMM:

| Operation | Main kind of work |
|---|---|
| QKV projection, FFN | GEMM |
| attention | GEMM + reduction |
| router | GEMM + top-k |
| log-softmax | reduction |
| ratio | elementwise exp |
| clipping | elementwise |
| advantage normalisation | reduction |
| policy loss | elementwise + reduction |

**Why kernel fusion matters (GRF, SLM).** For `new_logps, old_logps, advantages, mask` of shape `[64, 4096]` a naive loss launches six kernels (`new - old`, `exp`, `clamp`, `× advantage`, `× mask`, reduction), each reading and writing global memory. A fused kernel loads the four inputs once, computes ratio, clipped weight, advantage product and mask in registers, reduces, and writes one loss: less global-memory traffic and fewer launches. But fusion cannot grow without bound: larger tiles raise GRF pressure, high register pressure lowers occupancy, the reduction needs a subgroup / workgroup design, and more SLM per workgroup means fewer resident workgroups. The same principles as vLLM XPU FMHA, KV tiles and split-KV: performance depends on data movement, register use and workgroup scheduling, not just FLOPs.

## 8. Benchmark design: dense, LoRA, MoE and reasoning RL compared fairly

**Experiment A, model quality.** Fix the tokenizer, evaluation set, prompt template, temperature, sampling configuration and max output tokens; compare base, SFT, DPO, GRPO and CISPO on accuracy, Pass@1, Pass@8 and average output tokens. The order of DPO, GRPO and CISPO must not be assumed; it has to be measured under the same data and protocol.

**Experiment B, training efficiency.** Training samples/s, generated tokens/s, training tokens/s, peak memory, device utilisation, training time, reward improvement per device hour; record rollout and training time separately: $T_\text{total} = T_\text{rollout} + T_\text{reward} + T_\text{training}$. If the rollout takes 70% of the time, optimising only the policy backward cannot give a large end-to-end speed-up.

**Experiment C, inference efficiency.** Fixed model, batch, prompt and output length: TTFT, TPOT, decode tokens/s, peak KV cache, concurrent requests, end-to-end latency, also over CoT lengths 512 / 1,024 / 2,048 / 4,096 / 8,192 to see what long contexts do to the KV cache, memory bandwidth and decode throughput.

**Measure correctly.** PyTorch XPU runs asynchronously:

```python
for _ in range(10):                     # warm-up
    output = model(input_ids)
torch.xpu.synchronize()
start = time.perf_counter()
for _ in range(100):
    output = model(input_ids)
torch.xpu.synchronize()
print("Average latency:", (time.perf_counter() - start) / 100)
```

Without `torch.xpu.synchronize()` the CPU may time only the kernel submissions. A formal benchmark also fixes the warm-up count and the input / output shapes, repeats the measurement, reports the median and P95, and records the precision (BF16 / FP16 / FP8) and the model, driver, PyTorch, vLLM and kernel versions.

## 9. Capstone: from MiniGPT to a reasoning model

1. **Base model**: load the pretrained checkpoint, check tokenizer / vocabulary compatibility, run a baseline evaluation.
2. **Reasoning SFT**: prepare reasoning data, the chat template and assistant-label masking, train the SFT model.
3. **Preference alignment**: build chosen / rejected pairs, implement the DPO loss, train and evaluate.
4. **Reasoning RL**: multi-response rollouts, a verifier, group advantages, GRPO, CISPO.
5. **Performance**: rollout throughput, policy-training throughput, KV-cache memory, accuracy / Pass@k, XPU kernel profiles.

Get the algorithms right on a small MiniGPT (CPU / CUDA / XPU) first, then scale the model and the sequence length; debugging rewards, masks, ratios and advantages on a large model is much harder.

## 10. Final knowledge check (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | The main difference between the old policy and the reference policy? | the old policy gives the importance-sampling denominator, the reference the KL / reference regularisation |
| 2 | GRPO with B = 8, G = 4: the flattened response batch size? | 32 |
| 3 | The rollout used policy version 10 but old log-probs come from version 11: the problem? | the ratio's denominator no longer belongs to the policy that generated the responses |
| 4 | Why can end-to-end reasoning-RL performance not be judged by the policy backward alone? | rollout, reward evaluation and training all take time |
| 5 | On Intel Xe, DPAS best accelerates? | Transformer GEMMs |
| 6 | Why fix the output length / sampling configuration when benchmarking reasoning models? | to compare accuracy and inference cost fairly |

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Task and models from [Phase 05](part6_phase05_reasoning.md): 3-digit addition `计算：a+b=？`, 300 held-out 3-digit and 200 4-digit problems; the RL start is the 160-step CoT model (41.0% greedy). RL: 300 iterations × 4 problems × G 8 (≤ 80 tokens), 2 epochs, lr 1e-5, ε 0.2, sampling and log-probs at T 0.7, verifier reward. DPO: 599 pairs from 600 RL problems × 8 on-policy samples (chosen = a correct sample, or the reference CoT if none; rejected = a wrong sample), 300 steps × 8 pairs. Pass@k: 8 samples at T 0.7 on 100 problems, the unbiased estimator $1 - \binom{n-c}{k}/\binom{n}{k}$.

**Benchmark A, quality and cost** (greedy accuracy; tokens and ms are per greedy reply, batch 1):

| Model | 3-digit | 4-digit | Pass@1 | Pass@8 | Tokens | Tokens / correct | ms / correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| base: Part 3 SFT, no task data | 0.0% | 0.0% | 0.0% | 0.0% | 79.3 | — | — |
| SFT direct, 3,000 steps | 80.3% | 0.0% | 76.4% | 97.0% | 4.7 | **5.8** | **11.6** |
| SFT CoT, 3,000 steps | **100.0%** | 0.0% | **99.9%** | **100.0%** | 43.6 | 43.6 | 63.3 |
| SFT CoT, 160 steps (RL start) | 41.0% | 0.0% | 14.6% | 60.0% | 43.8 | 106.8 | 153.2 |
| + DPO, β 0.1, lr 1e-5 | 1.7% | 0.0% | 0.9% | 3.0% | 45.3 | 2720.0 | 3924.6 |
| + DPO, β 0.5, lr 1e-6 | 44.7% | 0.0% | 14.0% | 56.0% | 43.8 | 98.1 | 139.2 |
| + GRPO, outcome reward | 37.3% | 0.0% | 23.2% | 63.0% | 44.0 | 117.8 | 171.3 |
| + GRPO, **outcome + step-level process** | **53.0%** | 0.0% | **31.2%** | **78.0%** | 43.9 | 82.8 | 124.2 |
| + CISPO, outcome reward | 23.0% | 0.0% | 11.8% | 46.0% | 43.9 | 190.7 | 282.3 |

**Benchmark B, training efficiency** (share of wall time per iteration; gain = greedy accuracy points over the 41.0% start):

| Method | Iterations × samples | Rollout decode | Reward | log π_old / π_ref | Train | Total | Gain | Points / min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO, outcome | 300 × 32 | 56% | 0% | 9% | 34% | 4.0 min | −3.7 | −0.9 |
| GRPO, outcome + process | 300 × 32 | 55% | 0% | 10% | 34% | 3.9 min | **+12.0** | **+3.0** |
| CISPO, outcome | 300 × 32 | 54% | 0% | 11% | 35% | 4.0 min | −18.0 | −4.5 |
| DPO, β 0.5, lr 1e-6 (pairs from 4,800 samples) | 300 × 8 pairs | 61% (making pairs) | 0% | — | 39% | 1.8 min | +3.7 | +2.0 |
| PPO + critic | 20 × 32 | 46% | 0% | 11% | 42% | 0.95 s / iter (GRPO 0.80) | | |

**Benchmark C, inference** (dense SFT model, fp32, KV cache; 20 / 50 timed repeats after warm-up):

| Batch | Context | TTFT median / P95 | TPOT median / P95 | KV cache |
|---:|---:|---:|---:|---:|
| 1 | 64 | 3.65 / 3.67 ms | 1.36 / 1.38 ms | 0.13 MiB |
| 1 | 448 | 8.81 / 8.95 ms | 1.71 / 1.73 ms | 0.88 MiB |
| 8 | 64 | 8.38 / 8.48 ms | 2.01 / 2.04 ms | 1.02 MiB |
| 8 | 256 | 20.07 / 20.44 ms | 2.43 / 2.45 ms | 4.02 MiB |
| 8 | 448 | 104.66 / 106.71 ms | 2.39 / 2.42 ms | 7.02 MiB |

![part6 exp06 integrate & benchmark](../figures/part6_exp06_integrate_benchmark.png)

| Section | Measured |
|---|---|
| §1 roles | policy 5.44 M parameters, 83.0 MiB of fp32 training state (weights, gradients, AdamW m and v); reference 20.8 MiB frozen; π_old costs nothing: its log-probs `[N, R]` are stored at rollout time. Model memory: DPO and GRPO / CISPO with a verifier 103.8 MiB, PPO with a reward model and a critic 207.6 MiB, GRPO at β 0 83.0 MiB |
| §2 shapes | q `[2, 16, 256]`, k / v `[2, 16, 64]` each: with GQA (8 query heads, 2 KV heads of 32) the QKV projection is 384 wide, not the lesson's 768 |
| §3 batch | real rollout of 8 problems × G 4: ids `[32, 73]`, actions / mask / old / ref log-probs `[32, 45]`, rewards `[8, 4]`, advantages `[32]`; response-only log-probs equal the slices of the full `[32, 73, 6400]` log-softmax exactly, at 1/10,382 of its 57.0 MiB; 0.9% of the response grid is padding, every response ends with EOS |
| §4 one pipeline | `rl_pipeline.update` gives **bit-identical weights** to Phase 05's inline GRPO and CISPO updates; the full Phase 05 RL runs reproduce exactly (37.3 / 53.0 / 23.0%) |
| §5.1 | the lesson's loop computes `old_logps` without `no_grad` from the same weights: ρ = exp(new − old) has gradient ρ(∇new − ∇old) = 0, the GRPO gradient norm is **4.8e-9** instead of 0.486; CISPO is immune (its weight is detached) |
| §5.2 | 8 epochs per rollout: with π_old fixed at rollout time 1.65% of tokens are clipped; recomputing π_old before every epoch gives **0.00%**: the ratio restarts at 1 and the clip never acts |
| §5.3 | β 0.1, 100 iterations, KL(π_θ ‖ π_start) per sequence: KL to π_ref 0.62; KL to π_old (confused) **1.66**, as without any KL (β 0: 1.57) |
| §5.4 | on this task the gradient without the action mask has cosine 0.985 to the correct one: only 0.9% padding, all responses near 44 tokens; the error grows with the spread of response lengths |
| §5.5 | rollouts generated k policy versions ago, ratio against the generating snapshot: clipped tokens 0.70% (k 1), 2.96% (k 4), 4.10% (k 32), max ρ up to 34 |
| §6 Pass@k | lesson example 3 of 8 right: Pass@8 1.000, Pass@1 0.375, Pass@4 0.929. One model, three temperatures: Pass@1 30.2 / 14.6 / 5.9% and Pass@8 63 / 60 / 37% at T 0.3 / 0.7 / 1.0; greedy 41.0% |
| §7 execution | CPU self time: rollout decode GEMM 20%, copy / cat / index 21%, elementwise and other 56%; policy update GEMM 37% (`mm` alone 35%). The policy loss on `[512, 4096]`: 7 full-size intermediates 0.46 ms, in-place with 2 intermediates 0.30 ms, same value |

Findings:
- **One pipeline is enough.** PPO, GRPO and CISPO share rollout, log-prob and reward code; only the advantage and the loss differ. The integrated `RolloutBatch` + `update` path reproduces every Phase 05 run exactly, and DPO plugs in with preference pairs built from the same rollouts.
- **Process reward is the clear winner here**: 53.0% greedy and 78.0% Pass@8 from a 41.0% start, and the best "accuracy per minute" (+3.0 points / min). Outcome-only GRPO ends below its start (37.3%) but raises Pass@1 from 14.6% to 23.2%: RL sharpens the sampling distribution before it moves the greedy answer. CISPO is lowest (23.0%).
- **DPO's learning rate decides everything.** At lr 1e-5 (β 0.1) both log-probabilities fall, chosen by −12.7 and rejected by −17.7 nats per reply after 300 steps: the margin grows while the model unlearns the task (1.7%). At lr 1e-6, β 0.5 it is stable and gains a little (44.7%).
- **CoT costs tokens.** The lesson's A vs B example measured: CoT reaches 100.0% but uses 43.6 tokens and 63.3 ms per correct answer; direct answers 80.3% at 5.8 tokens and 11.6 ms. With an accuracy floor CoT wins; per correct token, direct answers are 7.5× cheaper.
- **The rollout dominates.** Decoding takes 54–56% of every GRPO / CISPO iteration, the verifier 0%, the update 34–35%; PPO's critic adds 19% per iteration. Optimising only the backward pass cannot give more than ~1.5× end to end.
- **Pitfalls are silent.** A non-detached `old_logps` gives a zero GRPO gradient without any error, a recomputed π_old switches clipping off, and a KL to π_old regularises nothing; none of them crashes, all of them show only in the metrics.
- **Inference scales differently from training.** TPOT hardly grows with context here (1.36 → 1.71 ms at batch 1), while TTFT at batch 8 rises from 8.4 to 104.7 ms for 448-token prompts: on this CPU the prefill becomes compute-bound, decode stays bound by per-step overhead. GQA keeps the KV cache at 2 KiB per token.

## Next: [Part 7 / Phase 01 — Architecture Evolution](part7_phase01_architecture_evolution.md)

Part 6 is complete: preference alignment, DPO, PPO, GRPO, CISPO, reasoning training, and their integration and benchmark. The lesson's next step is Part 7, advanced reasoning-model architecture and training (DeepSeek-R1-style GRPO reasoning, process supervision, self-verification, and how long CoT affects the KV cache, MTP and the decode kernel).
