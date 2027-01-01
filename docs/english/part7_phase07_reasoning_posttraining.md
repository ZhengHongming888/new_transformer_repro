**English** | [中文](../chinese/part7_phase07_reasoning_posttraining.md)

# Part 7 / Phase 07 — Reasoning Post-training: MiniGPT vs MiniDeepSeek vs MiniQwen

> Experiment: [`part7_exp07_reasoning_posttraining.py`](../../experiments/part7_phase7_reasoning_posttraining/part7_exp07_reasoning_posttraining.py), output: [`part7_exp07_reasoning_posttraining.log`](../../result_logs/part7_exp07_reasoning_posttraining.log).
> The lesson's **Part 7 Phase 7**. Three backbones built from this repo's modules: the dense MiniGPT, MiniDeepSeek ([`deepseek.py`](../../minigpt/deepseek.py): MLA + DeepSeekMoE) and MiniQwen ([`qwen.py`](../../minigpt/qwen.py): Gated DeltaNet + gated attention + MoE), all pretrained from scratch on the same data, then post-trained on [Phase 03](part7_phase03_deepseek_reasoning.md)'s verifiable task with SFT, DPO, PPO, GRPO and CISPO through the [Phase 06](part6_phase06_integrate_benchmark.md) pipeline. `rl_pipeline.rollout` gained a `sampler` argument and `sample_group_batched`, which samples from any model whose cache is not a list of (K, V) (MLA latents, GDN states).

**How do MiniDeepSeek and MiniQwen become advanced reasoning models?** Phases 1–6 studied the model architecture (MiniDeepSeek: MLA + DeepSeekMoE + MTP; MiniQwen: GDN + gated attention + MoE + MTP). Now the other dimension, the **training architecture**: the ability of an advanced reasoning model is not decided by the Transformer, MoE or attention alone; the model must learn, through reasoning SFT, preference optimisation and RL, to produce more reliable, longer and more effective reasoning. Not a `<think>` tag added to MiniGPT, but a whole post-training pipeline.

## 1. Model architecture vs training architecture

**Model architecture, how the model computes**: attention (how it processes context), MLA / GDN (how it keeps the history), MoE (how it allocates compute), MTP (how it predicts future tokens). **Training architecture, how the model learns**: SFT (correct answers and reasoning trajectories), DPO (preferred answers), PPO / GRPO (optimise the generation policy from a reward), CISPO (clipped importance sampling). The same backbone can go through different pipelines (MiniDeepSeek backbone → reasoning SFT → GRPO → reasoning model A; MiniQwen backbone → the same → model B), which answers a research question: **with the same data, reward and RL budget, is MLA + DeepSeekMoE or GDN + hybrid attention better for reasoning?**

## 2. The post-training pipeline

```text
pretrained base model (next-token prediction)
→ Stage 1 reasoning SFT (learn to reason and answer)
→ Stage 2 preference optimisation (DPO / preference learning, optional)
→ Stage 3 reasoning RL (GRPO / PPO / CISPO)
→ Stage 4 evaluation & iteration (verifier + benchmark + data collection)
→ advanced reasoning model
```

DPO is not required for every reasoning model; PPO, GRPO and CISPO are alternative policy optimisers, not stages to chain; DeepSeek-R1's recipe is not SFT → DPO → PPO → GRPO → CISPO. Treat them as different experiments.

## 3. Stage 1: reasoning SFT

Ordinary SFT data `{"prompt": "What is 12 * 13?", "response": "156"}` becomes `{"prompt": ..., "response": "<think>12 * 13 = 12 * (10 + 3) = 120 + 36 = 156.</think>\n<answer>156</answer>"}`. `<think>` and `<answer>` are format markers; they give no reasoning ability by themselves; what matters is whether the model learns useful intermediate steps, correct computation and reliable answers.

**Objective.** $x$ the prompt, $y = (y_1, \dots, y_T)$ the reasoning response, $P_\theta(y \mid x) = \prod_t P_\theta(y_t \mid x, y_{<t})$, $L_\text{SFT} = -\sum_t \log P_\theta(y_t \mid x, y_{<t})$: the ordinary cross-entropy, on data that contains good reasoning trajectories.

**Shapes.** `B = 8, T = 512, V = 6400, d_model = 256`: `input_ids [8, 512]`, `logits [8, 512, 6400]`, `labels [8, 512]`, a scalar loss; the prompt is usually excluded, `labels[~assistant_mask] = -100`.

**Why it matters.** GRPO straight from a base model may not know how to organise reasoning, may not emit a final answer, may miss the verifier's format, may write reasoning too short to explore; SFT gives RL a starting policy. It is not always required: DeepSeek-R1-Zero shows that a strong enough base model can learn useful reasoning behaviour through RL alone.

## 4. Stage 2: DPO, learning which reasoning is better

SFT data is (prompt, chosen); DPO needs (prompt, chosen, rejected), e.g. `Solve 25 * 16.` chosen `25 * (10 + 6) = 250 + 150 = 400`, rejected `25 + 16 = 41`: raise the chosen probability, lower the rejected. With a frozen reference $\pi_\text{ref}$ and the trained $\pi_\theta$: $r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\text{ref}(y \mid x)}$, $L_\text{DPO} = -\log\sigma(r_\theta(x, y_w) - r_\theta(x, y_l))$ ($y_w$ chosen, $y_l$ rejected, $\beta$ the allowed deviation). DPO does not check the answer; it learns the relative preference in the data, so **if "chosen" is wrong, DPO learns to prefer wrong reasoning** (a long wrong reply labelled chosen over a short right one). Hence the verifier: **a preference model says what is preferred; a verifier says whether the answer meets a checkable correctness condition.** The two signals must not be confused.

## 5. Stage 3: GRPO, learning to reason by trying and verifying

Math and code have an advantage: many results can be verified automatically. `What is 25 * 16?`, four samples (400, 425, 400, 410), `reward = math_verifier(response, ground_truth)` → $R = [1, 0, 1, 0]$: no hand-built pairs, the relative rewards of responses to one prompt drive the update. With $G = 4$: $\mu = 0.5$, $\sigma = 0.5$, $A_i = (R_i - \mu)/(\sigma + \epsilon) \approx [1, -1, 1, -1]$: above the group mean → positive advantage, below → negative.

**Objective.** $r_{i,t}(\theta) = \pi_\theta(y_{i,t} \mid x, y_{i,<t}) / \pi_\text{old}(y_{i,t} \mid x, y_{i,<t})$; $L_\text{policy} = -\mathbb{E}[\min(r_{i,t}A_i, \text{clip}(r_{i,t}, 1 - \epsilon, 1 + \epsilon)A_i)]$; usually plus a KL to the reference, $L = L_\text{policy} + \beta D_\text{KL}$ (estimator and sign conventions must match the code).

| Tensor | Shape (B 8, G 4, T_prompt 128, T_response 384) |
|---|---|
| prompt | `[8, 128]` |
| repeated prompt | `[32, 128]` |
| response | `[32, 384]` |
| full input | `[32, 512]` |
| logits | `[32, 512, 6400]` |
| response log-prob | `[32, 384]` |
| reward, advantage | `[8, 4]` |
| token-level advantage | `[32, 384]` |

**The group dimension is the several responses to one prompt, not different prompts.** Mathematically MiniDeepSeek and MiniQwen use the same GRPO objective; execution differs:

| | MiniDeepSeek | MiniQwen |
|---|---|---|
| attention prefill | MLA | GDN + full attention |
| decode cache | compressed KV | recurrent state + KV cache |
| expert compute | DeepSeekMoE | Qwen-style MoE |
| rollout | autoregressive | autoregressive |
| GRPO objective | same | same |

The algorithm need not change; the rollout engine, cache management and expert execution must fit each architecture.

## 6. Stage 4: PPO, why a critic?

PPO usually has a critic $V_\psi(s_t)$ predicting the expected return, $A_t = R_t - V_\psi(s_t)$, with $s_t = (\text{prompt}, y_{<t})$, $a_t = y_t$: the critic learns a value per token position. Prompt + response → policy (token log-probs) and value model (state values) → reward model / verifier → advantage estimation → policy + value update. It can estimate the value of different states, at the price of an extra value model to train, extra value forward / backward, possibly inaccurate values and more complex training and memory; GRPO avoids the critic with group-relative advantages. Shapes with $N = B \times G = 32$: policy log-probs `[32, 384]`, values `[32, 384]`, reward `[32]`, advantage `[32, 384]`.

## 7. Stage 5: CISPO vs GRPO / PPO

With $\rho_t = \pi_\theta(a_t \mid s_t)/\pi_\text{old}(a_t \mid s_t)$, PPO clips the ratio, $\text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)$; CISPO truncates the importance weight used in the gradient and keeps the log-prob gradient: $L_\text{CISPO} = -\mathbb{E}[\text{stopgrad}(\text{clip}(\rho_t, 0, c))\,A_t \log\pi_\theta(a_t \mid s_t)]$, $c$ the weight's upper bound (papers and code differ in clip range, token mask, sequence normalisation and KL). For very long trajectories the ratio can swing widely and destabilise training; CISPO bounds the weight's influence. Compare PPO clip fraction, GRPO ratio distribution, CISPO clipped-weight distribution, KL, reward improvement and stability; **do not assume CISPO beats GRPO**; on a small MiniGPT first check for a stable, reproducible gain.

## 8. Reward design

Start both models with verifiable rewards. **Math**: extract the final answer, 1.0 if it equals the ground truth, else 0.0. **Code**: extract the code, 0.0 if it does not compile, 1.0 if the tests pass; always in a sandbox with timeouts and resource limits. **Format**: 1.0 for a valid think / answer structure. They can be combined, $R = R_\text{accuracy} + \lambda R_\text{format}$, but early experiments should use the strict reward: 1 if the answer is right and the format valid, else 0, so the model cannot learn a pretty format without correct reasoning. **Reward hacking**: if `<answer>400</answer>` earns the format reward, the model may learn the format instead of the problem; monitor exact-match accuracy, format compliance, reasoning length, verifier pass rate and held-out accuracy. A rising reward does not prove better reasoning.

## 9. GPU / XPU: why reasoning RL costs more than SFT

SFT: dataset → forward → cross-entropy → backward → optimiser. GRPO: prompts → policy rollout → G responses per prompt → verifier → reward / advantage → policy forward → backward → optimiser: an extra, expensive **rollout generation**. With $B = 8, G = 8, T = 2048$: $N = 64$, $64 \times 2048 = 131{,}072$ generated tokens. Full logits `[64, 2048, 6400]` = 838,860,800 elements, about 1.56 GiB in BF16, for one tensor; with policy, reference and old-policy logits memory explodes. Keep the sampled tokens' log-probs, `LogProb [64, 2048]`, and recompute the current policy's log-probs by forward passes.

| RL stage | XPU focus |
|---|---|
| rollout prefill | attention / GDN prefill |
| rollout decode | KV cache / recurrent state |
| MoE routing | top-k / dispatch |
| expert compute | DPAS / grouped GEMM |
| verifier | CPU / sandbox |
| log-prob | selected-token gather |
| GRPO reduction | subgroup / vector reduction |
| backward | GEMM / activation memory |
| optimiser | memory bandwidth |

MiniDeepSeek: the MLA cache and MoE expert compute; MiniQwen: GDN state management, the full-attention KV cache and MoE. Even with the same GRPO algorithm their training throughput can differ a lot.

## 10. The experiments: MiniDeepSeek vs MiniQwen

**A, SFT baseline**: both backbones, the same reasoning SFT data; compare math (and code) accuracy, response length, training throughput, inference latency. **B, GRPO** from each SFT checkpoint with the same settings `group_size 4, learning_rate 1e-6, beta 0.01, clip_eps 0.2, max_new_tokens 256` (initial values, not tuned for either; batch, token count, budget and verifier must also be controlled). **C, the RL algorithms** on each backbone: A SFT only, B SFT + DPO, C SFT + PPO, D SFT + GRPO, E SFT + CISPO, to separate "which backbone suits reasoning" from "which algorithm suits the backbone". Metrics: math accuracy, code pass rate, mean reward, response length, KL, entropy, clip fraction, tokens/s, peak memory, and the **mixed-reward group ratio**: the share of prompts whose group has both right and wrong answers; groups that are all right or all wrong give $A_i = 0$ and no signal, so the ratio shows whether the model still has room to explore.

## 11. Summary

| Algorithm | Data | Critic | Idea |
|---|---|---|---|
| SFT | prompt + answer | no | imitate good answers |
| DPO | chosen + rejected | no | learn relative preferences |
| PPO | reward + value | yes | policy + value optimisation |
| GRPO | group responses + rewards | no | group-relative policy optimisation |
| CISPO | sampled actions + advantages | no | clipped importance sampling |

SFT teaches the basic reasoning behaviour; DPO which answers are preferred; PPO / GRPO / CISPO optimise the policy from a reward; the verifier supplies a checkable correctness signal; the architecture decides how much compute, memory and communication all this costs.

## 12. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

**Setup.** Pretraining: the same 1,500 steps × 8 × 512 tokens of MiniMind text for all three (Phase 02 / 04 recipe). Reasoning SFT: 400 steps × 16 on 40,000 R1-format problems (lr 3e-4). DPO: on-policy pairs from 250 problems × 8 samples (chosen a correct sample, rejected a wrong one), 200 steps × 8 pairs, β 0.5, lr 1e-6 (the stable setting of Part 6 Phase 06). PPO / GRPO / CISPO: the lesson's experiment-B settings, G 4 × 8 prompts, lr 1e-6, β 0.01, clip 0.2, T 0.7, 150 iterations, verifier reward (PPO: critic = a copy of the backbone, GAE λ 0.95); max 90 new tokens (the replies have 57). Evaluation: greedy on 300 held-out 3-digit problems; pass@k with 8 samples at T 0.7 on 50.

| Backbone | Parameters (active) | Layers | Pretraining loss | SFT accuracy at step 100 / 200 / 300 / 400 |
|---|---:|---:|---:|---|
| MiniGPT (dense, GQA) | 5.44 M | 4 | 4.481 | 2 / 25 / 83 / 92% |
| MiniDeepSeek (MLA + DeepSeekMoE 1 + 31, top-7) | 27.45 M (8.58 M) | 4 | **4.281** | 1 / 11 / 51 / 85% |
| MiniQwen (`GGGAGGGA` + MoE 1 + 15, top-3) | 28.30 M (9.43 M) | 8 | 4.310 | 1 / 36 / **92 / 97%** |

| Backbone | Experiment | Greedy | Pass@1 | Pass@8 | Correct steps | Mean RL reward | Mixed groups | KL / seq | Clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniGPT | A SFT only | 91.0% | 69.8% | 96.0% | 98.4% | | | | |
| | B + DPO | 90.7% | 65.5% | 98.0% | 98.0% | | | | |
| | C + PPO | 96.3% | **78.0%** | 96.0% | 98.6% | 0.773 | 48% | 0.28 | 0.00% |
| | D + GRPO | **97.3%** | 76.0% | 94.0% | 98.9% | 0.760 | 47% | 0.11 | 0.00% |
| | E + CISPO | 95.7% | 77.0% | 96.0% | 98.3% | 0.768 | 49% | 0.16 | 0.00% |
| MiniDeepSeek | A SFT only | 82.7% | 31.8% | 90.0% | 94.1% | | | | |
| | B + DPO | 78.3% | 34.0% | 86.0% | 92.4% | | | | |
| | C + PPO | **85.7%** | 35.2% | 88.0% | 94.9% | 0.347 | 70% | 0.05 | 0.00% |
| | D + GRPO | 81.3% | **36.5%** | 94.0% | 93.7% | 0.341 | 68% | 0.05 | 0.00% |
| | E + CISPO | **85.7%** | 36.2% | 90.0% | 95.1% | 0.350 | 71% | 0.05 | 0.00% |
| MiniQwen | A SFT only | 95.7% | 87.8% | 98.0% | 99.1% | | | | |
| | B + DPO | 96.0% | 87.5% | 98.0% | 99.7% | | | | |
| | C + PPO | **97.0%** | 92.8% | 98.0% | 99.4% | 0.893 | 24% | 0.11 | 0.00% |
| | D + GRPO | 96.7% | 92.2% | 100.0% | 99.4% | 0.881 | 27% | 0.07 | 0.00% |
| | E + CISPO | 96.7% | **93.8%** | 100.0% | 99.4% | 0.893 | 24% | 0.09 | 0.00% |

| Backbone | Training memory (weights + grads + AdamW, fp32) | SFT tokens / s | GRPO time: rollout / log-probs / update | Rollout tokens / s | Decode TPOT at 512 | Cache growth per token |
|---|---:|---:|---|---:|---:|---:|
| MiniGPT | 83 MiB | 7,099 | 76 / 5 / 18% | 1,620 | 2.56 ms | 1,024 B |
| MiniDeepSeek | 419 MiB | 1,616 | 78 / 5 / 17% | 461 | 6.26 ms | 576 B |
| MiniQwen | 432 MiB | 1,176 | 76 / 5 / 19% | 344 | 8.71 ms | 512 B (+ fixed GDN state) |

![part7 exp07 reasoning post-training](../figures/part7_exp07_reasoning_posttraining.png)

| Section | Measured |
|---|---|
| §3 | R1-format data: 40,000 conversations padded to 80 tokens, labels on the reply only (72.0% of positions); a batch `[16, 80]` → logits `[16, 80, 6400]` |
| §4 | MiniGPT SFT model, 219 on-policy pairs, lr 1e-5, β 0.1, 150 steps (a larger step to make the direction visible): the correct pairs already collapse the model from 92% to **20%** (both log-probabilities fall, as in Part 6 Phase 06), with chosen and rejected swapped to **0%**; at lr 1e-6, β 0.5 (experiment B) DPO is stable but does not help (−0.3 / −4.4 / +0.3 points) |
| §5–7 | real GRPO rollouts of 8 prompts × G 4 on all three backbones: ids `[32, 80]`, actions / mask / old log-probs `[32, 58]`, rewards `[8, 4]`, advantages `[32]`: the same tensors for MLA, GDN and dense attention |
| §8 | accuracy + 0.5 × format gives 0.5 to a well-formatted wrong answer and 0 to a correct answer without the format; the strict reward gives 1 only to the correct formatted one |
| §9 | the lesson's 131,072 rollout tokens and 1.56 GiB of bf16 logits vs 512 KiB of selected-token log-probs; rollout decode is 76–78% of every GRPO iteration on all three backbones |

Findings:
- **The backbone matters more than the RL algorithm here.** After the same pretraining and SFT, MiniQwen starts at 95.7% greedy / 87.8% pass@1, MiniGPT at 91.0 / 69.8%, MiniDeepSeek at 82.7 / 31.8%; every RL algorithm moves each backbone by 1–6 points, far less than the gap between backbones. Caveat: MiniQwen has 8 layers, the others 4, so depth is confounded with GDN + hybrid attention; and pretraining loss does not predict reasoning here (MiniDeepSeek has the best pretraining loss, 4.281, and the worst reasoning).
- **PPO, GRPO and CISPO are indistinguishable at the lesson's settings.** With lr 1e-6 no ratio ever leaves [0.8, 1.2] (clip fraction 0.00% everywhere), so GRPO's clip and CISPO's clipped weight never act and both reduce to the same policy gradient; results differ by ≤ 4 points greedy, within the noise of 300 problems and one seed. PPO's critic changes little with a verifier reward at the last token. The comparison the lesson asks for needs a larger learning rate or longer trajectories to separate them (Part 6 Phase 04 did that for CISPO).
- **RL mainly sharpens sampling.** The clearest gains are in pass@1 (MiniGPT 69.8 → 76–78%, MiniQwen 87.8 → 92–94%), while pass@8 stays about the same: RL moves probability onto answers the model could already produce.
- **The mixed-group ratio explains how much each model can still learn**: 24–27% for MiniQwen (most groups all right, no signal), 47–49% for MiniGPT, 68–71% for MiniDeepSeek, whose low sampling accuracy (rollout reward 0.35) leaves the most signal but also the least reliable policy.
- **DPO does not help on a verifiable task, and can hurt badly.** With verified pairs at a safe learning rate it changes accuracy by −4 to +0.3 points; at lr 1e-5 it destroys the model even with correct pairs, and with inverted labels it drives accuracy to 0%: preference learning follows the labels, right or wrong.
- **The sparse backbones are 4–5× slower to train and decode here.** MiniDeepSeek and MiniQwen store 5× the parameters of MiniGPT (419–432 vs 83 MiB of training state), SFT at 1,616 / 1,176 vs 7,099 tokens/s, rollout at 461 / 344 vs 1,620 tokens/s, and decode at 6.3 / 8.7 vs 2.6 ms per token, because the Python MoE dispatch and the GDN recurrence cost more than they save at this size; their caches are smaller (576 / 512 vs 1,024 bytes per token), which pays only at long contexts.

## Next

Phase 08: GPU / XPU execution and benchmark: the prefill / decode pipeline, the MLA KV cache vs the GDN recurrent state, hybrid-attention kernels, MoE dispatch / grouped GEMM / EP, MTP speculative decoding, DPAS / GRF / SLM / subgroups, continuous batching and KV-cache management, vLLM integration, throughput, TTFT, TPOT and memory, and the final performance comparison of MiniDeepSeek and MiniQwen.
