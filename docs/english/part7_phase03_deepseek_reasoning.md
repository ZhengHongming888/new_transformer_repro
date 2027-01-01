**English** | [中文](../chinese/part7_phase03_deepseek_reasoning.md)

# Part 7 / Phase 03 — DeepSeek Reasoning Training: MiniDeepSeek-R0 → MiniDeepSeek-R1

> Experiment: [`part7_exp03_deepseek_reasoning.py`](../../experiments/part7_phase3_deepseek_reasoning/part7_exp03_deepseek_reasoning.py), output: [`part7_exp03_deepseek_reasoning.log`](../../result_logs/part7_exp03_deepseek_reasoning.log).
> This is the lesson's **Part 7 Phase 3**, the second phase of Track A. New shared code: `R1AdditionTask` in [`minigpt/reasoning.py`](../../minigpt/reasoning.py): [Phase 05](part6_phase05_reasoning.md)'s 3-digit addition problems in DeepSeek-R1's output format, `<think>` reasoning `</think>` `<answer>` sum `</answer>` (`<think>` / `</think>` are special tokens of the MiniMind tokenizer), with rule-based accuracy and format rewards. Training uses the [Phase 06](part6_phase06_integrate_benchmark.md) pipeline (`rl_pipeline.rollout` / `update`). The model is the dense Part 3 SFT MiniGPT: Track A learns reasoning on an unchanged architecture first ([Phase 01](part7_phase01_architecture_evolution.md)).

This phase moves **from model architecture to model training**. [Phase 02](part7_phase02_deepseek_architecture.md) covered DeepSeek's two architectural innovations, MLA (a cheaper KV cache) and DeepSeekMoE (more capacity at controlled active compute). Now the other half of DeepSeek-R1: **how does a pretrained base model, through SFT and reinforcement learning, learn complex math, code and multi-step reasoning?** The project: **MiniDeepSeek-R0 → MiniDeepSeek-R1**, names of our own experimental versions, not a reproduction of DeepSeek's models.

## 1. DeepSeek-R1's training routes

| Model | Start | Training | Why it matters |
|---|---|---|---|
| DeepSeek-V3-Base | pretrained base | large-scale pretraining | general language and knowledge |
| DeepSeek-R1-Zero | V3-Base | direct RL | can RL alone induce reasoning? |
| DeepSeek-R1 | V3-Base | cold start + RL + SFT + RL | better reasoning and output quality |

The main difference between R1-Zero and R1 is whether cold-start data is used for supervised fine-tuning first, and how the later stages are organised. Two experiments: **A, R1-Zero**: base model → RL → reasoning model. **B, R1**: base model → cold-start SFT → reasoning RL → rejection sampling → SFT → further RL. R1-Zero shows that a model can learn more effective reasoning behaviour through RL without conventional reasoning SFT; that does not make SFT useless: R1's cold start and the later data filtering and SFT improve readability, stability and breadth.

## 2. Why a language model does not become a reasoning model by itself

Pretraining minimises $L_\text{pretrain} = -\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})$: predict the next token. For `What is 17 × 23?` → `The answer is 391.`, the loss falls as long as the model predicts the training continuation. **Next-token prediction does not tell the model which reasoning process is reliable.** Between `17 × 23 = 391.` (correct) and `17 × 23 = 381.` (wrong), a language-modelling objective has no separate verification mechanism; it learns conditional probabilities from data. Reasoning training adds a loop: generate → evaluate → assign reward → update the policy: the RL of Part 6.

## 3. Policy, trajectory, reward

**Policy.** The language model is the policy $\pi_\theta(y \mid x)$ ($x$ prompt, $y$ response, $\theta$ parameters), with $P_\theta(y \mid x) = \prod_{t=1}^{T} P_\theta(y_t \mid x, y_{<t})$ and $\log P_\theta(y \mid x) = \sum_t \log P_\theta(y_t \mid x, y_{<t})$, as in DPO, PPO, GRPO and CISPO.

**Trajectory.** A chat response may be one sentence; a reasoning response is a long trajectory (`17 × 23 = 17 × (20 + 3) = 340 + 51 = 391`, then `Answer: 391`). Each generated token is an action $a_t = y_t$ in state $s_t = (x, y_{<t})$ with policy $\pi_\theta(a_t \mid s_t)$; the full response is $\tau = (s_1, a_1, \dots, s_T, a_T)$. Reasoning RL optimises the policy that generates the whole trajectory.

**Reward.** To judge a math result, a separate math verifier:

```python
def math_verifier(response, ground_truth):
    predicted = extract_final_answer(response)
    return 1.0 if predicted == ground_truth else 0.0
```

$R(x, y) = 1$ if correct, else 0. For code, run the generated program against test cases and return `passed / len(test_cases)`. This is the idea of a **verifiable reward**: check the result with executable rules instead of relying only on a learned reward model. A real verifier must handle timeouts, exceptions, sandboxing and isolation, test coverage and answer formats; string comparison is only for teaching.

## 4. DeepSeek-R1-Zero: RL without reasoning SFT

The traditional order is base model → reasoning SFT → reasoning model → RL, because a model is assumed to need many correct reasoning examples first. R1-Zero tries base model → GRPO + verifiable reward → reasoning model, without first teaching step-by-step solutions.

**Why can RL work?** For `A store sells 3 notebooks for $12. How much do 7 notebooks cost?` the model may write `7 notebooks cost $28.` (reward 1) or `$24.` (reward 0). Over many samples and updates it raises the probability of output patterns that earn reward: nobody gives it $7 \times 12/3 = 28$; the reward teaches which generation behaviour tends to be right. One correct answer proves nothing; it takes many problems of varying difficulty, many trajectories and a reliable verifier.

**Accuracy + format rewards.** R1-Zero uses rule-based rewards $R = R_\text{accuracy} + R_\text{format}$: accuracy checks the final answer or the program's result; format checks the prescribed reasoning format, e.g. `<think> 3 notebooks cost $12. One notebook costs $12 / 3 = $4. Therefore, 7 notebooks cost $4 * 7 = $28. </think> <answer> $28 </answer>`. `<think>` and `<answer>` are format markers in the data that separate reasoning from answer, not special computation modules. The paper states that R1-Zero's reasoning RL used no neural reward model for math and code, to reduce reward hacking.

**Why not reward the format alone?** `<think> I will solve this carefully. </think> <answer> 999 </answer>` is perfectly formatted and may be completely wrong; rewarding only the tags teaches the format, not the math. With `compute_reward = accuracy + format_score`, a wrong answer in the right format earns 1 if both parts are 0 / 1, so weights need care. The lesson's stricter teaching start: $R = 1$ if the answer is right **and** the format valid, else 0 (not the only configuration DeepSeek used).

## 5. MiniDeepSeek's GRPO pipeline

```text
1 prompt dataset (math / coding / logic) → 2 policy samples G responses per prompt → 3 record the old-policy log-probs
→ 4 reward verifier (accuracy + format) → 5 group-relative advantages → 6 GRPO update (clipped objective + optional KL) → repeat
```

**Tensor flow.** `B = 8, G = 4, T_prompt = 128, T_response = 384, V = 6400`: $N = 32$; $X$ `[8, 128]` → repeated `[32, 128]`; $Y$ `[32, 384]`; input `[32, 512]`; logits `[32, 512, 6400]`; only the response tokens enter the log-probs: new and old `[32, 384]`; $R$ `[8, 4]` → $\mu, \sigma$ `[8, 1]` → $A$ `[8, 4]` → `[32]` → broadcast $A_\text{token}$ `[32, 384]`; ratio `[32, 384]`; loss a scalar.

**No critic.** PPO needs a value model, $A_t = R_t - V_\psi(s_t)$; GRPO compares the responses to one prompt, $A_i = (R_i - \mu_G)/(\sigma_G + \epsilon)$, so no value model is trained: one model fewer, less memory. It still needs old-policy log-probs, a reference (if KL is used), a rollout buffer, reward computation and policy forward / backward; and larger $G$ costs more rollout.

**All wrong, or all right.** $R = [0, 0, 0, 0]$ gives $\mu = 0, \sigma = 0$, $A = [0, 0, 0, 0]$; so does $R = [1, 1, 1, 1]$: such a group has no relative signal. The model's ability and the sampling distribution matter at the start; monitor group accuracy, the share of groups with mixed rewards, mean reward, response length, KL and clip fraction, not just the loss.

## 6. DeepSeek-R1: why rejection sampling + SFT

RL raises the reward, but the outputs may be long, unstable in format, worse at general questions, or repetitive. R1 adds **rejection sampling + SFT**: for 1,000 problems let the RL model write 8 candidates each ($1000 \times 8 = 8000$), verify answer, format and abnormal or repeated output, keep the good ones, $D_\text{reasoning} = \{(x_i, y_i^\text{good})\}$, and train $L_\text{SFT} = -\sum_t \log P_\theta(y_t^\text{good} \mid x, y_{<t}^\text{good})$: the good trajectories RL found are distilled back into the model. SFT says what a good answer is; RL explores better strategies through reward; rejection sampling selects the best of the exploration; SFT again learns them stably: SFT → RL → sampling → filtering → SFT. The R1 paper describes exactly this: cold-start data, reasoning RL, new SFT data from rejection sampling, then further RL over broader tasks.

```python
def build_reasoning_dataset(prompts, policy, verifier, num_samples=8):
    selected = []
    policy.eval()
    for prompt in prompts:
        for response in generate(policy, prompt, num_return_sequences=num_samples):
            if verifier(prompt, response) >= 1.0:
                selected.append({"prompt": prompt, "response": response})
    return selected

reasoning_dataset = build_reasoning_dataset(prompts, policy, verifier, num_samples=8)
train_sft(policy, reasoning_dataset)
```

Teaching logic; production needs batched generation, EOS and truncation handling, deduplication, quality tiers and task mixing.

## 7. MiniDeepSeek-R0 → MiniDeepSeek-R1

```text
Stage 0 MiniGPT base (pretrained checkpoint; dense or MiniDeepSeek architecture)
→ Stage 1 reasoning SFT (math / code / logic; reasoning + final answer)
→ Stage 2 GRPO (group sampling + verifiable reward)
→ Stage 3 rejection sampling (sample, verify, filter, deduplicate)
→ Stage 4 reasoning SFT v2 (learn the high-quality trajectories)
→ Stage 5 final RL (GRPO / CISPO + broader task rewards) → MiniDeepSeek-R1
```

Our experiments can start with R1-Zero-style direct RL and then run the R1-style route with a cold start, and compare the two.

## 8. GPU / XPU: the real cost of reasoning RL

Reasoning RL keeps generating responses during training. With $B = 8, G = 8, T_\text{response} = 2048$: 64 responses, $64 \times 2048 = 131{,}072$ generated tokens per rollout. **Rollout** (autoregressive generation: prefill, token-by-token decode, KV cache, saved old log-probs) and **training** (policy forward, new log-probs, ratio / clip, loss / backward, optimiser) have different bottlenecks:

| Component | Main bottleneck |
|---|---|
| prefill | large GEMMs, attention |
| decode | KV-cache reads, memory bandwidth |
| reward verification | CPU / sandbox / external execution |
| GRPO advantage | group reduction |
| policy backward | GEMM, activation memory |
| optimiser | parameter / optimiser-state memory |

On Intel Xe: DPAS for the QKV / FFN GEMMs; GRF for QKV, attention, gradients, accumulators; SLM for local sharing; subgroups for reductions and softmax; global memory for KV cache, rollout buffer, weights; bandwidth for decode, KV cache, activations. 2,048 reasoning tokens cost 2,048 decode steps even if only one answer token is shown: long CoT raises decode latency, KV-cache memory, rollout time, log-prob storage and training tokens. Reasoning quality and inference efficiency must be studied together.

**Memory.** Full logits for $N = 64, T = 2048, V = 6400$ are `[64, 2048, 6400]`, $838{,}860{,}800$ elements, about 1.56 GiB in BF16, for one tensor. So: store only the generated tokens' log-probs at rollout, recompute logits per batch or token chunk in training, precompute or cache the reference log-probs, use a correct action mask for padding / EOS, and avoid keeping `[N, T, V]` intermediates.

## 9. The first MiniDeepSeek experiments

Start with a MiniDeepSeek-R0 that closes the training loop, not a full R1. **Experiment 1, math-reasoning GRPO**, starting config `d_model 256, n_layers 4, n_heads 8, vocab_size 6400, max_seq_len 512, group_size 4, learning_rate 1e-6, beta 0.01, clip_eps 0.2, max_new_tokens 128` (a starting point, not tuned), math only (`{"prompt": "What is 17 * 23?", "answer": "391"}`, …), with components `reasoning_dataset.py`, `generation.py`, `math_verifier.py`, `reward.py`, `grpo.py`, `train_grpo.py`, `evaluate.py`. **Experiment 2, did the model really improve?** Record math accuracy, mean reward, group accuracy, mixed-reward groups, response length, approximate KL, entropy and clip fraction, and compare a baseline SFT model without GRPO, model A (reasoning SFT + GRPO) and model B (base model + direct GRPO), to see what the cold start does.

## 10. Summary

| Component | Role |
|---|---|
| base model | basic language ability |
| cold-start SFT | high-quality initial reasoning behaviour |
| GRPO | optimises the reasoning policy |
| verifiable reward | judges whether the result is right |
| rejection sampling | selects high-quality trajectories |
| SFT v2 | distils the good trajectories back |
| final RL | improves across tasks |

**A reasoning model is not a chat model that prints `<think>` tags, but a language model whose generation policy keeps improving through data, reward, sampling and policy optimisation.** A correct final answer does not prove each intermediate step correct; process rewards, verifier quality, reward hacking and generalisation come next.

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Task: [Phase 05](part6_phase05_reasoning.md)'s problem splits (300 held-out 3-digit and 200 4-digit sums), replies in R1 format, e.g. `<think>\n7+6+0=13，写3进1；5+8+1=14，写4进1；4+3+1=8，写8进0\n</think>\n\n<answer>843</answer>`; the prompt ends at `assistant\n`, so the model writes `<think>` itself. Strict reward = right answer in a valid format (non-empty reasoning, one numeric `<answer>`, nothing after it). GRPO: 4 prompts × G 8, ≤ 80 tokens, T 0.7, 2 epochs, lr 1e-5, β 0 (model A) or the lesson's experiment-1 settings G 4 × 8 prompts, lr 1e-6, β 0.01, ≤ 128 tokens (model L), 300 iterations. Pass@k: 8 samples at T 0.7 on 100 problems.

| Stage | 3-digit (greedy) | Format | Correct steps | Pass@1 | Pass@8 | 4-digit |
|---|---:|---:|---:|---:|---:|---:|
| base: Part 3 SFT | 0.0% | 0.0% | — | 0.0% | 0.0% | 0.0% |
| cold start: R1-format CoT SFT, 160 steps | 41.0% | 100.0% | 81.2% | 17.2% | 65.0% | 0.0% |
| + GRPO, lr 1e-5, G 8 (model A) | 51.7% | 100.0% | **64.8%** | 33.0% | 77.0% | 0.0% |
| + GRPO, lesson config (model L) | 62.3% | 99.0% | 88.4% | 27.4% | 74.0% | 0.0% |
| SFT v2: base + model A samples (lesson filter: correct + format) | 8.7% | 100.0% | 42.1% | 2.0% | 13.0% | 0.0% |
| SFT v2: base + model L samples (quality filter: + every step right) | 78.3% | 100.0% | 92.2% | 63.2% | 91.0% | 0.0% |
| **MiniDeepSeek-R1**: SFT v2 + final GRPO (lesson config, 150 it.) | **79.0%** | 100.0% | **92.4%** | **65.6%** | 90.0% | 0.0% |
| RFT: cold start + SFT on its own correct samples (no RL) | 55.7% | 100.0% | 89.1% | 26.2% | 76.0% | 0.0% |

R1-Zero, direct RL from the base model (no cold start):

| Run | Rollout reward | Groups with a signal | Held-out result |
|---|---:|---:|---|
| 3-digit, strict reward, 50 it. at T 1.0 | 0.000 | 0% | 0.0% accuracy, 0.0% format |
| 3-digit, accuracy + format, 50 it. | 0.000 | 0% | 0.0% / 0.0% |
| 1-digit sums, lenient verifier (sum appears anywhere), 150 it. | 0.30 → **0.66** | 79–90% | strict accuracy 3.7% → **0.0%**; replies with ≥ 3 numbers 53% → **100%** |
| 1-digit sums, strict verifier (exactly one number, the sum), 150 it. | 0.007 → 0.043 | 6–22% | strict accuracy 3.7% → 8.6%; replies with ≥ 3 numbers 53% → 0% |

GRPO monitoring, model A (means over 50-iteration windows):

| Iterations | Reward | Mixed groups | Length | KL / seq | Entropy | Clip |
|---|---:|---:|---:|---:|---:|---:|
| 1–50 | 0.177 | 54% | 57.8 | 1.14 | 0.062 | 0.24% |
| 101–150 | 0.265 | 70% | 57.8 | 1.86 | 0.053 | 0.19% |
| 251–300 | 0.414 | 82% | 57.8 | **10.55** | 0.046 | 0.22% |

![part7 exp03 DeepSeek reasoning](../figures/part7_exp03_deepseek_reasoning.png)

| Section | Measured |
|---|---|
| §2 | the Part 3 SFT model gives `17 × 23 = 391.` −40.97 and `= 381.` −41.03; over 200 random 2-digit products it prefers the correct reply to a near miss (±1 / ±10 / ±100) in **45.5%** (mean gap −0.18 nats): no better than chance |
| §3 | the R1-format reply to 457 + 386 has 57 action tokens, log P(y\|x) −322.28 under the base model (it never saw the format); the math verifier extracts 843 / 833 / none / 999 from four replies; the sandboxed code verifier (separate `python -I` process, 2 s timeout) gives 1.000 (correct), 0.667 (one failing test), 0.000 (raises), 0.000 after 2.00 s (infinite loop, timeout), 0.000 (syntax error) |
| §4 | the lesson's `<think> I will solve this carefully. </think> <answer> 999 </answer>` gets format 1, accuracy 0: reward 1 under accuracy + format, more than a correct answer without the format (0) and half of a correct formatted one (2); 0 under the strict reward |
| §5 | `[0,0,0,0]` and `[1,1,1,1]` → advantages 0; `[1,0,1,0]` → `[1,−1,1,−1]`; share of groups with a signal $1 - p^G - (1-p)^G$: 3.9% / 7.7% at p 0.01 (G 4 / 8), 57.0% at p 0.1 with G 8, 99.2% at p 0.5 |
| §6 | rejection sampling from model A: 8,000 samples, 2,894 correct, 865 kept (unique) from 779 problems, **488 of them (56%) with a wrong digit step**; from model L with the quality filter: 16,000 samples, 4,961 correct, 1,579 kept; from the cold start: 8,000, 1,496 correct, 659 kept |
| §8 | 64 × 2,048 = 131,072 rollout tokens; `[64, 2048, 6400]` = 838,860,800 elements = 1.5625 GiB (bf16), 3.125 GiB (fp32). Response-only log-probs with the LM head applied in chunks of 8 rows equal the full computation exactly (0.0); for this batch 11.3 MiB of logits instead of 125.0 MiB, 14.5 KiB of stored log-probs. Model A's run: rollout decode 58%, verifier 0%, log π_old / π_ref 10%, update 33% of 4.8 min |

Findings:
- **R1-Zero needs a base that is sometimes right.** From the 5 M base model every 3-digit rollout scores 0: no group has a signal, GRPO does not move (0% → 0%). R1-Zero worked for DeepSeek because V3-Base already solves a fraction of its problems; on a small model the cold start is not optional.
- **A lenient verifier is hacked within 50 iterations.** On 1-digit sums, "the sum appears anywhere" lets the training reward climb from 0.30 to 0.66 while the real accuracy falls to 0%: every reply becomes a list of numbers (`3、4、5、8、8、8…`). The strict verifier raises the reward only slowly (0.007 → 0.043), but what it raises is real (3.7% → 8.6%), and the number lists disappear.
- **Outcome-only RL can buy answers with wrong reasoning.** Model A (lr 1e-5) improves greedy accuracy 41.0% → 51.7% and pass@1 17.2% → 33.0%, but its correct-step rate falls 81.2% → 64.8% and its KL to the start reaches 10.55 per sequence: **56% of its distinct correct samples contain a wrong digit step**. The lesson's lower learning rate with a KL term (model L) gains more (62.3%) and keeps the steps right (88.4%), at KL 0.78.
- **Rejection sampling is only as good as its filter.** Distilling model A's samples with the lesson's filter (correct + format) into the base model gives 8.7%: half of the data teaches wrong steps. Adding a process check (every step right) and sampling from model L gives 1,579 clean trajectories and an SFT v2 model at 78.3%; a short final GRPO stage reaches **79.0% greedy, 65.6% pass@1** (MiniDeepSeek-R1), almost double the cold start.
- **Most of the gain comes from SFT on filtered samples, not from the final RL** (+0.7 points). Rejection-sampling fine-tuning without any RL (cold start + its own 659 correct samples) already reaches 55.7%, close to model A. Caveat: SFT v2 trained 296 steps against the cold start's 160; Phase 05 showed that 3,000 steps of ground-truth CoT SFT reach 100% on this task, so here RL-generated data is a way to obtain correct trajectories, not data better than the ground truth.
- **None of it generalises to 4 digits (0% everywhere)**, as in Phase 05: the format and the three steps are learned, not the algorithm.
- **Cost is dominated by the rollout** (58% of the time), and storing only response log-probs (chunked) keeps the logits at 9% of the full tensor here.

## Next: [Part 7 / Phase 04 — Qwen Hybrid Attention](part7_phase04_qwen_hybrid_attention.md)

Phase 04: Track B begins with Qwen's hybrid attention and the Gated DeltaNet it is built on: why Qwen does not use only full attention, linear vs softmax attention, the derivation of the delta rule, the update of the state matrix $S_t$, GDN's Q / K / V / gate shapes, why prefill can run in parallel while decode updates a recurrent state, and a minimal Gated DeltaNet in PyTorch.
