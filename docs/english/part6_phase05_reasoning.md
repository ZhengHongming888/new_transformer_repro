**English** | [中文](../chinese/part6_phase05_reasoning.md)

# Part 6 / Phase 05 — Reasoning / Thinking Model Training

> Experiment: [`part6_exp05_reasoning.py`](../../experiments/part6_phase5_reasoning/part6_exp05_reasoning.py), output: [`part6_exp05_reasoning.log`](../../result_logs/part6_exp05_reasoning.log).
> This is the lesson's **Part 6 Phase 6**. It starts from the Part 3 SFT model and uses `sft_runner.train_sft` (cold-start SFT), `sample_group` / `compute_group_advantages` of [Phase 03 (GRPO)](part6_phase03_grpo.md) and `compute_cispo_loss` of [Phase 04 (CISPO)](part6_phase04_cispo.md). The task is verifiable on purpose: 3-digit addition (`计算：457+386=？`), so outcome and process rewards can be computed exactly.

DPO, PPO, GRPO and CISPO mainly answer **how to make a model prefer better answers**. A reasoning model also has to learn **how to decompose a problem, explore solutions, find mistakes, re-check, and reach the right answer**: a different training goal from an ordinary chat model. As before: model architecture → training algorithm → tensor shapes → GPU / XPU execution.

## 1. Chat model vs reasoning model

For `What is 17 × 23?` a chat model may answer `17 × 23 = 391.` directly; a reasoning model may write

```text
Let me calculate this step by step.
17 × 23 = 17 × (20 + 3) = 340 + 51 = 391.
Let me verify: 17 × 20 = 340, 17 × 3 = 51, 340 + 51 = 391.
Therefore, the answer is 391.
```

Same final answer, different generation process. A chat model learns $P(y \mid x)$; a reasoning model also learns to produce intermediate reasoning, $P(y \mid x) = P(z, a \mid x)$ with $x$ the prompt, $z$ the intermediate reasoning / thinking tokens and $a$ the final answer:

$$P(z, a \mid x) = P(z \mid x)\,P(a \mid x, z)$$

The model learns not only the answer but the intermediate process that helps it get there. $z$ and $a$ are a conceptual split, not two decoders or two networks; in practice it is the same autoregressive Transformer.

## 2. Architecture

```text
input prompt ("What is 17 × 23?")
→ Transformer backbone (self-attention + FFN / MoE, KV cache + autoregressive decoding)
→ thinking tokens z (decompose → calculate → verify → reflect) → final answer a (391)
```

**A reasoning model usually needs no new Transformer architecture**: Transformer / GQA / RoPE, dense FFN or MoE, the KV cache, autoregressive decoding and MTP / speculative decoding (if supported) all stay. What changes is the training objective, the training data and the policy optimisation, so GRPO and CISPO apply directly.

## 3. Three stages of reasoning training

1. **Cold-start SFT**: teach the model how to lay out its reasoning.
2. **Outcome-based RL**: optimise the policy by whether the final answer is right.
3. **Process-based RL**: also evaluate the intermediate steps.

```text
cold-start SFT:     prompt + thinking tokens + final answer → supervised fine-tuning
outcome-based RL:   generate several responses → verify the final answer → GRPO / PPO / CISPO
process-based RL:   step-level evaluation → process reward → policy optimisation
```

A common design, not a strict order every reasoning model follows; some systems mix SFT, outcome rewards, process rewards and other objectives.

**Cold-start SFT.** Data such as `{"prompt": "What is 17 × 23?", "reasoning": "17 × 23 = 17 × (20 + 3) = 340 + 51 = 391.", "answer": "391"}` is put into the chat template (the user turn, then the reasoning and `The final answer is 391.` as the assistant turn) and trained as ordinary causal language modelling,

$$L_{SFT} = -\sum_{t=1}^T m_t\log P_\theta(y_t \mid x, y_{<t})$$

with the label mask $m_t$: as in Part 3, prompt tokens take part in the forward pass but usually not in the loss; reasoning and answer tokens are in both. The model learns $P_\theta(z, a \mid x)$. Cold-start SFT matters because a plain base model sent straight into RL may not yet master basic reasoning expression; high-quality demonstrations put the policy in a reasonable starting state. Its limit: it imitates the reasoning patterns in the data, which is not the same as learning to judge whether one's own reasoning is right. That needs RL.

## 4. Outcome-based RL

**An outcome reward only checks whether the final answer is right, not the intermediate reasoning.** For one prompt the policy generates four responses (`17 × 23 = 391.`; `17 × 23 = 381.`; `17 × 20 + 17 × 3 = 340 + 51 = 391.`; `17 × 20 + 17 × 3 = 340 + 31 = 371.`) and a maths verifier gives

$$R(x, y) = \begin{cases}1 & \text{final answer correct}\\ 0 & \text{otherwise}\end{cases}$$

Response 1 shows no reasoning but is right, so it still gets 1: the outcome reward does not require a nice process, only the result.

**Group-relative advantage** (Phase 03): $R = [1, 0, 1, 0]$, $\mu_G = 0.5$, $\sigma_G = 0.5$, $A_i = (R_i - \mu_G)/(\sigma_G + \epsilon) = [1, -1, 1, -1]$: responses 1 and 3 get a positive advantage (their generation becomes more likely), 2 and 4 a negative one. **GRPO does not tell the model which reasoning step was wrong; the whole response's reward becomes the training signal of every token that generated it**: the credit-assignment problem of outcome-based RL.

**A limit of outcome rewards.** `17 × 23 = 391.` and `17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391.` both get reward 1, so the outcome reward cannot tell which reasoning is clearer, more reliable, better at catching errors or more likely to generalise to harder problems. Outcome RL still works, through many problems of varying difficulty and many samples, but it gives no direct supervision of the intermediate steps. That leads to process rewards.

## 5. The process reward model (PRM)

| Model | Evaluates | Typical output |
|---|---|---|
| outcome reward model / verifier | the result of the whole response | one sequence-level reward |
| process reward model | each reasoning step | step-level rewards |

For `17 × 23 = 17 × (20 + 3)` → `17 × 20 = 340` → `17 × 3 = 51` → `340 + 51 = 391` a PRM scores every step, so the model learns not only whether the answer is right but gets feedback per step. With a response split into $K$ steps, $y = (s_1, \ldots, s_K)$, the PRM predicts each step's quality $r_\phi(x, s_1, \ldots, s_k)$ (it may look at the prompt and the earlier steps, not only the current one), and a simple cumulative reward is

$$R_{\text{process}} = \sum_{k=1}^K r_\phi(x, s_{\le k})$$

Real systems use different aggregation, normalisation, step weighting or terminal rewards.

**Training a PRM** with a step-level dataset, e.g. steps `17 × 23 = 17 × (20 + 3)` (label 1, correct / useful) and `17 × 3 = 31` (label 0, wrong), and a binary cross entropy

$$L_{PRM} = -\left[z\log p + (1 - z)\log(1 - p)\right]$$

with $z$ the step label and $p$ the predicted probability that the step is correct; pairwise preference or ranking losses are alternatives.

**Step segmentation.** The model generates a token sequence $y = [y_1, \ldots, y_T]$, but the PRM needs to know which tokens form one step. Newlines, step markers or a structured format can split them (`First, calculate 17 × 20 = 340.` / `Next, …` / `Finally, …`), but a logical step can span several sentences and one sentence can contain several reasoning actions; PRM quality depends on the step boundaries and on consistent labelling, not only on the labels.

## 6. Tensor shapes: outcome vs process reward

With `B = 8, G = 4, T_prompt = 128, T_response = 384, V = 6400, K = 6` steps per response, $N = B \times G = 32$:

| Outcome reward | Shape | Process reward | Shape |
|---|---|---|---|
| prompt IDs | `[8, 128]` | step representations | `[32, 6, H]` |
| response IDs | `[32, 384]` | PRM logits | `[32, 6, 1]` |
| policy logits | `[32, 512, 6400]` | step rewards | `[32, 6]` |
| response rewards | `[32]` | step masks | `[32, 6]` |
| group rewards / advantages | `[8, 4]` | aggregated rewards | `[32]` |
| flattened advantages | `[32]` | | |

With $H = 256$: `step_hidden [32, 6, 256]`, `prm_logits [32, 6, 1]`, `step_rewards [32, 6]`. The PRM does not necessarily take `[32, 6, 256]`: it may be a separate Transformer scoring each step, a reward head on the policy backbone's hidden states, or a separate model fed the prompt and part of the reasoning context. The difference: outcome RL goes from `[32, 384]` tokens to a `[32]` sequence reward; process RL goes from `[32, 384]` to `[32, 6]` step rewards and then, through a mapping, to a `[32, 384]` token-level reward / advantage. The simplest mapping gives step 1's reward to its tokens (e.g. tokens 0–39), step 2's to tokens 40–79, and so on; more elaborate methods use token-level credit assignment, GAE or other reward propagation.

## 7. Combining a PRM with GRPO / CISPO

GRPO used $A_i = (R_i - \mu_G)/(\sigma_G + \epsilon)$ with one reward per response. With step rewards $R_i = [r_{i,1}, \ldots, r_{i,K}]$ one can aggregate, $R_i = \sum_k w_kr_{i,k}$, and then apply GRPO: a simple process-reward + GRPO combination. To keep the per-step differences, build a step-level advantage

$$A_{i,k} = \frac{r_{i,k} - \mu_k}{\sigma_k + \epsilon}$$

with $\mu_k, \sigma_k$ over the group's step-$k$ rewards (real systems must handle different numbers of steps, inconsistent step boundaries and masks), and map it to tokens, $A_{i,t} = A_{i,k(t)}$ with $k(t)$ the step token $t$ belongs to, giving $A \in \mathbb{R}^{N\times T}$ instead of $\mathbb{R}^N$. This goes straight into a token-level objective, e.g. CISPO:

$$J = \mathbb{E}\left[\operatorname{sg}(\hat r_{i,t})\,A_{i,t}\,\log\pi_\theta(y_{i,t} \mid s_{i,t})\right]$$

**The PRM produces finer-grained rewards; GRPO / CISPO use them to update the policy.** A PRM's step score is not automatically a correct advantage; it usually still needs reward shaping, a baseline, normalisation or other credit assignment.

## 8. PyTorch: a simplified reasoning-RL pipeline

One prompt, four responses, six steps each, scored by a PRM, then GRPO:

```python
step_rewards = torch.tensor([[0.9, 0.8, 0.9, 0.8, 0.9, 1.0],
                             [0.9, 0.1, 0.2, 0.1, 0.2, 0.0],
                             [0.8, 0.9, 0.8, 0.9, 0.9, 1.0],
                             [0.9, 0.2, 0.1, 0.2, 0.1, 0.0]])
sequence_rewards = step_rewards.mean(dim=1)                       # 1. aggregate steps -> [4]
group_mean = sequence_rewards.mean()                              # 2. group-relative normalisation
group_std = sequence_rewards.std(unbiased=False)
advantages = (sequence_rewards - group_mean) / (group_std + 1e-6)
token_advantages = advantages.unsqueeze(1).expand(-1, 384)        # 3. expand to tokens -> [4, 384]
```

```text
PRM → step rewards [4, 6] → sequence rewards [4] → group advantage [4] → token advantage [4, 384] → GRPO / CISPO loss → policy backward
```

Averaging the step rewards into one sequence reward still gives one advantage per response; this is not yet step-level credit assignment, which needs different advantages along `[4, 384]` from the token-to-step mapping.

## 9. GPU / Intel XPU: why reasoning training is so expensive

Reasoning RL needs a lot of rollout sampling. With `B = 8, G = 8, T_prompt = 512, T_response = 4096`: $N = 64$ responses and up to $64 \times 4096 = 262{,}144$ response tokens per rollout. **Prefill** runs the prompts, $X \in \mathbb{R}^{64\times512\times d_{\text{model}}}$, and builds the KV cache; with GQA, $H_q = 16$, $H_{kv} = 2$, $D = 128$: $Q: [64, 16, 512, 128]$, $K, V: [64, 2, 512, 128]$. **Decode** then generates 4,096 tokens, each step computing the new token's Q / K / V, reading the KV cache, running attention and FFN / MoE, and producing the next token: long CoT makes training expensive because responses are longer and every prompt is sampled several times.

| Hardware | Work in reasoning RL |
|---|---|
| DPAS | Transformer attention, FFN / MoE GEMMs |
| GRF | Q / K / V tiles, accumulators, intermediates |
| SLM | workgroup data sharing, reductions |
| Subgroup | cooperative attention, softmax, reductions |
| Global memory | model weights, KV cache, rollout buffers, reward tensors |

**Rollout generation and policy training have different bottlenecks.** Rollout / decode reads the KV cache continually, can be bandwidth-bound, needs continuous batching and KV-cache management, and the cache grows with the generated length. Training needs forward + backward, stores or recomputes activations, computes log-probs, ratios and advantages, and handles larger batches and gradients. Real systems therefore often put rollout and training on different GPUs / XPUs, a design similar in spirit to prefill / decode disaggregation, but separating RL rollout from training rather than prefill from decode.

## 10. Four challenges

1. **Reward hacking.** A verifier that only checks whether `391` appears can be satisfied by `The answer is 391.` even with completely wrong reasoning. Remedies: stricter verifiers, checking the answer format and mathematical equivalence, unit tests for code, process rewards, and monitoring whether reward and real task accuracy agree.
2. **The cost of long CoT.** From 512 to 4,096 response tokens the KV cache grows with them; per layer $M_{KV} = 2BTH_{kv}DS$ (2 for K and V, $B$ batch, $T$ length, $H_{kv}$ KV heads, $D$ head dim, $S$ bytes per element). With `B = 64, T = 4096, Hkv = 2, D = 128, S = 2`: $2 \times 64 \times 4096 \times 2 \times 128 \times 2 = 256$ MiB per layer, × 32 layers = 8 GiB (without block metadata or allocator fragmentation). Long CoT increases KV-cache memory and decode work, not just token count.
3. **A process reward can mislead.** A model may learn neat-looking steps (`Step 1: Let's analyze the problem. Step 2: Let's verify the calculation. Step 3: The answer is correct.`) that contain no real reasoning; a PRM that rewards the form gets optimised instead of the reasoning quality. Independent outcome verifiers, PRM calibration and real task evaluation are needed.
4. **Reasoning tokens are not reasoning.** Long thinking text does not prove effective reasoning; what matters is accuracy, generalisation to unseen problems, self-correction, robustness to small changes, and efficiency (the right answer with fewer tokens), so a longer CoT is not automatically better. Training with reasoning tokens also does not mean a product must show the full internal reasoning to users; training supervision, internal computation and what is displayed are separate design questions.

## 11. Integration: DPO, PPO, GRPO, CISPO and reasoning training

| Algorithm | Core mechanism | Role in reasoning training |
|---|---|---|
| DPO | chosen vs rejected | learn preferred answers and reasoning style |
| PPO | policy + value + advantage | optimise the policy from a reward |
| GRPO | group-relative advantage | compare several reasoning results for one problem |
| CISPO | clipped, detached IS weight | bound the IS weight while keeping the log-prob gradient |
| PRM | step-level evaluation | feedback on intermediate steps |
| verifier | outcome evaluation | check that the final result is right |

```text
pretrained model → reasoning SFT (cold-start data) → reasoning rollouts (several responses per prompt)
→ outcome verifier (final answer) + process reward (intermediate steps) → reward / advantage construction
→ GRPO / CISPO / PPO → improved reasoning policy
```

A conceptual combination; not every model uses a verifier, a PRM, GRPO and CISPO together.

## 12. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | The core training difference between a reasoning model and a chat model? | it learns intermediate reasoning / thinking tokens and optimises the reasoning behaviour with matching objectives |
| 2 | Outcome vs process reward? | outcome rewards judge the final result, process rewards the intermediate steps |
| 3 | Why can GRPO with an outcome reward not point at the wrong step? | the outcome reward judges only the final result, and the sequence-level advantage is shared by many tokens |
| 4 | 384 tokens and 6 steps per response, 32 responses: the PRM's step-reward shape? | `[32, 6]` |
| 5 | Why does long CoT raise the inference cost on an Intel XPU? | longer responses mean more decode steps and a KV cache that grows with the sequence length |

## 13. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Task: 3-digit addition `计算：a+b=？`, 40,000 training problems, 300 held-out 3-digit and 200 held-out 4-digit problems (none overlapping). Two reply formats: **direct** `答案：843` (5 tokens) and **CoT** `7+6+0=13，写3进1；5+8+1=14，写4进1；4+3+1=8，写8进0；答案：843` (44 tokens: one step per digit, separated by `；`, then the answer). Cold-start SFT from the Part 3 SFT model with `sft_runner.train_sft` (lr 3e-4, batch 16, 3,000 steps for the full models). RL starts from a CoT model with only 160 SFT steps (41% correct) and runs 300 iterations × 4 problems × G 8 samples (≤ 80 tokens), 2 epochs, lr 1e-5, ε 0.2, no KL; samples at temperature 0.7 with log-probs at the same temperature unless stated. Accuracy is greedy.

| Model | 3-digit accuracy | 4-digit accuracy | Correct digit steps | Tokens / reply | Time |
|---|---:|---:|---:|---:|---:|
| cold-start SFT, direct, 3,000 steps | 80.3% | 0.0% | — | 5 | 2.2 min |
| cold-start SFT, **CoT**, 3,000 steps | **100.0%** | 0.0% | 100.0% | 44 | 3.7 min |
| cold-start CoT, 160 steps (RL start) | 41.0% | 0.0% | 79.4% | 44 | |
| + GRPO, outcome reward, sampled at T 1.0 | 33.7% | 0.0% | 69.4% | 44 | 4.3 min |
| + GRPO, outcome reward | 37.3% | 0.0% | 74.0% | 44 | 4.2 min |
| + GRPO, **outcome + step-level process advantage** | **53.0%** | 0.0% | 78.8% | 44 | 4.3 min |
| + CISPO, outcome reward | 23.0% | 0.0% | 60.8% | 44 | 4.3 min |

![part6 exp05 reasoning](../figures/part6_exp05_reasoning.png)

| Section | Measured |
|---|---|
| §1 | for the CoT model, log P(z, a \| x) = −0.004 splits into log P(z \| x) = −0.004 over the 45 labelled tokens before `答案` (the template's empty `<think>` block plus the digit steps) and log P(a \| x, z) = −0.001 over the 6 answer tokens; the sum matches the full sequence exactly. The MiniMind tokenizer splits numbers irregularly (`457+386` → `45`, `7`, `+`, `3`, `8`, `6`) |
| §3 | same data, same steps: CoT 100.0% vs direct 80.3% on held-out 3-digit sums; CoT costs 9× the tokens (43 vs 5) and 7× the time per reply (63 vs 9 ms). **Neither generalises to 4 digits (0%)**: the model learned the three-step format, not the algorithm |
| §4 | the lesson's group `[1, 0, 1, 0]` → `[1, −1, 1, −1]`; a reply with a wrong middle step (`5+8+1=15，写5进1`) but the right final answer gets outcome reward 1.0 and step rewards `[1, 0, 1, 1]` |
| §5 | the rule-based step checker segments by `；` (3 digit steps + the answer); a learned PRM (the SFT backbone + a head on each step's last token, BCE, 300 steps × 16 replies with one corrupted step in half of them) scores held-out steps with **84.3%** accuracy, step representations `[200, 3, 256]` → logits `[200, 3]` |
| §6 | real rollouts of 8 problems × G 4: responses `[32, 45]`, logits `[32, 73, 6400]`; outcome rewards `[32]` → `[8, 4]` → `[32]`; process: step rewards and masks `[32, 4]`, aggregated `[32]`, token-level advantage `[32, 45]` |
| §8 | the lesson's pipeline: sequence rewards `[0.8833, 0.25, 0.8833, 0.25]` → group advantages `[1, −1, 1, −1]` → token advantages `(4, 384)`, identical on every token |
| RL start | the 160-step CoT model is 41.0% correct greedily but only **3.0%** of its samples at T 1.0 and 12.5% at T 0.7 are correct (33.0% at T 0.3): many digits are uncertain, and errors compound over ~12 digit tokens |
| §10 | 1: `答案：842，843，844` passes a lenient verifier (answer appears anywhere) and fails the strict one (the last `答案：` equals the sum). 2: the lesson's KV-cache example, 2 × 64 × 4096 × 2 × 128 × 2 bytes = 256 MiB per layer, 8 GiB for 32 layers. 3: a format-only PRM gives `7+6+0=12，写2进1；…；答案：912` full marks `[1, 1, 1]`, the exact checker `[0, 0, 0]`. 4: right answers with a wrong step: ≤ 0.3% in every model, because this format leaves no room for a shortcut |

Findings:
- **Thinking tokens help this model.** With the same 3,000 SFT steps, writing the digit steps first raises held-out accuracy from 80.3% to 100.0%, at 9× the tokens; the answer becomes almost deterministic given the steps (log P(a | x, z) = −0.001).
- **But they teach a format, not an algorithm.** Both models score 0% on 4-digit sums: a 5 M model trained on one length does not extrapolate, with or without CoT.
- **Process rewards give the clearest RL gain.** From the same weak start (41%), GRPO with a step-level process advantage (each step's group-normalised score plus the outcome advantage) reaches 53.0%; with the outcome reward alone it first falls (18% after 100 iterations) and only recovers to 37.3% within 300 iterations. With one reward per reply, a wrong digit and the correct digits around it share the same negative advantage; the step reward hits the wrong digit only.
- **Sampling temperature matters for outcome RL.** At T 1.0 only 3% of the rollouts are correct, most groups carry no signal, and the model ends lower (33.7%). The first version of this run used T 1.0 with lr 2e-5: outcome-only GRPO collapsed to 0.3% and CISPO to 0.0%, the process run reached only 32.3%; with lr 1e-5 and T 0.7 (the rerun reported here) training is stable.
- **CISPO is the least stable here** (23.0%), in line with Phase 04: without the zero-gradient brake of the clipped surrogate it keeps pushing rare tokens.
- **The four challenges are concrete**: a lenient verifier is hacked by listing candidates, a format-only PRM rewards well-formed wrong steps, and long CoT multiplies decode cost (9× tokens here, 8 GiB of KV cache in the lesson's example).

## Next: [Part 6 / Phase 06 — Integrate & Benchmark](part6_phase06_integrate_benchmark.md)

The lesson's last Part 6 phase: put MiniGPT + SFT + LoRA, preference data + DPO, a reward model / verifier and the GRPO / CISPO loop together, evaluate reasoning rollouts, and benchmark accuracy, reward, response length, TTFT, TPOT and tokens / s, with the Intel XPU view of rollout, KV cache, policy forward / backward and memory.
