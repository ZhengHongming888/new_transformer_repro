**English** | [中文](../chinese/part6_phase03_grpo.md)

# Part 6 / Phase 03 — GRPO: Group Relative Policy Optimization

> Experiment: [`part6_exp03_grpo.py`](../../experiments/part6_phase3_grpo/part6_exp03_grpo.py), output: [`part6_exp03_grpo.log`](../../result_logs/part6_exp03_grpo.log).
> Shared code: [`minigpt/grpo.py`](../../minigpt/grpo.py) (the lesson's `compute_group_advantages` and `compute_grpo_loss`, the `r − log r − 1` KL estimator, and `sample_group`, which draws a prompt's G responses as one batch sharing a single prefill). This is the lesson's **Part 6 Phase 4**. Policy and reference start from the Part 3 SFT model; the reward models RM-A / RM-B and the prompt split are those of [Phase 02 (PPO)](part6_phase02_ppo.md).

GRPO is an important basis for understanding how reasoning models such as DeepSeek-R1 are trained. Its key design change: **PPO estimates each state's future reward with a value model (critic); GRPO samples several responses to the same prompt and estimates the advantage from their relative rewards within the group.** That removes the separate critic at the price of generating several responses per prompt. We derive GRPO's advantage and loss from PPO's problems, then follow them into tensor shapes, PyTorch and Intel XPU execution.

## 1. Why GRPO?

PPO usually needs a policy (generates), a reference (KL baseline), a reward model (scores) and a value model (estimates each state's future return, $A_t = Q(s_t, a_t) - V(s_t)$). The critic brings engineering problems: extra parameters and memory; a value head or critic backbone to train; value estimates that can be inaccurate; an extra value loss, GAE and training flow. GRPO's idea: if we can generate several responses to the same prompt, why not compare their rewards directly?

```text
Prompt: What is 17 × 23?
Response 1: 391   Reward = 1.0
Response 2: 381   Reward = 0.0
Response 3: 391   Reward = 1.0
Response 4: 392   Reward = 0.0
```

Responses 1 and 3 are better, 2 and 4 worse, without training a critic to predict each response's value. The DeepSeekMath paper introduced GRPO as a critic-free variant of PPO.

## 2. Architecture

```text
one prompt ("What is 17 × 23?") → policy model → group sampling: G responses
→ group reward normalisation A_i = (r_i − μ_G) / σ_G → GRPO policy optimisation (policy loss + optional KL penalty)
```

GRPO needs no separate value model for the group advantage, but that does not mean no other models: training may still use a reference model, a reward model, a rule-based verifier or an external evaluation model. For maths, a program can check the answer instead of a trained reward model.

## 3. The group-relative advantage

For a prompt $q$ the policy generates $G$ responses $o_1, \ldots, o_G$, the reward model or verifier gives $r_1, \ldots, r_G$, and

$$\boxed{\mu_G = \frac{1}{G}\sum_{i=1}^G r_i},\qquad \boxed{\sigma_G = \sqrt{\frac{1}{G}\sum_{i=1}^G (r_i - \mu_G)^2}},\qquad \boxed{A_i = \frac{r_i - \mu_G}{\sigma_G + \epsilon}}$$

with $\epsilon$ for numerical stability. For $r = [1, 0, 1, 0]$: $\mu_G = 0.5$, $\sigma_G = 0.5$, $A = [1, -1, 1, -1]$.

| Response | Reward | Advantage |
|---|---:|---:|
| 1 | 1.0 | +1 |
| 2 | 0.0 | −1 |
| 3 | 1.0 | +1 |
| 4 | 0.0 | −1 |

Dividing by the standard deviation makes advantages comparable across prompts whose reward distributions differ (prompt A $[0.9, 1.0, 0.95, 0.85]$ vs prompt B $[0, 0, 1, 1]$). It also has a consequence: if a group's rewards are all equal ($[1, 1, 1, 1]$), $\sigma_G = 0$ and every advantage is 0. The group gives no relative signal to tell good from bad responses; that is not a bug but an inherent limit of group-relative learning.

## 4. Sequence-level reward, token-level advantage

The reward model scores a whole response, $r_i \in \mathbb{R}$, but the Transformer generates token by token and the policy gradient needs each token's action. Response 1 has tokens $o_1 = [y_1, \ldots, y_T]$ with probabilities $\pi_\theta(y_t \mid q, y_{<t})$. A common form of GRPO computes $A_i$ per response and broadcasts it to every valid token:

$$\boxed{A_{i,t} = A_i}$$

The signal is therefore coarse: it says whether the whole response was good, not which reasoning step was right. In a long chain where early steps are correct and the final answer wrong, every token can get a negative advantage. This is why later reasoning-RL work turns to token-level rewards, process supervision and finer credit assignment. Not every GRPO variant computes the advantage the same way; some use token-level rewards, other masks or normalisations.

## 5. The GRPO objective

GRPO keeps PPO's importance-sampling ratio, because responses come from $\pi_{\theta_{old}}$ while $\pi_\theta$ is trained:

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})}$$

A classic clipped objective:

$$\boxed{J_{GRPO}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\left(\rho_{i,t}(\theta)A_i,\ \operatorname{clip}(\rho_{i,t}(\theta), 1-\epsilon, 1+\epsilon)A_i\right)\right]}$$

with $G$ responses per prompt, $o_i$ the $i$-th response, $|o_i|$ its token count, $\rho_{i,t}$ the token ratio, $A_i$ its group advantage and $\epsilon$ the clipping threshold; it is maximised, and PyTorch minimises its negative.

| PPO | GRPO |
|---|---|
| a critic estimates $V(s_t)$ | group rewards give the advantage |
| usually GAE | usually group normalisation |
| needs a value loss | classic GRPO has no value loss |
| usually actor + critic | no separate critic |

GRPO keeps PPO's optimisation machinery (importance sampling, the probability ratio, clipping, KL regularisation); what it changes is **advantage estimation**.

## 6. KL regularisation: does GRPO still need a reference?

Two different things: GRPO needs no separate critic, but that does not mean no reference model; it usually still constrains policy drift with one. A common sampled estimator, with

$$r_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})},\qquad \boxed{D_{KL}^{\text{approx}} = r_{i,t} - \log r_{i,t} - 1}$$

Why: $D_{KL}(P \| Q) = \mathbb{E}_{x\sim P}[\log\frac{P(x)}{Q(x)}]$, and with $r = Q(x)/P(x)$, $-\log r = \log\frac{P(x)}{Q(x)}$; but the single-sample estimate $-\log r$ can be negative, whereas $r - \log r - 1 \ge 0$, equals 0 at $r = 1$, and has the right expectation under a suitable sampling distribution. It enters the objective as

$$\boxed{J_{\text{total}} = J_{GRPO} - \beta D_{KL}^{\text{approx}}}$$

Papers and codebases differ in the KL definition, direction and sampling distribution; a variable called `kl` does not mean every implementation computes the same thing.

## 7. Tensor shapes

With `B = 8` prompts, `G = 4` responses each, `T_prompt = 128, T_response = 384, V = 6400, d_model = 256, n_layers = 4`: $N = B \times G = 32$ responses.

| Step | Shape |
|---|---|
| prompt_ids | `[8, 128]` |
| group sampling, response_ids | `[8, 4, 384]`, flattened `[32, 384]` |
| input_ids (prompt + response) | `[32, 512]` |
| policy logits | `[32, 512, 6400]` |
| old_logps of the generated tokens | `[32, 384]` |
| rewards (reward model or verifier) | `[8, 4]` |
| group mean / std (along the group dimension) | `[8, 1]` |
| advantages | `[8, 4]` → flattened `[32]` → broadcast `[32, 384]` |
| new_logps, ratio | `[32, 384]` |
| masked GRPO loss | scalar |

With `G = 8` the number of generated responses is 8× that of one response per prompt: GRPO needs no critic but gets its signal from group sampling, which increases rollout compute. **Dropping the critic does not make RL training cheaper overall.**

## 8. PyTorch: the group advantage

```python
def compute_group_advantages(rewards, eps=1e-4):
    """rewards: [B, G] -> advantages: [B, G]"""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    advantages = (rewards - mean) / (std + eps)
    return advantages


rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0, 1.0]])
print(compute_group_advantages(rewards))     # tensor([[ 1., -1.,  1., -1.], [-1., -1.,  1.,  1.]])
```

`dim=1` because rewards are `[B, G]`: each prompt's group gets its own mean and std, without mixing prompts; A's responses are only compared with A's, B's with B's.

## 9. PyTorch: the GRPO loss

```python
def compute_grpo_loss(new_logps, old_logps, advantages, action_mask, clip_eps=0.2):
    """new_logps, old_logps: [B*G, T]; advantages: [B*G]; action_mask: [B*G, T]"""
    ratio = torch.exp(new_logps - old_logps)                        # [B*G, T]
    advantages = advantages.unsqueeze(-1)                           # [B*G, 1]
    loss1 = ratio * advantages                                      # broadcast to [B*G, T]
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    loss2 = clipped_ratio * advantages
    loss = -torch.minimum(loss1, loss2)                             # PPO-style clipped objective
    loss = loss * action_mask                                       # mask invalid tokens
    per_response_loss = loss.sum(dim=-1) / action_mask.sum(dim=-1).clamp_min(1)   # per-response token average
    return per_response_loss.mean()                                 # average over responses
```

1. **Broadcasting the advantage**: `[32]` → `[32, 1]`, then `[32, 1] × [32, 384]` → `[32, 384]`.
2. **The action mask**: responses differ in length (`391 EOS PAD PAD`, `381 EOS PAD PAD`); padding must not enter the policy loss.
3. **The reduction**: first the mean over each response's valid tokens, then over responses. This is a teaching implementation; papers and frameworks also use other token normalisations (a mean over all valid tokens, weighting by group or sequence length), and the reductions are not mathematically equivalent.

## 10. The complete training pipeline

```python
for prompt_batch in dataloader:
    with torch.no_grad():                                           # 1. group sampling
        response_ids = policy.generate(prompt_batch, num_return_sequences=G)
        response_ids = response_ids.view(-1, response_ids.size(-1))  # [B, G, T] -> [B*G, T]
        old_logps = get_action_logps(old_policy, prompt_batch, response_ids)
        ref_logps = get_action_logps(reference_model, prompt_batch, response_ids)
        rewards = reward_function(prompt_batch, response_ids)        # [B*G]
    rewards = rewards.view(B, G)                                    # 2. group advantage
    advantages = compute_group_advantages(rewards).reshape(-1)
    for _ in range(grpo_epochs):                                    # 3. GRPO update
        new_logps = get_action_logps(policy, prompt_batch, response_ids)
        loss = compute_grpo_loss(new_logps, old_logps, advantages, action_mask)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
```

A teaching pipeline showing the data flow, not a production implementation: real code must expand the prompts, align response tokens, handle EOS and padding, compute the reference KL, manage the rollout policy snapshot, and set importance sampling and loss reduction for the specific algorithm version. In particular, after `num_return_sequences=G` the `prompt_batch` must be repeated in response order so that it lines up with the flattened responses.

## 11. GPU / Intel XPU: GRPO's bottlenecks

GRPO's biggest difference from SFT is **group sampling**. With `B = 8, G = 8, T_response = 2048`: $8 \times 8 = 64$ responses, up to $64 \times 2048 = 131{,}072$ generated tokens per step before counting prompts, so rollout can dominate the training cost. Per prompt: prefill (process the prompt), decode (generate the response), the KV cache (history K / V) and sampling. A larger group means an effective batch $B \times G$ (e.g. 64), which drives decode batch size, KV-cache memory, attention-kernel concurrency, sampling throughput and scheduler batch management: the same issues as vLLM's continuous batching.

| Component | Main execution path |
|---|---|
| policy forward | DPAS GEMM + attention |
| reference forward | DPAS GEMM + attention |
| reward model | Transformer forward |
| group mean / std | reduction |
| advantage broadcast | memory / element-wise |
| probability ratio | exp / element-wise |
| clipping | min / max |
| loss reduction | subgroup / workgroup reduction |

On Intel Xe: DPAS for the Transformer GEMMs; GRF determines GEMM tiles and register pressure; SLM can help workgroup reductions or data sharing; subgroups suit local reductions within a group or along tokens; global memory holds rollout tokens, log-probs, rewards, advantages and the KV cache. The group mean / std run along the group dimension, not tokens: with `B = 8, G = 8, T = 2048`, rewards are `[8, 8]` and each prompt needs a reduction over 8 numbers, negligible next to a Transformer forward. The real pressure comes from group sampling, policy and reference forwards, the KV cache and weight reads. So optimise the whole rollout-to-training pipeline (policy rollout, KV-cache management, reward evaluation, reference log-probs, advantage, policy training), not just a GRPO-loss kernel: e.g. a rule-based verifier for maths answers saves a whole Transformer forward, while quality judgements may still need a reward model. GRPO performance work spans the inference engine and the training engine.

## 12. GRPO's limitations

1. **Group-sampling cost**: 16 responses per prompt raise rollout compute a lot; a larger group gives a richer comparison but costs more decode on the GPU / XPU.
2. **All-equal rewards**: if every response to a prompt is right (or wrong), $r_1 = \cdots = r_G$, the group advantage is essentially 0 and the group gives no relative signal.
3. **Reward hacking**: a flawed verifier or reward model can teach the policy tricks instead of better reasoning.
4. **Credit assignment**: one reward per response does not say which reasoning step went wrong; a serious limit for long chain-of-thought.

## 13. DPO vs PPO vs GRPO

| Dimension | DPO | PPO | GRPO |
|---|---|---|---|
| input data | preference pairs | prompts | prompts |
| online group sampling | no | usually no group | yes |
| reward model | no separate RM | classic RLHF usually | optional, a verifier works |
| critic | no | classic implementations | no separate critic |
| advantage | none | GAE | group relative |
| importance sampling | no PPO-style ratio | yes | usually |
| clipping | no PPO clipping | yes | in the classic form |
| KL reference | usually | usually | usually possible |

DPO compares two answers and learns the human preference directly; PPO estimates the advantage with a critic; GRPO estimates it from the relative rewards of several answers and drops the separate critic.

## 14. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | The key architectural change of GRPO relative to PPO? | group rewards give the advantage; no separate critic |
| 2 | With rewards `[B, G]`, along which dimension is the group mean taken? | `dim=1`: each prompt gets its own mean and std |
| 3 | Why broadcast the group advantage to the token dimension? | the reward is per sequence but the policy loss is per token |
| 4 | What if every reward in a group is the same? | the group std is 0 and there is no relative training signal |
| 5 | No critic: does GRPO also need no reference model? | no: the reference can still be used for KL regularisation |

## 15. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Setup: policy and reference = Part 3 SFT model, no critic; prompts, split and reward models from Phase 02 (Chinese first turns ≤ 128 tokens; RM-A rewards, RM-B judges). Every run: 500 iterations × **8 responses** (the same rollout budget per iteration as Phase 02's PPO), sampled at T 1 with ≤ 64 new tokens via `sample_group`, 2 epochs, lr 1e-5, ε 0.2, the k3 KL in the loss with β 0.04 (DeepSeekMath's value) unless stated, the lesson's per-response reduction. Two rewards: a **rule-based verifier** (1 if the reply ends with `<|im_end|>` within 32 tokens, else 0) and **RM-A**. Held-out: 4 samples for each of 40 prompts.

| Run | Task reward, start → end | Judge RM-B | Length | EOS | All-equal groups, first 50 → last 50 iters | KL / seq | SFT val | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| verifier, G 4 × 2 prompts | 12.5% → 88.1% | 0.238 → 0.109 | 24 | 99% | 45% → 61% | 5.21 | 2.044 | 2.5 min |
| verifier, **G 8** × 1 prompt | 12.5% → **92.5%** | 0.238 → 0.098 | 21 | 99% | 24% → 42% | 5.36 | 2.065 | 2.0 min |
| verifier, **G 2** × 4 prompts | 12.5% → 80.0% | 0.238 → 0.106 | 25 | 98% | 64% → **79%** | 5.03 | 2.034 | 3.4 min |
| verifier, G 4, **no std** (A = r − mean) | 12.5% → 82.5% | 0.238 → 0.103 | 25 | 95% | 41% → 48% | 4.58 | 2.034 | 2.7 min |
| RM-A, G 4 × 2, β 0.04 | 0.185 → 0.349 | 0.238 → 0.412 | 64 | **1%** | 0% → 0% | **20.89** | 2.081 | 4.2 min |
| RM-A, G 4 × 2, β 0 | 0.185 → 0.385 | 0.238 → 0.438 | 64 | 0% | 0% → 0% | **116.72** | 2.918 | 4.2 min |

(Phase 02's PPO with the same RM-A, 8 responses per iteration and β 0.1 in the reward: RM-A 0.149 → 0.220, KL 0.92 per sequence, SFT val 1.981.)

![part6 exp03 grpo](../figures/part6_exp03_grpo.png)

| Section | Measured |
|---|---|
| §1 | no critic: saves 5.44 M trainable parameters, 83 MiB of fp32 training state and 327 MiB of saved activations per 8 × 214 rollout compared with Phase 02's PPO |
| §3 | the lesson's test: `[[1, 0, 1, 0], [0, 0, 1, 1]]` → `[[1, −1, 1, −1], [−1, −1, 1, 1]]`; `[1, 1, 1, 1]` → all 0. Prompt A `[0.9, 1.0, 0.95, 0.85]`: r − mean `[−0.025, 0.075, 0.025, −0.075]`, divided by std `[−0.45, 1.34, 0.45, −1.34]` (as large as prompt B's ±1). Normalising all 8 rewards together instead of `dim=1` gives every answer of the easy prompt A a positive advantage `[0.45, 0.69, 0.57, 0.33]` |
| §4 | advantages `[4]` → `[4, 1]` → broadcast with the mask to `[4, 6]`, zero on padding |
| §5 | `compute_grpo_loss` with a token-mean reduction equals Phase 02's `compute_ppo_policy_loss` with the advantage broadcast (−0.377618 both) |
| §6 | on a 50-way toy distribution (KL 1.0275, 200,000 samples) −log r averages 1.0257 but is negative in 17% of samples; r − log r − 1 averages 1.0200 and is never negative. For a policy close to the reference (KL 0.0057) its std is 0.0049 against 0.106 for −log r: 22× less noisy |
| §7 | real group sampling, B 8 × G 4 at up to 384 tokens: prompt `[8, 122]`, response `[8, 4, 326]` → `[32, 326]`, input `[32, 371]`, logits `[32, 371, 6400]`, old_logps `[32, 326]`, rewards `[8, 4]`, mean / std `[8, 1]`, advantages `[8, 4]` → `[32, 326]`; 3,251 tokens in 3.3 s. **Ordering pitfall**: with a reward that depends only on the prompt every advantage must be 0; with `repeat_interleave` order max |A| = 0.0, with `prompt_batch.repeat(G)` order max |A| = 1.34 |
| §8/9 | gradient weight per token for a 4-token and a 40-token response with the same advantage: the lesson's per-response mean 0.125 vs 0.0125 (**10×** for the short one); a mean over all tokens or a constant normaliser 1× |
| zero signal | the SFT model passes the verifier in 12.5% of samples, so p^G + (1 − p)^G predicts 78% / 59% / 34% all-equal groups for G 2 / 4 / 8; at the end, with each run's own rollout success rate (0.855 / 0.877 / 0.905), the prediction is 75% / 59% / 45% and the measured share is 79% / 61% / 42% |
| §11 | per iteration (G 4 × 2, ≤ 64 tokens): rollout 147 ms (54%), scoring 26 ms (10%), update 98 ms (36%). 8 responses to one prompt: one at a time 733 ms, as a group sharing the prefill 179 ms (**4.1×**). At B 8, G 8, T_response 2,048: 131,072 generated tokens per step and a 136 MiB bf16 KV cache even for this 4-layer model |

Findings:
- **GRPO learns a verifiable reward fast and without a critic.** The verifier success rate goes from 12.5% to 88–93% within 100 iterations; the policy learns to answer in about 20 tokens and stop.
- **Larger groups give more signal per response.** At the same 8 responses per iteration, G 8 reaches 92.5%, G 4 88.1%, G 2 80.0%. With a binary reward the share of groups with no signal closely follows p^G + (1 − p)^G: as the policy improves, more and more groups are all correct (79% for G 2), so the effective batch shrinks.
- **The std normalisation amplifies small reward differences.** It speeds up the verifier task a little (88.1% vs 82.5% without it), but with RM-A it turns tiny within-group score differences into ±1 advantages. GRPO with RM-A at β 0.04 drifted to a KL of 21 per sequence, replies always hit the 64-token limit (EOS 1%) and SFT val rose to 2.081, while Phase 02's PPO with the same reward stayed at KL 0.92: the learned reward model's preference for length is exploited much harder. Without the KL term (β 0) the text degenerates as in Phase 02 (KL 117, SFT val 2.918), and the judge RM-B again rates it higher.
- **A verifier is not a quality judge.** The verifier runs make RM-B's score drop (0.238 → 0.10): the short answers it rewards are not what the preference data likes. What the reward checks is what you get.
- **The KL estimator is non-negative and low-variance near the reference**, which is why GRPO puts it in the loss rather than in the reward.
- **Two implementation pitfalls**: the response order after `num_return_sequences` (mixing prompts in a group gives |A| up to 1.34 where it should be 0), and the per-response mean, which weights the tokens of short answers 10× more.
- **Group sampling is where the cost moves.** Rollout is still the largest part of an iteration; sharing the prompt prefill and decoding the G responses as one batch made it 4.1× faster on CPU, the same effect continuous batching exploits on a GPU / XPU.

## Next: [Part 6 / Phase 04 — CISPO](part6_phase04_cispo.md)

The lesson's next phase: CISPO (MiniMax-M1) clips the importance-sampling weight itself, under stop-gradient, instead of using PPO / GRPO's `min()`; why the clipped surrogate can block the gradient of rare tokens such as reflection tokens in long reasoning, and how the gradients of the two losses differ.
