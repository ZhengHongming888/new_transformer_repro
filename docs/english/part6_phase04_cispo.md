**English** | [中文](../chinese/part6_phase04_cispo.md)

# Part 6 / Phase 04 — CISPO: Clipped Importance Sampling Policy Optimization

> Experiment: [`part6_exp04_cispo.py`](../../experiments/part6_phase4_cispo/part6_exp04_cispo.py), output: [`part6_exp04_cispo.log`](../../result_logs/part6_exp04_cispo.log).
> Shared code: [`minigpt/cispo.py`](../../minigpt/cispo.py) (the lesson's `compute_cispo_loss` and `zero_gradient_tokens`, which marks the tokens whose clipped GRPO surrogate has no gradient). This is the lesson's **Part 6 Phase 5**. Everything else (policy, reference, prompts, verifier, reward models RM-A / RM-B, group sampling) is the setup of [Phase 03 (GRPO)](part6_phase03_grpo.md).

CISPO is a policy-optimisation method proposed in the MiniMax-M1 paper, in the same policy-gradient family as GRPO / PPO. The central question: **GRPO already clips; why CISPO?**

## 1. GRPO's problem

GRPO: prompt → generate G responses → reward / verifier → group-relative advantage → PPO-style clipped policy objective → update. It uses the importance-sampling ratio

$$r_t(\theta) = \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{old}}(y_t \mid s_t)}$$

with $\pi_{\theta_{old}}$ the policy that generated the responses and $\pi_\theta$ the one being trained; $r_t$ says how much the current policy changed this token's probability.

| Token | Old policy | New policy | Ratio |
|---|---:|---:|---:|
| A | 0.20 | 0.22 | 1.1 |
| B | 0.10 | 0.15 | 1.5 |
| C | 0.20 | 0.05 | 0.25 |

A very large or small ratio means the current policy already differs noticeably from the one that produced the data. GRPO clips PPO-style:

$$J_{GRPO} = \min\left(r_t A_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)A_t\right)$$

With $\epsilon = 0.2$, $A_t = 1$, $r_t = 1.5$: $J_{GRPO} = \min(1.5, 1.2) = 1.2$. For this positive-advantage token the clipped branch is selected and the gradient no longer flows through the ratio: tokens whose ratio left the clip range can, under the corresponding conditions, stop receiving any gradient from the surrogate.

**This can be a problem in long chain-of-thought training.** A model may generate

```text
Let me think.
Wait, this assumption may be wrong.
Aha, I should reconsider.
Let me verify the calculation.
The final answer is 391.
```

where tokens such as `Wait`, `Aha` and `reconsider` can be an important part of reflection and self-correction. One motivation of CISPO in MiniMax-M1 is to change how the gradient of such tokens is handled.

## 2. The core idea: clip the weight, not the gradient path

CISPO is not GRPO with a different clip range; it changes the objective. With the ratio

$$r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})}$$

($i$ the response, $t$ the token, $q$ the prompt, $o_{i,<t}$ the tokens before) the ratio is clipped,

$$\hat r_{i,t} = \operatorname{clip}(r_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}),$$

e.g. $\epsilon_{\text{low}} = \epsilon_{\text{high}} = 0.2$ gives $\operatorname{clip}(r, 0.8, 1.2)$, and the key part is $\boxed{\operatorname{sg}(\hat r)}$, the **stop gradient** (detach):

$$\boxed{J_{CISPO} = \mathbb{E}\left[\operatorname{sg}(\hat r_{i,t})\,\hat A_{i,t}\,\log\pi_\theta(o_{i,t} \mid q, o_{i,<t})\right]}$$

1. `clipped_ratio.detach()`: the importance-sampling weight is clipped and gets no gradient.
2. `log πθ`: keeps its gradient and still updates the policy.

**CISPO bounds the importance-sampling weight but does not cut the gradient path of `log πθ` when the weight leaves the clip range.**

## 3. Why the gradients differ

**GRPO**, on the unclipped branch: $J_{GRPO} = r_t A_t$ with $r_t = \pi_\theta / \pi_{\text{old}}$ and the old policy constant, so $\nabla_\theta r_t = r_t\nabla_\theta\log\pi_\theta$ and

$$\nabla_\theta J_{GRPO} = r_t A_t\nabla_\theta\log\pi_\theta$$

When the clipped branch is selected the ratio is replaced by a constant bound and the sample's gradient for this surrogate can become zero.

**CISPO**: $J_{CISPO} = \operatorname{sg}(\hat r_t)A_t\log\pi_\theta$, so

$$\boxed{\nabla_\theta J_{CISPO} = \operatorname{sg}(\hat r_t)\,A_t\,\nabla_\theta\log\pi_\theta}$$

Even when the ratio is outside the clip range, `log πθ` still has a gradient: that is the essential difference.

## 4. A concrete example

$\epsilon = 0.2$, $A = 1$, the current token's $r = 1.5$, so $\hat r = 1.2$:

| | Objective | Gradient |
|---|---|---|
| GRPO | $J = \min(1.5, 1.2) = 1.2$ | 0 for this sample (with respect to the ratio) |
| CISPO | $J = 1.2\log\pi_\theta$ | $\nabla J = 1.2\,\nabla\log\pi_\theta$: still updates the policy |

GRPO does not drop the gradient of every clipped token: whether the clipped branch is selected depends on the sign of the advantage. The example is the case of a positive advantage with the ratio above the upper bound.

## 5. Tensor shapes in MiniGPT

As for GRPO, `B = 8, G = 4, T_prompt = 128, T_response = 384, V = 6400`, $N = B \times G = 32$:

| Tensor | Shape | Meaning |
|---|---|---|
| prompt IDs | `[8, 128]` | original prompts |
| response IDs | `[32, 384]` | generated responses |
| input IDs | `[32, 512]` | prompt + response |
| logits | `[32, 512, 6400]` | policy output |
| new logps | `[32, 384]` | current policy's token log-probs |
| old logps | `[32, 384]` | rollout policy's token log-probs |
| ratio | `[32, 384]` | importance-sampling ratio |
| clipped ratio | `[32, 384]` | the clipped weight |
| advantage | `[32, 384]` | token advantage |
| action mask | `[32, 384]` | valid response tokens |
| loss | scalar | the training loss |

With GRPO's sequence-level advantage $A_i = (r_i - \mu_G)/(\sigma_G + \epsilon)$ the advantage starts as `[32]`, becomes `[32, 1]` and broadcasts to `[32, 384]`.

## 6. PyTorch

```python
import torch

def compute_cispo_loss(new_logps, old_logps, advantages, action_mask, eps_low=0.2, eps_high=0.2):
    ratio = torch.exp(new_logps - old_logps)                          # [N, T]
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) # clip importance-sampling weights
    weight = clipped_ratio.detach()                                   # critical: stop gradient through the weights
    if advantages.dim() == 1:                                         # advantages can be [N] or [N, T]
        advantages = advantages.unsqueeze(-1)
    objective = weight * advantages * new_logps                       # CISPO objective
    loss = -objective                                                 # maximisation -> minimisation
    loss = loss * action_mask                                         # ignore padding / invalid response tokens
    return loss.sum() / action_mask.sum().clamp_min(1)                # token-level average
```

The three lines to understand:

```python
ratio = torch.exp(new_logps - old_logps)
weight = torch.clamp(ratio, 0.8, 1.2).detach()
objective = weight * advantages * new_logps
```

Without `.detach()` the gradient would also flow through the clipped ratio and would not be the CISPO gradient defined here. This is a simplified teaching loss; the paper and frameworks may differ in token / sequence reduction, the advantage definition and where the KL term goes, so this code alone does not reproduce MiniMax-M1's full training.

## 7. GPU / Intel XPU: what the CISPO kernel does

CISPO itself is not a heavy computation; the expensive parts remain the Transformer policy's forward, backward and rollout:

```text
1. policy forward: Transformer GEMMs, attention, logits
2. token log-prob extraction: log-softmax + gather
3. CISPO weight: exp → clip → detach
4. policy gradient: weight × advantage × log-prob
5. backward + optimizer: update the policy parameters
```

| Hardware | Work in CISPO |
|---|---|
| DPAS | Transformer QKV, attention, FFN matrix products |
| GRF | GEMM tiles, accumulators, intermediates |
| Subgroup | log-softmax, reductions, cooperative element-wise work |
| SLM | possibly workgroup reductions or data sharing |
| Global memory | logits, log-probs, advantages, masks, KV cache |

Optimisation directions: (1) fuse `log_softmax + gather`, since only the target token's log-prob is needed, not the full log-probability tensor in global memory; (2) ratio, clip, detach, advantage multiply, mask and reduction are element-wise / reduction work that can be fused into one kernel, cutting global-memory traffic and kernel launches; (3) the detached weight builds no backward path, saving some autograd graph and gradient work, but not the main policy forward / backward cost. Whether an Intel XPU kernel actually fuses these needs checking against the implementation; these are possible directions, not claims about an existing kernel.

## 8. Where CISPO applies, and its limits

CISPO is closely tied to long-CoT reasoning: long responses may contain low-probability but important reflection tokens, and CISPO bounds the importance-sampling weight while keeping the gradient along the log-probability path. It does not mean that every token trains better, that CISPO is always more stable than GRPO, that clipping removes the off-policy distribution shift, or that KL, reward, entropy and gradient norm no longer need monitoring. In practice watch the ratio distribution and clip fraction, the KL between policy and rollout policy, response length, reward / verifier accuracy, gradient norm and training stability.

## 9. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | The biggest difference between CISPO and GRPO? | CISPO detaches the clipped importance weight but keeps the gradient of log πθ |
| 2 | ratio 1.5, ε 0.2, advantage +1: the clipped weight? | 1.2, detached, multiplying ∇ log πθ |
| 3 | Why `.detach()` in CISPO? | to stop the gradient through the clipped weight while keeping the gradient of the log-probability |

## 10. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Setup as in Phase 03: policy / reference = Part 3 SFT model, 2 prompts × G 4 = 8 responses per iteration (≤ 64 new tokens, T 1), group-normalised advantages, k3 KL with β 0.04 in the loss, lr 1e-5, ε 0.2, both losses reduced as a mean over all valid tokens, 400 iterations, one seed. "Epochs" = updates per rollout: the first is on-policy (r = 1), later ones are off-policy. Tasks: the rule-based verifier (reply ends with `<|im_end|>` within 32 tokens) and RM-A; RM-B judges. Held-out: 4 samples × 40 prompts.

| Run | Task, start → iter 100 → end | Judge RM-B | Length | EOS | Clipped tokens | Tokens with zero GRPO gradient | Entropy | KL / seq | SFT val | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| verifier, GRPO, 2 epochs | 12.5% → 88.7% → **89.4%** | 0.106 | 23 | 100% | < 0.1% | < 0.1% | 3.81 → 3.95 | 4.57 | 2.046 | 2.1 min |
| verifier, CISPO, 2 epochs | 12.5% → 81.2% → 84.4% | 0.101 | 24 | 99% | < 0.1% | < 0.1% | 3.86 → 4.01 | 4.39 | 2.040 | 2.1 min |
| verifier, GRPO, 8 epochs | 12.5% → 90.0% → **93.1%** | 0.121 | 22 | 94% | 17.8% | 15.2% | 3.91 → 4.32 | 9.94 | 2.215 | 4.2 min |
| verifier, CISPO, 8 epochs | 12.5% → 90.0% → 77.5% | 0.112 | 27 | 98% | 18.1% | (11.4%) | 3.71 → 4.11 | 13.34 | 2.349 | 3.8 min |
| verifier, CISPO, 8 epochs, **no detach** | 12.5% → 5.6% → **3.1%** | 0.275 | 61 | 17% | 8.1% | 0 | 4.07 → 4.26 | 4.33 | 2.025 | 5.3 min |
| RM-A, GRPO, 2 epochs | 0.185 → 0.321 → 0.345 | 0.404 | 64 | 1% | < 0.1% | < 0.1% | 4.17 → 4.81 | 17.24 | 2.075 | 3.3 min |
| RM-A, CISPO, 2 epochs | 0.185 → 0.311 → 0.360 | 0.416 | 64 | 1% | < 0.1% | < 0.1% | 4.08 → 4.74 | 20.85 | 2.115 | 3.3 min |

(For the CISPO rows the zero-gradient column counts the tokens GRPO *would* have dropped; CISPO still trains them with clip(r) · A.)

![part6 exp04 cispo](../figures/part6_exp04_cispo.png)

| Section | Measured |
|---|---|
| §1 | the lesson's ratio table: 1.10, 1.50, 0.25; GRPO with r 1.5, A 1: J = 1.2 and **dJ/d log π = 0**; CISPO on the same token: dJ/d log π = 1.2 |
| §3 gradients | over r ∈ {0.5 … 3} and A = ±1, autograd matches the formulas: GRPO gives r·A on the unclipped branch and exactly 0 for (A > 0, r > 1.2) and (A < 0, r < 0.8); CISPO always gives clip(r)·A, never 0 (and caps the A < 0, r = 3 case at −1.2 where GRPO gives −3.0). **With new = old (the on-policy first epoch) the two gradients are identical** (difference 0.0) |
| §3 no detach | without `.detach()` the gradient becomes r·A·(1 + log π) inside the clip range: for A = +1 and a token with log π_old = −5 it is −4.3 instead of +1.1, i.e. **a positive advantage pushes a typical token down** |
| §5 | B 8 × G 4 at up to 384 tokens: responses `[32, 326]`, input `[32, 371]`, logits `[32, 371, 6400]`, logps / ratio / clipped ratio / mask `[32, 326]`, advantage `[32]` → `[32, 1]` → `[32, 326]` |
| §6 | the lesson's loss on-policy is −Σ A log π / tokens (0.2126) and its gradient w.r.t. log π is −A / tokens exactly |
| §7 | after four GRPO epochs on one rollout of 3,251 tokens: 423 tokens left the clip range, 417 lost their GRPO gradient. By probability under the old policy: p < 0.01 → 17.5% lose it, 0.01–0.1 → 18.0%, 0.1–0.5 → 10.7%, p > 0.5 → 0%: **the dropped tokens are the low-probability ones**, the case CISPO is designed for |

Findings:
- **The mechanics hold exactly.** GRPO's surrogate drops the gradient of tokens that already moved in the advantage's direction past the clip range; CISPO keeps clip(r)·A for every token; both are identical on the first, on-policy epoch, so CISPO only differs when rollouts are reused.
- **The tokens GRPO silences are rare tokens.** In real rollouts the clipped, zero-gradient tokens are almost all tokens with probability < 0.5, mostly < 0.1; confident tokens barely change their ratio.
- **On this task CISPO does not help.** With 2 epochs the two are close (84.4% vs 89.4%, one seed). With 8 epochs per rollout, where 15% of tokens lose their GRPO gradient, CISPO keeps pushing them: it drifts further from the reference (KL 13.3 vs 9.9, SFT val 2.349 vs 2.215) and ends lower on the verifier (77.5% vs 93.1%). GRPO's dropped gradients act as a brake here. The answers are short (≤ 64 tokens) and there is no long chain of thought with rare reflection tokens to preserve, the setting where MiniMax-M1 reports the benefit; this experiment cannot show that benefit, only the mechanism.
- **With RM-A the two behave alike** (0.345 vs 0.360; both exploit the reward model's length preference, KL 17–21, as GRPO did in Phase 03).
- **`.detach()` is not optional.** Without it CISPO is no longer a policy gradient: the verifier success rate falls below the SFT model's (3.1% vs 12.5%) and replies get longer instead of shorter.
- **Entropy rises in every run** (by 0.1–0.7 nats); this run gives no evidence that CISPO keeps entropy higher than GRPO.

## Next: [Part 6 / Phase 05 — Reasoning / Thinking Model Training](part6_phase05_reasoning.md)

The lesson's next phase connects DPO, PPO, GRPO and CISPO to reasoning models: multi-step reasoning, self-correction and reflection, and training with outcome and process rewards.
