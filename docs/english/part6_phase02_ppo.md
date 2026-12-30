**English** | [中文](../chinese/part6_phase02_ppo.md)

# Part 6 / Phase 02 — PPO: Proximal Policy Optimization

> Experiment: [`part6_exp02_ppo.py`](../../experiments/part6_phase2_ppo/part6_exp02_ppo.py), output: [`part6_exp02_ppo.log`](../../result_logs/part6_exp02_ppo.log).
> Shared code: [`minigpt/ppo.py`](../../minigpt/ppo.py) (the lesson's `compute_gae`, `compute_ppo_policy_loss`, `compute_value_loss`, plus sampling, per-token action log-probs, a `ValueModel` and reward shaping). This is the lesson's **Part 6 Phase 3**. Actor, reference and the backbones of critic and reward models all start from the Part 3 SFT model; prompts and preference pairs come from MiniMind's `dpo.jsonl` as in [Phase 01](part6_phase01_preference_dpo.md).

PPO is one of the core algorithms of classic RLHF. Compared with DPO:

- **DPO** takes chosen / rejected responses and updates the policy directly with a preference loss.
- **PPO** lets the policy generate answers, scores them with a reward model, uses the advantage to decide which behaviour to reinforce, and updates the policy with PPO.

**PPO's core idea: learn to produce high-reward answers, but never let one update move the new policy too far from the old one.** The point is not just maximising reward but controlling the size of each policy update so training stays stable.

## 1. The architecture of PPO for LLMs

```text
prompt dataset (e.g. "Explain why the sky is blue.")
  → policy / actor (trainable): generates the response
  → reward model (frozen): r(x, y) for the whole answer  |  value model / critic (trainable): V(s)
  → advantage estimation A_t = R_t − V(s_t)
  → PPO optimisation: policy loss + value loss + KL penalty
```

| Model | Role | Updated |
|---|---|---|
| policy / actor | generates answers | yes |
| reference policy | constrains the policy's drift | no |
| reward model | scores answers | no |
| value / critic | estimates future reward | yes |

The reference policy and the reward model are different things: the first provides a reference distribution, the second a quality score. Actor and critic may share a Transformer backbone with different heads or be two separate models; that is an engineering choice, not part of PPO's mathematics.

## 2. The LLM as a reinforcement-learning agent

In SFT, prompt → Transformer → next token. In RL every generated token is an action. For the prompt `What is 17 × 23?` and the response `17 × 23 = 391.`:

| RL concept | LLM counterpart |
|---|---|
| state $s_t$ | prompt + tokens generated so far |
| action $a_t$ | the token generated now |
| policy $\pi_\theta$ | the Transformer's next-token distribution |
| reward $r_t$ | the reward of this action or of the final answer |
| episode | one complete response generation |
| trajectory | the whole generated token sequence |

$s_0$ = prompt, $a_0$ = `17`, $s_1$ = prompt + `17`, $a_1$ = `×`, $s_2$ = prompt + `17 ×`, … up to EOS. RL for an LLM does not act once on a whole sentence; it treats autoregressive generation as a sequence of actions:

$$\boxed{\pi_\theta(a_t \mid s_t) = P_\theta(y_t \mid x, y_{<t})}$$

with $s_t$ the context visible at the current position.

## 3. The reward model

In classic RLHF the reward model is trained on human preference data (`17 × 23 = 391.` chosen over `17 × 23 = 381.`), learning $r_\phi(x, y_w) > r_\phi(x, y_l)$; it reads the prompt and the complete response and outputs a scalar $r_\phi(x, y) \in \mathbb{R}$ (e.g. +2.4 vs −1.3, illustrative). It does not necessarily know whether an answer is objectively correct; it scores by the preference standard of its training data. Hence **reward hacking**: a policy that finds a pattern fooling the reward model gets a high reward without really better answers. PPO training therefore cannot look only at the reward; it needs the KL constraint, real task evaluation and other checks.

## 4. Reward shaping: why the reference model

Optimising only $\max_\theta \mathbb{E}[r_\phi(x, y)]$ can pull the policy away from the SFT model, so classic RLHF adds a KL penalty to the reward. A common sampled per-token estimate is

$$k_t = \log\pi_{\text{old}}(a_t \mid s_t) - \log\pi_{\text{ref}}(a_t \mid s_t)$$

with $\pi_{\text{old}}$ the policy that produced this rollout and $\pi_{\text{ref}}$ the frozen reference: the old policy and the reference policy are not the same model. PPO uses $r_t^{KL} = -\beta k_t$ as a per-token penalty and adds the reward model's score at the end of the sequence. For `17 × 23 = 391.` with token penalties `[-0.02, -0.03, -0.01, -0.04, -0.02]` and a final reward +2.4: token rewards `[-0.02, -0.03, -0.01, -0.04, 2.38]` (illustrative; real implementations must handle EOS, padding, truncation and where the reward goes). The objective becomes

$$\boxed{R_{\text{total}} = R_{\text{RM}} - \beta\,KL(\pi_{\text{old}} \| \pi_{\text{ref}})}$$

Strictly the theory constrains the KL of the whole generation distribution; PPO implementations usually estimate it with per-token sampled log-ratios. The point is that the model should not just please the reward model but improve while keeping the SFT model's abilities.

## 5. The value model: why PPO needs a critic

DPO compares chosen and rejected probabilities directly. PPO has to decide whether a generated token turned out better or worse than the model expected, which needs a value model:

$$\boxed{V_\psi(s_t) = \mathbb{E}[G_t \mid s_t]}$$

with $G_t$ the cumulative future reward from state $s_t$. If after `17 × 23 = 391` the critic predicts $V(s_t) = 1.8$ (it expects about 1.8 if generation continues) and the reward model then gives 2.4, $A_t = G_t - V(s_t) = 2.4 - 1.8 = 0.6$: better than expected. $A_t > 0$: reinforce; $A_t < 0$: suppress; $A_t \approx 0$: as expected. Formally $A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t)$: how much better an action is than the state's average expectation.

## 6. GAE: Generalized Advantage Estimation

Responses have tens to thousands of tokens; giving every token the same advantage from the last one would be a coarse signal. With the TD error

$$\boxed{\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)},\qquad \boxed{A_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}}$$

($r_t$ the token reward, $\gamma$ the discount). $\lambda = 0$ uses only the current TD error (low variance, possibly more bias); $\lambda = 1$ approaches the Monte-Carlo return minus the value under suitable termination and bootstrapping (higher variance); values in between trade bias for variance.

Example: three tokens `17`, `×`, `391`, $r = [0, 0, 2]$, $V = [0.5, 0.8, 1.0, 0]$ (the last 0 is the terminal value), $\gamma = \lambda = 1$: $\delta_0 = 0 + 0.8 - 0.5 = 0.3$, $\delta_1 = 0 + 1.0 - 0.8 = 0.2$, $\delta_2 = 2 + 0 - 1.0 = 1.0$, so $A_2 = 1.0$, $A_1 = 1.2$, $A_0 = 1.5$.

| Token | Reward | Value | TD error | Advantage |
|---|---:|---:|---:|---:|
| 17 | 0 | 0.5 | 0.3 | 1.5 |
| × | 0 | 0.8 | 0.2 | 1.2 |
| 391 | 2 | 1.0 | 1.0 | 1.0 |

Even with the reward only at the end, GAE carries the signal back to earlier tokens. Real training also handles padding masks, EOS, truncation, different lengths and value bootstrapping.

## 7. Importance sampling + clipping

A batch is generated by the old policy $\pi_{\theta_{old}}$ but we train $\pi_\theta$, which is already different. Importance sampling corrects for that with the ratio

$$\boxed{\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}} = \exp\left(\log\pi_\theta(a_t \mid s_t) - \log\pi_{\theta_{old}}(a_t \mid s_t)\right)$$

$\rho = 1$: same probability; $\rho = 1.2$: the new policy gives the token 1.2× the probability; $\rho = 0.8$: 0.8×. With $A_t = 0.6$ we want the probability up; at $\rho_t = 1.2$ it already went up, and raising it without limit could change the policy too much. Hence the **clipped surrogate objective**

$$\boxed{L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t A_t, \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)A_t\right)\right]}$$

maximised; code minimises $L_{\text{policy}} = -L^{CLIP}$. With $\epsilon = 0.2$ the ratio is clipped to $[0.8, 1.2]$:

| Case | A | ρ | ρA | clip(ρ)A | min | |
|---|---:|---:|---:|---:|---:|---|
| A: positive advantage, probability up | 0.6 | 1.5 | 0.9 | 0.72 | 0.72 | limits an over-large increase |
| B: positive advantage, probability down | 0.6 | 0.9 | 0.54 | 0.54 | 0.54 | no clipping, the corrective gradient stays |
| C: negative advantage, probability up | −0.6 | 1.5 | −0.9 | −0.72 | −0.9 | no reward for raising what should not rise |

`min` picks the more conservative objective according to the sign of the advantage. Clipping does not force every ratio into `[0.8, 1.2]`; it limits the benefit the surrogate gives to an over-large policy update. **Clipping does not guarantee the actual ratio after an update stays in that range**; it is an objective design, not a strict trust-region constraint.

## 8. Tensor shapes in MiniGPT

With `B = 8, T_prompt = 128, T_response = 384, T_total = 512, V = 6400, d_model = 256, n_layers = 4, n_heads = 8`:

- **Rollout**: `prompt_ids [8, 128]` → the policy generates `response_ids [8, 384]` → `input_ids [8, 512]`, `logits [8, 512, 6400]`; only the sampled actions' log-probs are needed, `old_logps [8, 384]`; the value model gives `values [8, 384]`; the reward model scores each complete response, `sequence_rewards [8]`; the KL penalty is per token, `kl [8, 384]`; reward shaping gives `token_rewards [8, 384]`; GAE gives `advantages [8, 384]` and `returns [8, 384]`.
- **Update**: the current policy recomputes `new_logps [8, 384]` on the same rollout tokens, `ratio = exp(new_logps − old_logps)` is `[8, 384]`, and the PPO loss over all valid tokens is reduced with a mask to a scalar.

An easy mistake: `logits` are `[B, T, V]` but PPO's `ratio` is `[B, T_response]`, because only the probability of the actually sampled action is compared, not the whole vocabulary.

## 9. PyTorch: the PPO loss

```python
def compute_ppo_policy_loss(new_logps, old_logps, advantages, action_mask, clip_eps=0.2):
    ratio = torch.exp(new_logps - old_logps)                          # importance-sampling ratio
    loss1 = ratio * advantages                                        # original objective
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    loss2 = clipped_ratio * advantages                                # clipped objective
    loss = -torch.minimum(loss1, loss2)                               # maximise the objective -> minimise its negative
    loss = loss * action_mask                                         # ignore padding / invalid tokens
    return loss.sum() / action_mask.sum().clamp_min(1)
```

`ratio = torch.exp(new_logps - old_logps)` computes the probability ratio and `torch.minimum(loss1, loss2)` implements the clipping. The critic is trained too, with $\boxed{L_V = \mathbb{E}_t[(V_\psi(s_t) - R_t)^2]}$ ($R_t$ the GAE return target):

```python
def compute_value_loss(values, returns, action_mask):
    loss = (values - returns) ** 2
    loss = loss * action_mask
    return loss.sum() / action_mask.sum().clamp_min(1)
```

Real implementations often clip the value too. An entropy bonus $H(\pi) = -\sum_a\pi(a \mid s)\log\pi(a \mid s)$ keeps the policy from becoming deterministic too early:

$$\boxed{L_{\text{total}} = L_{\text{policy}} + c_vL_{\text{value}} - c_hH(\pi)}$$

The reference KL can go into reward shaping or be controlled another way; do not penalise it twice once it is fully in the reward.

## 10. The training loop

```python
for prompt_batch in dataloader:
    with torch.no_grad():                                            # 1. rollout with the old policy
        response_ids = old_policy.generate(prompt_batch)
        old_logps = get_action_logps(old_policy, prompt_batch, response_ids)
        ref_logps = get_action_logps(reference_model, prompt_batch, response_ids)
        values = value_model(prompt_batch, response_ids)
        rewards = reward_model(prompt_batch, response_ids)
    kl = old_logps - ref_logps                                       # 2. reward shaping
    token_rewards = build_token_rewards(rewards, kl, beta=0.1)
    advantages, returns = compute_gae(token_rewards, values)         # 3. advantage estimation
    for _ in range(ppo_epochs):                                      # 4. PPO update
        new_logps = get_action_logps(policy, prompt_batch, response_ids)
        new_values = value_model(prompt_batch, response_ids)
        policy_loss = compute_ppo_policy_loss(new_logps, old_logps, advantages, action_mask)
        value_loss = compute_value_loss(new_values, returns, action_mask)
        loss = policy_loss + 0.5 * value_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
```

A simplified version for understanding, not a production PPO trainer: a real one also handles the rollout buffer and model versions, EOS / padding / truncation, GAE's terminal mask, value-model training, mini-batch shuffling, several PPO epochs, a KL controller, optimizers for policy and critic, and distributed rollout and training. `old_policy` must be the snapshot that generated this batch and `policy` the one being updated; at each new rollout the old policy is synchronised.

## 11. GPU / Intel XPU: why PPO is more complex than DPO

| Stage | Computation | Backward |
|---|---|---|
| policy rollout | Transformer forward + sampling | no |
| reference forward | Transformer forward | no |
| reward model | Transformer forward | no |
| value model on the rollout | Transformer forward | no |
| GAE | vector operations + reductions | no |
| policy update | Transformer forward + backward | yes |
| value update | Transformer forward + backward | yes |

PPO's memory pressure is higher because it is not one policy model: policy, old policy (often a parameter snapshot or weight sync), reference, reward and value models can all be separate Transformers. Remedies: share a backbone between policy and value model; put reward and reference models on another device; separate devices for rollout and training; offload models not in use; activation checkpointing; BF16 / FP16; different batch sizes for rollout and training.

On Intel Xe most of the work is still Transformer GEMMs and attention (QKV projections and FFN on DPAS; QKᵀ, softmax, PV), plus a small value-head GEMM, a scalar reward head, GAE vector reductions, the element-wise exp of the ratio and min / max of the clipping. DPAS is the main compute path, because policy, reference, reward and value models may all run Transformers; GRF limits tile sizes and register pressure at large batch and sequence length; SLM and subgroups suit the reductions of GAE, advantage normalisation, entropy and the loss (which one depends on data layout and workgroup size); and **rollout is not training**: forward + sampling vs forward + backward + optimizer, with different kernel profiles, batching and memory pressure. PPO performance therefore depends on rollout latency, sampling, model synchronisation and cross-device transfers as well as GEMM throughput.

## 12. DPO vs PPO

| Dimension | DPO | PPO |
|---|---|---|
| training data | chosen / rejected | prompts + rollouts |
| policy rollout | usually none online | needed |
| reward model | no separate RM | classic RLHF usually has one |
| reference model | usually | usually |
| value model | no | usually |
| advantage | no | yes |
| importance sampling | no PPO-style ratio | yes |
| clipping | none | PPO clipping |
| training complexity | relatively simple | more complex |

PPO does not need a separate reward model in theory, but the classic RLHF-PPO pipeline uses one; the value model can also share the policy's backbone.

## 13. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | The actor's main task in PPO? | generate tokens and have its token probabilities optimised |
| 2 | Reference policy vs old policy? | the reference is a fixed baseline; the old policy is the snapshot that produced the current rollout |
| 3 | What does the advantage A = Q − V measure? | how much better an action is than the state's average expectation |
| 4 | What does GAE's λ control? | how far TD errors are accumulated into the future: the bias-variance trade-off |
| 5 | The real purpose of PPO clipping? | to limit the surrogate's incentive for over-large policy updates (it does not bound the ratio) |

## 14. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Setup: actor = Part 3 SFT model; reference = a frozen copy; critic = a second SFT backbone + per-token value head (separate model, lr 1e-5); **two reward models** (Bradley-Terry, SFT backbone + scalar head, 1,000 steps × 8 pairs each) trained on disjoint halves of the `dpo.jsonl` training pairs: **RM-A** is the PPO reward, **RM-B** is a judge PPO never sees. Prompts: the Chinese first turns of the same split with ≤ 128 tokens (5,731 train, 40 held out). Every PPO run: 300 iterations × 8 prompts, responses sampled at T 1 with ≤ 64 new tokens, γ 1, λ 0.95, advantages whitened per batch, 2 PPO epochs on the whole batch, actor lr 1e-5, ε 0.2. Held-out numbers: 40 prompts sampled with a fixed seed.

| Run | Own reward, start → end | Judge RM-B, start → end | Length | EOS / 40 | KL / sequence | Max ratio | SFT val | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| verifiable length reward (target 24 tokens + EOS), β 0.05 | −0.152 → **+0.771** | +0.206 → +0.104 | 25 | **40** | 4.61 | 1.78 | 2.068 | 3.0 min |
| RM-A reward, β 0.1 (lesson) | +0.149 → +0.220 | +0.206 → +0.280 | 58 | 10 | 0.92 | 1.82 | 1.981 | 5.7 min |
| RM-A reward, **β 0 (no KL)** | +0.149 → +0.389 | +0.206 → **+0.437** | 64 | **0** | **88.58** | 1.82 | 2.254 | 6.1 min |
| RM-A, β 0.1, **no clipping**, 4 epochs | +0.149 → +0.208 | +0.206 → +0.263 | 57 | 9 | 2.57 | **7.05** | 2.003 | 6.9 min |
| RM-A, β 0.1, **no critic** (A = whitened reward-to-go) | +0.149 → +0.186 | +0.206 → +0.244 | 54 | 14 | 0.95 | 1.82 | 1.983 | 4.8 min |

(SFT val of the SFT model: 1.973.)

![part6 exp02 ppo](../figures/part6_exp02_ppo.png)

| Section | Measured |
|---|---|
| §1 | four Transformers of 5.44 M (+ 257-parameter heads): actor and critic trainable, reference and reward model frozen; the old policy is a log-prob snapshot of the rollout, not a fifth model |
| §2 | $\pi(a_t \mid s_t)$ from one forward over [prompt, response] equals the per-step decode distribution (6e-06) |
| §3 | RM-A and RM-B: held-out accuracy 63.9% each; they rank 82.5% of the held-out pairs the same way, score correlation +0.87 |
| §4 | the lesson's shaping example reproduces: `[-0.02, -0.03, -0.01, -0.04, 2.38]` |
| §6 | GAE for the lesson's example: λ 1 → A `[1.5, 1.2, 1.0]`, returns `[2, 2, 2]`; λ 0 → A = δ = `[0.3, 0.2, 1.0]`; λ 0.95 → `[1.392, 1.15, 1.0]`; the batched, padded implementation equals the direct sum $\sum(\gamma\lambda)^l\delta_{t+l}$ (4.8e-07) |
| §7 | the lesson's cases: A (A > 0, ρ 1.5) objective 0.72, **gradient 0**; B (A > 0, ρ 0.9) 0.54 with gradient; C (A < 0, ρ 1.5) −0.90 with gradient; D (A < 0, ρ 0.5) −0.48, gradient 0. Clipping only removes the incentive to move further |
| §8 | a real rollout (8 prompts, up to 384 sampled tokens): prompt `[8, 52]`, response `[8, 109]`, input `[8, 130]` (prompts and responses are shorter than the maxima), logits `[8, 130, 6400]`, old_logps / values / kl / token_rewards / advantages / returns / ratio all `[8, 109]`, sequence rewards `[8]` |
| §10 | per iteration: rollout 753 ms (71%), scoring (old / ref / value / reward forwards + GAE) 69 ms (6%), update 240 ms (23%). Activations saved for backward on an 8 × 214 rollout: actor 512 MiB, critic 327 MiB, every no-grad model 0. Trainable state 83 MiB for the actor + 83 MiB for the critic |

Findings:
- **The implementation optimises a known reward.** With a verifiable reward (stop near 24 tokens) the held-out reward goes from −0.152 to +0.771 in 150 iterations and all 40 replies end with EOS; the critic learns (explained variance 0.02 → 0.32).
- **Reward hacking without the KL term, and the judge is fooled too.** With β 0 the RM-A reward climbs fastest, the KL to the reference reaches 89 nats per sequence and the text degenerates into repeated characters (`…色色色色色根…`), never stopping (0 / 40 EOS, always the 64-token limit). RM-B, trained on different pairs, also rates this higher (+0.437): both reward models share the SFT backbone, the data distribution and a liking for long replies, so a second reward model is not an independent check. Only the KL and the SFT loss (2.254 vs 1.973) show the damage.
- **β 0.1 keeps the policy usable.** KL 0.92 per sequence, SFT loss almost unchanged (1.981), a modest gain on both reward models (+0.07 on RM-A and RM-B); replies get longer (58 tokens) and stop less often (10 / 40), because both reward models prefer longer answers.
- **Clipping does not bound the ratio, but it matters.** Even with ε 0.2 the update sees ratios up to 1.8 (the first epoch is on-policy, the second already moved). Without clipping and with 4 epochs the ratio reaches 7.05, the KL per sequence grows 2.8× (2.57) for no reward gain.
- **The critic helps a little here.** Without it (advantage = whitened reward-to-go) the reward rises less (+0.186 vs +0.220 on RM-A); the critic needs time to become useful (explained variance 0.13 → 0.55 with β 0.1).
- **Rollout dominates the time.** 71% of each iteration is token-by-token sampling; the update with backward is 23%. On a GPU / XPU this is where batching the generation (and a separate inference engine) pays off.
- The length-reward run also shows the trade-off of shaping a policy: it hit the target but drifted from the SFT model (SFT val 2.068, KL 4.6).

## Next: [Part 6 / Phase 03 — GRPO](part6_phase03_grpo.md)

The lesson's next phase: GRPO drops the value / critic model and estimates the advantage from the rewards of a group of responses to the same prompt: group sampling shapes, group-relative advantage, reward normalisation, KL and importance sampling in GRPO, and its training loop.
