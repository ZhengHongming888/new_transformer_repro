**English** | [中文](../chinese/part6_phase01_preference_dpo.md)

# Part 6 / Phase 01 — Preference Alignment Fundamentals & DPO

> Experiment: [`part6_exp01_preference_dpo.py`](../../experiments/part6_phase1_preference_dpo/part6_exp01_preference_dpo.py), output: [`part6_exp01_preference_dpo.log`](../../result_logs/part6_exp01_preference_dpo.log).
> Shared code: [`minigpt/dpo.py`](../../minigpt/dpo.py) (preference pairs, the lesson's `get_batch_log_probs` and `compute_dpo_loss`, a Bradley-Terry `RewardModel`). This phase is the lesson's **Part 6 Phase 1 (Preference Alignment Fundamentals) and Phase 2 (DPO)** together. Policy and reference start from the Part 3 SFT model `outputs/minigpt_sft.pth`; the data is MiniMind's `dpo.jsonl` (fetched by [`scripts/prepare_part2_data.sh`](../../scripts/prepare_part2_data.sh)).

Part 6 moves from supervised fine-tuning to **preference alignment, reinforcement learning and reasoning-model training**. Parts 1–5 taught a model to predict the next token, follow instructions, and change its capacity and training with LoRA, MoE and distillation. Left open: **once a model can answer, how does it learn to choose the better answer, follow human preferences and improve complex reasoning step by step?** Each topic is followed from architecture → algorithm → tensor shapes → training pipeline → GPU / XPU execution → kernel optimisation.

| Phase | Content |
|---|---|
| starting point | an SFT model: a policy that already follows instructions |
| 1 — Preference alignment fundamentals | human preference, reward model, policy, reference model, KL regularisation |
| 2 — DPO | chosen / rejected pairs, implicit reward, preference loss, reference policy |
| 3 — PPO | policy gradient, reward model, value model, advantage, clipped surrogate objective, KL penalty |
| 4 — GRPO | group sampling, relative advantage, no critic, reasoning RL, outcome reward |
| 5 — CISPO | importance sampling, off-policy correction, clipping, token-level policy optimisation |
| 6 — Reasoning / thinking model training | chain of thought, process and outcome rewards, verifiable rewards, long trajectories, RL scaling |
| 7 — Integrate & benchmark | DPO vs PPO vs GRPO vs CISPO, a MiniGPT reasoning model, training efficiency and inference performance |

| Algorithm | Core idea | Needs a reward model? |
|---|---|---|
| DPO | optimise the policy directly from preference pairs | no explicit RM |
| PPO | reward + value + policy gradient | classic RLHF usually does |
| GRPO | several samples per prompt, group-relative reward as the advantage | not necessarily; verifiable rewards work |
| CISPO | policy optimisation with clipped importance-sampling weights | depends on the framework and reward source |

DPO is not an online-rollout RL algorithm: it turns preference optimisation into a direct supervised-style objective; GRPO and CISPO are policy-optimisation methods. CISPO follows its paper's definition; it is not PPO's clipping renamed.

For the prompt `Solve: 17 × 23 = ?` and three answers (A: `391. Correct.`, B: `381. Incorrect.`, C: `391. Let me verify... 17 × 20 + 17 × 3 = 340 + 51 = 391.`): **DPO** already has a better and a worse answer and makes the model prefer the chosen one; **PPO** lets the model generate, a reward model scores, and policy gradient updates the model; **GRPO** samples a group of answers for one question and uses the rewards relative to the group as the advantage, without a critic; **CISPO** also optimises the policy but clips the importance-sampling weights themselves. All four change $\pi_\theta(y \mid x)$, the model's distribution over responses $y$ for prompt $x$.

## Phase 1 — Preference alignment fundamentals

### 1. The policy model: what are we optimising?

The SFT model is a conditional language model $P_\theta(y \mid x)$ ($x$ the user prompt, $y$ the assistant response, $\theta$ the parameters). For an autoregressive Transformer

$$P_\theta(y \mid x) = \prod_{t=1}^T P_\theta(y_t \mid x, y_{<t}),\qquad \log P_\theta(y \mid x) = \sum_{t=1}^T \log P_\theta(y_t \mid x, y_{<t})$$

This formula matters because DPO, PPO, GRPO and CISPO all work with token-level probabilities. If `17 × 23 = 391.` is 6 tokens, $\log P_\theta(y \mid x) = \log P_\theta(y_1 \mid x) + \log P_\theta(y_2 \mid x, y_1) + \cdots + \log P_\theta(y_6 \mid x, y_{<6})$: the response probability is the product of each token's conditional probability, which is why RL training has to keep or recompute the log-probability of every generated token.

### 2. The reward model: which answer is better?

Classic RLHF first trains a reward model on preference data:

```json
{"prompt": "What is 17 × 23?", "chosen": "17 × 23 = 391.", "rejected": "17 × 23 = 381."}
```

The annotator says $y_w \succ y_l$ ($y_w$ chosen / winner, $y_l$ rejected / loser). The reward model $r_\phi(x, y)$ takes prompt and response and outputs a scalar reward (e.g. chosen +2.4, rejected −1.2, illustrative). The Bradley-Terry preference model:

$$P(y_w \succ y_l \mid x) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l)),\qquad \sigma(z) = \frac{1}{1 + e^{-z}},\qquad \boxed{L_{RM} = -\log\sigma(r_\phi(x, y_w) - r_\phi(x, y_l))}$$

If the chosen reward is much higher, $P \rightarrow 1$ and the loss is small; equal rewards give $P = 0.5$: the model cannot tell the two apart yet. The reward model learns the preferences expressed by its dataset, which is not automatically objective correctness; data quality and reward hacking both affect the result.

### 3. The reference model: why keep a reference policy?

RLHF has a **policy** $\pi_\theta$ (being trained), a **reference** $\pi_{\text{ref}}$ (the initial SFT model) and a **reward model** $r_\phi$. The SFT model already answers properly; RL should make it better without throwing away its language distribution to chase reward. A reward model that likes long answers could otherwise teach the policy to lengthen answers needlessly, repeat phrases the reward model likes, lose diversity, i.e. reward hacking. Hence the KL-regularised objective

$$\boxed{\max_\theta\ \mathbb{E}_{y\sim\pi_\theta}[r_\phi(x, y)] - \beta D_{KL}(\pi_\theta \parallel \pi_{\text{ref}})}$$

The first term pushes for better answers, the second keeps the policy close to the reference; $\beta$ sets the trade-off: large $\beta$ keeps the original behaviour, small $\beta$ lets the policy change more. This formula is the common basis of PPO and DPO.

### 4. The four pipelines

```text
DPO:          preference dataset (chosen / rejected) → policy + reference → DPO loss → backward → update policy
PPO:          policy generates responses → reward model + value model → advantage → PPO loss → update policy
GRPO / CISPO: one prompt → a group of responses → reward / verifier → group-relative advantage → GRPO or CISPO loss
```

GRPO does not necessarily drop the reference model: classic GRPO can use it for a KL term; it only drops PPO's separately trained value / critic model, and implementations treat the KL differently. CISPO builds on GRPO-family policy optimisation with a clipped importance-sampling weight used under stop-gradient; it is not GRPO with a different `clip()` parameter.

### 5. Tensor shapes

With MiniGPT's `B = 8, T = 512, V = 6400`, a DPO sample holds a prompt, a chosen and a rejected response, concatenated into `chosen_input_ids [8, 512]` and `rejected_input_ids [8, 512]`. The policy forward gives $\text{Logits}_{\text{chosen}}, \text{Logits}_{\text{rejected}}: [8, 512, 6400]$, from which the response log-probabilities $\log\pi_\theta(y_w \mid x), \log\pi_\theta(y_l \mid x): [8]$; the reference computes the same two, and $L_{DPO}$ is a scalar. GRPO's data is different: prompt `[B, T_prompt]`, generated responses `[G, T_response]`, rewards `[G]`, advantages `[G]` or `[G, T_response]`, with $G$ responses per prompt: GRPO generates many rollout tokens, unlike training on a fixed SFT dataset.

### 6. Phase 1 exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | What is the policy model in RLHF? | the language model being optimised |
| 2 | The main role of the reference model? | to keep the policy from drifting too far from the initial SFT model |
| 3 | Why does classic PPO RLHF need a value model? | to estimate values and advantages and lower the policy-gradient variance |
| 4 | A main change of GRPO relative to PPO? | group rewards give the advantage, no separate critic |
| 5 | What does CISPO clip? | the importance-sampling weights |

The lesson's references: the DPO paper (Rafailov et al., 2023), DeepSeekMath (GRPO), MiniMax-M1 (CISPO) and the Hugging Face TRL GRPO trainer.

## Phase 2 — DPO: Direct Preference Optimization

**DPO uses human preference data directly to adjust the policy: it raises the probability of the chosen response and lowers the relative probability of the rejected one.**

### 7. Preference data

For `{"prompt": "What is 17 × 23?", "chosen": "17 × 23 = 391.", "rejected": "17 × 23 = 381."}` DPO does not simply learn the chosen response; it learns $P_\theta(y_w \mid x) > P_\theta(y_l \mid x)$ with $x$ the prompt, $y_w$ / $y_l$ the chosen / rejected response and $\pi_\theta$ the policy. These are whole-sequence probabilities, $\log P_\theta(y \mid x) = \sum_t \log P_\theta(y_t \mid x, y_{<t})$: DPO compares the log-probabilities of two complete responses.

### 8. Why a reference model

SFT gives $\pi_{SFT}$, which does not always choose the answer people prefer; we continue $\pi_{SFT} \rightarrow \pi_\theta$, but chasing reward alone could take the policy far from the SFT model, hence $\max_\theta \mathbb{E}_{y\sim\pi_\theta}[r(x, y)] - \beta D_{KL}(\pi_\theta \| \pi_{\text{ref}})$ with usually $\pi_{\text{ref}} = \pi_{SFT}$: the policy is updated, the reference is the frozen SFT model, $\beta$ controls the deviation.

### 9. The derivation

Expand the KL in the objective:

$$\max_\pi \sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log\frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

With the constraint $\sum_y \pi(y \mid x) = 1$ and a Lagrange multiplier, the optimum is

$$\boxed{\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y \mid x)\exp\left(\frac{r(x, y)}{\beta}\right)},\qquad Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\left(\frac{r(x, y)}{\beta}\right)$$

the reference policy reweighted by the reward. Taking logs, $\log\pi^* = \log\pi_{\text{ref}} + r/\beta - \log Z$, so

$$\boxed{r(x, y) = \beta\log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + C(x)},\qquad C(x) = \beta\log Z(x)$$

**the reward can be written through the probability ratio of the policy and the reference**, so preference data can be used without training a separate reward model. This is the core of the DPO paper.

### 10. From Bradley-Terry to the DPO loss

Insert this reward into $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$. Both responses share the prompt, so $C(x)$ cancels and $P(y_w \succ y_l \mid x) = \sigma(\beta\Delta)$ with

$$\Delta = \log\pi_\theta(y_w \mid x) - \log\pi_{\text{ref}}(y_w \mid x) - \log\pi_\theta(y_l \mid x) + \log\pi_{\text{ref}}(y_l \mid x)$$

Minimising the negative log-likelihood of the preferences gives

$$\boxed{L_{DPO} = -\log\sigma\left(\beta\left[\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right]\right)}$$

If the policy favours the chosen response more than the reference does, the chosen log-ratio grows; if it favours the rejected one, the rejected log-ratio grows; DPO optimises the difference.

### 11. Tensor shapes

| Tensor | Shape | Meaning |
|---|---|---|
| prompt_ids | `[8, T_prompt]` | prompt |
| chosen_ids | `[8, 512]` | chosen sequence |
| rejected_ids | `[8, 512]` | rejected sequence |
| chosen_logits | `[8, 512, 6400]` | model output on chosen |
| rejected_logits | `[8, 512, 6400]` | model output on rejected |
| chosen_logps | `[8]` | sequence log-prob of each chosen response |
| rejected_logps | `[8]` | sequence log-prob of each rejected response |
| dpo_loss | scalar | the final DPO loss |

At every position the model predicts a distribution over the vocabulary, $\text{logits}: [B, T, V]$, and $\log P(y_t \mid \text{context}) = \log\mathrm{Softmax}(\text{logits}_t)[y_t]$. **DPO uses the log-probabilities of the response tokens, not of the prompt tokens.**

### 12. get_batch_log_probs()

Inputs `logits [B, T, V]` and `labels [B, T]` with prompt and padding labels set to `-100`:

```python
def get_batch_log_probs(logits, labels):
    shift_logits = logits[:, :-1, :]                     # causal LM shift
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)      # [B, T-1, V]
    valid_mask = shift_labels != -100                    # avoid gather with -100 labels
    safe_labels = shift_labels.masked_fill(~valid_mask, 0)
    token_log_probs = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)   # [B, T-1]
    token_log_probs = token_log_probs * valid_mask       # ignore prompt and padding positions
    sequence_log_probs = token_log_probs.sum(dim=-1)     # sum over response tokens -> [B]
    return sequence_log_probs
```

1. **Causal shift**: `logits[:, 0:T-1, :]` predicts `labels[:, 1:T]`, because position $t$ predicts token $t + 1$.
2. **Gather**: for `logits = [1.2, 0.5, 2.1, 0.8]` and the correct next token `2`, `log_probs.gather(-1, labels)` takes the log-probability of the third token.
3. **Sum**: a 3-token response gives $\log P(y \mid x) = \log P(y_1 \mid x) + \log P(y_2 \mid x, y_1) + \log P(y_3 \mid x, y_1, y_2)$.

This is the common sequence-level summed log-probability; the response-length distribution affects its value, so replacing the sum by a mean changes the objective's scale and length preference.

### 13. compute_dpo_loss()

```python
def compute_dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    chosen_log_ratio = policy_chosen_logps - ref_chosen_logps        # policy vs reference
    rejected_log_ratio = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_log_ratio - rejected_log_ratio)          # preference margin
    loss = -F.logsigmoid(logits).mean()                              # DPO objective
    return loss
```

`logits` here is the preference margin of shape `[8]`, not the language model's `[B, T, V]` logits; $L_{DPO}$ is a scalar; `loss.backward()` and `optimizer.step()` update the policy; the reference is not updated.

### 14. Training architecture

```text
preference dataset (prompt + chosen + rejected)
  ├── policy model (trainable): chosen / rejected forward → log π_θ
  └── reference model (frozen): chosen / rejected forward → log π_ref
→ DPO loss −log σ(βΔ) → backward (gradient only into the policy) → policy updated
```

DPO learns directly from a fixed preference dataset; PPO usually needs policy rollouts, a reward model and a value model to compute the advantage. DPO needs neither a separate reward model nor online sampling from the current policy at every step: its main engineering advantage.

### 15. GPU / Intel XPU execution

With `B = 8, T = 512, V = 6400, d_model = 256, n_layers = 4`, every pair has two responses, each through a Transformer forward. The **policy** runs chosen and rejected forward and a backward, so it keeps the activations for backward (or recomputes them with activation checkpointing). The **reference** runs chosen and rejected forward without backward:

```python
reference_model.eval()
with torch.no_grad():
    ref_chosen_logits = reference_model(chosen_input_ids)
    ref_rejected_logits = reference_model(rejected_input_ids)
```

One BF16 logits tensor is $8 \times 512 \times 6400 \times 2 = 52{,}428{,}800$ bytes ≈ 50 MiB; chosen + rejected ≈ 100 MiB per model, ≈ 200 MiB if policy and reference keep all four, plus Transformer activations, attention intermediates, gradients, optimizer states and workspace.

| Component | XPU execution |
|---|---|
| QKV projection | GEMM / DPAS |
| attention QKᵀ | matrix / vector compute |
| attention softmax | subgroup reduction |
| attention PV | matrix compute |
| FFN | GEMM / DPAS |
| log softmax | vector + reduction |
| gather | memory access |
| DPO loss | element-wise + reduction |

DPAS runs the QKV and FFN matrix products, GRF holds tiles, accumulators and intermediates, SLM may share data within a workgroup depending on the kernel, subgroups suit softmax and reductions, and weights, activations and logits all consume global-memory bandwidth. One optimisation: policy and reference can process chosen and rejected as one concatenated batch to save some kernel launches and scheduling, at the price of a larger batch and more memory pressure, which has to be measured on the device.

### 16. Phase 2 exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | Why does DPO not need a separate reward model? | the reward difference is expressed by the policy / reference log-ratios; the prompt-dependent normaliser cancels |
| 2 | The reference model's role in DPO? | a fixed baseline policy that constrains how far the new model moves |
| 3 | Why shift the logits? | the logits at position t predict the token at t + 1 |
| 4 | Does the reference need a backward? | no, it is frozen |
| 5 | What does β control? | the strength of the constraint relative to the reference and the scale of the preference logit |

Core of this phase: derive the optimal policy from the KL-regularised objective; derive the implicit reward and the DPO loss from it; understand how `get_batch_log_probs()` turns `[B, T, V]` into the `[B]` sequence log-probability.

## 17. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Data: MiniMind's `dpo.jsonl`, shuffled with seed 0, 1,000 pairs held out; each pair encoded with the chat template at max_length 512, labels on the assistant reply. Policy and reference start from the Part 3 SFT model. Every DPO run: 500 steps × 8 pairs (4,000 pairs, chosen + rejected in one batch of 16), AdamW, warm-up 10% + cosine, clip 1.0, bf16, reference log-probs cached once. Evaluation on 500 held-out pairs: **preference accuracy** = implicit-reward margin Δ > 0, **margin** = mean Δ in nats, **dlogp** = change of the summed log-prob of chosen / rejected vs the reference, **KL** = KL(policy ‖ reference) per assistant token on 64 Part 3 validation conversations; **RM score / len / EOS** = greedy replies to 40 held-out DPO prompts scored by the reward model of sec 9.

| Run | Pref acc | Margin Δ | dlogp chosen | dlogp rejected | KL / token | SFT val | RM score | Length | EOS / 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT model (= reference) | tie | 0 | 0 | 0 | 0 | 1.978 | +0.14 | 83 | 25 |
| DPO β 0.1, lr 1e-6 | 65.8% | +2.47 | +2.6 | +0.2 | 0.0005 | 1.978 | +0.15 | 86 | 25 |
| DPO β 0.1, lr 1e-5 | **67.8%** | **+6.95** | +7.1 | +0.1 | 0.0083 | 1.984 | +0.18 | 88 | 24 |
| DPO β 0.5, lr 1e-5 | 66.4% | +2.68 | +5.4 | +2.7 | 0.0028 | 1.980 | +0.13 | 80 | 30 |
| DPO β 0.15, lr 4e-8 (MiniMind's `train_dpo.py`) | 57.0% | +0.19 | −0.3 | −0.5 | 0.0000 | 1.977 | +0.14 | 82 | 26 |
| SFT on the chosen replies, lr 1e-5 | 51.4% | +1.30 | +173.6 | +172.3 | 0.0938 | 2.073 | +0.18 | 115 | 15 |

![part6 exp01 preference dpo](../figures/part6_exp01_preference_dpo.png)

| Section | Measured |
|---|---|
| §1 | `17 × 23 = 391.` is **10 tokens** with the MiniMind tokenizer (`×` alone takes two byte tokens) + `<\|im_end\|>`; the token-by-token log-probs from KV-cache decoding sum to −49.6038, exactly the one-forward + gather value; $P(y \mid x) = 2.9\times10^{-22}$ |
| §2 | r_w +2.4, r_l −1.2: P = 0.973, L_RM = 0.027; equal rewards: 0.5, ln 2 = 0.6931; reversed: 0.027, 3.627 |
| §3 | on an 8-response toy space the closed form $\pi^* \propto \pi_{\text{ref}}\,e^{r/\beta}$ matches gradient ascent on the objective (≤ 1.9e-04); β 0.1 / 0.5 / 1 / 5: E[r] 1.999 / 1.892 / 1.747 / 1.158 with KL 0.902 / 0.525 / 0.323 / 0.036 (reference E[r] 0.770) |
| §4 | DPO `[8, 512]` → logits `[8, 512, 6400]` → log π `[8]`; GRPO: 4 samples of 24 tokens for one prompt → `[4, 24]`, rewards `[4]` |
| §5 data | 17,166 pairs, all one user turn + one reply with the same prompt; 52% Chinese, 48% English; median tokens: prompt 40, chosen 586, rejected 636; chosen longer in only 38.8%. **82% of the pairs have a reply cut by max_length 512**: with Part 3's `generate_labels` (which needs the EOS) 9,021 pairs (53%) would lose all labels; labelling a cut reply up to the cut, as MiniMind's `DPODataset` does, keeps all but 715 |
| §6 | $r = \beta\log(\pi^*/\pi_{\text{ref}}) + \beta\log Z$ recovers r to 1.2e-07; adding C(x) = 0 / +3 / −7 leaves r(y₀) − r(y₃) = 0.5000 |
| §7 | the lesson's `get_batch_log_probs` equals a manual loop (−741.833 for a 109-token reply); on 16 held-out pairs the summed log-prob is −646 (chosen) vs −926 (rejected), per-token −4.92 / −5.15; MiniMind's `(π_c − π_r) − (ref_c − ref_r)` is the same margin rearranged |
| §8 | policy = reference: every margin 0, loss 0.6931 = ln 2; autograd $\partial L/\partial\Delta = -\beta\,\sigma(-\beta\Delta)/N$ exactly |
| §9 reward model | SFT backbone + scalar head on the EOS hidden state, 1,000 steps × 8 pairs, lr 1e-5: held-out accuracy **63.0%** (val loss 0.636); length baselines 41.3% (longer wins) / 33.4% (shorter wins); corr(score, length) +0.18; Chinese pairs 67.4%, English 58.2% |
| §10 reference | the SFT model ranks chosen above rejected by summed log-prob in only 46.7% of the held-out pairs (per-token mean 50.2%): it has no preference of its own |
| §11 | four bf16 logits tensors 200 MiB; activations saved for backward for 8 pairs: policy 1,544 MiB, reference under `no_grad` 0; chosen and rejected as two batches of 8: 435 ms, one batch of 16: 437 ms; caching the reference log-probs of 4,000 pairs took 132 s once and saves 264 ms per step |

Findings:
- **DPO learns the preference; SFT on the chosen replies does not.** With the same data and lr, DPO reaches 67.8% held-out preference accuracy, SFT on the chosen answers 51.4% (chance), because SFT raises chosen and rejected alike (+174 / +172 nats: they share prompts and style) and drifts 11× further from the reference (KL 0.094 vs 0.008), losing EOS discipline (15 / 40 stops, replies 115 tokens).
- **The implicit reward beats an explicit reward model here.** DPO's implicit reward ranks 67.8% of the held-out pairs correctly after 4,000 pairs; the Bradley-Terry reward model trained on 8,000 pairs reaches 63.0%. Neither just learned length (length baselines 41% / 33%).
- **The chosen log-prob goes up here.** In many reported DPO runs both log-probs fall and only the gap grows; on this data the chosen summed log-prob rises (+7.1) while the rejected one stays (+0.1) for β 0.1. With β 0.5 both rise and the margin is smaller (+2.7): a larger β keeps the policy nearer the reference (KL 0.0028 vs 0.0083).
- **The lr matters more than β.** lr 1e-6 already gives 65.8%; MiniMind's default 4e-8 (meant for much larger models and longer runs) barely moves the policy in 500 steps (KL 0.0000, 57.0%).
- **Small effect on generations.** DPO keeps the SFT quality (SFT val 1.978–1.984) and lifts the reward-model score of greedy replies only slightly (+0.14 → +0.18); a 63%-accurate reward model and 40 prompts are a weak judge.
- **Truncation is the biggest data pitfall.** At max_length 512 most replies are cut; a labeller that requires the EOS would silently discard half of the dataset.
- **Reference cost.** The reference needs no activations (0 MiB vs 1,544 MiB for the policy), and since it is frozen its log-probs can be cached once. Concatenating chosen and rejected saved no time on this CPU.

## Next: [Part 6 / Phase 02 — PPO](part6_phase02_ppo.md)

The lesson's next phase: policy rollouts, reward and value models, advantage estimation with GAE, importance sampling, the clipped surrogate objective, and why PPO needs a much more complex online training loop than DPO.
