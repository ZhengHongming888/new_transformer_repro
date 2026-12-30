"""Part 6 Phase 3 (lesson Phase 4): GRPO for a MiniGPT policy.

Source: docs/english/part6_phase03_grpo.md. compute_group_advantages and compute_grpo_loss follow the lesson;
sample_group draws the G responses of one prompt as a batch that shares a single prefill.
Rollouts use minigpt.ppo.pack / action_logps (sequences = [prompt, response, padding]).
"""

import torch
import torch.nn.functional as F


def compute_group_advantages(rewards, eps=1e-4, scale=True):
    """The lesson's code. rewards [B, G] -> advantages [B, G], normalised within each prompt's group (dim=1)."""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps) if scale else rewards - mean


def kl_k3(new_logps, ref_logps):
    """Per-token estimator r - log r - 1 with r = pi_ref / pi_theta (>= 0, 0 when r = 1)."""
    lr = ref_logps - new_logps
    return torch.exp(lr) - lr - 1


def compute_grpo_loss(new_logps, old_logps, advantages, action_mask, clip_eps=0.2, ref_logps=None, beta=0.0,
                      reduction="sequence"):
    """The lesson's code, plus the optional KL term and two other reductions.

    reduction: "sequence" (the lesson: mean over each response's tokens, then over responses),
               "token" (mean over all valid tokens of the batch), "constant" (sum / (N * max_len), length-unbiased)."""
    ratio = torch.exp(new_logps - old_logps)                                 # [B*G, T]
    adv = advantages.unsqueeze(-1)                                           # [B*G, 1] -> broadcast to [B*G, T]
    loss1 = ratio * adv
    loss2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    loss = -torch.minimum(loss1, loss2)                                      # PPO-style clipped objective
    if ref_logps is not None and beta > 0:
        loss = loss + beta * kl_k3(new_logps, ref_logps)
    loss = loss * action_mask                                                # mask invalid tokens
    if reduction == "sequence":
        return (loss.sum(-1) / action_mask.sum(-1).clamp_min(1)).mean()
    if reduction == "token":
        return loss.sum() / action_mask.sum().clamp_min(1)
    return loss.sum() / (action_mask.size(0) * action_mask.size(1))


@torch.no_grad()
def sample_group(model, prompt, G, max_new, eos_id, temperature=1.0, generator=None):
    """G responses to one prompt: prefill once, expand the KV cache to G rows, decode the G rows together."""
    lg, past = model(torch.tensor([prompt]), use_cache=True)
    past = [(k.expand(G, -1, -1, -1).contiguous(), v.expand(G, -1, -1, -1).contiguous()) for k, v in past]
    lg = lg[:, -1:].expand(G, -1, -1)
    out = [[] for _ in range(G)]
    done = torch.zeros(G, dtype=torch.bool)
    for _ in range(max_new):
        p = F.softmax(lg[:, -1].float() / temperature, -1)
        nt = torch.multinomial(p, 1, generator=generator)                     # [G, 1]
        for g in range(G):
            if not done[g]:
                out[g].append(nt[g].item())
        done |= nt[:, 0] == eos_id
        if done.all():
            break
        lg, past = model(nt, past_key_values=past, use_cache=True)
    return out
