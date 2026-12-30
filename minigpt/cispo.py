"""Part 6 Phase 4 (lesson Phase 5): CISPO, Clipped Importance Sampling Policy Optimization (MiniMax-M1).

Source: docs/english/part6_phase04_cispo.md. compute_cispo_loss is the lesson's simplified loss:
-sg(clip(ratio, 1 - eps_low, 1 + eps_high)) * A * log pi, token-mean over valid tokens, plus an optional k3 KL.
"""

import torch

from .grpo import kl_k3


def compute_cispo_loss(new_logps, old_logps, advantages, action_mask, eps_low=0.2, eps_high=0.2,
                       detach=True, ref_logps=None, beta=0.0):
    ratio = torch.exp(new_logps - old_logps)                                # [N, T]
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)       # clip the importance-sampling weights
    weight = clipped_ratio.detach() if detach else clipped_ratio           # critical: stop gradient through the weight
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(-1)                               # [N] -> [N, 1]
    objective = weight * advantages * new_logps                             # CISPO objective
    loss = -objective                                                       # maximisation -> minimisation
    if ref_logps is not None and beta > 0:
        loss = loss + beta * kl_k3(new_logps, ref_logps)
    loss = loss * action_mask                                               # ignore padding / invalid tokens
    return loss.sum() / action_mask.sum().clamp_min(1)                      # token-level average


def zero_gradient_tokens(ratio, advantages, eps=0.2):
    """Tokens whose PPO / GRPO clipped surrogate has zero gradient: A > 0 and r > 1 + eps, or A < 0 and r < 1 - eps."""
    a = advantages if advantages.dim() == ratio.dim() else advantages.unsqueeze(-1)
    return ((a > 0) & (ratio > 1 + eps)) | ((a < 0) & (ratio < 1 - eps))
