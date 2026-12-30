"""Part 6 Phase 2 (lesson Phase 3): PPO for a MiniGPT policy.

Source: docs/english/part6_phase02_ppo.md. compute_gae, compute_ppo_policy_loss and compute_value_loss follow the
lesson; the rest is the plumbing of a rollout: sampling, per-token action log-probs, a value model, reward shaping.
Sequences are [prompt, response, padding] (right padding is safe for a causal model); action t is response token t,
predicted from position P - 1 + t.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueModel(nn.Module):
    """Critic: a ModernGPT backbone + a scalar head on every position's final hidden state."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.final_norm.weight.numel(), 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self._h = None
        backbone.final_norm.register_forward_hook(lambda m, i, o: setattr(self, "_h", o))

    def forward(self, ids):
        self.backbone(ids)
        return self.head(self._h.float()).squeeze(-1)             # [B, T]: V of the state ending at each position


@torch.no_grad()
def sample(model, prompt, max_new, eos_id, temperature=1.0, generator=None):
    """Sample one response with the KV cache; returns the list of response token ids (EOS included if produced)."""
    lg, past = model(torch.tensor([prompt]), use_cache=True)
    out = []
    for _ in range(max_new):
        p = F.softmax(lg[0, -1].float() / temperature, -1)
        nt = torch.multinomial(p, 1, generator=generator).item()
        out.append(nt)
        if nt == eos_id:
            break
        lg, past = model(torch.tensor([[nt]]), past_key_values=past, use_cache=True)
    return out


def pack(prompts, responses, pad_id=0):
    """-> ids [B, L], start [B] (index of the first response token), action_mask [B, R], actions [B, R]."""
    B = len(prompts)
    L = max(len(p) + len(r) for p, r in zip(prompts, responses))
    R = max(len(r) for r in responses)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    actions = torch.full((B, R), pad_id, dtype=torch.long)
    mask = torch.zeros(B, R)
    for b, (p, r) in enumerate(zip(prompts, responses)):
        ids[b, :len(p) + len(r)] = torch.tensor(p + r)
        actions[b, :len(r)] = torch.tensor(r)
        mask[b, :len(r)] = 1
    start = torch.tensor([len(p) for p in prompts])
    return ids, start, mask, actions


def _response_index(start, R):
    return (start[:, None] - 1 + torch.arange(R)[None]).clamp(min=0)    # positions whose output predicts action t


def action_logps(model, ids, start, actions, return_entropy=False, temperature=1.0):
    """log pi(a_t | s_t) for every response token: [B, R] (not [B, T, V]: only the sampled actions matter).
    temperature: the sampling temperature, so that the optimised policy is the one the rollouts came from."""
    logits = model(ids).float() / temperature
    idx = _response_index(start, actions.size(1)).clamp(max=ids.size(1) - 1)
    lg = logits.gather(1, idx[..., None].expand(-1, -1, logits.size(-1)))  # [B, R, V]
    lp = F.log_softmax(lg, -1)
    out = lp.gather(-1, actions[..., None]).squeeze(-1)
    if return_entropy:
        return out, -(lp.exp() * lp).sum(-1)
    return out


def state_values(critic, ids, start, R):
    v = critic(ids)
    idx = _response_index(start, R).clamp(max=ids.size(1) - 1)
    return v.gather(1, idx)                                               # [B, R]: V(s_t) before action t


def build_token_rewards(scores, old_logps, ref_logps, mask, beta):
    """Per-token reward -beta * (log pi_old - log pi_ref), plus the sequence score on the last action."""
    kl = (old_logps - ref_logps) * mask
    r = -beta * kl
    last = mask.sum(1).long() - 1
    r[torch.arange(len(scores)), last] += scores
    return r, kl


def compute_gae(rewards, values, mask, gamma=1.0, lam=0.95):
    """delta_t = r_t + gamma V(s_{t+1}) - V(s_t); A_t = sum_l (gamma lam)^l delta_{t+l}; terminal value 0."""
    B, R = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B)
    for t in reversed(range(R)):
        nxt = values[:, t + 1] * mask[:, t + 1] if t + 1 < R else torch.zeros(B)
        delta = rewards[:, t] + gamma * nxt - values[:, t]
        last = delta + gamma * lam * last * (mask[:, t + 1] if t + 1 < R else 0)
        adv[:, t] = last * mask[:, t]
    returns = (adv + values) * mask
    return adv, returns


def compute_ppo_policy_loss(new_logps, old_logps, advantages, action_mask, clip_eps=0.2):
    """The lesson's code."""
    ratio = torch.exp(new_logps - old_logps)                              # importance-sampling ratio
    loss1 = ratio * advantages                                            # original objective
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    loss2 = clipped_ratio * advantages                                    # clipped objective
    loss = -torch.minimum(loss1, loss2)                                   # maximise -> minimise the negative
    loss = loss * action_mask                                             # ignore padding / invalid tokens
    return loss.sum() / action_mask.sum().clamp_min(1)


def compute_value_loss(values, returns, action_mask):
    """The lesson's code."""
    loss = (values - returns) ** 2
    loss = loss * action_mask
    return loss.sum() / action_mask.sum().clamp_min(1)


def masked_whiten(x, mask, eps=1e-8):
    m = (x * mask).sum() / mask.sum()
    v = (((x - m) * mask) ** 2).sum() / mask.sum()
    return (x - m) / (v.sqrt() + eps) * mask
