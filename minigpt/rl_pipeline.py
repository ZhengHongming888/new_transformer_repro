"""Part 6 Phase 6 (lesson Phase 7): one rollout / reward / advantage / update pipeline for PPO, GRPO and CISPO.

Source: docs/english/part6_phase06_integrate_benchmark.md. The four optimisers of Part 6 share the same plumbing;
only the advantage and the loss differ:

    rollout   policy (frozen snapshot = pi_old) samples G responses per prompt; log pi_old is recorded *at rollout
              time*, under no_grad, together with the policy version that produced the samples
    reference log pi_ref of the same tokens (frozen model), only needed for a KL term
    reward    a verifier (code) or a reward model scores every response -> rewards [B, G]
    advantage GRPO / CISPO: group-normalised [B, G] -> [N]; PPO: GAE with a critic -> [N, R]
    update    several epochs on the same batch; the ratio is always pi_theta / pi_old of the rollout
DPO has no rollout: it reuses minigpt.dpo on (chosen, rejected) pairs.
"""

import time
from dataclasses import dataclass, field

import torch

from .cispo import compute_cispo_loss
from .grpo import compute_group_advantages, kl_k3, sample_group
from .ppo import action_logps, compute_ppo_policy_loss, pack


@dataclass
class RolloutBatch:
    prompts: list                     # B prompts (token lists)
    responses: list                   # N = B * G responses, prompt-major
    ids: torch.Tensor                 # [N, L]   prompt + response + padding
    start: torch.Tensor               # [N]      index of the first response token
    actions: torch.Tensor             # [N, R]   response tokens
    action_mask: torch.Tensor         # [N, R]   1 on response tokens incl. EOS, 0 on padding
    old_logps: torch.Tensor           # [N, R]   log pi_old, recorded at rollout time
    rewards: torch.Tensor             # [B, G]
    advantages: torch.Tensor          # [N]      group advantages (or [N, R] after token-level shaping)
    ref_logps: torch.Tensor = None    # [N, R]   log pi_ref (only if a reference model is given)
    version: int = 0                  # policy version that generated the batch
    B: int = 0
    G: int = 0
    timing: dict = field(default_factory=dict)

    def shapes(self):
        out = {k: list(getattr(self, k).shape) for k in ("ids", "start", "actions", "action_mask", "old_logps",
                                                          "rewards", "advantages")}
        if self.ref_logps is not None:
            out["ref_logps"] = list(self.ref_logps.shape)
        return out


@torch.no_grad()
def rollout(policy, prompts, G, max_new, eos_id, reward_fn, temperature=1.0, generator=None, ref=None, version=0,
            scale=True, sampler=None):
    """reward_fn(prompt_index, response_ids) -> float. Returns a RolloutBatch (policy is left in train mode).
    sampler(policy, prompt, G, max_new, eos_id, temperature=, generator=) defaults to grpo.sample_group; pass
    sample_group_batched for models whose cache is not a list of (K, V) (MLA, MiniQwen)."""
    t0 = time.perf_counter()
    policy.eval()
    groups = [(sampler or sample_group)(policy, p, G, max_new, eos_id, temperature=temperature, generator=generator) for p in prompts]
    policy.train()
    t1 = time.perf_counter()
    ps = [p for p in prompts for _ in range(G)]
    rs = [r for g in groups for r in g]
    ids, start, mask, act = pack(ps, rs)
    rewards = torch.tensor([reward_fn(i // G, r) for i, r in enumerate(rs)]).view(len(prompts), G)
    t2 = time.perf_counter()
    adv = compute_group_advantages(rewards, scale=scale).reshape(-1)
    old = action_logps(policy, ids, start, act, temperature=temperature)
    refl = action_logps(ref, ids, start, act, temperature=temperature) if ref is not None else None
    t3 = time.perf_counter()
    return RolloutBatch(prompts, rs, ids, start, act, mask, old, rewards, adv, refl, version, len(prompts), G,
                        dict(sample=t1 - t0, reward=t2 - t1, logps=t3 - t2))


def token_advantages(batch, adv=None):
    """[N] -> [N, R]: the same advantage on every valid token of a response (or pass a ready [N, R] tensor)."""
    a = batch.advantages if adv is None else adv
    return (a[:, None].expand(-1, batch.actions.size(1)) if a.dim() == 1 else a) * batch.action_mask


def policy_loss(algo, new_logps, batch, adv_tok, clip_eps=0.2, beta=0.0):
    """GRPO = the PPO clipped surrogate with a group advantage and no critic; CISPO = sg(clip(rho)) * A * log pi."""
    if algo in ("grpo", "ppo"):
        loss = compute_ppo_policy_loss(new_logps, batch.old_logps, adv_tok, batch.action_mask, clip_eps)
    elif algo == "cispo":
        loss = compute_cispo_loss(new_logps, batch.old_logps, adv_tok, batch.action_mask, clip_eps, clip_eps)
    else:
        raise ValueError(algo)
    if beta > 0:
        loss = loss + beta * (kl_k3(new_logps, batch.ref_logps) * batch.action_mask).sum() / batch.action_mask.sum()
    return loss


def update(policy, opt, batch, algo, adv_tok, epochs=2, temperature=1.0, clip_eps=0.2, beta=0.0, max_norm=1.0):
    """Several optimisation epochs on one rollout batch; the denominator stays batch.old_logps throughout."""
    t0 = time.perf_counter()
    m = batch.action_mask.bool()
    stats = dict(clip=0.0, max_ratio=0.0, grad_norm=0.0)
    for _ in range(epochs):
        new = action_logps(policy, batch.ids, batch.start, batch.actions, temperature=temperature)
        loss = policy_loss(algo, new, batch, adv_tok, clip_eps, beta)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm); opt.step()
        with torch.no_grad():
            r = torch.exp(new - batch.old_logps)[m]
            stats["clip"] += ((r - 1).abs() > clip_eps).float().mean().item() / epochs
            stats["max_ratio"] = max(stats["max_ratio"], r.max().item())
            stats["grad_norm"] += gn.item() / epochs
    stats["train_time"] = time.perf_counter() - t0
    return stats


@torch.no_grad()
def sample_group_batched(model, prompt, G, max_new, eos_id, temperature=1.0, generator=None):
    """G responses to one prompt for any model with forward(ids, past_key_values, use_cache) -> (logits, cache):
    the prompt is prefilled G times as a batch (no cache expansion, so any cache layout works)."""
    import torch.nn.functional as F
    lg, past = model(torch.tensor([prompt] * G), use_cache=True)
    out = [[] for _ in range(G)]
    done = torch.zeros(G, dtype=torch.bool)
    for _ in range(max_new):
        nt = torch.multinomial(F.softmax(lg[:, -1].float() / temperature, -1), 1, generator=generator)
        for g in range(G):
            if not done[g]:
                out[g].append(nt[g].item())
        done |= nt[:, 0] == eos_id
        if done.all():
            break
        lg, past = model(nt, past_key_values=past, use_cache=True)
    return out
