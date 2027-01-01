"""Part 7 Phase 6: multi-token prediction (DeepSeek-V3-style sequential MTP, and parallel heads) for MiniGPT models.

Source: docs/english/part7_phase06_mtp_speculative.md. Shapes follow DeepSeek-V3 (eh_proj [d, 2d], enorm / hnorm,
one Transformer block per depth, the main model's embedding and LM head shared) and Qwen3.6 (mtp.fc [d, 2d],
pre_fc_norm_embedding / pre_fc_norm_hidden, one full-attention + MoE layer).

    main:     h^0 = trunk(x)                      logits^0 = head(h^0_t)        predicts x_{t+1}
    depth k:  u^k_t = M_k [RMSNorm(h^{k-1}_t); RMSNorm(Emb(x_{t+k}))]
              h^k = TRM_k(u^k)  (causal over t)   logits^k = head(h^k_t)        predicts x_{t+k+1}
    loss:     L = L_main + lambda / D * sum_k L_k
At depth k only positions t < T - k have the input token x_{t+k}; the module runs on those T - k positions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modern_gpt import RMSNorm


class MTPModule(nn.Module):
    def __init__(self, d_model, block, parallel=False):
        super().__init__()
        self.parallel = parallel
        self.hnorm, self.enorm = RMSNorm(d_model), RMSNorm(d_model)
        self.proj = None if parallel else nn.Linear(2 * d_model, d_model, bias=False)   # M_k (DeepSeek eh_proj)
        self.block = block
        self.norm = RMSNorm(d_model)                                                # before the shared head

    def forward(self, h, emb_next, pos):
        u = self.hnorm(h) if self.parallel else self.proj(torch.cat([self.hnorm(h), self.enorm(emb_next)], -1))
        out = self.block(u, pos)
        return out[0] if isinstance(out, tuple) else out


def trunk(model, ids):
    """ModernGPT / MiniDeepSeek / MiniQwen main path without the final norm: hidden states [B, T, d]."""
    pos = torch.arange(ids.size(1), device=ids.device)
    x = model.token_embedding(ids)
    for blk in model.blocks:
        out = blk(x, pos)
        x = out[0] if isinstance(out, tuple) else out
    return x


def mtp_forward(model, mtp, ids):
    """-> main logits [B, T, V], list of depth-k logits [B, T - k, V] (k = 1..D)."""
    h = trunk(model, ids)
    head = lambda z, norm: model.lm_head(norm(z))
    logits = [head(h, model.final_norm)]
    T = ids.size(1)
    for k, m in enumerate(mtp, 1):
        n = T - k
        if n <= 1:
            break
        hk = m(h[:, :n], model.token_embedding(ids[:, k:k + n]), torch.arange(n, device=ids.device))
        logits.append(head(hk, m.norm))
        if not m.parallel:                                                          # sequential: depth k reads h^{k-1};
            h = hk                                                                  # parallel heads all read h^0
    return logits


def mtp_loss(model, mtp, ids, lam=0.3):
    logits = mtp_forward(model, mtp, ids)
    main = F.cross_entropy(logits[0][:, :-1].reshape(-1, logits[0].size(-1)).float(), ids[:, 1:].reshape(-1))
    depth = []
    for k, lg in enumerate(logits[1:], 1):
        tgt = ids[:, k + 1:]
        depth.append(F.cross_entropy(lg[:, :tgt.size(1)].reshape(-1, lg.size(-1)).float(), tgt.reshape(-1)))
    extra = sum(depth) / len(depth) if depth else torch.zeros(())
    return main + lam * extra, main, depth
