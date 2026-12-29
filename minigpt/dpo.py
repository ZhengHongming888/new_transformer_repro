"""Part 6 Phase 1 (lesson Phases 1 + 2): preference data, sequence log-probabilities, DPO loss, a Bradley-Terry reward model.

Source: docs/english/part6_phase01_preference_dpo.md. Labels follow Part 3: aligned with input_ids, -100 outside
the assistant reply (minigpt.sft.generate_labels), shifted once inside get_batch_log_probs.
"""

import json
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sft import generate_labels  # noqa: F401  (Part 3 behaviour, keep_truncated=False)


def reply_labels(ids, header):
    """Label every token after the (last) assistant header up to and including EOS, or up to the truncation point
    (MiniMind's DPODataset does the same; Part 3's generate_labels gives a truncated reply no labels at all)."""
    lab = [-100] * len(ids)
    for i in range(len(ids) - len(header), -1, -1):
        if ids[i:i + len(header)] == header:
            lab[i + len(header):] = ids[i + len(header):]
            break
    return lab


def encode_pair(tok, sample, max_length=512, keep_truncated=True):
    """chosen / rejected conversations -> (ids, labels) each, or None if a reply has no label."""
    header = tok(tok.bos_token + "assistant\n", add_special_tokens=False).input_ids
    eos = tok(tok.eos_token, add_special_tokens=False).input_ids
    out = []
    for key in ("chosen", "rejected"):
        full = tok(tok.apply_chat_template(sample[key], tokenize=False, add_generation_prompt=False)).input_ids
        ids = full[:max_length]
        if keep_truncated:
            lab = reply_labels(ids, header)
        else:
            lab = generate_labels(ids, header, eos)
        if all(l == -100 for l in lab):
            return None
        pad = max_length - len(ids)
        out.append((ids + [tok.pad_token_id] * pad, lab + [-100] * pad))
    return out


def load_preference_tensors(tok, path, max_length=512, n_val=1000, seed=0, keep_truncated=True):
    """Shuffle (seeded), split, encode; returns dict split -> (chosen_ids, chosen_labels, rejected_ids, rejected_labels)."""
    lines = open(path, encoding="utf-8").readlines()
    random.Random(seed).shuffle(lines)
    splits = {"val": lines[:n_val], "train": lines[n_val:]}
    res, dropped = {}, {}
    for name, ls in splits.items():
        cols = [[], [], [], []]
        drop = 0
        for l in ls:
            e = encode_pair(tok, json.loads(l), max_length, keep_truncated)
            if e is None:
                drop += 1
                continue
            (ci, cl), (ri, rl) = e
            for c, v in zip(cols, (ci, cl, ri, rl)):
                c.append(v)
        res[name] = tuple(torch.tensor(c) for c in cols)
        dropped[name] = (drop, len(ls))
    return res, dropped


def get_batch_log_probs(logits, labels, average=False):
    """The lesson's code: [B, T, V] logits + aligned labels -> [B] summed log-prob of the labelled tokens."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    valid_mask = shift_labels != -100
    safe_labels = shift_labels.masked_fill(~valid_mask, 0)
    token_log_probs = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * valid_mask
    s = token_log_probs.sum(dim=-1)
    return s / valid_mask.sum(-1).clamp_min(1) if average else s


def compute_dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """The lesson's code; also returns the per-pair margin beta * (chosen log-ratio - rejected log-ratio)."""
    chosen_log_ratio = policy_chosen_logps - ref_chosen_logps
    rejected_log_ratio = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_log_ratio - rejected_log_ratio)
    loss = -F.logsigmoid(logits).mean()
    return loss, logits


class RewardModel(nn.Module):
    """Bradley-Terry reward model: a ModernGPT backbone + a scalar head on the hidden state of the last labelled token."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.final_norm.weight.numel(), 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self._h = None
        backbone.final_norm.register_forward_hook(lambda m, i, o: setattr(self, "_h", o))

    def forward(self, ids, labels):
        self.backbone(ids)
        last = (labels != -100).long().cumsum(1).argmax(1)          # index of the last labelled token (the EOS)
        h = self._h[torch.arange(ids.size(0)), last]
        return self.head(h.float()).squeeze(-1)                     # [B]
