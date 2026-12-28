"""Part 2 Phase 2 training utilities (MiniMind trainer/train_pretrain.py + trainer_utils.py, adapted)."""

import math
import os

import torch
import torch.nn.functional as F


def compute_loss(logits, labels):
    """Next-token loss for ALIGNED labels: logits at position t predict labels at t+1."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


def get_lr_minimind(current_step, total_steps, lr, warmup_ratio=0.0):
    """MiniMind trainer_utils.get_lr, verbatim: linear warm-up, then cosine from lr down to 0.1 * lr."""
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


def get_lr(step, total_steps, max_lr, warmup_ratio=0.05):
    """The lesson's version: same curve, with progress clamped to [0, 1]."""
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return max_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def init_weights(model, std=0.02):
    """N(0, std) for Linear / Embedding (MiniMind / GPT-2 style); see Part 2 Phase 1."""
    for m in model.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
            torch.nn.init.normal_(m.weight, std=std)
    return model


def save_weights(model, path):
    """Inference weights only, fp16, written atomically (tmp file + os.replace) like MiniMind."""
    tmp = path + ".tmp"
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, tmp)
    os.replace(tmp, path)


def save_resume(path, model, optimizer, epoch, step, scaler=None, **extra):
    """Everything needed to continue training exactly: model, optimizer moments, progress, RNG."""
    data = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "step": step,
            "rng_cpu": torch.get_rng_state(), **extra}
    if scaler is not None:
        data["scaler"] = scaler.state_dict()
    tmp = path + ".tmp"
    torch.save(data, tmp)
    os.replace(tmp, path)
