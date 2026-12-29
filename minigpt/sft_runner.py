"""Part 5: the SFT setup shared by every Part 5 experiment (same data, sample order and schedule as Part 3 Phase 02).

Source: docs/english/part5_phase01_project_setup.md. Data: outputs/sft_{train19k,val1k}.jsonl written by part3_exp02,
tokenised with the Part 3 SFTDataset at max_length 512, samples without any trainable label dropped; the tensors are
cached in outputs/part5_sft_512.pt.
"""

import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from .moe import aux_loss
from .sft import SFTDataset

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "outputs")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
PRE = os.path.join(TOK_DIR, "pretrain_t2t_mini_head31k.jsonl")


def load_sft_tensors(tok):
    cache = os.path.join(OUT, "part5_sft_512.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=True)
    out = {}
    for split, name in (("train", "sft_train19k.jsonl"), ("val", "sft_val1k.jsonl")):
        ds = SFTDataset(os.path.join(OUT, name), tok, max_length=512)
        xs, ys = [], []
        for i in range(len(ds)):
            s = ds[i]
            if (s["labels"] != -100).any():
                xs.append(s["input_ids"]); ys.append(s["labels"])
        out[split] = (torch.stack(xs), torch.stack(ys))
    torch.save(out, cache)
    return out


def pretrain_val_docs(tok, n=500):
    lines = open(PRE, encoding="utf-8").readlines()[30000:30000 + n]
    return [torch.tensor([tok.bos_token_id] + tok.encode(json.loads(l)["text"], add_special_tokens=False)[:510]
                         + [tok.eos_token_id]) for l in lines]


def sft_loss(logits, labels):
    """Token-mean next-token loss on assistant positions (labels aligned with input_ids, shifted here)."""
    lg, y = logits[:, :-1].float(), labels[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100)


@torch.no_grad()
def sft_val(model, VX, VY, bs=16):
    """Token-weighted SFT validation loss (the lesson's evaluate_perplexity: reduction='sum' / valid tokens)."""
    was = model.training; model.eval(); tot = n = 0.0
    for i in range(0, len(VX), bs):
        lg = model(VX[i:i + bs])[:, :-1].float(); y = VY[i:i + bs, 1:]
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum").item()
        n += (y != -100).sum().item()
    model.train(was)
    return tot / n


@torch.no_grad()
def pre_val(model, docs):
    was = model.training; model.eval(); tot = n = 0.0
    for d in docs:
        tot += F.cross_entropy(model(d[None])[0, :-1].float(), d[1:], reduction="sum").item(); n += len(d) - 1
    model.train(was)
    return tot / n


def make_lambda(total, warmup):
    """Warm-up + cosine to 0.1 (Part 3 Phase 02, shifted by one step and clamped)."""
    def f(step):
        step += 1
        if step <= warmup:
            return step / warmup
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def train_sft(name, model, X, Y, lr, steps, loss_fn=None, params=None, evals=(), log_every=250, seed=0, bs=8):
    """AdamW wd 0.01, warm-up 5% + cosine, clip 1.0, bf16 autocast; MoE aux losses are added automatically.

    loss_fn(model, x, y) -> (loss, extra dict) replaces the plain SFT loss (used for distillation).
    evals: list of (label, fn(model) -> float) evaluated at step 0 and every log_every steps."""
    torch.manual_seed(seed)
    params = [p for p in (params if params is not None else model.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sch = LambdaLR(opt, make_lambda(steps, max(1, steps // 20)))
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    hist = {"step": [0], "train": [], "trainable": sum(p.numel() for p in params)}
    for lab, fn in evals:
        hist[lab] = [fn(model)]
    t1 = time.perf_counter(); model.train()
    for step in range(1, steps + 1):
        idx = order[((step - 1) * bs) % len(X):][:bs]
        if len(idx) < bs:
            idx = order[:bs]
        x, y = X[idx], Y[idx]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            if loss_fn is None:
                loss = sft_loss(model(x), y)
            else:
                loss, _ = loss_fn(model, x, y)
        loss = loss + aux_loss(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sch.step()
        hist["train"].append(loss.item())
        if step % log_every == 0 or step == steps:
            hist["step"].append(step)
            msg = []
            for lab, fn in evals:
                hist[lab].append(fn(model)); msg.append(f"{lab} {hist[lab][-1]:.3f}")
            tr = hist["train"][-100:]
            print(f"  [{name}] step {step:5d} lr {opt.param_groups[0]['lr']:.2e} train {sum(tr) / len(tr):.3f}  "
                  + "  ".join(msg) + f"  ({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1
    return model, hist
