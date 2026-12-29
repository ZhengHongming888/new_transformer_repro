"""Part 3 Phase 2 (lesson "SFT Phase 3") / Experiment 02: the SFT training loop.

Source: docs/english/part3_phase02_sft_training_loop.md (Chinese: docs/chinese/part3_phase02_sft_training_loop.md).
Needs: data from scripts/prepare_part2_data.sh and the base model outputs/minigpt_pretrained.pth (part2_exp03).

    sec 1   initialise from the pretrained checkpoint (strict load, same config)
    sec 2   why a smaller learning rate: lr 5e-5 vs 3e-4 vs 1e-5, forgetting measured on pretraining data
    sec 3   a fresh AdamW (empty state) for a new SFT run
    sec 4/5 the lesson's train step / compute_sft_loss; shapes [4,512,6400] -> [4,511,6400]; full fine-tuning
            batch-mean vs token-weighted epoch loss
    sec 6   gradient accumulation (token-weighted == one big batch)
    sec 7   bf16 autocast
    sec 8   the lesson's LambdaLR warm-up + cosine (and two pitfalls)
    sec 9   save the SFT model; resume checkpoint with scheduler -> bit-exact continuation
    sec 10  SFT from the base model vs SFT from random init; chat generations before / after
    sec 11  the five exercises
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minigpt import ModernGPT, SFTDataset  # noqa: E402
from minigpt.train_utils import init_weights  # noqa: E402

torch.set_num_threads(16)
torch.set_printoptions(precision=4, sci_mode=False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
SFT = os.path.join(TOK_DIR, "sft_t2t_mini_head20k.jsonl")
PRE = os.path.join(TOK_DIR, "pretrain_t2t_mini_head31k.jsonl")
OUT = os.path.join(ROOT, "outputs")
BASE = os.path.join(OUT, "minigpt_pretrained.pth")
FIG = os.path.join(ROOT, "docs", "figures", "part3_exp02_sft_training.png")
assert os.path.exists(SFT) and os.path.exists(BASE), "run scripts/prepare_part2_data.sh and part2_exp03 first"
STEPS = int(os.environ.get("STEPS", 1500))
CFG = dict(vocab_size=6400, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained(TOK_DIR)
V = len(tok)
lines = open(SFT, encoding="utf-8").readlines()
os.makedirs(OUT, exist_ok=True)
tr_path, va_path = os.path.join(OUT, "sft_train19k.jsonl"), os.path.join(OUT, "sft_val1k.jsonl")
open(tr_path, "w", encoding="utf-8").writelines(lines[:19000])
open(va_path, "w", encoding="utf-8").writelines(lines[19000:20000])
t0 = time.perf_counter()


def materialise(path):
    ds = SFTDataset(path, tok, max_length=512)
    xs, ys, dropped = [], [], 0
    for i in range(len(ds)):
        s_ = ds[i]
        if (s_["labels"] != -100).sum() == 0:          # the lesson's `assert valid_tokens > 0`: drop such samples
            dropped += 1
            continue
        xs.append(s_["input_ids"]); ys.append(s_["labels"])
    return torch.stack(xs), torch.stack(ys), dropped, len(ds)


TX, TY, tdrop, tn = materialise(tr_path)
VX, VY, vdrop, vn = materialise(va_path)
print(f"SFT data (lesson's SFTDataset, max_length 512): train {len(TX):,} of {tn:,} (dropped {tdrop} without labels),"
      f" val {len(VX):,} of {vn:,} (dropped {vdrop}); {time.perf_counter() - t0:.0f} s")
pre_val = [torch.tensor([tok.bos_token_id] + tok.encode(json.loads(l)["text"], add_special_tokens=False)[:510] + [tok.eos_token_id])
           for l in open(PRE, encoding="utf-8").readlines()[30000:30500]]


def compute_sft_loss(logits, labels):
    """The lesson's code."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100)


@torch.no_grad()
def sft_val(model, lesson_style=False):
    model.eval(); tot = n = 0.0; means = []
    for i in range(0, len(VX), 16):
        lg = model(VX[i:i + 16])
        y = VY[i:i + 16, 1:]
        s_ = F.cross_entropy(lg[:, :-1].reshape(-1, V), y.reshape(-1), ignore_index=-100, reduction="sum").item()
        k = (y != -100).sum().item()
        tot += s_; n += k; means.append(s_ / k)
    model.train()
    return sum(means) / len(means) if lesson_style else tot / n


@torch.no_grad()
def pre_val_loss(model):
    """Loss on 500 held-out PRETRAINING documents: measures forgetting of the base skill."""
    model.eval(); tot = n = 0.0
    for d in pre_val:
        lg = model(d[None])
        tot += F.cross_entropy(lg[0, :-1], d[1:], reduction="sum").item(); n += len(d) - 1
    model.train()
    return tot / n


def load_base():
    m = ModernGPT(**CFG)
    m.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    return m


CHAT = ["你好，请介绍一下你自己。", "中国的首都是哪里？", "1+1等于几？", "请写一句关于春天的诗。", "什么是人工智能？"]


@torch.no_grad()
def chat(model, q, n=48):
    model.eval()
    p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = torch.tensor([tok(p).input_ids])
    logits, past = model(ids, use_cache=True)
    out, stopped = [], False
    for _ in range(n):
        nt = logits[:, -1].argmax(-1, keepdim=True)
        if nt.item() == tok.eos_token_id:
            stopped = True
            break
        out.append(nt.item())
        logits, past = model(nt, past_key_values=past, use_cache=True)
    model.train()
    return tok.decode(out), stopped


# ============================================================
header("sec 1: initialise from the pretrained checkpoint")
base = load_base()
missing = base.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True), strict=True)
print("load_state_dict(strict=True):", missing, f" ({sum(p.numel() for p in base.parameters()) / 1e6:.2f} M parameters)")
try:
    ModernGPT(**{**CFG, "n_kv_heads": 8}).load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    raise SystemExit("expected a shape mismatch")
except RuntimeError as e:
    print("a different attention config (n_kv_heads 8) cannot load it:", str(e).split("\n")[1].strip()[:80])
b_sft, b_pre = sft_val(base), pre_val_loss(base)
print(f"base model before SFT: SFT val loss (assistant tokens) {b_sft:.3f}, pretraining val loss {b_pre:.3f}")
for q in CHAT[:3]:
    a, st = chat(base, q)
    print(f"  base  {q!r} -> {a[:60]!r}{'  [EOS]' if st else ''}")

# ============================================================
header("sec 4/5: one SFT step with the lesson's code, shapes, full fine-tuning")
m = load_base()
opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.01, betas=(0.9, 0.999))
print("fresh AdamW state entries before the first step:", len(opt.state), "(no moments carried over from pretraining)")
assert len(opt.state) == 0
input_ids, labels = TX[:4], TY[:4]
logits = m(input_ids)
print("input_ids", list(input_ids.shape), "-> logits", list(logits.shape), "-> shift_logits", list(logits[:, :-1].shape),
      "shift_labels", list(labels[:, 1:].shape))
assert list(logits.shape) == [4, 512, 6400]
loss = compute_sft_loss(logits, labels)
opt.zero_grad(set_to_none=True); loss.backward()
with_grad = sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
total = sum(1 for _ in m.parameters())
pre_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
w0 = m.blocks[0].attention.q_proj.weight.detach().clone()
opt.step()
print(f"loss {loss:.4f}; parameter tensors with gradient {with_grad}/{total} (full fine-tuning); grad norm before clip {pre_norm:.2f};"
      f" q_proj changed by {(m.blocks[0].attention.q_proj.weight - w0).abs().max():.2e} (about lr)")
assert with_grad == total and len(opt.state) == total

# ============================================================
header("sec 6: gradient accumulation, token-weighted")
mm = load_base()
xb, yb = TX[:16], TY[:16]
mm.zero_grad(); compute_sft_loss(mm(xb), yb).backward()
g_big = torch.cat([p.grad.flatten() for p in mm.parameters()]).clone()
n_all = (yb[:, 1:] != -100).sum()
for mode in ("mean / 8", "sum / tokens"):
    mm.zero_grad()
    for k in range(8):
        x_, y_ = xb[2 * k:2 * k + 2], yb[2 * k:2 * k + 2]
        lg = mm(x_)[:, :-1]
        if mode == "mean / 8":
            (compute_sft_loss(mm(x_), y_) / 8).backward()
        else:
            F.cross_entropy(lg.reshape(-1, V), y_[:, 1:].reshape(-1), ignore_index=-100, reduction="sum").div(n_all).backward()
    g = torch.cat([p.grad.flatten() for p in mm.parameters()])
    print(f"  micro 2 x 8 with loss {mode:<13s}: relative grad diff to batch 16 = {((g - g_big).norm() / g_big.norm()):.2e}")
print("  (SFT batches have very different numbers of assistant tokens, so only the token-weighted form is exact)")

# ============================================================
header("sec 8: the lesson's LambdaLR schedule")


def lr_lambda(step):
    warmup_steps = 100
    total_steps = 2000
    if step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


p_ = torch.nn.Parameter(torch.zeros(1))
o_ = torch.optim.AdamW([p_], lr=5e-5)
sched = LambdaLR(o_, lr_lambda=lr_lambda)
print(f"lr used by the FIRST optimizer.step(): {o_.param_groups[0]['lr']:.2e}  (lr_lambda(0) = 0: the first update does nothing)")
assert o_.param_groups[0]["lr"] == 0
for s_ in (1, 50, 100, 1050, 2000):
    print(f"  step {s_:4d}: {5e-5 * lr_lambda(s_):.3e}")
print(f"  past the end the cosine rises again: step 3000 -> {5e-5 * lr_lambda(3000):.3e} (no clamp; keep total_steps right)")
assert abs(lr_lambda(2000) - 0.1) < 1e-12 and lr_lambda(3000) > 0.5


def make_lambda(total, warmup):
    def f(step):                                   # same curve, shifted by one so the first update already learns
        step += 1
        if step <= warmup:
            return step / warmup
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))
    return f


# ============================================================
header("sec 2/7/10: SFT runs (bf16 autocast, batch 8 x 512, warm-up 5% + cosine to 0.1, clip 1.0, wd 0.01)")


def train_sft(name, model, lr, steps=STEPS, seed=0, log_every=250):
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = LambdaLR(optimizer, make_lambda(steps, max(1, steps // 20)))
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(TX), generator=g)
    hist = dict(step=[0], sft=[sft_val(model)], pre=[pre_val_loss(model)], train=[])
    t1 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        idx = order[(step - 1) * 8 % len(TX):][:8]
        if len(idx) < 8:
            idx = order[:8]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = compute_sft_loss(model(TX[idx]), TY[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step(); scheduler.step()
        hist["train"].append(loss.item())
        if step % log_every == 0 or step == steps:
            hist["step"].append(step); hist["sft"].append(sft_val(model)); hist["pre"].append(pre_val_loss(model))
            print(f"  [{name}] step {step:5d} lr {optimizer.param_groups[0]['lr']:.2e} train {sum(hist['train'][-100:]) / len(hist['train'][-100:]):.3f}"
                  f"  SFT val {hist['sft'][-1]:.3f}  pretrain val {hist['pre'][-1]:.3f}  ({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1
    return model, hist


runs = {}
print(f"{STEPS} steps x 8 = {STEPS * 8:,} samples ({STEPS * 8 / len(TX):.2f} epochs of {len(TX):,})")
runs["base lr 5e-5 (lesson)"] = train_sft("base 5e-5", load_base(), 5e-5)
runs["base lr 3e-4 (pretraining lr)"] = train_sft("base 3e-4", load_base(), 3e-4)
runs["base lr 1e-5 (MiniMind default)"] = train_sft("base 1e-5", load_base(), 1e-5)
torch.manual_seed(0)
runs["random init lr 3e-4"] = train_sft("scratch 3e-4", init_weights(ModernGPT(**CFG)), 3e-4)

print(f"\n{'run':<32s} {'SFT val':>8s} {'pretrain val':>13s} {'time':>6s}")
print(f"{'base model, no SFT':<32s} {b_sft:8.3f} {b_pre:13.3f}")
for k, (_, h) in runs.items():
    print(f"{k:<32s} {h['sft'][-1]:8.3f} {h['pre'][-1]:13.3f} {h['time'] / 60:5.1f}m")
r5, r3, r1, rs = (runs[k][1] for k in runs)
if STEPS >= 1000:
    assert r5["sft"][-1] < b_sft - 1.0                                   # SFT works
    assert rs["sft"][-1] > r3["sft"][-1] + 0.3                           # pretraining helps (same lr 3e-4)
    assert r3["sft"][-1] < r5["sft"][-1] < r1["sft"][-1]                 # at this scale a larger lr fits SFT faster
    assert r3["pre"][-1] > r5["pre"][-1]                                 # larger lr forgets more of the base skill
model = runs["base lr 3e-4 (pretraining lr)"][0]                         # best SFT val loss: saved for the next phase
lsn, tw = sft_val(model, lesson_style=True), sft_val(model)
print(f"\nlesson's epoch loss (mean of batch means) {lsn:.4f} vs token-weighted {tw:.4f} on the same val set")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for (k, (_, h)), c in zip(runs.items(), ("C0", "C3", "C2", "C7")):
    ax[0].plot(h["step"], h["sft"], "o-", ms=3, color=c, label=k)
    ax[1].plot(h["step"], h["pre"], "o-", ms=3, color=c, label=k)
for a, t in zip(ax, ("SFT validation loss (assistant tokens)", "pretraining validation loss (forgetting)")):
    a.set_title(t); a.set_xlabel("SFT step (batch 8 x 512)"); a.grid(alpha=0.3); a.legend(fontsize=8)
ax[1].axhline(b_pre, color="grey", ls=":", lw=1)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print("saved docs/figures/part3_exp02_sft_training.png")

# ============================================================
header("sec 10: chat before and after SFT")
for q in CHAT:
    a0, s0 = chat(base, q)
    a5, s5 = chat(runs["base lr 5e-5 (lesson)"][0], q)
    a1, s1 = chat(model, q)
    a2, s2 = chat(runs["random init lr 3e-4"][0], q)
    print(f"  Q: {q}")
    print(f"     base               -> {a0[:70]!r}{'  [EOS]' if s0 else ''}")
    print(f"     SFT lr 5e-5        -> {a5[:70]!r}{'  [EOS]' if s5 else ''}")
    print(f"     SFT lr 3e-4        -> {a1[:70]!r}{'  [EOS]' if s1 else ''}")
    print(f"     SFT from random    -> {a2[:70]!r}{'  [EOS]' if s2 else ''}")
stops = [chat(model, json.loads(l)["conversations"][0]["content"], 200)[1] for l in lines[19000:19050]]
stops0 = [chat(base, json.loads(l)["conversations"][0]["content"], 200)[1] for l in lines[19000:19050]]
print(f"first user turns of 50 held-out conversations: ends with <|im_end|> within 200 tokens: base {sum(stops0)}/50, SFT lr 3e-4 {sum(stops)}/50")
if STEPS >= 1000:
    assert sum(stops) > sum(stops0)

# ============================================================
header("sec 9: save the SFT model; resume with scheduler")
ck = os.path.join(OUT, "minigpt_sft.pth")
torch.save(model.state_dict(), ck)
re_ = ModernGPT(**CFG); re_.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)); re_.eval(); model.eval()
with torch.no_grad():
    assert torch.equal(re_(VX[:1]), model(VX[:1]))
print(f"saved outputs/minigpt_sft.pth ({os.path.getsize(ck) / 2**20:.1f} MiB), reload gives identical logits")
small = dict(CFG, d_model=64, d_ff=128, n_heads=4, n_kv_heads=2, n_layers=2)


def run_small(steps, start=0, state=None):
    torch.manual_seed(0)
    mdl = init_weights(ModernGPT(**small))
    o = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=0.01)
    sc = LambdaLR(o, make_lambda(40, 4))
    if state is not None:
        mdl.load_state_dict(state["model"]); o.load_state_dict(state["optimizer"]); sc.load_state_dict(state["scheduler"])
    for step in range(start, steps):
        loss_ = compute_sft_loss(mdl(TX[step * 2:step * 2 + 2, :128]), TY[step * 2:step * 2 + 2, :128])
        o.zero_grad(set_to_none=True); loss_.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        o.step(); sc.step()
    return mdl, o, sc


full, _, _ = run_small(40)
half, o_h, sc_h = run_small(20)
rp = os.path.join(OUT, "sft_resume.pth")
torch.save({"model": half.state_dict(), "optimizer": o_h.state_dict(), "scheduler": sc_h.state_dict(), "epoch": 0, "global_step": 20}, rp)
ckd = torch.load(rp, map_location="cpu", weights_only=False)
resumed, _, _ = run_small(40, start=ckd["global_step"], state=ckd)
same = all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), resumed.state_dict().values()))
print(f"resume checkpoint keys {sorted(ckd)}; 40 steps straight vs 20 + save/load + 20: bit-identical {same}")
assert same
print(f"fp32 AdamW full fine-tuning memory: 16 bytes x {sum(p.numel() for p in model.parameters()):,} params ="
      f" {16 * sum(p.numel() for p in model.parameters()) / 2**20:.0f} MiB before activations")

# ============================================================
header("sec 11: exercises")
print("Q1 B: start from the pretrained checkpoint (sec 10: at the same lr random init ends far worse)")
print("Q2 A: a smaller lr keeps more of the pretrained skill (sec 2: pretraining val loss rises most at 3e-4,"
      " though at this tiny scale 3e-4 also fits SFT best)")
print("Q3 B: a new SFT run starts with a fresh AdamW state (sec 4/5: empty state)")
print("Q4 A: accumulation lowers activation memory per micro-batch, not total compute (sec 6)")
print("Q5 B: user tokens shape the reply through attention, so they affect its gradient (Part 3 Phase 1)")

print("\nPART3 EXP02 PASS: pretrained init, learning-rate study, SFT loop, accumulation, schedule, checkpoint/resume, chat before/after")
