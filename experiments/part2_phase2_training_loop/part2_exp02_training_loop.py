"""Part 2 Phase 2 / Experiment 02: MiniMind's pretraining loop mechanics on our ModernGPT.

Source: docs/english/part2_phase02_training_loop.md (Chinese: docs/chinese/part2_phase02_training_loop.md).
Data: scripts/prepare_part2_data.sh (same MiniMind subset as Part 2 Phase 1).

    sec 1   MiniMind's aligned labels + shift in the loss == Phase 1's pre-shifted dataset; mixing them double-shifts
    sec 3   gradient accumulation == one big batch (and the padding caveat); effective batch; last-group bug
    sec 4   AdamW by hand for 3 steps; two moment buffers; MiniMind's default weight_decay
    sec 5   MiniMind get_lr (warm-up + cosine to 0.1 lr): the lesson's table, figure
    sec 6   clip_grad_norm_; why unscale_ must come before clipping (GradScaler)
    sec 7   bf16 autocast on CPU: memory of an activation, dtypes, speed
    sec 8   the lesson's full train(): Phase 1 baseline vs the upgraded loop on 30k MiniMind samples
    sec 9   weights vs resume checkpoint; interrupted + resumed run == uninterrupted run (bit-exact)
    sec 10  training memory 16 bytes / parameter for fp32 AdamW
    sec 11  the five exercises
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minigpt import AlignedPretrainDataset, ModernGPT, PretrainDataset  # noqa: E402
from minigpt.train_utils import (compute_loss, get_lr, get_lr_minimind, init_weights,  # noqa: E402
                                 save_resume, save_weights)

torch.set_num_threads(16)
torch.set_printoptions(precision=4, sci_mode=False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
MINIMIND = os.path.join(TOK_DIR, "pretrain_t2t_mini_head31k.jsonl")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)
assert os.path.exists(MINIMIND), "run scripts/prepare_part2_data.sh first"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained(TOK_DIR)
V = len(tok)
lines = open(MINIMIND, encoding="utf-8").readlines()
train_path, val_path = os.path.join(OUT, "pretrain_train30k.jsonl"), os.path.join(OUT, "pretrain_val1k.jsonl")
open(train_path, "w", encoding="utf-8").writelines(lines[:30000])
open(val_path, "w", encoding="utf-8").writelines(lines[30000:31000])
CFG = dict(vocab_size=V, d_model=256, d_ff=768, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=128)

# ============================================================
header("sec 1: MiniMind's label layout (aligned labels, shift in the loss)")
aligned = AlignedPretrainDataset(train_path, tok, max_length=128)
shifted = PretrainDataset(train_path, tok, max_length=128)
xa, ya = aligned[0]
xs, ys = shifted[0]
print("aligned  :", list(xa.shape), list(ya.shape), " input == labels except PAD:", torch.equal(xa[ya != -100], ya[ya != -100]))
print("shifted  :", list(xs.shape), list(ys.shape), " (Phase 1: tokens[:-1], tokens[1:])")
assert xa.shape == ya.shape == (128,) and xs.shape == (127,)
assert torch.equal(xs, xa[:-1])
torch.manual_seed(0)
m = init_weights(ModernGPT(**CFG))
_opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
_ld = iter(DataLoader(aligned, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0)))
for _ in range(150):                                            # a briefly trained model: at init every loss is ~ln V
    _x, _y = next(_ld); compute_loss(m(_x), _y).backward(); _opt.step(); _opt.zero_grad()
m.eval()
Xa = torch.stack([aligned[i][0] for i in range(8)]); Ya = torch.stack([aligned[i][1] for i in range(8)])
Xs = torch.stack([shifted[i][0] for i in range(8)]); Ys = torch.stack([shifted[i][1] for i in range(8)])
with torch.no_grad():
    la = compute_loss(m(Xa), Ya)
    ls = F.cross_entropy(m(Xs).reshape(-1, V), Ys.reshape(-1), ignore_index=-100)
    lab = compute_loss(m(Xs), Ys)                                    # mixing the two conventions
print(f"aligned + compute_loss {la:.6f}  ==  Phase 1 shifted + plain CE {ls:.6f}")
assert torch.allclose(la, ls, atol=1e-5)
print(f"Phase 1 shifted dataset + compute_loss (double shift, position t learns t+2): {lab:.4f}  <- wrong")
assert abs(lab - la) > 0.05
lg = m(Xa)
print("shapes: logits", list(lg.shape), "-> shift_logits", list(lg[:, :-1].shape), " labels", list(Ya.shape),
      "-> shift_labels", list(Ya[:, 1:].shape))

# ============================================================
header("sec 3: gradient accumulation")
torch.manual_seed(1)
mm = init_weights(ModernGPT(**{**CFG, "n_layers": 2}))
ids = torch.randint(3, V, (32, 64))                               # no padding: every sample has 63 targets


def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


mm.zero_grad(); compute_loss(mm(ids), ids).backward(); g_big = grads(mm).clone()
mm.zero_grad()
for k in range(8):
    (compute_loss(mm(ids[4 * k:4 * k + 4]), ids[4 * k:4 * k + 4]) / 8).backward()
g_acc = grads(mm).clone()
print(f"batch 32 in one go vs 8 micro-batches of 4 with loss / 8: max |grad diff| {(g_big - g_acc).abs().max():.1e}"
      f" (grad norm {g_big.norm():.3f})")
assert torch.allclose(g_big, g_acc, atol=1e-5)
mm.zero_grad()
for k in range(8):
    compute_loss(mm(ids[4 * k:4 * k + 4]), ids[4 * k:4 * k + 4]).backward()
print(f"without dividing by 8: grad norm {grads(mm).norm():.3f} = 8 x {g_big.norm():.3f}")
assert torch.allclose(grads(mm), 8 * g_big, rtol=1e-4, atol=1e-5)

# padding caveat: different numbers of valid tokens per micro-batch
X = torch.stack([aligned[i][0] for i in range(32)]); Y = torch.stack([aligned[i][1] for i in range(32)])
valid = (Y[:, 1:] != -100).sum(1)
print(f"real MiniMind samples: valid targets per sample {valid.min().item()}..{valid.max().item()}")
mm.zero_grad(); compute_loss(mm(X), Y).backward(); g_big = grads(mm).clone()
mm.zero_grad()
for k in range(8):
    (compute_loss(mm(X[4 * k:4 * k + 4]), Y[4 * k:4 * k + 4]) / 8).backward()
g_mean = grads(mm).clone()
mm.zero_grad()
n_all = valid.sum()
for k in range(8):
    xb, yb = X[4 * k:4 * k + 4], Y[4 * k:4 * k + 4]
    lg_ = mm(xb)[:, :-1]
    F.cross_entropy(lg_.reshape(-1, V), yb[:, 1:].reshape(-1), ignore_index=-100, reduction="sum").div(n_all).backward()
g_tok = grads(mm).clone()
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
print(f"  loss/8 per micro-batch vs one big batch: relative grad diff {rel(g_mean, g_big):.3f}  (micro-batches weighted equally)")
print(f"  sum-loss / total valid tokens:           relative grad diff {rel(g_tok, g_big):.1e}  (exact)")
assert rel(g_mean, g_big) > 1e-3 and rel(g_tok, g_big) < 1e-4
for b, a, w in ((4, 8, 1), (4, 8, 4), (32, 8, 1)):
    print(f"  effective batch: micro {b} x accumulation {a} x world_size {w} = {b * a * w}")

# last-group bug: 10 micro-batches, accumulation 4 -> the final group has only 2
mm.zero_grad(); compute_loss(mm(ids[:8]), ids[:8]).backward(); g_ref = grads(mm).clone()   # 2 micro-batches of 4
mm.zero_grad()
for k in range(2):
    (compute_loss(mm(ids[4 * k:4 * k + 4]), ids[4 * k:4 * k + 4]) / 4).backward()
print(f"10 micro-batches, accumulation 4: last group has 2; dividing by 4 gives grad norm"
      f" {grads(mm).norm():.3f} = half of the true {g_ref.norm():.3f} (fix: divide by the group's real size)")
assert torch.allclose(grads(mm), 0.5 * g_ref, rtol=1e-4, atol=1e-6)

# ============================================================
header("sec 4: AdamW")
torch.manual_seed(0)
w = torch.nn.Parameter(torch.randn(6))
opt = torch.optim.AdamW([w], lr=1e-2, weight_decay=0.01)
lr, wd, b1, b2, eps = 1e-2, 0.01, 0.9, 0.999, 1e-8
theta, mt, vt = w.detach().clone(), torch.zeros(6), torch.zeros(6)
gs = [torch.randn(6) for _ in range(3)]
for t, g in enumerate(gs, 1):
    w.grad = g.clone(); opt.step()
    mt = b1 * mt + (1 - b1) * g
    vt = b2 * vt + (1 - b2) * g * g
    mh, vh = mt / (1 - b1 ** t), vt / (1 - b2 ** t)
    theta = theta - lr * (mh / (vh.sqrt() + eps) + wd * theta)
    print(f"  step {t}: max |torch - hand| = {(w.detach() - theta).abs().max():.1e}")
    assert torch.allclose(w.detach(), theta, atol=1e-6)
st = opt.state[w]
print("optimizer state per parameter:", sorted(k for k in st if k != "step"), " (m and v, same shape as the weight)")
assert {"exp_avg", "exp_avg_sq"} <= set(st) and st["exp_avg"].shape == w.shape
print("MiniMind builds optim.AdamW(model.parameters(), lr=...) without weight_decay ->",
      torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]).defaults["weight_decay"], "(PyTorch default)")

# ============================================================
header("sec 5: learning-rate schedule (MiniMind get_lr)")
lr_max, total = 5e-4, 20000
for s_ in (1, 100, 500, 1000):
    v = get_lr_minimind(s_, total, lr_max, warmup_ratio=1000 / total)
    print(f"  warm-up 1000 steps, step {s_:4d}: lr {v:.7f}")
assert abs(get_lr_minimind(1, total, lr_max, 0.05) - 5e-7) < 1e-12 and abs(get_lr_minimind(1000, total, lr_max, 0.05) - 5e-4) < 1e-12
print(f"  end of training (step {total}): {get_lr_minimind(total, total, lr_max, 0.05):.6f} = 0.1 x lr")
assert abs(get_lr_minimind(total, total, lr_max, 0.05) - 0.1 * lr_max) < 1e-12
print(f"  MiniMind default warmup_ratio 0: step 1 already uses {get_lr_minimind(1, total, lr_max, 0.0):.6f} (~peak, no warm-up)")
assert all(abs(get_lr(s_, total, lr_max, 0.05) - get_lr_minimind(s_, total, lr_max, 0.05)) < 1e-12 for s_ in range(1, total + 1, 37))
print(f"  the lesson's get_lr == MiniMind's for every step; past the end it clamps:"
      f" step {total + 5000} -> {get_lr(total + 5000, total, lr_max):.6f} vs MiniMind {get_lr_minimind(total + 5000, total, lr_max, 0.05):.6f}")

# ============================================================
header("sec 6: gradient clipping and GradScaler order")
torch.manual_seed(0)
p = torch.nn.Parameter(torch.zeros(4))
p.grad = torch.tensor([3.0, 4.0, 0.0, 12.0])                       # norm 13
pre = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)
print(f"clip_grad_norm_ returns the norm before clipping: {pre:.1f}; after: {p.grad.norm():.4f};"
      f" direction kept: {torch.allclose(p.grad, torch.tensor([3., 4., 0., 12.]) / 13, atol=1e-6)}")
assert abs(pre - 13) < 1e-5 and abs(p.grad.norm() - 1) < 1e-5
p.grad = torch.tensor([0.3, 0.4, 0.0, 0.0])
torch.nn.utils.clip_grad_norm_([p], 1.0)
assert torch.allclose(p.grad, torch.tensor([0.3, 0.4, 0.0, 0.0]))
print("a gradient already below the threshold is left unchanged")


def scaled_step(unscale_first):
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 1)
    opt_ = torch.optim.SGD(lin.parameters(), lr=1.0)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    loss_ = (lin(torch.randn(16, 8)) ** 2).mean() * 50
    scaler.scale(loss_).backward()
    if unscale_first:
        scaler.unscale_(opt_)
    norm = torch.nn.utils.clip_grad_norm_(lin.parameters(), 1.0)
    w0 = lin.weight.detach().clone()
    scaler.step(opt_); scaler.update()
    return norm.item(), (lin.weight.detach() - w0).norm().item()


n1, d1 = scaled_step(True)
n0, d0 = scaled_step(False)
print(f"GradScaler(scale 1024): unscale_ then clip -> seen norm {n1:.2f}, update size {d1:.4f}")
print(f"                        clip before unscale -> seen norm {n0:.1f} (x1024), update size {d0:.6f} (clip acted at 1/1024)")
assert abs(n0 / n1 - 1024) < 1 and d0 < d1 / 100

# ============================================================
header("sec 7: mixed precision (bf16 autocast on CPU)")
act = torch.empty(32, 512, 768)
print(f"activation [32, 512, 768]: fp32 {act.nbytes / 2**20:.0f} MiB, bf16 {act.to(torch.bfloat16).nbytes / 2**20:.0f} MiB")
assert act.nbytes == 48 * 2**20
torch.manual_seed(0)
mb = init_weights(ModernGPT(**CFG))
with torch.autocast("cpu", dtype=torch.bfloat16):
    lgb = mb(Xa)
    lossb = compute_loss(lgb, Ya)
print(f"inside autocast: logits {lgb.dtype}, loss {lossb.dtype}; parameters stay {next(mb.parameters()).dtype}")
assert lgb.dtype == torch.bfloat16 and next(mb.parameters()).dtype == torch.float32
with torch.no_grad():
    lossf = compute_loss(mb(Xa), Ya)
print(f"loss fp32 {lossf:.4f} vs bf16 autocast {lossb:.4f}")
assert abs(lossf - lossb) < 0.05
print(f"bf16 max {torch.finfo(torch.bfloat16).max:.2e}, fp16 max {torch.finfo(torch.float16).max:.0f}:"
      f" 1e-8 in fp16 -> {torch.tensor(1e-8).half().item()}, in bf16 -> {torch.tensor(1e-8).bfloat16().item():.2e}")
assert torch.tensor(1e-8).half().item() == 0 and torch.tensor(1e-8).bfloat16().item() > 0
print("fp16 underflows small gradients (hence GradScaler); bf16 has fp32's exponent range")
optb = torch.optim.AdamW(mb.parameters(), lr=1e-4)
tm = {}
for name, ctx in (("fp32", None), ("bf16 autocast", torch.bfloat16)):
    for i in range(6):
        if i == 1:
            t0 = time.perf_counter()
        if ctx:
            with torch.autocast("cpu", dtype=ctx):
                loss_ = compute_loss(mb(Xa.repeat(4, 1)), Ya.repeat(4, 1))
        else:
            loss_ = compute_loss(mb(Xa.repeat(4, 1)), Ya.repeat(4, 1))
        optb.zero_grad(); loss_.backward(); optb.step()
    tm[name] = (time.perf_counter() - t0) / 5
print(f"train step, batch 32 x 128 tokens, 16 threads: fp32 {tm['fp32'] * 1e3:.0f} ms, bf16 autocast {tm['bf16 autocast'] * 1e3:.0f} ms")

# ============================================================
header("sec 8: the lesson's train() vs the Phase 1 loop on 30k MiniMind samples")
val = AlignedPretrainDataset(val_path, tok, max_length=128)
VX = torch.stack([val[i][0] for i in range(len(val))]); VY = torch.stack([val[i][1] for i in range(len(val))])


@torch.no_grad()
def val_loss(model):
    model.eval(); tot = n = 0
    for i in range(0, len(VX), 100):
        lg_ = model(VX[i:i + 100])[:, :-1]
        y_ = VY[i:i + 100, 1:]
        tot += F.cross_entropy(lg_.reshape(-1, V), y_.reshape(-1), ignore_index=-100, reduction="sum").item()
        n += (y_ != -100).sum().item()
    model.train()
    return tot / n


def run(name, micro, accum, opt_steps, lr_max, warmup_ratio, clip, wd, bf16, schedule=True, seed=0, log_every=500):
    torch.manual_seed(seed)
    model = init_weights(ModernGPT(**CFG))
    opt_ = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=wd)
    loader = DataLoader(aligned, batch_size=micro, shuffle=True, generator=torch.Generator().manual_seed(seed), drop_last=True)
    it = iter(loader)
    hist, lrs, norms, vals = [], [], [], [(0, val_loss(model))]
    t0 = time.perf_counter()
    for step in range(1, opt_steps + 1):
        cur = get_lr(step, opt_steps, lr_max, warmup_ratio) if schedule else lr_max
        for gr in opt_.param_groups:
            gr["lr"] = cur
        tot = 0.0
        for _ in range(accum):
            try:
                xb, yb = next(it)
            except StopIteration:
                it = iter(loader); xb, yb = next(it)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                loss_ = compute_loss(model(xb), yb) / accum
            loss_.backward()
            tot += loss_.item()
        nrm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf"))
        opt_.step(); opt_.zero_grad(set_to_none=True)
        hist.append(tot); lrs.append(cur); norms.append(nrm.item())
        if step % log_every == 0 or step == opt_steps:
            vals.append((step, val_loss(model)))
            print(f"  [{name}] step {step:5d} lr {cur:.2e} grad-norm {nrm:.2f} train {sum(hist[-50:]) / len(hist[-50:]):.3f}"
                  f" held-out {vals[-1][1]:.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return model, dict(hist=hist, lrs=lrs, norms=norms, vals=vals, time=time.perf_counter() - t0)


SAMPLES = int(os.environ.get("SAMPLES", 96000))                 # same data budget for every run (~3.2 epochs)
runs = {}
print("baseline = Phase 1 loop: batch 32, constant lr 3e-4, no clipping, no weight decay, fp32, 3000 steps")
_, runs["baseline"] = run("baseline", 32, 1, SAMPLES // 32, 3e-4, 0, None, 0.0, False, schedule=False)
print("phase 2 loop: micro 8 x accumulation 4 = 32, lr 5e-4, warm-up 5% + cosine to 0.1, clip 1.0, wd 0.01, bf16 autocast")
model2, runs["phase2"] = run("phase2", 8, 4, SAMPLES // 32, 5e-4, 0.05, 1.0, 0.01, True)
print("ablation: the same with MiniMind's effective batch 32 x 8 = 256 (375 optimizer steps for the same data)")
_, runs["batch256"] = run("batch256", 32, 8, SAMPLES // 256, 5e-4, 0.05, 1.0, 0.01, True, log_every=125)
for k_, r in runs.items():
    print(f"  {k_:<9s} final held-out loss {r['vals'][-1][1]:.3f} (ppl {math.exp(r['vals'][-1][1]):.1f}),"
          f" {len(r['hist'])} optimizer steps, {r['time'] / 60:.1f} min, median grad norm {sorted(r['norms'])[len(r['norms']) // 2]:.2f}")
if SAMPLES >= 96000:
    assert runs["phase2"]["vals"][-1][1] < runs["baseline"]["vals"][-1][1]
clipped = sum(n > 1.0 for n in runs["phase2"]["norms"]) / len(runs["phase2"]["norms"])
print(f"phase 2 run: clipping was active on {clipped * 100:.0f}% of the optimizer steps")
torch.save({"model": model2.state_dict(), "config": CFG, "val_loss": runs["phase2"]["vals"][-1][1]},
           os.path.join(OUT, "part2_exp02_modern_gpt.pt"))

import json
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs/figures/part2_exp02_training_loop_hist.json"), "w") as f_:
    json.dump({"samples": SAMPLES, "runs": {k: {"hist": v["hist"], "vals": v["vals"], "norms": v["norms"]} for k, v in runs.items()}}, f_)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
x = range(1, 20001)
axes[0].plot(x, [get_lr_minimind(s_, 20000, 5e-4, 0.05) for s_ in x], label="warmup_ratio 0.05")
axes[0].plot(x, [get_lr_minimind(s_, 20000, 5e-4, 0.0) for s_ in x], "--", label="warmup_ratio 0 (MiniMind default)")
axes[0].set_title("MiniMind get_lr: warm-up + cosine to 0.1 lr"); axes[0].set_xlabel("step"); axes[0].legend(fontsize=8)
for k_, c in (("baseline", "C3"), ("phase2", "C0"), ("batch256", "C2")):
    r = runs[k_]
    frac = [s_ * (SAMPLES / len(r["hist"])) / 1000 for s_, _ in r["vals"]]
    axes[1].plot(frac, [v for _, v in r["vals"]], "o-", ms=3, color=c, label=k_)
    axes[2].plot([i * SAMPLES / len(r["hist"]) / 1000 for i in range(len(r["norms"]))], r["norms"], color=c, lw=0.6, alpha=0.7, label=k_)
axes[1].set_title("held-out loss vs samples seen"); axes[1].set_xlabel("samples seen (k)"); axes[1].set_yscale("log"); axes[1].legend(fontsize=8)
axes[2].axhline(1.0, color="grey", ls=":"); axes[2].set_yscale("log"); axes[2].set_title("grad norm before clipping (clip = 1.0)")
axes[2].set_xlabel("samples seen (k)"); axes[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "part2_exp02_training_loop.png"), dpi=120)
print("saved docs/figures/part2_exp02_training_loop.png")

# ============================================================
header("sec 9: checkpoints - weights vs resume, and an exact resume")
wpath = os.path.join(OUT, "part2_exp02_weights_fp16.pth")
save_weights(model2, wpath)
sd = torch.load(wpath, weights_only=True)
print(f"weights file: {os.path.getsize(wpath) / 2**20:.1f} MiB, dtype {next(iter(sd.values())).dtype};"
      f" written via a .tmp file + os.replace (no half-written checkpoint)")
assert not os.path.exists(wpath + ".tmp") and next(iter(sd.values())).dtype == torch.float16
small_cfg = {**CFG, "d_model": 64, "d_ff": 128, "n_heads": 4, "n_kv_heads": 2, "n_layers": 2}


def batches(epoch, seed=0):
    order = torch.randperm(len(aligned), generator=torch.Generator().manual_seed(seed + epoch))[:64 * 8]
    return [order[i:i + 8] for i in range(0, len(order), 8)]


def train_small(steps, start=0, model=None, opt_=None):
    if model is None:
        torch.manual_seed(0)
        model = init_weights(ModernGPT(**small_cfg))
        opt_ = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    bl = batches(0)
    for step in range(start, steps):
        idx = bl[step]
        xb = torch.stack([aligned[i][0] for i in idx]); yb = torch.stack([aligned[i][1] for i in idx])
        for gr in opt_.param_groups:
            gr["lr"] = get_lr(step + 1, 64, 1e-3)
        compute_loss(model(xb), yb).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_.step(); opt_.zero_grad(set_to_none=True)
    return model, opt_


full, _ = train_small(64)
half_m, half_o = train_small(32)
rpath = os.path.join(OUT, "part2_exp02_resume.pth")
save_resume(rpath, half_m, half_o, epoch=0, step=32)
ck = torch.load(rpath, weights_only=False)
print("resume checkpoint keys:", sorted(ck.keys()))
m2 = ModernGPT(**small_cfg); m2.load_state_dict(ck["model"])
o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=0.01); o2.load_state_dict(ck["optimizer"])
resumed, _ = train_small(64, start=ck["step"], model=m2, opt_=o2)
same = all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), resumed.state_dict().values()))
print(f"64 steps straight vs 32 steps + save + load + 32 steps: parameters bit-identical: {same}")
assert same
m3 = ModernGPT(**small_cfg); m3.load_state_dict(ck["model"])
o3 = torch.optim.AdamW(m3.parameters(), lr=1e-3, weight_decay=0.01)          # fresh optimizer: m, v lost
weights_only, _ = train_small(64, start=32, model=m3, opt_=o3)
diff = max((a - b).abs().max().item() for a, b in zip(full.state_dict().values(), weights_only.state_dict().values()))
print(f"resuming from weights only (AdamW m / v reset): max parameter difference {diff:.2e}")
assert diff > 1e-4

# ============================================================
header("sec 10: training memory per parameter (fp32 AdamW)")
n_p = sum(p_.numel() for p_ in model2.parameters())
opt_bytes = sum(t.numel() * t.element_size() for s_ in torch.optim.AdamW(model2.parameters()).state.values() for t in s_.values())
ob = torch.optim.AdamW(model2.parameters())
compute_loss(model2(Xa[:2]), Ya[:2]).backward(); ob.step()
pbytes = sum(p_.numel() * 4 for p_ in model2.parameters())
gbytes = sum(p_.grad.numel() * p_.grad.element_size() for p_ in model2.parameters())
sbytes = sum(t.numel() * t.element_size() for s_ in ob.state.values() for k, t in s_.items() if k != "step")
print(f"our model: {n_p:,} params -> weights {pbytes / 2**20:.1f} MiB + grads {gbytes / 2**20:.1f} MiB"
      f" + AdamW m,v {sbytes / 2**20:.1f} MiB = {(pbytes + gbytes + sbytes) / n_p:.0f} bytes / parameter")
assert (pbytes + gbytes + sbytes) == 16 * n_p
print(f"100 M parameters x 16 bytes = {100e6 * 16 / 1e9:.1f} GB before activations")

# ============================================================
header("sec 11: exercises")
print("Q1 C: 4 x 8 = 32 (sec 3)")
print("Q2 B: unscale_ first so the norm compared with 1.0 is the real gradient norm (sec 6: x1024 otherwise)")
print("Q3 B: first and second moments m, v (sec 4: exp_avg, exp_avg_sq)")
print("Q4 A: ramp the learning rate up from small values at the start (sec 5)")
print("Q5 C: model + optimizer + progress (+ scaler, RNG) (sec 9: bit-exact resume; weights only is not)")

print("\nPART2 EXP02 PASS: label shift, accumulation, AdamW, LR schedule, clipping, bf16, full loop and resume verified")
