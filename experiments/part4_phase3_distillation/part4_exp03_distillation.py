"""Part 4 Phase 3 / Experiment 03: knowledge distillation, teacher -> student.

Source: docs/english/part4_phase03_distillation.md (Chinese: docs/chinese/part4_phase03_distillation.md).
Needs: data from scripts/prepare_part2_data.sh, outputs/minigpt_sft.pth and outputs/sft_{train19k,val1k}.jsonl (part3_exp02).

    sec 1/2  hard vs soft labels: the teacher's next-token distribution on a real prompt
    sec 4    temperature: the lesson's softmax examples, teacher entropy vs tau on SFT targets
    sec 5    KL divergence: the lesson's 0.0915 example, KL = CE - H(teacher), asymmetry
    sec 6    gradient (1/tau)(p_S - p_T), and why tau^2: gradient norm vs tau
    sec 7    F.kl_div argument order and reduction="batchmean" on [B, T, V]
    sec 8    the lesson's distillation_loss with this repo's (unshifted) labels, and the shifted version
    sec 9    teacher (5.4 M SFT model) -> student (1.3 M) runs: CE only, KD at tau 1 / 2 / 4, pure KD,
             top-32 cached teacher, + hidden-state distillation; small-data runs; MiniMind's alpha convention
    sec 11   memory: teacher / student state, logits, offline cache size
    sec 13   the five exercises
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minigpt import ModernGPT, SFTDataset  # noqa: E402
from minigpt.train_utils import get_lr, init_weights  # noqa: E402

torch.set_num_threads(16)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
OUT = os.path.join(ROOT, "outputs")
SFTW = os.path.join(OUT, "minigpt_sft.pth")
TR, VA = os.path.join(OUT, "sft_train19k.jsonl"), os.path.join(OUT, "sft_val1k.jsonl")
FIG = os.path.join(ROOT, "docs", "figures", "part4_exp03_distillation.png")
for p_ in (SFTW, TR, VA):
    assert os.path.exists(p_), f"missing {p_}: run part3_exp02 first"
STEPS = int(os.environ.get("STEPS", 1500))
T_CFG = dict(vocab_size=6400, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512)
S_CFG = dict(vocab_size=6400, d_model=128, d_ff=512, n_heads=4, n_kv_heads=1, n_layers=2, max_seq_len=512)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained(TOK_DIR)
V = len(tok)
teacher = ModernGPT(**T_CFG)
teacher.load_state_dict(torch.load(SFTW, map_location="cpu", weights_only=True))
teacher.eval().requires_grad_(False)
n_t = sum(p.numel() for p in teacher.parameters())
n_s = sum(p.numel() for p in ModernGPT(**S_CFG).parameters())
print(f"teacher: Part 3 SFT model, d_model 256, 4 layers, {n_t:,} parameters; student: d_model 128, 2 layers, {n_s:,} "
      f"({n_t / n_s:.1f}x smaller); same tokenizer, vocab {V}")

# ============================================================
header("sec 1/2: hard labels vs the teacher's soft labels")
ids = tok(tok.apply_chat_template([{"role": "user", "content": "中国的首都是哪里？"}], tokenize=False,
                                  add_generation_prompt=True) + "中国的首都是").input_ids
with torch.no_grad():
    pt = F.softmax(teacher(torch.tensor([ids]))[0, -1].float(), -1)
top = pt.topk(6)
print("prompt '...<|im_start|>assistant ... 中国的首都是' -> teacher next-token probabilities:")
for pr, t in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {tok.decode([t])!r:10s} {pr:.3f}")
print(f"  (the hard label would put 1.0 on one of them; the top-6 hold {top.values.sum():.2f} of the mass)")
print("the lesson's example: hard [1, 0, 0, 0], teacher [0.85, 0.05, 0.03, 0.07], student [0.60, 0.20, 0.10, 0.10]")

# ============================================================
header("sec 4: temperature")
for tau, z in ((1, [4.0, 2.0, 1.0]), (2, [4.0, 2.0, 1.0]), (0.5, [4.0, 2.0, 1.0])):
    print(f"  softmax({z} / {tau}) = {[round(v, 2) for v in F.softmax(torch.tensor(z) / tau, -1).tolist()]}")
assert [round(v, 2) for v in F.softmax(torch.tensor([4.0, 2.0, 1.0]), -1).tolist()] == [0.84, 0.11, 0.04]
assert [round(v, 2) for v in F.softmax(torch.tensor([2.0, 1.0, 0.5]), -1).tolist()] == [0.63, 0.23, 0.14]


def materialise(path, limit=None):
    ds = SFTDataset(path, tok, max_length=512)
    xs, ys = [], []
    for i in range(len(ds) if limit is None else limit):
        s_ = ds[i]
        if (s_["labels"] != -100).sum() > 0:
            xs.append(s_["input_ids"]); ys.append(s_["labels"])
    return torch.stack(xs), torch.stack(ys)


TX, TY = materialise(TR)
VX, VY = materialise(VA)
VX, VY = VX[:400], VY[:400]
print(f"SFT data: train {len(TX):,}, validation {len(VX)} conversations")
with torch.no_grad():
    lt = teacher(VX[:16]).float()[:, :-1]
m = VY[:16, 1:] != -100
zt = lt[m]                                                          # teacher logits at assistant target positions
print(f"teacher on {zt.size(0):,} assistant target positions:")
for tau in (1, 2, 4):
    pp = F.softmax(zt / tau, -1)
    ent = -(pp * pp.clamp_min(1e-12).log()).sum(-1).mean().item()
    print(f"  tau {tau}: mean entropy {ent:.2f} nats, top-1 prob {pp.max(-1).values.mean():.3f}, "
          f"tokens with p > 1%: {(pp > 0.01).sum(-1).float().mean():.1f}")

# ============================================================
header("sec 5: KL divergence")
P, Q = torch.tensor([0.8, 0.2]), torch.tensor([0.6, 0.4])
kl = (P * (P / Q).log()).sum().item()
print(f"D_KL([0.8, 0.2] || [0.6, 0.4]) = {kl:.4f};  D_KL(P || P) = {(P * (P / P).log()).sum().item():.1f}")
assert abs(kl - 0.0915) < 1e-4
ce = -(P * Q.log()).sum().item(); h = -(P * P.log()).sum().item()
print(f"cross entropy H(P_T, P_S) {ce:.4f} - entropy H(P_T) {h:.4f} = {ce - h:.4f} = KL: minimising KL == minimising CE "
      f"to the soft target")
print(f"not symmetric: D_KL(P_S || P_T) = {(Q * (Q / P).log()).sum().item():.4f}")

# ============================================================
header("sec 6: gradient and the tau^2 factor")
torch.manual_seed(0)
stud0 = init_weights(ModernGPT(**S_CFG))
with torch.no_grad():
    ls0 = stud0(VX[:16]).float()[:, :-1][m]
for tau in (1.0, 2.0):
    z = ls0[:4].clone().requires_grad_(True)
    pT = F.softmax(zt[:4] / tau, -1)
    F.kl_div(F.log_softmax(z / tau, -1), pT, reduction="sum").backward()
    an = (F.softmax(z.detach() / tau, -1) - pT) / tau
    print(f"  tau {tau}: autograd dKL/dz_S == (1/tau)(p_S - p_T): max diff {(z.grad - an).abs().max().item():.1e}")
    assert (z.grad - an).abs().max() < 1e-6
print(f"{'tau':>5s} {'|grad| KL':>11s} {'|grad| tau^2 KL':>16s}   (student at init vs teacher, per position)")
g_rows = {}
for tau in (1.0, 2.0, 4.0, 8.0, 32.0, 128.0, 512.0):
    z = ls0.clone().requires_grad_(True)
    F.kl_div(F.log_softmax(z / tau, -1), F.softmax(zt / tau, -1), reduction="batchmean").backward()
    g = z.grad.norm(dim=-1).mean().item() * z.size(0)
    g_rows[tau] = g
    print(f"{tau:5.0f} {g:11.2e} {g * tau ** 2:16.4f}")
spread = (zt.max(-1).values - zt.median(-1).values).mean().item()
print(f"tau^2 * |grad| levels off only once tau >> the logit spread (teacher max - median logit = {spread:.1f} on average): "
      f"the 1/tau^2 rule is the high-temperature limit; at tau 2-4 the gradient falls faster than 1/tau^2")
assert abs(g_rows[512.0] * 512 ** 2 / (g_rows[128.0] * 128 ** 2) - 1) < 0.05
zc = zt[:64] + 0.3 * torch.randn_like(zt[:64])                       # a student close to the teacher
for tau in (1.0, 4.0):
    z = zc.clone().requires_grad_(True)
    F.kl_div(F.log_softmax(z / tau, -1), F.softmax(zt[:64] / tau, -1), reduction="batchmean").backward()
    g = z.grad.norm(dim=-1).mean().item() * 64
    print(f"  student near the teacher, tau {tau:.0f}: |grad| {g:.4f}, x tau^2 {g * tau ** 2:.4f}")

# ============================================================
header("sec 7: F.kl_div argument order and batchmean")
logS = F.log_softmax(ls0[:8], -1); pT = F.softmax(zt[:8], -1)
manual = (pT * (pT.log() - logS)).sum(-1).mean().item()
right = F.kl_div(logS, pT, reduction="batchmean").item()
wrong = F.kl_div(pT.log(), logS.exp(), reduction="batchmean").item()
print(f"manual D_KL(P_T || P_S) {manual:.4f};  F.kl_div(student_log_probs, teacher_probs) {right:.4f};  "
      f"swapped arguments {wrong:.4f} (= D_KL(P_S || P_T), a different objective)")
assert abs(manual - right) < 1e-4
with torch.no_grad():
    lt3, ls3 = teacher(VX[:2]).float(), stud0(VX[:2]).float()
bm = F.kl_div(F.log_softmax(ls3, -1), F.softmax(lt3, -1), reduction="batchmean").item()
per_tok = F.kl_div(F.log_softmax(ls3, -1), F.softmax(lt3, -1), reduction="none").sum(-1).mean().item()
print(f"on [2, 512, 6400]: batchmean {bm:.1f} = sum / B; per-token mean {per_tok:.3f}; ratio {bm / per_tok:.0f} = T")
assert abs(bm / per_tok - 512) < 1

# ============================================================
header("sec 8: the lesson's distillation_loss and this repo's labels")


def lesson_distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7):     # the lesson's code
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    valid_mask = labels != -100
    kd_loss = (kd_loss * valid_mask).sum() / valid_mask.sum().clamp_min(1)
    kd_loss = kd_loss * temperature ** 2
    ce_loss = F.cross_entropy(student_logits.reshape(-1, student_logits.size(-1)), labels.reshape(-1), ignore_index=-100)
    total_loss = alpha * kd_loss + (1 - alpha) * ce_loss
    return total_loss, kd_loss, ce_loss


def distill_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7, topk=None):
    """The same loss for UNSHIFTED labels (SFTDataset): shift once, token-weighted, optional top-k teacher."""
    s, t, y = student_logits[:, :-1].float(), teacher_logits[:, :-1].float(), labels[:, 1:]
    mask = y != -100
    s, t = s[mask], t[mask]                                         # [N, V] at assistant target positions
    log_ps = F.log_softmax(s / temperature, -1)
    if topk is None:
        p_t = F.softmax(t / temperature, -1)
        kd = (p_t * (p_t.clamp_min(1e-12).log() - log_ps)).sum(-1).mean()
    else:                                                            # only the teacher's top-k kept (an offline cache)
        v, ix = t.topk(topk, -1)
        p_t = F.softmax(v / temperature, -1)
        kd = (p_t * (p_t.log() - log_ps.gather(-1, ix))).sum(-1).mean()
    kd = kd * temperature ** 2
    ce = F.cross_entropy(s, y[mask])
    return alpha * kd + (1 - alpha) * ce, kd, ce


with torch.no_grad():
    lt8 = teacher(VX[:8]).float()
    _, _, ce_lesson = lesson_distillation_loss(lt8, lt8, VY[:8])
    _, kd_self, ce_shift = distill_loss(lt8, lt8, VY[:8])
print(f"teacher scored against itself: the lesson's CE with SFTDataset labels (not shifted) {ce_lesson:.3f}, "
      f"shifted {ce_shift:.3f}; KD(teacher, teacher) {kd_self:.1e}")
assert ce_lesson > ce_shift + 3
print("the lesson's code assumes labels that are already shifted; SFTDataset (Part 3) and MiniMind keep them aligned with "
      "input_ids and shift inside the loss")

# ============================================================
header("sec 9: teacher -> student training")


@torch.no_grad()
def evaluate(student):
    student.eval(); ce_s = kl_s = agree = n_ = 0.0
    for i in range(0, len(VX), 16):
        s = student(VX[i:i + 16]).float()[:, :-1]; t = teacher(VX[i:i + 16]).float()[:, :-1]
        y = VY[i:i + 16, 1:]; mk = y != -100
        s, t = s[mk], t[mk]
        ce_s += F.cross_entropy(s, y[mk], reduction="sum").item()
        pt_ = F.softmax(t, -1)
        kl_s += (pt_ * (pt_.clamp_min(1e-12).log() - F.log_softmax(s, -1))).sum().item()
        agree += (s.argmax(-1) == t.argmax(-1)).sum().item(); n_ += mk.sum().item()
    student.train()
    return ce_s / n_, kl_s / n_, agree / n_


def hidden_states(model, x):
    hs = []
    hooks = [b.register_forward_hook(lambda mod, inp, out: hs.append(out)) for b in model.blocks]
    logits = model(x)
    for hk in hooks:
        hk.remove()
    return logits, hs


def train(name, alpha, tau, data=None, topk=None, hidden=0.0, steps=STEPS, seed=0, log_every=500):
    X, Y = data if data is not None else (TX, TY)
    torch.manual_seed(seed)
    student = init_weights(ModernGPT(**S_CFG))
    proj = nn.Linear(256, 128, bias=False) if hidden else None      # teacher hidden 256 -> student 128 (trainable)
    params = list(student.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    hist = dict(step=[0], ce=[], kl=[], agree=[])
    c0 = evaluate(student); hist["ce"].append(c0[0]); hist["kl"].append(c0[1]); hist["agree"].append(c0[2])
    t1 = time.perf_counter(); student.train(); tt = 0.0
    for step in range(1, steps + 1):
        idx = order[((step - 1) * 8) % len(X):][:8]
        if len(idx) < 8:
            idx = order[:8]
        x, y = X[idx], Y[idx]
        for g in opt.param_groups:
            g["lr"] = get_lr(step, steps, 1e-3, 0.05)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ta = time.perf_counter()
            with torch.no_grad():
                if hidden:
                    t_logits, t_h = hidden_states(teacher, x)
                else:
                    t_logits = teacher(x) if alpha > 0 else None
            tt += time.perf_counter() - ta
            if hidden:
                s_logits, s_h = hidden_states(student, x)
            else:
                s_logits = student(x)
        if alpha > 0:
            loss, kd, ce = distill_loss(s_logits, t_logits, y, temperature=tau, alpha=alpha, topk=topk)
        else:
            sl, yl = s_logits[:, :-1].float(), y[:, 1:]
            loss = ce = F.cross_entropy(sl.reshape(-1, V), yl.reshape(-1), ignore_index=-100)
        if hidden:                                                   # teacher layers 2, 4 -> student layers 1, 2
            hl = sum(F.mse_loss(s_h[j].float(), proj(t_h[2 * j + 1].float())) for j in range(2))
            loss = loss + hidden * hl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % log_every == 0 or step == steps:
            c = evaluate(student)
            hist["step"].append(step); hist["ce"].append(c[0]); hist["kl"].append(c[1]); hist["agree"].append(c[2])
            extra = f" |proj| {proj.weight.norm():.2f} |h_S| {s_h[-1].float().norm(dim=-1).mean():.2f}" if hidden else ""
            print(f"  [{name}] step {step:5d} val CE {c[0]:.3f} KL(T||S) {c[1]:.3f} agree {c[2]:.1%}{extra} "
                  f"({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1; hist["teacher_time"] = tt
    return student, hist


small = (TX[:1000], TY[:1000])
RUNS = [("CE only (alpha 0)", dict(alpha=0.0, tau=1.0)),
        ("KD alpha 0.7 tau 2 (lesson)", dict(alpha=0.7, tau=2.0)),
        ("KD alpha 0.7 tau 1", dict(alpha=0.7, tau=1.0)),
        ("KD alpha 0.7 tau 4", dict(alpha=0.7, tau=4.0)),
        ("pure KD alpha 1 tau 2", dict(alpha=1.0, tau=2.0)),
        ("KD tau 2, teacher top-32 only", dict(alpha=0.7, tau=2.0, topk=32)),
        ("KD tau 2 + hidden-state MSE", dict(alpha=0.7, tau=2.0, hidden=1.0)),
        ("1k data: CE only", dict(alpha=0.0, tau=1.0, data=small)),
        ("1k data: KD alpha 0.7 tau 2", dict(alpha=0.7, tau=2.0, data=small))]
runs = {}
for name, kw in RUNS:
    runs[name] = train(name, **kw)
tce, tkl, _ = evaluate(teacher)
print(f"\nteacher: val CE {tce:.3f}")
print(f"{'student run':<34s} {'val CE':>7s} {'KL(T||S)':>9s} {'top-1 agree':>11s} {'min':>5s} {'teacher fwd':>11s}")
for k, (_, h) in runs.items():
    print(f"{k:<34s} {h['ce'][-1]:7.3f} {h['kl'][-1]:9.3f} {h['agree'][-1]:11.1%} {h['time'] / 60:5.1f} "
          f"{h['teacher_time'] / max(h['time'], 1e-9):10.0%}")
H = {k: h for k, (_, h) in runs.items()}
if STEPS >= 1000:
    assert H["KD alpha 0.7 tau 2 (lesson)"]["kl"][-1] < H["CE only (alpha 0)"]["kl"][-1]           # KD matches the teacher better
    assert H["1k data: KD alpha 0.7 tau 2"]["ce"][-1] < H["1k data: CE only"]["ce"][-1]             # KD helps most with little data

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for (k, h), c in zip(H.items(), ("k", "C0", "C1", "C2", "C3", "C4", "C5", "C7", "C6")):
    ls_ = "--" if k.startswith("1k") else "-"
    ax[0].plot(h["step"], h["ce"], ls_, marker="o", ms=3, color=c, label=k)
    ax[1].plot(h["step"], h["kl"], ls_, marker="o", ms=3, color=c, label=k)
ax[0].axhline(tce, color="grey", ls=":", lw=1, label="teacher")
ax[0].set_ylim(1.5, 6.5); ax[1].set_ylim(0, 4)
for a, t in zip(ax, ("student validation CE (assistant tokens)", "KL(teacher || student) on validation")):
    a.set_title(t); a.set_xlabel("step (batch 8 x 512)"); a.grid(alpha=0.3); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print("saved docs/figures/part4_exp03_distillation.png")

print("MiniMind train_distillation.py: loss = alpha * CE + (1 - alpha) * KD with alpha 0.5, temperature 1.5, KD on the "
      "rows of the loss mask (batchmean over [N, V] = per token); the lesson writes alpha * KD + (1 - alpha) * CE: same "
      "family, opposite meaning of alpha")

# ============================================================
header("sec 11: memory")
MiB = 2 ** 20
print(f"teacher bf16 weights {n_t * 2 / MiB:.1f} MiB, no gradients / optimizer; student fp32 weights + grads + AdamW "
      f"{n_s * 16 / MiB:.1f} MiB")
print(f"logits [8, 512, 6400] in bf16: {8 * 512 * 6400 * 2:,} bytes = {8 * 512 * 6400 * 2 / MiB:.0f} MiB each "
      f"(teacher and student)")
n_tok = (TY[:, 1:] != -100).sum().item()
print(f"offline teacher cache for {len(TX):,} conversations ({n_tok:,} assistant targets): full bf16 logits at every "
      f"position {len(TX) * 512 * 6400 * 2 / 2 ** 30:.0f} GiB, at assistant targets only {n_tok * 6400 * 2 / 2 ** 30:.1f} GiB, "
      f"top-32 (bf16 value + int16 id) {n_tok * 32 * 4 / 2 ** 30:.2f} GiB")
with torch.no_grad():
    t = time.perf_counter(); teacher(TX[:8]); t_inf = time.perf_counter() - t
tg = ModernGPT(**T_CFG); tg.load_state_dict(teacher.state_dict())
t = time.perf_counter(); F.cross_entropy(tg(TX[:8])[:, :-1].reshape(-1, V), TX[:8, 1:].reshape(-1)).backward()
print(f"teacher [8, 512]: no_grad forward {t_inf:.2f} s vs forward + backward {time.perf_counter() - t:.2f} s")

# ============================================================
header("sec 13: exercises")
print("Q1 A: the teacher supplies soft probability distributions; only the student is updated")
print("Q2 B: soft labels carry the relative probabilities of the other candidates (sec 1/4)")
print("Q3 B: in F.kl_div(input, target) the target is the teacher probability (sec 7)")
print("Q4 A: tau^2 offsets the ~1/tau^2 shrink of the gradient at high temperature (sec 6: exact only for tau >> logit spread)")
print("Q5 B: no_grad: no teacher gradients and no saved backward graph (sec 11)")
print("\nPART4 EXP03 PASS: soft labels, temperature, KL, tau^2, kl_div order, label shift, teacher -> student runs, memory")
