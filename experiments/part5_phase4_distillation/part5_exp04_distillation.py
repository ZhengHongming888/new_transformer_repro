"""Part 5 Phase 4 / Experiment 04: teacher-student knowledge distillation, implemented in the project.

Source: docs/english/part5_phase04_distillation.md (Chinese: docs/chinese/part5_phase04_distillation.md).
Needs: outputs/minigpt_sft.pth and outputs/sft_{train19k,val1k}.jsonl (part3_exp02).
Writes: outputs/part5_student.pth (used by part5_exp05).

    sec 1   teacher (Part 3 SFT model, d_model 256) and student (d_model 128, 4 layers): hidden vs logits shapes
    sec 2   CE vs soft targets: the lesson's cat / dog example; its temperature chart vs the real softmax
    sec 3   F.kl_div argument order
    sec 4   the lesson's distillation_loss (now with the causal shift) == this repo's loss; teacher vs itself
    sec 5   teacher.eval() vs torch.no_grad(): dropout targets and the saved autograd graph
    sec 6   shape trace [8, 512, V] -> [8, 511, V] -> KL [8, 511] -> masked mean
    sec 7   memory of an SFT step vs a distillation step (saved activations, logits)
    sec 8   hidden-state distillation with a student -> teacher projection W_P
    sec 9   student runs (3000 steps): CE only, KD tau 2 (lesson), KD tau 1, KD tau 1 + hidden; chat stop rate
    sec 10  the four exercises
"""

import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, CKPT, STUDENT, build_model, count_parameters, load_checkpoint  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, pre_val, pretrain_val_docs, sft_loss, sft_val, train_sft  # noqa: E402
from minigpt.train_utils import init_weights  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
STEPS = int(os.environ.get("STEPS", 3000))
assert os.path.exists(CKPT["sft"])


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7):     # the lesson's code (Part 5)
    student_logits = student_logits[:, :-1, :]                     # causal LM shift
    teacher_logits = teacher_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    kd_per_token = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    valid_mask = (shift_labels != -100)
    kd_loss = (kd_per_token * valid_mask).sum() / valid_mask.sum().clamp_min(1)
    kd_loss = kd_loss * (temperature ** 2)
    ce_loss = F.cross_entropy(student_logits.reshape(-1, student_logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100)
    total_loss = (alpha * kd_loss + (1 - alpha) * ce_loss)
    return total_loss, kd_loss, ce_loss


def kd_masked(s_logits, t_logits, labels, tau, alpha):
    """Same loss, computed only at assistant positions (no [B, T, V] softmax over masked positions)."""
    s, t, y = s_logits[:, :-1].float(), t_logits[:, :-1].float(), labels[:, 1:]
    m = y != -100
    s, t = s[m], t[m]
    p_t = F.softmax(t / tau, -1)
    kd = (p_t * (p_t.clamp_min(1e-12).log() - F.log_softmax(s / tau, -1))).sum(-1).mean() * tau ** 2
    ce = F.cross_entropy(s, y[m])
    return alpha * kd + (1 - alpha) * ce, kd, ce


tok = AutoTokenizer.from_pretrained("data/minimind")
D = load_sft_tensors(tok)
TX, TY = D["train"]; VX, VY = D["val"]
docs = pretrain_val_docs(tok)
teacher = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"]).eval()
for p in teacher.parameters():
    p.requires_grad = False

# ============================================================
header("sec 1: teacher and student")
torch.manual_seed(0)
st = init_weights(build_model(STUDENT)).eval()                       # N(0, 0.02), untrained
print(f"{'':10s} {'d_model':>8s} {'layers':>7s} {'heads':>6s} {'kv heads':>9s} {'d_ff':>6s} {'params':>11s}")
for name, cfg, m in (("teacher", BASE, teacher), ("student", STUDENT, st)):
    print(f"{name:10s} {cfg.d_model:>8d} {cfg.n_layers:>7d} {cfg.n_heads:>6d} {cfg.n_kv_heads:>9d} {cfg.d_ff:>6d} "
          f"{count_parameters(m)['total']:>11,}")
print("(the lesson's pair is 512 / 8 layers -> 256 / 4 layers; here the Part 3 model is the teacher, half its width the student)")
hs = {}
for name, m in (("teacher", teacher), ("student", st)):
    m.final_norm.register_forward_hook(lambda mod, i, o, n=name: hs.__setitem__(n, o.shape))
with torch.no_grad():
    lt, ls = teacher(TX[:8]), st(TX[:8])
print(f"hidden: teacher {list(hs['teacher'])}, student {list(hs['student'])}; logits: teacher {list(lt.shape)}, "
      f"student {list(ls.shape)} -> comparable on the vocabulary dimension")

# ============================================================
header("sec 2: CE vs soft targets")
ps = torch.tensor([0.60, 0.20, 0.10, 0.10]); pt = torch.tensor([0.55, 0.35, 0.05, 0.05])
print(f"tokens [cat, dog, apple, car]; student {ps.tolist()}, teacher {pt.tolist()}")
print(f"  CE with the hard label 'cat': -log 0.60 = {-ps[0].log():.3f}; it says nothing about dog vs apple")
print(f"  KL(teacher || student) = {(pt * (pt / ps).log()).sum():.4f}: the student is pushed to raise dog ({ps[1]:.2f} -> {pt[1]:.2f}) "
      f"and lower apple / car")
p1 = torch.tensor([0.70, 0.20, 0.07, 0.03])
p3 = F.softmax(p1.log() / 3, -1)
print(f"  the lesson's temperature chart: T 1 {p1.tolist()} -> T 3 drawn as [0.4, 0.3, 0.18, 0.12]; the real softmax(log p / 3) "
      f"= {[round(v, 2) for v in p3.tolist()]} (the chart is illustrative)")

# ============================================================
header("sec 3: F.kl_div argument order")
a = F.kl_div(ps.log(), pt, reduction="sum").item(); b = F.kl_div(pt.log(), ps, reduction="sum").item()
print(f"F.kl_div(student_log_probs, teacher_probs) = {a:.4f} = KL(T || S);  swapped = {b:.4f} = KL(S || T)")
assert abs(a - (pt * (pt / ps).log()).sum().item()) < 1e-6

# ============================================================
header("sec 4: the lesson's distillation_loss (with the shift)")
with torch.no_grad():
    l1 = distillation_loss(ls, lt, TY[:8])
    l2 = kd_masked(ls, lt, TY[:8], 2.0, 0.7)
    self_ = distillation_loss(lt, lt, TY[:8])
print(f"lesson: total {l1[0]:.4f}, KD {l1[1]:.4f}, CE {l1[2]:.4f};  masked implementation: total {l2[0]:.4f}, KD {l2[1]:.4f}, CE {l2[2]:.4f}")
assert abs(l1[0] - l2[0]) < 1e-3
print(f"teacher against itself: KD {self_[1]:.1e}, CE {self_[2]:.3f} (the Part 4 version without the shift gave 8.5)")
assert self_[2] < 3

# ============================================================
header("sec 5: teacher.eval() vs torch.no_grad()")
torch.manual_seed(0)
dt = ModernGPT(**BASE.model_kwargs()); dt.load_state_dict(teacher.state_dict())
for blk in dt.blocks:                                              # a teacher with dropout 0.1 (the lesson's config)
    blk.mlp = nn.Sequential(blk.mlp, nn.Dropout(0.1))
x = TX[:2]
with torch.no_grad():
    dt.train(); d1, d2 = dt(x), dt(x)
    dt.eval(); e1, e2 = dt(x), dt(x)
print(f"dropout teacher in train mode: two calls differ by {(d1 - d2).abs().max():.2f} (noisy targets); in eval mode {(e1 - e2).abs().max():.1e}")
assert (d1 - d2).abs().max() > 0.1 and (e1 - e2).abs().max() == 0


def saved_bytes(fn):
    tot = [0]

    def pack(t):
        tot[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return tot[0]


tg = ModernGPT(**BASE.model_kwargs()); tg.load_state_dict(teacher.state_dict()); tg.eval()
print(f"teacher forward [2, 512], eval() only (parameters still require grad): {saved_bytes(lambda: tg(x)) / 2 ** 20:.0f} MiB "
      f"saved for backward; with torch.no_grad(): {saved_bytes(lambda: torch.no_grad()(tg)(x)) / 2 ** 20:.0f} MiB")

# ============================================================
header("sec 6: shape trace")
y = TY[:8]
print(f"logits {list(lt.shape)} -> shifted {list(lt[:, :-1].shape)}, labels {list(y[:, 1:].shape)}; KL per token "
      f"{list(F.kl_div(F.log_softmax(ls[:, :-1], -1), F.softmax(lt[:, :-1], -1), reduction='none').sum(-1).shape)}; "
      f"valid tokens {(y[:, 1:] != -100).sum().item():,} of {y[:, 1:].numel():,}")

# ============================================================
header("sec 7: memory, SFT step vs distillation step ([8, 512], bf16 autocast)")
sm = init_weights(build_model(STUDENT)); sm.train()
xb, yb = TX[:8], TY[:8]


def sft_step():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        sft_loss(sm(xb), yb)


def kd_step(lesson=True):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.no_grad():
            t = teacher(xb)
        s = sm(xb)
        (distillation_loss(s, t, yb) if lesson else kd_masked(s, t, yb, 2.0, 0.7))


b_sft, b_kd, b_kdm = saved_bytes(sft_step), saved_bytes(kd_step), saved_bytes(lambda: kd_step(False))
print(f"activations saved for backward: SFT {b_sft / 2 ** 20:.0f} MiB, distillation (lesson's loss over all positions) "
      f"{b_kd / 2 ** 20:.0f} MiB, distillation at assistant positions only {b_kdm / 2 ** 20:.0f} MiB")
print(f"one [8, 512, 6400] logits tensor: bf16 {8 * 512 * 6400 * 2 / 2 ** 20:.0f} MiB, fp32 {8 * 512 * 6400 * 4 / 2 ** 20:.0f} MiB; "
      f"teacher weights bf16 {count_parameters(teacher)['total'] * 2 / 2 ** 20:.1f} MiB")
for name, f in (("SFT step", sft_step), ("KD step (lesson loss)", kd_step), ("KD step (masked loss)", lambda: kd_step(False))):
    f(); t = time.perf_counter()
    for _ in range(3):
        f()
    print(f"  forward + loss, {name:22s}: {(time.perf_counter() - t) / 3 * 1000:.0f} ms")

# ============================================================
header("sec 8: hidden-state distillation, student -> teacher projection")
proj = nn.Linear(STUDENT.d_model, BASE.d_model, bias=False)                # W_P: [256, 128] as nn.Linear(128, 256)
print(f"H_T {[8, 512, BASE.d_model]}, H_S {[8, 512, STUDENT.d_model]}; W_P {list(proj.weight.shape)} -> H_S W_P^T "
      f"{[8, 512, BASE.d_model]}; layer mapping teacher block i -> student block i (both have 4)")


def block_outputs(model, x):
    outs = []
    hk = [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in model.blocks]
    lg = model(x)
    for h in hk:
        h.remove()
    return lg, outs


# ============================================================
header("sec 9: student runs (3000 steps x batch 8 x 512, lr 1e-3, warm-up 5% + cosine)")
evals = [("SFT val", lambda m: sft_val(m, VX, VY)), ("pretrain val", lambda m: pre_val(m, docs))]


@torch.no_grad()
def agree_kl(m):
    m.eval(); kl = ag = n = 0.0
    for i in range(0, 320, 16):
        s, t = m(VX[i:i + 16])[:, :-1].float(), teacher(VX[i:i + 16])[:, :-1].float()
        mk = VY[i:i + 16, 1:] != -100
        s, t = s[mk], t[mk]
        pt_ = F.softmax(t, -1)
        kl += (pt_ * (pt_.clamp_min(1e-12).log() - F.log_softmax(s, -1))).sum().item()
        ag += (s.argmax(-1) == t.argmax(-1)).sum().item(); n += mk.sum().item()
    m.train()
    return kl / n, ag / n


def make_kd(tau, alpha=0.7, hidden=0.0, proj=None):
    def fn(model, x, y):
        with torch.no_grad():
            t_lg, t_h = block_outputs(teacher, x) if hidden else (teacher(x), None)
        s_lg, s_h = block_outputs(model, x) if hidden else (model(x), None)
        loss, kd, ce = kd_masked(s_lg, t_lg, y, tau, alpha)
        if hidden:
            loss = loss + hidden * sum(F.mse_loss(proj(s_h[i].float()), t_h[i].float()) for i in range(4)) / 4
        return loss, {}
    return fn


def student():
    torch.manual_seed(0)
    return init_weights(build_model(STUDENT))


runs = {}
runs["CE only"] = train_sft("CE only", student(), TX, TY, 1e-3, STEPS, evals=evals, log_every=500)
runs["KD alpha 0.7 tau 2 (lesson)"] = train_sft("KD tau 2", student(), TX, TY, 1e-3, STEPS, loss_fn=make_kd(2.0), evals=evals, log_every=500)
runs["KD alpha 0.7 tau 1"] = train_sft("KD tau 1", student(), TX, TY, 1e-3, STEPS, loss_fn=make_kd(1.0), evals=evals, log_every=500)
runs["KD alpha 0.3 tau 1"] = train_sft("KD a0.3 tau 1", student(), TX, TY, 1e-3, STEPS, loss_fn=make_kd(1.0, alpha=0.3), evals=evals, log_every=500)
sm_h = student(); torch.manual_seed(1); proj = nn.Linear(STUDENT.d_model, BASE.d_model, bias=False)
runs["KD tau 1 + hidden-state MSE"] = train_sft("KD tau 1 + hidden", sm_h, TX, TY, 1e-3, STEPS,
                                               loss_fn=make_kd(1.0, hidden=1.0, proj=proj),
                                               params=list(sm_h.parameters()) + list(proj.parameters()), evals=evals, log_every=500)


@torch.no_grad()
def stop_rate(m, n=50):
    m.eval(); val = [json.loads(l)["conversations"] for l in open("outputs/sft_val1k.jsonl", encoding="utf-8")][:n]
    stops = 0
    for c in val:
        ids = torch.tensor([tok(tok.apply_chat_template([c[0]], tokenize=False, add_generation_prompt=True)).input_ids])
        lg, past = m(ids, use_cache=True)
        for _ in range(200):
            nt = lg[:, -1].argmax(-1, keepdim=True)
            if nt.item() == tok.eos_token_id:
                stops += 1; break
            lg, past = m(nt, past_key_values=past, use_cache=True)
    return stops


tkl = sft_val(teacher, VX, VY)
print(f"\n{'model':<32s} {'params':>10s} {'SFT val':>8s} {'pretrain':>9s} {'KL(T||S)':>9s} {'agree':>6s} {'EOS 50':>7s} {'min':>5s}")
print(f"{'teacher (Part 3 SFT)':<32s} {5441792:>10,} {tkl:8.3f} {pre_val(teacher, docs):9.3f} {'':>9s} {'':>6s} {stop_rate(teacher):>7d}")
res = {}
for k, (m, h) in runs.items():
    kl, ag = agree_kl(m); res[k] = (h["SFT val"][-1], kl, ag)
    print(f"{k:<32s} {count_parameters(build_model(STUDENT))['total']:>10,} {h['SFT val'][-1]:8.3f} {h['pretrain val'][-1]:9.3f} "
          f"{kl:9.3f} {ag:6.1%} {stop_rate(m):>7d} {h['time'] / 60:5.1f}")
best = min(res, key=lambda k: res[k][0])
torch.save(runs[best][0].state_dict(), CKPT["student"])
if STEPS >= 2000:
    assert all(v[0] < 3.0 for v in res.values())                                 # every student learns the task
    assert min(v[1] for k, v in res.items() if k != "CE only") < res["CE only"][1]  # KD moves the student towards the teacher
print(f"saved {CKPT['student']} from '{best}' (build_model(STUDENT))")
q = "请写一句关于春天的诗。"
for name, m in (("teacher", teacher), ("student " + best, runs[best][0]), ("student CE only", runs["CE only"][0])):
    m.eval()
    ids = torch.tensor([tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)).input_ids])
    out = []
    with torch.no_grad():
        lg, past = m(ids, use_cache=True)
        for _ in range(48):
            nt = lg[:, -1].argmax(-1, keepdim=True)
            if nt.item() == tok.eos_token_id:
                break
            out.append(nt.item()); lg, past = m(nt, past_key_values=past, use_cache=True)
    print(f"  {name:36s} -> {tok.decode(out)[:60]!r}")

# ============================================================
header("sec 10: exercises")
print("Q1 B: different d_model is fine; the vocabulary / token ids must match (sec 1)")
print("Q2 A: the teacher needs no gradient (sec 5: no_grad saves no graph)")
print("Q3 B: F.kl_div(student_log_probs, teacher_probs) (sec 3)")
print("Q4 A: a higher temperature flattens the distribution (sec 2)")
print("\nPART5 EXP04 PASS: shapes, soft targets, kl_div order, shifted lesson loss, eval vs no_grad, memory, hidden KD, student runs")
