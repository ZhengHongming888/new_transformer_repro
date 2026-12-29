"""Part 4 Phase 1 / Experiment 01: LoRA (low-rank adaptation) on the MiniGPT base model.

Source: docs/english/part4_phase01_lora.md (Chinese: docs/chinese/part4_phase01_lora.md).
Needs: data from scripts/prepare_part2_data.sh, outputs/minigpt_pretrained.pth (part2_exp03),
       outputs/minigpt_sft.pth and outputs/sft_{train19k,val1k}.jsonl (part3_exp02).

    sec 1   parameter count: full Delta W vs B A (4096 and MiniGPT's 256)
    sec 2   the lesson's LoRALinear: shapes, rank(B A) <= r
    sec 3   initialisation: B = 0 gives the base output; which matrix gets gradient first; A = B = 0 never learns
            pitfall: wrapping layers does not freeze the rest of the model
    sec 4   is the full fine-tuning update low-rank? SVD of W_sft - W_base from Part 3 Phase 02
    sec 5   LoRA SFT runs (targets, rank, lr) vs full fine-tuning, same data / steps / schedule as part3_exp02
            + LoRA with a trainable (tied) embedding; loss split into think block / reply text / <|im_end|>
    sec 6   memory: trainable parameters, gradients, AdamW state; step time
    sec 7   merge W' = W + (alpha/r) B A: same logits, plain structure, speed
    sec 8   adapter files: size, base + adapter reload, two adapters on one base
    sec 9   compute of the LoRA branch
    sec 10  chat with the LoRA model
    sec 11  exercises A and B
"""

import io
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minigpt import ModernGPT, SFTDataset  # noqa: E402
from minigpt.lora import ATTN, FFN, LoRALinear, apply_lora, count_trainable, load_lora, lora_state_dict, merge_lora  # noqa: E402

torch.set_num_threads(16)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
OUT = os.path.join(ROOT, "outputs")
PRE = os.path.join(TOK_DIR, "pretrain_t2t_mini_head31k.jsonl")
BASE, SFTW = os.path.join(OUT, "minigpt_pretrained.pth"), os.path.join(OUT, "minigpt_sft.pth")
TR, VA = os.path.join(OUT, "sft_train19k.jsonl"), os.path.join(OUT, "sft_val1k.jsonl")
FIG = os.path.join(ROOT, "docs", "figures", "part4_exp01_lora.png")
for p in (BASE, SFTW, TR, VA):
    assert os.path.exists(p), f"missing {p}: run part2_exp03 and part3_exp02 first"
STEPS = int(os.environ.get("STEPS", 1500))
CFG = dict(vocab_size=6400, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512)
ALL = ATTN + FFN


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained(TOK_DIR)
V = len(tok)


def load(path=BASE):
    m = ModernGPT(**CFG)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m


# ============================================================
header("sec 1: parameter count, full Delta W vs B A")
for d in (4096, 256):
    full, lora = d * d, 2 * d * 8
    print(f"  d_in = d_out = {d:4d}, r = 8: full {full:>12,}  LoRA {lora:>8,}  ratio {full / lora:.0f}x")
assert 4096 * 4096 // (2 * 4096 * 8) == 256
print("  MiniGPT d_model 256 (exercise A): " + ", ".join(f"r={r}: {2 * 256 * r:,} ({256 * 256 / (2 * 256 * r):.1f}x)" for r in (1, 4, 8, 16, 32, 64)))
for name, tg, r in (("q_proj + v_proj, r 8", ("q_proj", "v_proj"), 8), ("all attention + FFN, r 8", ALL, 8),
                    ("all attention + FFN, r 32", ALL, 32)):
    m = apply_lora(load(), tg, rank=r)
    n = count_trainable(m)
    print(f"  whole model, {name:26s}: {n:>8,} trainable of {sum(p.numel() for p in m.parameters()):,} ({n / 5441792:.2%})")

# ============================================================
header("sec 2: the lesson's LoRALinear, shapes and rank")
torch.manual_seed(0)
layer = LoRALinear(nn.Linear(256, 256, bias=False), rank=8, alpha=16)
x = torch.randn(2, 128, 256)
h = F.linear(x, layer.lora_A)
print(f"x {list(x.shape)} -> x A^T {list(h.shape)} -> (x A^T) B^T {list(F.linear(h, layer.lora_B).shape)}; "
      f"A {list(layer.lora_A.shape)}, B {list(layer.lora_B.shape)}, scaling alpha/r = {layer.scaling}")
with torch.no_grad():
    layer.lora_B.normal_()
rk = torch.linalg.matrix_rank(layer.delta_weight()).item()
print(f"with a random B: Delta W = (alpha/r) B A is {list(layer.delta_weight().shape)} but rank {rk} (<= r = 8)")
assert rk == 8
y_ref = x @ layer.base.weight.T + layer.scaling * x @ layer.lora_A.T @ layer.lora_B.T
print(f"forward == X W^T + (alpha/r) X A^T B^T: max diff {(layer(x) - y_ref).abs().max().item():.1e}")

# ============================================================
header("sec 3: initialisation")
base = load().eval()
ids = torch.randint(0, V, (2, 64))
with torch.no_grad():
    l0 = base(ids)
m = apply_lora(load(), ALL, rank=8).eval()
with torch.no_grad():
    print(f"B = 0: LoRA model logits == base logits, max diff {(m(ids) - l0).abs().max().item():.1e}")
F.cross_entropy(m(ids)[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1)).backward()
q = m.blocks[0].attention.q_proj
print(f"first backward: |grad A| = {q.lora_A.grad.norm().item():.1e}, |grad B| = {q.lora_B.grad.norm().item():.2e} "
      f"(dL/dA = (alpha/r) B^T g x is 0 while B = 0; B learns first)")
assert q.lora_A.grad.norm() == 0 and q.lora_B.grad.norm() > 0
z = apply_lora(load(), ALL, rank=8)
for mod in z.modules():
    if isinstance(mod, LoRALinear):
        nn.init.zeros_(mod.lora_A)
opt = torch.optim.AdamW([p for p in z.parameters() if p.requires_grad], lr=1e-3)
for _ in range(5):
    opt.zero_grad()
    F.cross_entropy(z(ids)[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1)).backward()
    opt.step()
zq = z.blocks[0].attention.q_proj
print(f"A = B = 0: after 5 AdamW steps |A| = {zq.lora_A.norm().item():.1e}, |B| = {zq.lora_B.norm().item():.1e} (both gradients stay 0)")
assert zq.lora_A.norm() == 0 and zq.lora_B.norm() == 0
lz = load()
for blk in lz.blocks:
    blk.attention.q_proj = LoRALinear(blk.attention.q_proj)
    blk.attention.v_proj = LoRALinear(blk.attention.v_proj)
n_bad, n_good = count_trainable(lz), count_trainable(apply_lora(load(), ("q_proj", "v_proj")))
print(f"pitfall: wrapping q/v with the lesson's LoRALinear only freezes those layers: {n_bad:,} trainable "
      f"(embedding + LM head {V * 256:,}, the other linears, RMSNorm) vs {n_good:,} after freezing the whole base")
assert n_bad > 100 * n_good

# ============================================================
header("sec 4: is the full fine-tuning update low-rank?")
sft_sd, base_sd = torch.load(SFTW, map_location="cpu", weights_only=True), torch.load(BASE, map_location="cpu", weights_only=True)
print(f"Delta W = W_sft - W_base (Part 3 Phase 02, full fine-tuning lr 3e-4): energy in the top 8 singular values")
print(f"{'module':10s} " + " ".join(f"{'L' + str(i):>6s}" for i in range(4)) + "   random matrix")
e8_all = []
for mod in ALL:
    row = []
    for i in range(4):
        k = next(k for k in base_sd if k.startswith(f"blocks.{i}.") and k.endswith(f"{mod}.weight"))
        s = torch.linalg.svdvals((sft_sd[k] - base_sd[k]).float())
        row.append((s[:8] ** 2).sum().item() / (s ** 2).sum().item())
    shp = base_sd[k].shape
    sr = torch.linalg.svdvals(torch.randn(*shp))
    rnd = (sr[:8] ** 2).sum().item() / (sr ** 2).sum().item()
    e8_all += row
    print(f"{mod:10s} " + " ".join(f"{v:6.1%}" for v in row) + f"   {rnd:6.1%}  {list(shp)}")
print(f"mean over 28 matrices: {sum(e8_all) / len(e8_all):.1%} of the update energy in rank 8")
s = torch.linalg.svdvals((sft_sd["blocks.0.attention.q_proj.weight"] - base_sd["blocks.0.attention.q_proj.weight"]).float())
print("blocks.0 q_proj: energy captured by rank r: " + ", ".join(f"r={r}: {(s[:r] ** 2).sum().item() / (s ** 2).sum().item():.1%}" for r in (1, 8, 32, 128)))

# ============================================================
header("sec 5: LoRA SFT vs full fine-tuning (same data, steps and schedule as part3_exp02)")


def materialise(path):
    ds = SFTDataset(path, tok, max_length=512)
    xs, ys = [], []
    for i in range(len(ds)):
        s_ = ds[i]
        if (s_["labels"] != -100).sum() > 0:
            xs.append(s_["input_ids"]); ys.append(s_["labels"])
    return torch.stack(xs), torch.stack(ys)


TX, TY = materialise(TR)
VX, VY = materialise(VA)
pre_val = [torch.tensor([tok.bos_token_id] + tok.encode(json.loads(l)["text"], add_special_tokens=False)[:510] + [tok.eos_token_id])
           for l in open(PRE, encoding="utf-8").readlines()[30000:30500]]


@torch.no_grad()
def sft_val(model):
    model.eval(); tot = n = 0.0
    for i in range(0, len(VX), 16):
        lg = model(VX[i:i + 16]); y = VY[i:i + 16, 1:]
        tot += F.cross_entropy(lg[:, :-1].reshape(-1, V), y.reshape(-1), ignore_index=-100, reduction="sum").item()
        n += (y != -100).sum().item()
    model.train()
    return tot / n


@torch.no_grad()
def pre_val_loss(model):
    model.eval(); tot = n = 0.0
    for d in pre_val:
        tot += F.cross_entropy(model(d[None])[0, :-1], d[1:], reduction="sum").item(); n += len(d) - 1
    model.train()
    return tot / n


def make_lambda(total, warmup):
    def f(step):
        step += 1
        if step <= warmup:
            return step / warmup
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def train(name, model, lr, steps=STEPS, seed=0, log_every=250):
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = LambdaLR(optimizer, make_lambda(steps, max(1, steps // 20)))
    order = torch.randperm(len(TX), generator=torch.Generator().manual_seed(seed))
    hist = dict(step=[0], sft=[sft_val(model)], pre=[pre_val_loss(model)], train=[], trainable=sum(p.numel() for p in params))
    t1 = time.perf_counter(); model.train()
    for step in range(1, steps + 1):
        idx = order[(step - 1) * 8 % len(TX):][:8]
        if len(idx) < 8:
            idx = order[:8]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lg = model(TX[idx])
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, V), TY[idx][:, 1:].reshape(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step(); scheduler.step()
        hist["train"].append(loss.item())
        if step % log_every == 0 or step == steps:
            hist["step"].append(step); hist["sft"].append(sft_val(model)); hist["pre"].append(pre_val_loss(model))
            print(f"  [{name}] step {step:5d} lr {optimizer.param_groups[0]['lr']:.2e} SFT val {hist['sft'][-1]:.3f}"
                  f"  pretrain val {hist['pre'][-1]:.3f}  ({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1
    hist["state"] = sum(v.numel() for st in optimizer.state.values() for v in st.values() if torch.is_tensor(v) and v.dim() > 0)
    return model, hist


full = load(SFTW)
ref = dict(sft=sft_val(full), pre=pre_val_loss(full))
b_sft, b_pre = sft_val(base), pre_val_loss(base)
print(f"base model: SFT val {b_sft:.3f}, pretrain val {b_pre:.3f};  full fine-tuning lr 3e-4 (part3_exp02): SFT val {ref['sft']:.3f}, pretrain val {ref['pre']:.3f}")
CONF = [("LoRA q,v r8 lr 5e-4 (lesson)", ("q_proj", "v_proj"), 8, 5e-4),
        ("LoRA all r8 lr 5e-4", ALL, 8, 5e-4),
        ("LoRA q,v r8 lr 2e-3", ("q_proj", "v_proj"), 8, 2e-3),
        ("LoRA all r8 lr 2e-3", ALL, 8, 2e-3),
        ("LoRA all r32 lr 2e-3", ALL, 32, 2e-3),
        ("LoRA all r8 lr 2e-3 + embedding", ALL, 8, 2e-3)]


def build(tg, r, with_emb=False):
    mm = apply_lora(load(), tg, rank=r, alpha=16)
    if with_emb:                                   # tied with the LM head: rows of never-seen template tokens can learn
        mm.token_embedding.weight.requires_grad = True
    return mm


runs = {}
for name, tg, r, lr in CONF:
    runs[name] = train(name, build(tg, r, "embedding" in name), lr)
    torch.save({k: v for k, v in runs[name][0].state_dict().items() if "lora_" in k or "embedding" in name and "token_embedding" in k},
               os.path.join(OUT, "part4_exp01_" + name.replace(" ", "_").replace(",", "").replace("+", "plus") + ".pth"))
adapters = {k: lora_state_dict(mm) for k, (mm, _) in runs.items()}       # before any merge


def step_time(mm, n=6):
    """Mean time of one training step (forward + backward + AdamW) on batch 8 x 512, after one warm-up step."""
    ps = [p for p in mm.parameters() if p.requires_grad]
    oo = torch.optim.AdamW(ps, lr=1e-5)
    mm.train()
    for i in range(n + 1):
        if i == 1:
            t = time.perf_counter()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lg = mm(TX[i * 8:(i + 1) * 8])
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, V), TY[i * 8:(i + 1) * 8, 1:].reshape(-1), ignore_index=-100)
        oo.zero_grad(set_to_none=True); loss.backward(); oo.step()
    return (time.perf_counter() - t) / n


step_full = step_time(load())
for name, tg, r, lr in CONF:
    runs[name][1]["step_s"] = step_time(build(tg, r, "embedding" in name))
print(f"\n{'run':<30s} {'trainable':>10s} {'SFT val':>8s} {'pretrain val':>13s} {'s/step':>7s}")
print(f"{'base model, no SFT':<30s} {'':>10s} {b_sft:8.3f} {b_pre:13.3f}")
print(f"{'full fine-tuning lr 3e-4':<30s} {5441792:>10,} {ref['sft']:8.3f} {ref['pre']:13.3f} {step_full:7.2f}")
for k, (_, hh) in runs.items():
    print(f"{k:<30s} {hh['trainable']:>10,} {hh['sft'][-1]:8.3f} {hh['pre'][-1]:13.3f} {hh['step_s']:7.2f}")
H = {k: hh for k, (_, hh) in runs.items()}
if STEPS >= 1000:
    assert all(hh["sft"][-1] < b_sft - 0.5 for hh in H.values())                      # every LoRA run learns SFT
    assert all(hh["sft"][-1] > ref["sft"] for hh in H.values())                       # none reaches full fine-tuning here
    assert H["LoRA all r32 lr 2e-3"]["sft"][-1] < H["LoRA all r8 lr 2e-3"]["sft"][-1]  # a larger rank helps here
    assert H["LoRA all r8 lr 2e-3"]["sft"][-1] < H["LoRA q,v r8 lr 2e-3"]["sft"][-1]   # more target modules help
    assert H["LoRA all r8 lr 2e-3"]["sft"][-1] < H["LoRA all r8 lr 5e-4"]["sft"][-1]   # the lesson's lr is small here
    assert all(hh["pre"][-1] < ref["pre"] for k, hh in H.items() if "embedding" not in k)  # LoRA forgets less than full FT
    assert H["LoRA all r8 lr 2e-3 + embedding"]["sft"][-1] < H["LoRA all r8 lr 2e-3"]["sft"][-1]

# where does LoRA lose? loss by label class
THINK = tok("<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
n_think_pre = sum(l.count("<think>") for l in open(PRE, encoding="utf-8").readlines()[:30000])
print(f"\nthe empty think block {THINK} is the first {len(THINK)} label tokens of every reply; "
      f"'<think>' occurs {n_think_pre} times in the 30k pretraining documents")
with torch.no_grad():
    W = base.token_embedding.weight
    norms = W.norm(dim=-1)
    print(f"base embedding row norm: <think> {norms[THINK[0]]:.3f}, </think> {norms[THINK[3]]:.3f}, "
          f"<|im_start|> {norms[tok.bos_token_id]:.3f}, <|im_end|> {norms[tok.eos_token_id]:.3f}, median of all rows {norms.median():.3f} "
          f"(an N(0, 0.02) row: {0.02 * 16:.2f})")


@torch.no_grad()
def loss_by_class(model):
    model.eval(); acc = {"think block": [0.0, 0], "reply text": [0.0, 0], "<|im_end|>": [0.0, 0]}
    for i in range(0, 320, 16):
        lg = model(VX[i:i + 16])[:, :-1].float(); y = VY[i:i + 16, 1:]
        nll = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), ignore_index=-100, reduction="none").view_as(y)
        for b in range(y.size(0)):
            pos = (y[b] != -100).nonzero().flatten()
            if len(pos) == 0:
                continue
            first = pos[0].item()
            for t in pos.tolist():
                c = "think block" if t < first + len(THINK) else "<|im_end|>" if y[b, t] == tok.eos_token_id else "reply text"
                acc[c][0] += nll[b, t].item(); acc[c][1] += 1
    model.train()
    return {k: v[0] / max(v[1], 1) for k, v in acc.items()}


print(f"{'loss by label class (320 val conversations)':44s} {'think block':>11s} {'reply text':>11s} {'<|im_end|>':>11s}")
for name, mm in [("base model", base), ("full fine-tuning lr 3e-4", full)] + [(k, runs[k][0]) for k in
                 ("LoRA all r8 lr 2e-3", "LoRA all r32 lr 2e-3", "LoRA all r8 lr 2e-3 + embedding")]:
    lc = loss_by_class(mm)
    print(f"  {name:42s} {lc['think block']:11.3f} {lc['reply text']:11.3f} {lc['<|im_end|>']:11.3f}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for (k, hh), c in zip(H.items(), ("C0", "C1", "C2", "C3", "C4", "C5")):
    ax[0].plot(hh["step"], hh["sft"], "o-", ms=3, color=c, label=k)
    ax[1].plot(hh["step"], hh["pre"], "o-", ms=3, color=c, label=k)
for a, key in zip(ax, ("sft", "pre")):
    a.axhline(ref[key], color="k", ls="--", lw=1, label="full fine-tuning lr 3e-4 (final)")
ax[1].axhline(b_pre, color="grey", ls=":", lw=1, label="base model")
for a, t in zip(ax, ("SFT validation loss (assistant tokens)", "pretraining validation loss (forgetting)")):
    a.set_title(t); a.set_xlabel("SFT step (batch 8 x 512)"); a.grid(alpha=0.3); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print("saved docs/figures/part4_exp01_lora.png")

# ============================================================
header("sec 6: memory, trainable parameters + gradients + AdamW state")
MiB = 2 ** 20
print(f"{'':30s} {'weights':>8s} {'grads':>8s} {'AdamW':>8s} {'total':>8s}  (fp32, before activations)")
rows = [("full fine-tuning", 5441792, 5441792 * 2)] + [(k, hh["trainable"], hh["state"]) for k, hh in H.items()]
print("(+ embedding: AdamW keeps moments for all 6400 rows although only the rows of tokens in the batch get gradient)")
for k, n, st in rows:
    w, g, a = 5441792 * 4 / MiB, n * 4 / MiB, st * 4 / MiB
    print(f"{k:30s} {w:8.1f} {g:8.2f} {a:8.2f} {w + g + a:8.1f} MiB")
best = min((k for k in H if "embedding" not in k), key=lambda k: H[k]["sft"][-1])     # pure LoRA
print(f"step time: full fine-tuning {step_full:.2f} s, {best} {H[best]['step_s']:.2f} s "
      f"(the frozen forward and the activation gradients remain)")

# ============================================================
header("sec 7: merge W' = W + (alpha/r) B A")
lm = runs[best][0].eval()
xb = VX[:4]
with torch.no_grad():
    y_lora = lm(xb)
adapter = adapters[best]
merged = merge_lora(lm)
with torch.no_grad():
    y_m = merged(xb)
print(f"merged vs LoRA logits: max diff {(y_m - y_lora).abs().max().item():.1e} (fp32 rounding)")
assert (y_m - y_lora).abs().max() < 1e-3
plain = ModernGPT(**CFG)
print("merged state_dict loads into a plain ModernGPT (strict):", plain.load_state_dict(merged.state_dict(), strict=True))
assert not any(isinstance(mm, LoRALinear) for mm in merged.modules())
unm = load_lora(apply_lora(load(), ALL if "all" in best else ("q_proj", "v_proj"), rank=32 if "r32" in best else 8), adapter).eval()
xx = VX[:8]
with torch.no_grad():
    for name, mm in (("LoRA branch (unmerged)", unm), ("merged", merged)):
        mm(xx); t = time.perf_counter()
        for _ in range(5):
            mm(xx)
        print(f"  forward [8, 512] {name:24s}: {(time.perf_counter() - t) / 5 * 1000:6.1f} ms")
    print(f"  base + adapter reload == merged: max diff {(unm(xb) - y_m).abs().max().item():.1e}")

# ============================================================
header("sec 8: adapter files")
buf = io.BytesIO(); torch.save(adapter, buf)
fb = io.BytesIO(); torch.save(base_sd, fb)
print(f"adapter {best}: {len(adapter)} tensors, {buf.tell() / 1024:.0f} KiB vs full model {fb.tell() / MiB:.1f} MiB "
      f"({fb.tell() / buf.tell():.0f}x)")
torch.save(adapter, os.path.join(OUT, "minigpt_lora_adapter.pth"))
a_qv = adapters["LoRA q,v r8 lr 2e-3"]
host = apply_lora(load(), ("q_proj", "v_proj"), rank=8).eval()
with torch.no_grad():
    outs = []
    for adp in (a_qv, {k: torch.zeros_like(v) if "lora_B" in k else v for k, v in a_qv.items()}, a_qv):
        load_lora(host, adp); outs.append(host(xb))
print(f"one base, swap adapters: q,v adapter -> zeroed adapter (== base: {(outs[1] - base(xb)).abs().max().item() < 1e-4}) "
      f"-> q,v adapter again (identical: {torch.equal(outs[0], outs[2])})")

# ============================================================
header("sec 9: compute of the LoRA branch")
B_, T_ = 8, 512
for r in (8, 32):
    print(f"  one 256x256 projection, r {r:2d}: base {2 * B_ * T_ * 256 * 256 / 1e9:.3f} GFLOP, LoRA branch "
          f"{2 * B_ * T_ * (256 * r + r * 256) / 1e9:.3f} GFLOP ({(256 * r * 2) / (256 * 256):.1%})")
xl = torch.randn(B_, T_, 256)
lin = nn.Linear(256, 256, bias=False)
lo = LoRALinear(nn.Linear(256, 256, bias=False), rank=8)
with torch.no_grad():
    for name, f in (("nn.Linear 256x256", lin), ("LoRALinear r 8", lo)):
        f(xl); t = time.perf_counter()
        for _ in range(200):
            f(xl)
        print(f"  CPU [8, 512, 256]: {name:18s} {(time.perf_counter() - t) / 200 * 1e6:7.0f} us")

# ============================================================
header("sec 10: chat with the LoRA model")
CHAT = ["你好，请介绍一下你自己。", "中国的首都是哪里？", "请写一句关于春天的诗。", "什么是人工智能？"]


@torch.no_grad()
def chat(model, q, n=48):
    model.eval()
    ids_ = torch.tensor([tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)).input_ids])
    lg, past = model(ids_, use_cache=True)
    out = []
    for _ in range(n):
        nt = lg[:, -1].argmax(-1, keepdim=True)
        if nt.item() == tok.eos_token_id:
            return tok.decode(out), True
        out.append(nt.item())
        lg, past = model(nt, past_key_values=past, use_cache=True)
    return tok.decode(out), False


for q in CHAT:
    print(f"  Q: {q}")
    for name, mm in (("full FT", full), (best, merged), ("+ embedding", runs["LoRA all r8 lr 2e-3 + embedding"][0])):
        a, st = chat(mm, q)
        print(f"     {name:22s} -> {a[:60]!r}{'  [EOS]' if st else ''}")
val = [json.loads(l)["conversations"] for l in open(VA, encoding="utf-8")][:50]
for name, mm in (("full FT", full), (best, merged), ("LoRA all r8 lr 2e-3 + embedding", runs["LoRA all r8 lr 2e-3 + embedding"][0])):
    print(f"  {name}: first user turns of 50 held-out conversations ending with <|im_end|> within 200 tokens: "
          f"{sum(chat(mm, c[0]['content'], 200)[1] for c in val)}/50")

# ============================================================
header("sec 11: exercises")
print("A: LoRA parameters of one 256x256 layer = 2 x 256 x r (sec 1: r=8 -> 4,096, 16x fewer)")
print(f"B: q_proj + v_proj is a cheap first experiment; all attention + FFN adapts more (sec 5: "
      f"{H['LoRA q,v r8 lr 2e-3']['sft'][-1]:.3f} vs {H['LoRA all r8 lr 2e-3']['sft'][-1]:.3f} at lr 2e-3); "
      f"embedding-only LoRA is not a standard choice")
print("\nPART4 EXP01 PASS: LoRA parameter math, LoRALinear, init, low-rank SFT update, LoRA vs full FT, memory, merge, adapters")
