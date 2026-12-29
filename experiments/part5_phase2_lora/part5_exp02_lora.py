"""Part 5 Phase 2 / Experiment 02: MiniGPT + LoRA, integrated into the project.

Source: docs/english/part5_phase02_lora.md (Chinese: docs/chinese/part5_phase02_lora.md).
Needs: outputs/minigpt_pretrained.pth (part2_exp03), outputs/sft_{train19k,val1k}.jsonl (part3_exp02).
Writes: outputs/part5_lora_adapter.pth, outputs/part5_lora_merged.pth (used by part5_exp05).

    sec 1   what LoRA changes: Q + dQ, shapes unchanged
    sec 2   parameter count: 65,536 vs 4,096 per projection; q, k, v, o per layer with MHA vs this repo's GQA
    sec 3   the lesson's LoRALinear (builds its own base, A ~ 0.01 N(0, 1), dropout): the lesson's exercise,
            B = 0, gradient of A at the start, its A init vs Kaiming
    sec 4   putting it into MiniGPT: the replacement loses the pretrained W unless it is copied in
    sec 5   freeze by name, optimizer filter, AdamW state only for adapters
    sec 6   compute: extra FLOPs and time unmerged, merged = plain linear; step time vs full fine-tuning
    sec 7   LoRA SFT runs (same data / order / schedule as Part 3): lesson setting, lr, A init, targets
    sec 8   merge; several adapters on one base vs merging them
    sec 9   the three exercises
"""

import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, CKPT, count_parameters, load_checkpoint  # noqa: E402
from minigpt.lora import ATTN, FFN  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, pre_val, pretrain_val_docs, sft_loss, sft_val, train_sft  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
STEPS = int(os.environ.get("STEPS", 1500))
assert os.path.exists(CKPT["pretrained"])


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


class LoRALinear(nn.Module):                         # the lesson's code (Part 5 version)
    def __init__(self, in_features, out_features, rank=8, alpha=16, dropout=0.0, bias=False):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)          # original linear layer
        self.base.requires_grad_(False)                                      # freeze original weights
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        base_output = self.base(x)                                           # original projection
        lora_output = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)   # LoRA branch
        return base_output + self.scaling * lora_output


def insert_lora(model, targets, rank=8, alpha=16, a_init="lesson", copy_base=True):
    """Replace nn.Linear attributes named in targets by the lesson's LoRALinear (copying W unless copy_base=False)."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                new = LoRALinear(child.in_features, child.out_features, rank, alpha)
                if copy_base:
                    new.base.weight.data.copy_(child.weight.data)
                if a_init == "kaiming":
                    nn.init.kaiming_uniform_(new.lora_A, a=math.sqrt(5))
                setattr(parent, name, new)
    for n, p in model.named_parameters():                                     # the lesson's freeze-by-name
        p.requires_grad = "lora_A" in n or "lora_B" in n
    return model


@torch.no_grad()
def merge(model):
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                lin = nn.Linear(child.base.in_features, child.base.out_features, bias=False)
                lin.weight.copy_(child.base.weight + child.scaling * child.lora_B @ child.lora_A)
                setattr(parent, name, lin)
    return model


def adapter(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}


tok = AutoTokenizer.from_pretrained("data/minimind")
D = load_sft_tensors(tok)
TX, TY = D["train"]; VX, VY = D["val"]
docs = pretrain_val_docs(tok)
base = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]).eval()

# ============================================================
header("sec 1: what LoRA changes")
x = torch.randn(8, 512, 256)
layer = LoRALinear(256, 256)
with torch.no_grad():
    layer.lora_B.normal_(std=0.02)
    q, dq = layer.base(x), layer.scaling * F.linear(F.linear(x, layer.lora_A), layer.lora_B)
print(f"X {list(x.shape)} -> Q = X W_Q^T {list(q.shape)};  X A^T {list(F.linear(x, layer.lora_A).shape)} -> dQ {list(dq.shape)};"
      f"  Q + dQ {list((q + dq).shape)} (same as without LoRA)")

# ============================================================
header("sec 2: parameter count")
print(f"one 256 x 256 projection: full {256 * 256:,}, LoRA r8 {8 * 256 + 256 * 8:,} ({4096 / 65536:.2%})")
print(f"q, k, v, o with the lesson's MHA: 4 x 4,096 = 16,384 per layer")
gqa = 2 * (8 * 256 + 256 * 8) + 2 * (8 * 256 + 64 * 8)
print(f"this repo's GQA (k_proj, v_proj are 256 -> 64): q 4,096 + k 2,560 + v 2,560 + o 4,096 = {gqa:,} per layer, "
      f"{4 * gqa:,} for 4 layers")
assert gqa == 13_312

# ============================================================
header("sec 3: the lesson's LoRALinear")
layer = LoRALinear(in_features=256, out_features=256, rank=8, alpha=16)    # the lesson's exercise
x = torch.randn(8, 512, 256)
y = layer(x)
print("Input:", tuple(x.shape)); print("Output:", tuple(y.shape))
trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
total = sum(p.numel() for p in layer.parameters())
print("Trainable:", trainable); print("Total:", total)
assert (trainable, total) == (4096, 69632)
print(f"B = 0: output == base output: {torch.equal(y, layer.base(x))}")
y.pow(2).mean().backward()
print(f"first backward: |grad A| = {layer.lora_A.grad.norm():.1e}, |grad B| = {layer.lora_B.grad.norm():.2e}")
assert layer.lora_A.grad.norm() == 0 and layer.lora_B.grad.norm() > 0
ka = torch.empty(8, 256); nn.init.kaiming_uniform_(ka, a=math.sqrt(5))
print(f"A init: lesson 0.01 * N(0, 1) -> std {layer.lora_A.std():.4f}; Kaiming uniform (Part 4, PEFT) -> std {ka.std():.4f} "
      f"({ka.std() / layer.lora_A.std():.1f}x larger); dL/dB is proportional to A x, so B starts {ka.std() / layer.lora_A.std():.1f}x slower")

# ============================================================
header("sec 4: putting LoRA into MiniGPT attention")
fresh = insert_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), ATTN, copy_base=False).eval()
kept = insert_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), ATTN).eval()
pv_base = pre_val(base, docs[:200])
print(f"pretraining val loss: base {pv_base:.3f};  'self.q_proj = LoRALinear(d_model, d_model)' as written "
      f"(new random base) {pre_val(fresh, docs[:200]):.3f};  with W copied into base.weight {pre_val(kept, docs[:200]):.3f}")
assert abs(pre_val(kept, docs[:200]) - pv_base) < 1e-6
print(f"LoRALinear modules: {sum(isinstance(m, LoRALinear) for m in kept.modules())} (q, k, v, o in 4 layers); "
      f"k_proj: base {list(kept.blocks[0].attention.k_proj.base.weight.shape)}, A {list(kept.blocks[0].attention.k_proj.lora_A.shape)}, "
      f"B {list(kept.blocks[0].attention.k_proj.lora_B.shape)}")

# ============================================================
header("sec 5: freeze by name, optimizer filter")
c = count_parameters(kept)
print(f"after the name filter: {c}")
assert c["trainable"] == 4 * gqa
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, kept.parameters()), lr=5e-4)
kept.train()
sft_loss(kept(TX[:2]), TY[:2]).backward(); opt.step()
n_state = sum(v.numel() for s in opt.state.values() for v in s.values() if torch.is_tensor(v) and v.dim() > 0)
print(f"AdamW state after one step: {len(opt.state)} tensors, {n_state:,} values (= 2 x {c['trainable']:,}); "
      f"full fine-tuning would keep 2 x 5,441,792")
assert n_state == 2 * c["trainable"]
nograd = sum(p.grad is not None for n, p in kept.named_parameters() if "lora_" not in n)
print(f"frozen parameters holding a .grad after backward: {nograd}")

# ============================================================
header("sec 6: compute")
kept.eval()
xb = TX[:8]
with FlopCounterMode(display=False) as fc:
    with torch.no_grad():
        kept(xb)
f_lora = fc.get_total_flops()
mg = merge(insert_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), ATTN)).eval()
with FlopCounterMode(display=False) as fc:
    with torch.no_grad():
        mg(xb)
f_merged = fc.get_total_flops()
print(f"forward [8, 512]: unmerged LoRA {f_lora / 1e9:.2f} GFLOP vs merged / base {f_merged / 1e9:.2f} GFLOP (+{f_lora / f_merged - 1:.2%})")


def t_fwd(m, n=5):
    with torch.no_grad():
        m(xb); t = time.perf_counter()
        for _ in range(n):
            m(xb)
    return (time.perf_counter() - t) / n * 1000


print(f"forward time: unmerged {t_fwd(kept):.0f} ms, merged {t_fwd(mg):.0f} ms, base {t_fwd(base):.0f} ms")


def t_step(m, n=4):
    ps = [p for p in m.parameters() if p.requires_grad]
    o = torch.optim.AdamW(ps, lr=1e-5); m.train()
    for i in range(n + 1):
        if i == 1:
            t = time.perf_counter()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            l = sft_loss(m(TX[i * 8:(i + 1) * 8]), TY[i * 8:(i + 1) * 8])
        o.zero_grad(set_to_none=True); l.backward(); o.step()
    return (time.perf_counter() - t) / n


st_full = t_step(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]))
st_lora = t_step(insert_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), ATTN))
print(f"training step [8, 512] bf16: full fine-tuning {st_full:.2f} s, LoRA q,k,v,o {st_lora:.2f} s")

# ============================================================
header("sec 7: LoRA SFT runs (1500 steps x batch 8 x 512, same data / order / schedule as Part 3 Phase 02)")
evals = [("SFT val", lambda m: sft_val(m, VX, VY)), ("pretrain val", lambda m: pre_val(m, docs))]
CONF = [("q,k,v,o r8 lr 5e-4, lesson A init (lesson)", ATTN, 8, 5e-4, "lesson"),
        ("q,k,v,o r8 lr 2e-3, lesson A init", ATTN, 8, 2e-3, "lesson"),
        ("q,k,v,o r8 lr 2e-3, Kaiming A init", ATTN, 8, 2e-3, "kaiming"),
        ("all 7 linears r16 lr 2e-3, Kaiming A", ATTN + FFN, 16, 2e-3, "kaiming")]
runs = {}
for name, tg, r, lr, ai in CONF:
    m = insert_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), tg, rank=r, a_init=ai)
    runs[name] = train_sft(name, m, TX, TY, lr, STEPS, evals=evals)
ref = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"])
print(f"\n{'run':<42s} {'trainable':>10s} {'SFT val':>8s} {'pretrain val':>13s} {'min':>5s}")
print(f"{'base model, no SFT':<42s} {'':>10s} {sft_val(base, VX, VY):8.3f} {pre_val(base, docs):13.3f}")
print(f"{'full fine-tuning lr 3e-4 (Part 3)':<42s} {5441792:>10,} {sft_val(ref, VX, VY):8.3f} {pre_val(ref, docs):13.3f}")
for k, (m, h) in runs.items():
    print(f"{k:<42s} {h['trainable']:>10,} {h['SFT val'][-1]:8.3f} {h['pretrain val'][-1]:13.3f} {h['time'] / 60:5.1f}")
H = {k: h for k, (_, h) in runs.items()}
if STEPS >= 1000:
    assert H["q,k,v,o r8 lr 2e-3, lesson A init"]["SFT val"][-1] < H["q,k,v,o r8 lr 5e-4, lesson A init (lesson)"]["SFT val"][-1]
    assert H["all 7 linears r16 lr 2e-3, Kaiming A"]["SFT val"][-1] < H["q,k,v,o r8 lr 2e-3, Kaiming A init"]["SFT val"][-1]

# ============================================================
header("sec 8: merge, and several adapters on one base")
best = min(H, key=lambda k: H[k]["SFT val"][-1])
bm = runs[best][0].eval()
ad = adapter(bm)
with torch.no_grad():
    y0 = bm(VX[:4])
merged = merge(bm).eval()
with torch.no_grad():
    y1 = merged(VX[:4])
print(f"best run '{best}': merged vs unmerged logits max diff {(y1 - y0).abs().max().item():.1e}; "
      f"merged SFT val {sft_val(merged, VX, VY):.3f}")
torch.save(merged.state_dict(), CKPT["lora"])
torch.save({"targets": list(ATTN + FFN) if "all" in best else list(ATTN), "rank": 16 if "r16" in best else 8,
            "alpha": 16, "adapter": ad}, "outputs/part5_lora_adapter.pth")
print(f"saved {CKPT['lora']} (plain ModernGPT state_dict) and outputs/part5_lora_adapter.pth "
      f"({sum(v.numel() for v in ad.values()) * 4 / 1024:.0f} KiB)")
a1 = adapter(runs["q,k,v,o r8 lr 2e-3, lesson A init"][0])
a2 = adapter(runs["q,k,v,o r8 lr 2e-3, Kaiming A init"][0])
host = insert_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), ATTN).eval()
res = {}
for nm, a in (("adapter 1", a1), ("adapter 2", a2)):
    host.load_state_dict(a, strict=False); res[nm] = sft_val(host, VX[:200], VY[:200])
both = insert_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), ATTN).eval()
both.load_state_dict(a1, strict=False)
both = merge(both)
both = insert_lora(both, ATTN).eval()
both.load_state_dict(a2, strict=False)
res["adapter 1 merged, then adapter 2"] = sft_val(merge(both), VX[:200], VY[:200])
print("one frozen base, adapters swapped (unmerged): " + ", ".join(f"{k} SFT val {v:.3f}" for k, v in list(res.items())[:2]))
print(f"merging both into one weight W + dW1 + dW2: SFT val {res['adapter 1 merged, then adapter 2']:.3f} (neither model)")

# ============================================================
header("sec 9: exercises")
print("Q1 B: X A^T is [8, 512, 8] (sec 1)")
print("Q2 B: B = 0 makes the initial update B A = 0 (sec 3: output == base)")
print(f"Q3 B: unmerged LoRA adds FLOPs (+{f_lora / f_merged - 1:.2%} here, sec 6); after merging it is a plain linear")
print("\nPART5 EXP02 PASS: lesson LoRALinear, insertion with W copied, freeze, optimizer state, compute, SFT runs, merge, adapters")
