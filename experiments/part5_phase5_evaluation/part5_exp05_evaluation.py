"""Part 5 Phase 5 / Experiment 05: evaluation and performance comparison of dense, LoRA, MoE and distilled MiniGPT.

Source: docs/english/part5_phase05_evaluation.md (Chinese: docs/chinese/part5_phase05_evaluation.md).
Needs: outputs/minigpt_pretrained.pth, outputs/minigpt_sft.pth (Parts 2-3) and the Part 5 checkpoints
       outputs/part5_lora_merged.pth + part5_lora_adapter.pth (exp02), part5_moe_sft.pth (exp03), part5_student.pth (exp04).
Run it alone: the latency numbers assume an otherwise idle machine.

    sec 1   parameters: the lesson's arithmetic, then total / trainable / frozen / active per token for each model
    sec 2   memory: weights, training state (16 bytes per trained parameter), activations saved by one training step
    sec 3   quality: the lesson's evaluate_perplexity (token-weighted) vs a mean of batch means; pretraining PPL;
            greedy chat: stop rate, loops, identity replies
    sec 4   compute: the lesson's FFN FLOP formula vs counted FLOPs of prefill and decode
    sec 5   latency: the lesson's benchmark_forward, warm-up, prefill, TTFT, decode TPOT, tokens / s; LoRA merged vs not
    sec 6   operator counts per decode step (the launch-overhead view)
    sec 7   the final comparison table and figure
    sec 8   the five exercises
"""

import collections
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, CKPT, STUDENT, build_model, count_parameters, load_checkpoint  # noqa: E402
from minigpt.lora import apply_lora  # noqa: E402
from minigpt.moe import MoEFFN, moe_layers  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, pre_val, pretrain_val_docs, sft_loss  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
FIG = "docs/figures/part5_exp05_evaluation.png"
for p in CKPT.values():
    assert os.path.exists(p), f"missing {p}: run part5_exp02-04 first"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained("data/minimind")
D = load_sft_tensors(tok)
VX, VY = D["val"]
TX, TY = D["train"]
docs = pretrain_val_docs(tok)
ad = torch.load("outputs/part5_lora_adapter.pth", weights_only=True)


def lora_unmerged():
    m = apply_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), tuple(ad["targets"]),
                   rank=ad["rank"], alpha=ad["alpha"])
    m.load_state_dict(ad["adapter"], strict=False)
    return m


M = {"base (no SFT)": load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]),
     "dense (full FT)": load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"]),
     "LoRA (merged)": load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["lora"]),
     "LoRA (unmerged)": lora_unmerged(),
     "MoE (upcycled)": load_checkpoint(build_model(ffn="moe", d_ff_expert=1024, top_k=2), CKPT["moe"]),
     "student (distilled)": load_checkpoint(build_model(STUDENT), CKPT["student"])}
for m in M.values():
    m.eval()
MAIN = ["dense (full FT)", "LoRA (merged)", "MoE (upcycled)", "student (distilled)"]

# ============================================================
header("sec 1: parameters")
ffn = 2 * 256 * 1024
print(f"the lesson's arithmetic (MHA, GELU FFN, no bias): dense FFN {ffn:,} per layer, {4 * ffn:,} for 4 layers; "
      f"8 experts {8 * ffn:,} per layer, {4 * 8 * ffn:,} for 4; active top-2 {2 * ffn:,} per layer")
print(f"this repo's SwiGLU FFN has 3 matrices: {3 * 256 * 1024:,} per layer")
TRAIN_MODE = {"dense (full FT)": None, "LoRA (unmerged)": "lora", "MoE (upcycled)": None, "student (distilled)": None}


def active(m):
    tot = count_parameters(m)["total"]
    for L in moe_layers(m):
        pe = sum(p.numel() for p in L.experts[0].parameters())
        tot -= pe * (L.num_experts - L.top_k)
    return tot


P = {}
print(f"{'model':22s} {'total':>11s} {'trainable':>11s} {'frozen':>11s} {'active / token':>15s} {'router':>7s}")
for k in ["dense (full FT)", "LoRA (unmerged)", "LoRA (merged)", "MoE (upcycled)", "student (distilled)"]:
    m = M[k]
    c = count_parameters(m)
    if k == "LoRA (unmerged)":
        c = count_parameters(apply_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]),
                                        tuple(ad["targets"]), rank=ad["rank"], alpha=ad["alpha"]))
    router = sum(L.gate.weight.numel() for L in moe_layers(m))
    P[k] = dict(c, active=active(m))
    print(f"{k:22s} {c['total']:>11,} {c['trainable']:>11,} {c['frozen']:>11,} {active(m):>15,} {router:>7,}")

# ============================================================
header("sec 2: memory")


def saved_bytes(fn):
    tot = [0]

    def pack(t):
        tot[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return tot[0]


teacher = M["dense (full FT)"]


def train_step_fn(k):
    m = {"dense (full FT)": ModernGPT(**BASE.model_kwargs()), "LoRA (unmerged)": lora_unmerged(),
         "MoE (upcycled)": build_model(ffn="moe", d_ff_expert=1024, top_k=2), "student (distilled)": build_model(STUDENT)}[k]
    if k != "LoRA (unmerged)":
        m.load_state_dict(M[k].state_dict())
    m.train()

    def f():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            if k == "student (distilled)":
                with torch.no_grad():
                    teacher(TX[:8])
            sft_loss(m(TX[:8]), TY[:8])
    return f


MiB = 2 ** 20
MEM = {}
print(f"{'model':22s} {'weights bf16':>12s} {'weights fp32':>12s} {'train state':>12s} {'activations':>12s}  (batch 8 x 512)")
for k in ["dense (full FT)", "LoRA (unmerged)", "MoE (upcycled)", "student (distilled)"]:
    c = P[k]
    state = 16 * c["trainable"] + 4 * c["frozen"]                       # fp32 weights + grads + AdamW for trained params
    if k == "student (distilled)":
        state += 2 * P["dense (full FT)"]["total"]                     # + the bf16 teacher
    act = saved_bytes(train_step_fn(k))
    MEM[k] = dict(w16=c["total"] * 2, w32=c["total"] * 4, state=state, act=act)
    print(f"{k:22s} {c['total'] * 2 / MiB:10.1f} MiB {c['total'] * 4 / MiB:9.1f} MiB {state / MiB:9.1f} MiB {act / MiB:9.0f} MiB")
print("train state = 16 bytes per trained parameter (fp32 weight, grad, Adam m, v) + 4 per frozen one (+ teacher bf16 for KD)")

# ============================================================
header("sec 3: quality")


@torch.no_grad()
def evaluate_perplexity(model, loader, device):                  # the lesson's code
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for input_ids, labels in loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        logits = model(input_ids)
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        loss_sum = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
                                   ignore_index=-100, reduction="sum")
        valid_tokens = (shift_labels != -100).sum()
        total_loss += loss_sum.item()
        total_tokens += valid_tokens.item()
    mean_loss = total_loss / max(total_tokens, 1)
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss)}


@torch.no_grad()
def batch_mean(model, loader):
    ls = []
    for x, y in loader:
        ls.append(sft_loss(model(x), y).item())
    return sum(ls) / len(ls)


loader = DataLoader(TensorDataset(VX, VY), batch_size=4)
val = [json.loads(l)["conversations"] for l in open("outputs/sft_val1k.jsonl", encoding="utf-8")][:100]


@torch.no_grad()
def greedy(m, ids, n=160):
    lg, past = m(torch.tensor([ids]), use_cache=True); out = []
    for _ in range(n):
        nt = lg[:, -1].argmax(-1, keepdim=True)
        if nt.item() == tok.eos_token_id:
            return out, True
        out.append(nt.item()); lg, past = m(nt, past_key_values=past, use_cache=True)
    return out, False


def loops(s, n=8):
    g = [tuple(s[i:i + n]) for i in range(len(s) - n + 1)]
    return len(g) != len(set(g))


Q = {}
print(f"{'model':22s} {'SFT loss':>8s} {'SFT PPL':>8s} {'batch-mean':>10s} {'pretrain PPL':>12s} {'EOS':>7s} {'loops':>7s} {'identity':>8s}")
for k in ["base (no SFT)"] + MAIN:
    m = M[k]
    r = evaluate_perplexity(m, loader, torch.device("cpu"))
    bm = batch_mean(m, loader)
    pp = math.exp(pre_val(m, docs))
    eos = lp = idt = 0
    for c in val:
        o, st = greedy(m, tok(tok.apply_chat_template([c[0]], tokenize=False, add_generation_prompt=True)).input_ids)
        eos += st; lp += loops(o); idt += "jingyaogong" in tok.decode(o)
    Q[k] = dict(loss=r["loss"], ppl=r["perplexity"], bm=bm, pre_ppl=pp, eos=eos, loops=lp, ident=idt)
    print(f"{k:22s} {r['loss']:8.3f} {r['perplexity']:8.2f} {bm:10.3f} {pp:12.1f} {eos:4d}/100 {lp:4d}/100 {idt:5d}/100")
print(f"lesson's example: PPL = e^2.00 = {math.exp(2.0):.2f}, e^1.60 = {math.exp(1.6):.2f}")
assert abs(Q["LoRA (merged)"]["loss"] - evaluate_perplexity(M["LoRA (unmerged)"], loader, torch.device("cpu"))["loss"]) < 1e-3

# ============================================================
header("sec 4: compute (FLOPs counted by torch.utils.flop_counter)")
print(f"the lesson's dense FFN prefill estimate 4 B T d d_ff at B 8, T 512: {4 * 8 * 512 * 256 * 1024 / 1e9:.2f} GFLOP per layer; "
      f"SwiGLU has 3 matrices: 6 B T d d_ff = {6 * 8 * 512 * 256 * 1024 / 1e9:.2f}")


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            fn()
    return fc.get_total_flops()


FL = {}
xb = VX[:8]
for k in MAIN + ["LoRA (unmerged)"]:
    m = M[k]
    with torch.no_grad():
        _, past = m(xb[:, :128], use_cache=True)
    FL[k] = dict(prefill=flops(lambda: m(xb)), decode=flops(lambda: m(xb[:, 128:129], past_key_values=past, use_cache=True)))
    mlp = sum(flops(lambda: blk.mlp(torch.randn(8, 512, 256))) for blk in m.blocks[:1]) if k != "student (distilled)" else \
        flops(lambda: m.blocks[0].mlp(torch.randn(8, 512, 128)))
    print(f"{k:22s} prefill [8, 512] {FL[k]['prefill'] / 1e9:7.2f} GFLOP, decode step [8, 1] {FL[k]['decode'] / 1e6:7.1f} MFLOP, "
          f"one FFN layer [8, 512] {mlp / 1e9:5.2f} GFLOP")

# ============================================================
header("sec 5: latency (CPU, 16 threads, fp32)")


@torch.no_grad()
def benchmark_forward(model, input_ids, device, warmup=10, iterations=50):     # the lesson's code
    model.eval()
    for _ in range(warmup):
        _ = model(input_ids)
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        _ = model(input_ids)
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {"avg_latency_ms": elapsed * 1000 / iterations}


cpu = torch.device("cpu")
fresh = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"]).eval()
x1 = VX[:1]
with torch.no_grad():
    t = time.perf_counter(); fresh(x1); first = (time.perf_counter() - t) * 1000
print(f"warm-up matters: the first forward [1, 512] of a fresh model takes {first:.1f} ms, steady state "
      f"{benchmark_forward(fresh, x1, cpu)['avg_latency_ms']:.1f} ms (on CPU synchronize is not needed: execution is synchronous)")


@torch.no_grad()
def decode_bench(m, B, prompt=128, new=64, reps=3):
    ids = VX[:B, :prompt]
    best_ttft = best_tpot = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        lg, past = m(ids, use_cache=True)
        nt = lg[:, -1:].argmax(-1)
        ttft = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(new):
            lg, past = m(nt, past_key_values=past, use_cache=True)
            nt = lg[:, -1:].argmax(-1)
        tpot = (time.perf_counter() - t) / new
        best_ttft, best_tpot = min(best_ttft, ttft), min(best_tpot, tpot)
    return best_ttft * 1000, best_tpot * 1000


LAT = {}
print(f"{'model':22s} {'prefill 1x512':>13s} {'prefill 8x512':>13s} {'TTFT 1x128':>11s} {'TPOT B1':>8s} {'TPOT B8':>8s} {'tok/s B8':>9s}")
for k in MAIN + ["LoRA (unmerged)"]:
    m = M[k]
    p1 = benchmark_forward(m, VX[:1], cpu, warmup=3, iterations=10)["avg_latency_ms"]
    p8 = benchmark_forward(m, VX[:8], cpu, warmup=2, iterations=5)["avg_latency_ms"]
    ttft, tp1 = decode_bench(m, 1)
    _, tp8 = decode_bench(m, 8)
    LAT[k] = dict(p1=p1, p8=p8, ttft=ttft, tp1=tp1, tp8=tp8, tps=8 / tp8 * 1000)
    print(f"{k:22s} {p1:10.1f} ms {p8:10.1f} ms {ttft:8.1f} ms {tp1:5.2f} ms {tp8:5.2f} ms {8 / tp8 * 1000:9.0f}")

# ============================================================
header("sec 6: operators per decode step (batch 1)")


class OpCount(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.c = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.c[func.overloadpacket.__name__] += 1
        return func(*args, **(kwargs or {}))


OPS = {}
for k in MAIN + ["LoRA (unmerged)"]:
    m = M[k]
    with torch.no_grad():
        _, past = m(VX[:1, :128], use_cache=True)
        with OpCount() as oc:
            m(VX[:1, 128:129], past_key_values=past, use_cache=True)
    mm = sum(v for n, v in oc.c.items() if n in ("mm", "addmm", "bmm", "matmul", "linear"))
    OPS[k] = (sum(oc.c.values()), mm)
    print(f"{k:22s} {sum(oc.c.values()):5d} aten ops, {mm:4d} matrix products; top: {oc.c.most_common(4)}")

# ============================================================
header("sec 7: the comparison table")
rows = [("total params", lambda k: f"{P[k]['total'] / 1e6:.2f} M"),
        ("trainable params (its training)", lambda k: f"{P['LoRA (unmerged)' if 'LoRA' in k else k]['trainable'] / 1e6:.3f} M"),
        ("active params / token", lambda k: f"{P[k]['active'] / 1e6:.2f} M"),
        ("weight memory bf16 (deployed)", lambda k: f"{P[k]['total'] * 2 / MiB:.1f} MiB"),
        ("training state", lambda k: f"{MEM['LoRA (unmerged)' if 'LoRA' in k else k]['state'] / MiB:.1f} MiB"),
        ("activations / step", lambda k: f"{MEM['LoRA (unmerged)' if 'LoRA' in k else k]['act'] / MiB:.0f} MiB"),
        ("SFT val loss", lambda k: f"{Q[k]['loss']:.3f}"), ("SFT perplexity", lambda k: f"{Q[k]['ppl']:.2f}"),
        ("pretraining perplexity", lambda k: f"{Q[k]['pre_ppl']:.1f}"), ("stops with EOS / 100", lambda k: f"{Q[k]['eos']}"),
        ("loops / 100", lambda k: f"{Q[k]['loops']}"),
        ("prefill 8 x 512", lambda k: f"{LAT[k]['p8']:.0f} ms"), ("TTFT 1 x 128", lambda k: f"{LAT[k]['ttft']:.1f} ms"),
        ("decode TPOT batch 1", lambda k: f"{LAT[k]['tp1']:.2f} ms"), ("decode tokens / s, batch 8", lambda k: f"{LAT[k]['tps']:.0f}"),
        ("prefill GFLOP 8 x 512", lambda k: f"{FL[k]['prefill'] / 1e9:.1f}")]
print(f"{'metric':32s} " + " ".join(f"{k:>20s}" for k in MAIN))
for name, f in rows:
    print(f"{name:32s} " + " ".join(f"{f(k):>20s}" for k in MAIN))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
cols = ["C0", "C1", "C2", "C3"]
ax[0].bar(MAIN, [Q[k]["loss"] for k in MAIN], color=cols); ax[0].axhline(Q["base (no SFT)"]["loss"], ls=":", color="grey")
ax[0].set_title("SFT validation loss (lower is better; dotted: base)")
ax[1].bar(MAIN, [P[k]["total"] / 1e6 for k in MAIN], color=cols, alpha=0.4, label="total")
ax[1].bar(MAIN, [P[k]["active"] / 1e6 for k in MAIN], color=cols, label="active / token")
ax[1].set_title("parameters (M): total (light) vs active (dark)")
ax[2].bar(MAIN, [LAT[k]["tp1"] for k in MAIN], color=cols); ax[2].set_title("decode TPOT, batch 1 (ms, CPU)")
for a in ax:
    a.tick_params(axis="x", labelrotation=20, labelsize=8); a.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
assert Q["dense (full FT)"]["loss"] < Q["student (distilled)"]["loss"]
assert P["MoE (upcycled)"]["total"] > 2 * P["MoE (upcycled)"]["active"]                  # experts stored, not run

# ============================================================
header("sec 8: exercises")
print("Q1 B: all 8 experts are stored (sec 1/2: MoE total vs active)")
print("Q2 B: after merging there is no LoRA branch (sec 5/6: merged == dense cost)")
print("Q3 A: GPU / XPU launches are asynchronous; synchronize before reading the clock (CPU runs synchronously)")
print("Q4 B: not necessarily faster (sec 5: MoE vs dense)")
print("Q5 B: perplexity alone does not measure instruction following (sec 3)")
print("\nPART5 EXP05 PASS: parameters, memory, perplexity, FLOPs, latency, operator counts, comparison table")
