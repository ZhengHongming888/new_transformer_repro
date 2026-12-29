"""Part 4 Phase 2 / Experiment 02: MoE (Mixture of Experts).

Source: docs/english/part4_phase02_moe.md (Chinese: docs/chinese/part4_phase02_moe.md).
Needs: data from scripts/prepare_part2_data.sh (MiniMind pretraining subset).

    sec 1   dense FFN parameter count (4096 / 16384, 32 layers)
    sec 3   the router: softmax, top-k, renormalisation (the lesson's 0.30 / 0.25 example)
    sec 4   expert parameters: total vs active (the lesson's Expert has biases)
    sec 5/6 the lesson's MoEFeedForward: shapes, == dense reference, dispatch counts + prefix sum,
            router gradient with top-2 / top-1 / MiniMind's straight-through, speed of three implementations
    sec 7/8 pretraining dense vs MoE (aux loss on / off, top-1 with and without router gradient):
            loss, expert load, dead experts, tokens dropped at capacity factor 1.0 / 1.25 / 2.0
    sec 9   grouped-GEMM view: per-expert M, padding to tiles
    sec 10  expert parallelism on 2 devices: remote assignments and all-to-all bytes
    sec 11  dense vs MoE table
    sec 12  MiniMind's MOEFeedForward and aux loss vs this one
    sec 13  the five exercises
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
from minigpt import ModernGPT  # noqa: E402
from minigpt.moe import MoEFFN, aux_loss, make_moe_gpt, moe_layers  # noqa: E402
from minigpt.train_utils import compute_loss, get_lr, init_weights  # noqa: E402

torch.set_num_threads(16)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
PRE = os.path.join(TOK_DIR, "pretrain_t2t_mini_head31k.jsonl")
FIG = os.path.join(ROOT, "docs", "figures", "part4_exp02_moe.png")
assert os.path.exists(PRE), "run scripts/prepare_part2_data.sh first"
STEPS = int(os.environ.get("STEPS", 1500))
CFG = dict(vocab_size=6400, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


# ============================================================
header("sec 1: dense FFN parameters")
n = 4096 * 16384 + 16384 * 4096
print(f"d_model 4096, d_ff 16384: {n:,} FFN parameters per layer (no bias); x 32 layers = {32 * n / 1e9:.2f} B")
assert n == 134_217_728
print(f"MiniGPT dense SwiGLU d_ff 1024: {3 * 256 * 1024:,} per layer; the lesson's 2-matrix GELU FFN: {2 * 256 * 1024:,}")

# ============================================================
header("sec 3: the router")
p = torch.tensor([0.05, 0.30, 0.08, 0.25, 0.10, 0.07, 0.10, 0.05])
w, i = torch.topk(p, 2)
wn = w / w.sum()
print(f"router probs {[round(v, 2) for v in p.tolist()]} (sum {p.sum():.2f}) -> top-2 experts {i.tolist()}, weights "
      f"{[round(v, 2) for v in w.tolist()]} -> renormalised "
      f"{[round(v, 3) for v in wn.tolist()]}")
assert i.tolist() == [1, 3] and abs(wn[0] - 0.545) < 1e-3
gate = nn.Linear(256, 8, bias=False)
print(f"W_router {list(gate.weight.shape)}; one token x [256] -> z {list(gate(torch.randn(256)).shape)}")

# ============================================================
header("sec 4-6: the lesson's Expert / MoEFeedForward")


class Expert(nn.Module):                                   # the lesson's code
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class MoEFeedForward(nn.Module):                           # the lesson's code
    def __init__(self, d_model=256, d_ff=1024, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x):
        B, T, C = x.shape
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(x)
        for expert_id, expert in enumerate(self.experts):
            token_mask = (indices == expert_id)
            token_positions = token_mask.any(dim=-1)
            if not token_positions.any():
                continue
            selected_x = x[token_positions]
            expert_output = expert(selected_x)
            selected_weights = (weights[token_mask])
            weighted_output = (expert_output * selected_weights.unsqueeze(-1))
            output[token_positions] += weighted_output
        return output


torch.manual_seed(0)
moe = MoEFeedForward()
e_params = sum(p.numel() for p in moe.experts[0].parameters())
print(f"one Expert: {e_params:,} parameters (lesson: 256x1024 + 1024x256 = 524,288; nn.Linear adds {e_params - 524288:,} bias)")
print(f"8 experts {8 * e_params:,} (lesson 4,194,304), active per token with top-2 {2 * e_params:,} (lesson 1,048,576), "
      f"router {moe.gate.weight.numel():,}")
x = torch.randn(2, 4, 256)
lg = moe.gate(x)
wts, idx = torch.topk(F.softmax(lg, -1), 2, dim=-1)
print(f"x {list(x.shape)} -> router logits {list(lg.shape)} -> top-k weights {list(wts.shape)}, indices {list(idx.shape)}; "
      f"{idx.numel()} token-to-expert assignments")
for t in range(4):
    print(f"  token {t} -> experts {idx[0, t].tolist()}")
out = moe(x)
with torch.no_grad():
    allx = torch.stack([e(x) for e in moe.experts], -2)                         # [2, 4, 8, 256]: every expert on every token
    wn_ = wts / wts.sum(-1, keepdim=True)
    ref = (allx.gather(-2, idx[..., None].expand(-1, -1, -1, 256)) * wn_[..., None]).sum(-2)
print(f"output {list(out.shape)}; lesson's loop == dense reference: max diff {(out - ref).abs().max().item():.1e}")
assert (out - ref).abs().max() < 1e-5
lesson_idx = torch.tensor([[1, 3], [0, 5], [1, 7], [2, 3]])
counts = torch.bincount(lesson_idx.flatten(), minlength=8)
print(f"the lesson's dispatch example: counts per expert {counts.tolist()}, exclusive prefix sum (offsets) "
      f"{(torch.cumsum(counts, 0) - counts).tolist()}")
assert counts.tolist() == [1, 2, 1, 2, 0, 1, 0, 1] and (torch.cumsum(counts, 0) - counts).tolist() == [0, 1, 3, 4, 6, 6, 7, 7]

# my sorted dispatch with the lesson's experts == the lesson's loop
mine = MoEFFN(256, 1024, 8, 2, aux_coef=0)
mine.gate, mine.experts = moe.gate, moe.experts
print(f"sorted dispatch (minigpt/moe.py) with the same gate + experts: max diff {(mine(x) - out).abs().max().item():.1e}")
assert (mine(x) - out).abs().max() < 1e-5

print("router gradient from the output alone (no aux loss):")
for name, k, st in (("top-2, renormalised", 2, True), ("top-1, renormalised (the lesson's code with top_k=1)", 1, False),
                    ("top-1, MiniMind straight-through", 1, True)):
    torch.manual_seed(0)
    m_ = MoEFFN(256, 256, 8, k, aux_coef=0, straight_through=st)
    m_(torch.randn(4, 16, 256)).pow(2).sum().backward()
    gn = m_.gate.weight.grad.norm().item() if m_.gate.weight.grad is not None else 0.0
    print(f"  {name:52s} |grad W_router| = {gn:.3e}")
    if k == 1 and not st:
        assert gn < 1e-3                                          # d(w / w)/dw = 0: only float rounding is left
    else:
        assert gn > 0
torch.manual_seed(0)
lm1 = MoEFeedForward(top_k=1)
lm1(torch.randn(4, 16, 256)).pow(2).sum().backward()
print(f"  the lesson's MoEFeedForward(top_k=1) itself: |grad W_router| = {lm1.gate.weight.grad.norm().item():.3e} "
      f"(weights / weights.sum() == 1: only rounding noise, the router never learns from the loss)")
assert lm1.gate.weight.grad.norm() < 1e-3

xb = torch.randn(8, 512, 256)
big = MoEFeedForward()
srt = MoEFFN(256, 1024, 8, 2, aux_coef=0)
srt.gate, srt.experts = big.gate, big.experts
with torch.no_grad():
    for name, f in (("lesson: boolean mask per expert", big), ("sorted dispatch + index_add", srt),
                    ("dense: all 8 experts on every token", lambda z: torch.stack([e(z) for e in big.experts], -2).sum(-2))):
        f(xb); t = time.perf_counter()
        for _ in range(5):
            f(xb)
        print(f"  CPU [8, 512, 256] {name:36s}: {(time.perf_counter() - t) / 5 * 1000:6.1f} ms")

# ============================================================
header("sec 7/8: pretraining dense vs MoE, load balancing")
tok = AutoTokenizer.from_pretrained(TOK_DIR)
BOS, EOS = tok.bos_token_id, tok.eos_token_id
texts = [json.loads(l)["text"] for l in open(PRE, encoding="utf-8")]
stream = []
for t in texts[:30000]:
    stream += [BOS] + tok.encode(t, add_special_tokens=False) + [EOS]
nchunk = len(stream) // 512
chunks = torch.tensor(stream[:nchunk * 512]).view(nchunk, 512)
val_docs = [torch.tensor([BOS] + tok.encode(t, add_special_tokens=False)[:510] + [EOS]) for t in texts[30000:30300]]
vstream = torch.cat(val_docs)
vchunks = vstream[:len(vstream) // 512 * 512].view(-1, 512)[:32]
print(f"{len(chunks):,} packed training chunks of 512; held-out: 300 documents, {len(vchunks)} chunks for routing statistics")


@torch.no_grad()
def eval_docs(model):
    model.eval(); tot = n_ = 0.0
    for d in val_docs:
        tot += F.cross_entropy(model(d[None])[0, :-1].float(), d[1:], reduction="sum").item(); n_ += len(d) - 1
    model.train()
    return tot / n_


def train(name, model, steps=STEPS, seed=0, log_every=500):
    torch.manual_seed(seed)
    init_weights(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(seed))
    hist = dict(step=[0], val=[eval_docs(model)], aux=[])
    t1 = time.perf_counter(); model.train()
    for step in range(1, steps + 1):
        ids = chunks[order[(step - 1) * 8 % len(chunks):][:8]]
        for g in opt.param_groups:
            g["lr"] = get_lr(step, steps, 3e-4, 0.05)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = compute_loss(model(ids), ids)
        a = aux_loss(model)
        opt.zero_grad(set_to_none=True)
        (loss + a).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        hist["aux"].append(a.item())
        if step % log_every == 0 or step == steps:
            hist["step"].append(step); hist["val"].append(eval_docs(model))
            print(f"  [{name}] step {step:5d} train {loss.item():.3f} aux {a.item():.4f} held-out {hist['val'][-1]:.3f} "
                  f"({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1
    return model, hist


RUNS = [("dense SwiGLU d_ff 1024", lambda: ModernGPT(**CFG)),
        ("MoE 8 x d_ff 512, top-2, aux 0.01", lambda: make_moe_gpt(CFG, 512, 8, 2, aux_coef=0.01)),
        ("MoE 8 x d_ff 512, top-2, no aux", lambda: make_moe_gpt(CFG, 512, 8, 2, aux_coef=0.0)),
        ("MoE 8 x d_ff 1024, top-1, no router grad", lambda: make_moe_gpt(CFG, 1024, 8, 1, aux_coef=0.0, straight_through=False)),
        ("MoE 8 x d_ff 1024, top-1, ST + aux 0.01", lambda: make_moe_gpt(CFG, 1024, 8, 1, aux_coef=0.01, straight_through=True))]
runs = {}
for name, mk in RUNS:
    runs[name] = train(name, mk())


def ffn_params(m):
    tot = act = 0
    for blk in m.blocks:
        if isinstance(blk.mlp, MoEFFN):
            pe = sum(p.numel() for p in blk.mlp.experts[0].parameters())
            tot += pe * blk.mlp.num_experts + blk.mlp.gate.weight.numel()
            act += pe * blk.mlp.top_k + blk.mlp.gate.weight.numel()
        else:
            pe = sum(p.numel() for p in blk.mlp.parameters()); tot += pe; act += pe
    return tot, act


@torch.no_grad()
def routing_stats(m):
    """Per layer on 32 held-out chunks: load share per expert, dead experts, drops at a capacity factor per batch of 4096."""
    m.eval()
    loads, drops = [], {1.0: 0, 1.25: 0, 2.0: 0}
    per_layer = [torch.zeros(8) for _ in moe_layers(m)]
    total = 0
    for b in range(0, len(vchunks), 8):
        m(vchunks[b:b + 8])
        for li, L in enumerate(moe_layers(m)):
            c = L.last_counts.float()
            per_layer[li] += c
            A = c.sum().item(); total += A
            for cf in drops:
                cap = math.floor(A / L.num_experts * cf)
                drops[cf] += (c - cap).clamp(min=0).sum().item()
    m.train()
    shares = [pl / pl.sum() for pl in per_layer]
    return shares, {cf: v / total for cf, v in drops.items()}


print(f"\n{'run':<42s} {'FFN total':>10s} {'FFN active':>10s} {'held-out':>9s} {'max share':>9s} {'<2% experts':>11s} "
      f"{'drop@1.0':>8s} {'@1.25':>6s} {'@2.0':>6s} {'min':>5s}")
stats = {}
for name, (m, h) in runs.items():
    tot, act = ffn_params(m)
    row = f"{name:<42s} {tot:>10,} {act:>10,} {h['val'][-1]:9.3f}"
    if moe_layers(m):
        shares, dr = routing_stats(m)
        stats[name] = (shares, dr)
        mx = max(s.max().item() for s in shares)
        dead = sum((s < 0.02).sum().item() for s in shares)
        row += f" {mx:9.1%} {dead:>8d}/32 {dr[1.0]:8.1%} {dr[1.25]:6.1%} {dr[2.0]:6.1%}"
    print(row + f" {h['time'] / 60:5.1f}")
H = {k: h for k, (_, h) in runs.items()}
for name, (shares, _) in stats.items():
    print(f"  {name}: load share per expert, layer 0 {[round(v, 3) for v in shares[0].tolist()]}, layer 3 {[round(v, 3) for v in shares[3].tolist()]}")
if STEPS >= 1000:
    a, na = stats["MoE 8 x d_ff 512, top-2, aux 0.01"], stats["MoE 8 x d_ff 512, top-2, no aux"]
    assert max(s.max() for s in a[0]) < max(s.max() for s in na[0])                  # aux loss flattens the load
    assert a[1][1.25] < na[1][1.25]                                                   # and drops fewer tokens at capacity
    assert H["MoE 8 x d_ff 512, top-2, aux 0.01"]["val"][-1] < H["dense SwiGLU d_ff 1024"]["val"][-1] + 0.1

# routing never changes for the top-1 model without router gradient
m1 = runs["MoE 8 x d_ff 1024, top-1, no router grad"][0]
g_now = m1.blocks[0].mlp.gate.weight.detach().clone()
m_init = make_moe_gpt(CFG, 1024, 8, 1, aux_coef=0.0, straight_through=False)
torch.manual_seed(0)                                                     # same order as train(): seed, then init_weights
g_init = init_weights(m_init).blocks[0].mlp.gate.weight
print(f"top-1 without router gradient: W_router after training vs at init, relative change "
      f"{((g_now - g_init).norm() / g_init.norm()).item():.2%} (only weight decay moves it)")

# what does each expert see? enrichment of tokens per expert (layer 0, top-2 + aux)
mA = runs["MoE 8 x d_ff 512, top-2, aux 0.01"][0].eval()
with torch.no_grad():
    mA(vchunks[:8])
L0 = moe_layers(mA)[0]
ids_flat = vchunks[:8].reshape(-1)
freq = torch.bincount(ids_flat, minlength=6400).float()
print("layer 0 experts, most over-represented tokens (count >= 20) - expert IDs are not hand-made topics:")
for e in range(8):
    sel = ids_flat[(L0.last_idx == e).any(-1)]
    c = torch.bincount(sel, minlength=6400).float()
    ratio = torch.where(freq >= 20, c / freq.clamp(min=1), torch.zeros_like(c))
    top = ratio.topk(4).indices.tolist()
    print(f"  expert {e}: " + ", ".join(f"{tok.decode([t])!r} {ratio[t]:.0%}" for t in top))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for (k, h), c in zip(H.items(), ("k", "C0", "C3", "C7", "C2")):
    ax[0].plot(h["step"], h["val"], "o-", ms=3, color=c, label=k)
ax[0].set_ylim(3.9, 6.0)
ax[0].set_title("held-out pretraining loss"); ax[0].set_xlabel("step (batch 8 x 512)"); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
names = list(stats)
for j, nm in enumerate(names):
    s = torch.stack(stats[nm][0]).mean(0)
    ax[1].bar([e + j * 0.2 - 0.4 for e in range(8)], s.sort(descending=True).values.tolist(), width=0.2, label=nm)
ax[1].axhline(1 / 8, color="grey", ls=":", lw=1)
ax[1].set_title("expert load share, sorted (mean over 4 layers)"); ax[1].set_xlabel("expert rank"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print("saved docs/figures/part4_exp02_moe.png")

# ============================================================
header("sec 9: grouped GEMM view (MoE top-2 + aux, layer 0, one batch of 8 x 512)")
cnt = L0.last_counts
print(f"per-expert M (rows of its GEMM [M, 256] @ [256, 512]): {cnt.tolist()}, sum {cnt.sum().item()} = 4096 tokens x 2")
for tile in (16, 32, 128):
    padded = (torch.ceil(cnt.float() / tile) * tile).sum().item()
    print(f"  tile M {tile:3d}: {padded:.0f} rows computed for {cnt.sum().item()} real ({cnt.sum().item() / padded:.1%} useful)")

# ============================================================
header("sec 10: expert parallelism on 2 devices (experts 0-3 on XPU 0, 4-7 on XPU 1)")
idx0 = L0.last_idx                                                       # [4096, 2]
home = (torch.arange(len(idx0)) >= len(idx0) // 2).long()               # first half of the tokens lives on device 0
remote = ((idx0 // 4) != home[:, None]).sum().item()
print(f"{remote:,} of {idx0.numel():,} assignments ({remote / idx0.numel():.1%}) cross devices; dispatch + combine in bf16: "
      f"{remote * 256 * 2 * 2 / 2 ** 20:.1f} MiB per MoE layer per batch (all-to-all)")
both = ((idx0 // 4)[:, 0] != (idx0 // 4)[:, 1]).float().mean().item()
print(f"tokens whose two experts sit on different devices: {both:.1%}")

# ============================================================
header("sec 11: dense vs MoE (the lesson's GELU FFN, d_model 256, d_ff 1024)")
print(f"{'':32s} {'dense':>10s} {'MoE 8, top-2':>13s}")
print(f"{'FFN parameters':32s} {524288:>10,} {8 * 524288:>13,}")
print(f"{'active FFN parameters / token':32s} {524288:>10,} {2 * 524288:>13,}")
print("FLOPs per token follow the active parameters: this MoE does 2x the dense FFN compute (plus router, dispatch, combine)")

# ============================================================
header("sec 12: MiniMind's MOEFeedForward vs minigpt/moe.py")
torch.manual_seed(0)
probs = F.softmax(torch.randn(4096, 8), -1)
_, ti = torch.topk(probs, 2, -1)
load = F.one_hot(ti, 8).float().mean(0)                                  # MiniMind: [k, E]
mm_aux = (load * probs.mean(0)).sum() * 8
f = torch.bincount(ti.flatten(), minlength=8).float() / ti.numel()
ours = 8 * (f * probs.mean(0)).sum()
print(f"aux loss on the same routing: MiniMind {mm_aux:.4f}, Switch / minigpt {ours:.4f} -> ratio {mm_aux / ours:.2f} = top_k")
assert abs(mm_aux / ours - 2) < 1e-4
print("MiniMind defaults: num_experts 4, num_experts_per_tok 1, norm_topk_prob True (top-1 uses the straight-through "
      "trick so the router still learns), router_aux_loss_coef 5e-4, experts = the same SwiGLU FeedForward as dense")

# ============================================================
header("sec 13: exercises")
print("Q1 B: 16 experts, top-k 2: each token runs at most 2 experts (all 16 stay in memory)")
print("Q2 C: router output [B, T, 8]; after top-k [B, T, 2] (sec 5)")
print("Q3 A: load balancing keeps tokens from piling onto a few experts (sec 7/8: max share and drops without aux)")
print("Q4 B: expert parallelism needs all-to-all dispatch / combine (sec 10)")
print("Q5 B: total = all experts, active = the experts a token actually runs (sec 4)")
print("\nPART4 EXP02 PASS: router, lesson MoEFeedForward, dispatch, router gradient, load balancing, capacity, EP, MiniMind")
