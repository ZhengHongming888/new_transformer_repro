"""Part 7 Phase 5 / Experiment 05: advanced MoE: router, dispatch / compute / combine, grouped GEMM, expert parallelism,
load balancing, where the time of an MoE layer goes.

Source: docs/english/part7_phase05_advanced_moe.md (Chinese: docs/chinese/part7_phase05_advanced_moe.md).
Needs: outputs/part5_moe_sft.pth (part5_exp03: 8 experts x 1024, top-2, upcycled from the SFT model), the Part 2 data,
the Qwen3.5 / 3.6 configs in experiments/part7_phase1_architecture/configs/.
The lesson's "Phase 6: Advanced MoE + MTP" is split in this repo: this phase is the MoE half, Phase 06 the MTP half.

    sec 1   why MoE: the dense FFN's 524,288 parameters work for every token
    sec 2   the router: the lesson's p = [.05 .10 .30 .08 .20 .12 .10 .05] -> experts 2, 4 with 0.6 / 0.4; shapes from
            [2, 4, 256] to 16 assignments; dispatch -> expert compute -> combine written out == the MoE module
    sec 3   fine-grained and shared experts (combinations), Qwen3.5-35B-A3B vs Qwen3.6-35B-A3B configs
    sec 4.1 grouped GEMM: the lesson's per-expert token counts, one GEMM per expert vs padded batched GEMM vs one
            dense GEMM; stage-by-stage latency of a real MoE layer from decode (1 token) to prefill (4,096 tokens)
    sec 4.2 expert parallelism: real routing of the Part 5 MoE model on held-out text, EP = 4 placement, remote
            assignments, all-to-all bytes, device imbalance, capacity drops
    sec 4.4 DeepSeek-V3's auxiliary-loss-free balancing applied to the trained router's scores: load before / after
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt.config import BASE, CKPT, build_model, load_checkpoint  # noqa: E402
from minigpt.moe import MoEFFN, moe_layers  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
FIG = "docs/figures/part7_exp05_advanced_moe.png"
CFG_DIR = "experiments/part7_phase1_architecture/configs"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


def median_time(fn, reps=50, warm=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


# ============================================================
header("sec 1: why MoE")
print(f"dense FFN 256 -> 1024 -> 256: 2 x 256 x 1024 = {2 * 256 * 1024:,} parameters (SwiGLU: {3 * 256 * 1024:,}), the same "
      f"weights for every token, whether it is math, code or prose")

# ============================================================
header("sec 2: the router")
torch.manual_seed(0)
moe = MoEFFN(256, 1024, num_experts=8, top_k=2, aux_coef=0.0).eval()
p = torch.tensor([0.05, 0.10, 0.30, 0.08, 0.20, 0.12, 0.10, 0.05])
s = p.log()                                                                   # scores whose softmax is p
pp = F.softmax(s, -1)
w, idx = torch.topk(pp, 2)
w = w / w.sum()
print(f"W_r [8, 256], one token x [256] -> scores s [8] -> softmax p {[round(v, 2) for v in pp.tolist()]}")
print(f"  top-2 experts {idx.tolist()}, renormalised weights {[round(v, 3) for v in w.tolist()]} -> y = 0.6 E2(x) + 0.4 E4(x)")
assert idx.tolist() == [2, 4] and abs(w[0] - 0.6) < 1e-6
x1 = torch.randn(256)
with torch.no_grad():
    y_manual = 0.6 * moe.experts[2](x1) + 0.4 * moe.experts[4](x1)
    moe.gate.weight.zero_()
    moe.gate.weight[:, 0] = s / x1[0]                                          # make the router produce exactly s for x1
    y_mod = moe(x1.view(1, 1, 256))[0, 0]
print(f"  with the router forced to these scores, the MoE module's output == 0.6 E2(x) + 0.4 E4(x): max |diff| "
      f"{(y_mod - y_manual).abs().max().item():.1e}")
assert (y_mod - y_manual).abs().max() < 1e-5
torch.manual_seed(1)
moe = MoEFFN(256, 1024, num_experts=8, top_k=2, aux_coef=0.0).eval()
X = torch.randn(2, 4, 256)
Xf = X.reshape(-1, 256)
with torch.no_grad():
    S = Xf @ moe.gate.weight.T                                                # [8 tokens, 8 experts]
    P = F.softmax(S, -1)
    Wt, I = torch.topk(P, 2, -1); Wt = Wt / Wt.sum(-1, keepdim=True)
    # 1 dispatch: group the 16 assignments by expert
    flat = I.reshape(-1); order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=8)
    tok_of = order // 2
    buf = Xf[tok_of]                                                          # [16, 256] permuted token copies
    # 2 expert compute, 3 combine
    out = torch.zeros_like(Xf); start = 0
    for e in range(8):
        n = counts[e].item()
        if n:
            ye = moe.experts[e](buf[start:start + n])
            out.index_add_(0, tok_of[start:start + n], ye * Wt.reshape(-1)[order[start:start + n], None])
        start += n
    ref = moe(X).reshape(-1, 256)
print(f"X [2, 4, 256] -> X_flat {list(Xf.shape)} -> S = X W_r^T {list(S.shape)} -> top-2 I {list(I.shape)} -> "
      f"{I.numel()} token-expert assignments (8 tokens, 2 experts each)")
print(f"  dispatch: sort by expert, counts per expert {counts.tolist()}, permuted buffer {list(buf.shape)}; compute per expert; "
      f"combine with index_add: == MoE module {(out - ref).abs().max().item():.1e}")

# ============================================================
header("sec 3: fine-grained and shared experts; Qwen3.5 vs Qwen3.6")
print(f"8 x 1024 top-2: total width {8 * 1024:,}, active {2 * 1024:,}, C(8, 2) = {math.comb(8, 2):,}; 32 x 256 top-8: total "
      f"{32 * 256:,}, active {8 * 256:,}, C(32, 8) = {math.comb(32, 8):,}")
q5 = json.load(open(f"{CFG_DIR}/qwen3_5_35b_a3b_config.json"))["text_config"]
q6 = json.load(open(f"{CFG_DIR}/qwen3_6_35b_a3b_config.json"))["text_config"]
keys = sorted(set(q5) | set(q6))
diff = {k: (q5.get(k), q6.get(k)) for k in keys if q5.get(k) != q6.get(k)}
arch = ("hidden_size", "num_hidden_layers", "layer_types", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
        "shared_expert_intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "linear_num_key_heads",
        "linear_num_value_heads", "vocab_size", "max_position_embeddings", "mtp_num_hidden_layers")
print(f"Qwen3.5-35B-A3B vs Qwen3.6-35B-A3B config.json: {len(keys)} keys, differing {diff}; the {len(arch)} architecture "
      f"keys are identical: {all(q5.get(k) == q6.get(k) for k in arch)}")
print(f"  MoE: {q6['num_experts']} routed experts of width {q6['moe_intermediate_size']}, top-{q6['num_experts_per_tok']}, + 1 shared "
      f"of width {q6['shared_expert_intermediate_size']} with a sigmoid gate (shared_expert_gate [1, 2048]); per token per layer "
      f"{q6['num_experts_per_tok'] + 1} x 3 x {q6['hidden_size']} x {q6['moe_intermediate_size']} = "
      f"{(q6['num_experts_per_tok'] + 1) * 3 * q6['hidden_size'] * q6['moe_intermediate_size'] / 1e6:.1f} M active expert weights "
      f"of {(q6['num_experts'] + 1) * 3 * q6['hidden_size'] * q6['moe_intermediate_size'] / 1e6:.0f} M")

# ============================================================
header("sec 4.1: grouped GEMM")
counts_l = [128, 64, 256, 32, 192, 64, 128, 160]
W1 = torch.randn(8, 256, 1024) * 0.02


def loop_gemm(Xs):
    return [Xs[e] @ W1[e] for e in range(8)]


def padded_bmm(Xp):
    return torch.bmm(Xp, W1)


GG = {}
for scale, label in ((1 / 32, "decode-like (x1/32)"), (1, "the lesson's counts"), (16, "prefill-like (x16)")):
    cn = [max(1, int(c * scale)) for c in counts_l]
    Xs = [torch.randn(c, 256) for c in cn]
    Xp = torch.zeros(8, max(cn), 256)
    for e, c in enumerate(cn):
        Xp[e, :c] = Xs[e]
    Xall = torch.cat(Xs)
    t_loop = median_time(lambda: loop_gemm(Xs))
    t_pad = median_time(lambda: padded_bmm(Xp))
    t_one = median_time(lambda: Xall @ W1[0])
    fl = 2 * sum(cn) * 256 * 1024
    GG[label] = dict(counts=cn, loop=t_loop, pad=t_pad, one=t_one, waste=1 - sum(cn) / (8 * max(cn)))
    print(f"  {label:22s} tokens per expert {cn} ({sum(cn):,} assignments): 8 GEMMs {t_loop * 1e6:8.0f} us "
          f"({fl / t_loop / 1e9:5.1f} GFLOP/s) | padded batched GEMM {t_pad * 1e6:8.0f} us ({1 - sum(cn) / (8 * max(cn)):.0%} "
          f"padding) | one dense GEMM of all tokens {t_one * 1e6:7.0f} us (lower bound)")
# stage-by-stage latency of a real MoE layer
moe_m = load_checkpoint(build_model(BASE, ffn="moe", d_ff_expert=1024, top_k=2), CKPT["moe"]).eval()
L0 = moe_layers(moe_m)[0]


def staged(xf):
    """MoEFFN.forward split into its stages (same arithmetic)."""
    T = {}
    t0 = time.perf_counter(); logits = L0.gate(xf); T["router GEMM"] = time.perf_counter() - t0
    t0 = time.perf_counter(); probs = F.softmax(logits.float(), -1); w_, i_ = torch.topk(probs, 2, -1); w_ = w_ / w_.sum(-1, keepdim=True)
    T["softmax + top-k"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    fe = i_.reshape(-1); od = torch.argsort(fe, stable=True); cnt = torch.bincount(fe, minlength=8)
    off = (torch.cumsum(cnt, 0) - cnt).tolist(); cl = cnt.tolist(); tk = od // 2; ws = w_.reshape(-1)[od].unsqueeze(-1)
    xs = xf[tk]
    T["dispatch (sort, gather)"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    outs = [L0.experts[e](xs[off[e]:off[e] + cl[e]]) if cl[e] else None for e in range(8)]
    T["expert FFNs"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    y = torch.zeros_like(xf)
    for e in range(8):
        if cl[e]:
            y.index_add_(0, tk[off[e]:off[e] + cl[e]], outs[e] * ws[off[e]:off[e] + cl[e]])
    T["combine (weight, scatter-add)"] = time.perf_counter() - t0
    return y, T


STG = {}
with torch.no_grad():
    for N in (1, 8, 512, 4096):
        xf = torch.randn(N, 256)
        y, _ = staged(xf)
        assert (y - L0(xf.view(1, N, 256)).view(N, 256)).abs().max() < 1e-4
        acc = {}
        for _ in range(30):
            _, T = staged(xf)
            for k, v in T.items():
                acc.setdefault(k, []).append(v)
        med = {k: sorted(v)[15] for k, v in acc.items()}
        tot = sum(med.values())
        STG[N] = med
        print(f"  MoE layer (8 x 1024, top-2), {N:5d} tokens: {tot * 1e6:7.0f} us = " +
              ", ".join(f"{k} {v / tot:.0%}" for k, v in med.items()))

# ============================================================
header("sec 4.2: expert parallelism, on real routing")
tok = AutoTokenizer.from_pretrained("data/minimind")
lines = open("data/minimind/pretrain_t2t_mini_head31k.jsonl", encoding="utf-8").readlines()[30000:30300]
docs = [torch.tensor([tok.bos_token_id] + tok.encode(json.loads(l)["text"], add_special_tokens=False)[:510]) for l in lines]
loads = [torch.zeros(8) for _ in moe_layers(moe_m)]
scores0, idx_all = [], [[] for _ in moe_layers(moe_m)]
hook_in = {}
h = L0.gate.register_forward_hook(lambda m_, i_, o_: hook_in.setdefault("s", []).append(o_.detach()))
with torch.no_grad():
    for d in docs:
        moe_m(d[None])
        for li, L in enumerate(moe_layers(moe_m)):
            loads[li] += L.last_counts.float(); idx_all[li].append(L.last_idx)
h.remove()
n_tok = sum(len(d) for d in docs)
print(f"Part 5 MoE model (8 x 1024, top-2, upcycled + SFT) on 300 held-out documents, {n_tok:,} tokens, {2 * n_tok:,} "
      f"assignments per layer")
EP = {}
for li, ld in enumerate(loads):
    share = ld / ld.sum()
    I_ = torch.cat(idx_all[li])                                               # [tokens, 2]
    dev_of_expert = torch.arange(8) // 2                                      # EP = 4: E0-1 on XPU 0, E2-3 on XPU 1, ...
    src = torch.arange(len(I_)) % 4                                           # tokens spread evenly over the 4 devices
    remote = (dev_of_expert[I_] != src[:, None]).float().mean().item()
    dev_load = torch.bincount(dev_of_expert[I_].reshape(-1), minlength=4).float()
    dev_load = dev_load / dev_load.sum()
    cap = {}
    for cf in (1.0, 1.25, 2.0):                                               # per batch of 4,096 tokens
        drops = tot_a = 0
        for b in range(0, len(I_) - 4096 + 1, 4096):
            c = torch.bincount(I_[b:b + 4096].reshape(-1), minlength=8).float()
            lim = math.floor(4096 * 2 / 8 * cf)
            drops += (c - lim).clamp(min=0).sum().item(); tot_a += c.sum().item()
        cap[cf] = drops / max(tot_a, 1)
    EP[li] = dict(share=share.tolist(), remote=remote, dev=dev_load.tolist(), cap=cap)
    print(f"  layer {li}: expert load {[f'{v:.1%}' for v in share.tolist()]} (hot expert {share.max() / share.mean():.2f}x "
          f"the mean); EP 4: {remote:.1%} of assignments remote, device load {[f'{v:.0%}' for v in dev_load.tolist()]}; "
          f"dropped at capacity factor 1.0 / 1.25 / 2.0: {cap[1.0]:.1%} / {cap[1.25]:.1%} / {cap[2.0]:.1%}")
rem = sum(e["remote"] for e in EP.values()) / len(EP)
print(f"  all-to-all per token per MoE layer: 2 assignments x {rem:.0%} remote x 256 x 2 bytes x 2 (dispatch + combine) = "
      f"{2 * rem * 256 * 2 * 2:.0f} bytes; uniform placement would give 75%; for Qwen3.6 (top-8, d 2048, bf16, EP 4): "
      f"8 x 0.75 x 2048 x 2 x 2 = {8 * 0.75 * 2048 * 2 * 2 / 1024:.0f} KiB per token per layer, x 40 layers = "
      f"{8 * 0.75 * 2048 * 2 * 2 * 40 / 2**20:.2f} MiB")

# ============================================================
header("sec 4.4: auxiliary-loss-free balancing on the trained router")
S0 = torch.cat(hook_in["s"]).float()                                          # layer-0 router scores [tokens, 8]
sc = torch.sigmoid(S0)
bias = torch.zeros(8)
sel0 = torch.topk(sc, 2, -1).indices
hist = []
for it in range(301):
    sel = torch.topk(sc + bias, 2, -1).indices
    c = torch.bincount(sel.reshape(-1), minlength=8).float()
    if it in (0, 10, 50, 100, 300):
        hist.append((it, (c / c.sum()).tolist()))
    bias += 1e-3 * torch.sign(c.mean() - c)
changed = (torch.sort(sel, -1).values != torch.sort(sel0, -1).values).any(-1).float().mean().item()
for it, sh in hist:
    print(f"  after {it:3d} bias updates (gamma 1e-3): load max {max(sh):.1%} min {min(sh):.1%} (uniform 12.5%)")
w_sel = sc.gather(-1, sel); w_sel = w_sel / w_sel.sum(-1, keepdim=True)
print(f"  bias range [{bias.min():+.3f}, {bias.max():+.3f}]; {changed:.1%} of tokens changed one of their experts; gating weights "
      f"still use the unbiased scores (mean top weight {w_sel.max(-1).values.mean():.3f}), so no loss term pulls on the model")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump(dict(GG=GG, STG={str(k): v for k, v in STG.items()}, EP={str(k): v for k, v in EP.items()}, BAL=hist), f_)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
Ns = list(STG); names = list(STG[Ns[0]])
bottom = [0.0] * len(Ns)
for nm, c in zip(names, ("C0", "C1", "C2", "C3", "C4")):
    v = [STG[n][nm] / sum(STG[n].values()) for n in Ns]
    ax[0].bar(range(len(Ns)), v, bottom=bottom, color=c, label=nm); bottom = [a + b for a, b in zip(bottom, v)]
ax[0].set_xticks(range(len(Ns))); ax[0].set_xticklabels([f"{n} tok" for n in Ns]); ax[0].set_title("MoE layer time by stage (CPU)")
ax[0].legend(fontsize=7)
for li, c in zip(EP, ("C0", "C1", "C2", "C3")):
    ax[1].bar([e + li * 0.2 - 0.3 for e in range(8)], EP[li]["share"], width=0.2, color=c, label=f"layer {li}")
ax[1].axhline(1 / 8, color="grey", ls=":"); ax[1].set_xlabel("expert"); ax[1].set_title("expert load on held-out text"); ax[1].legend(fontsize=7)
for it, sh in hist:
    ax[2].plot(range(8), sorted(sh, reverse=True), "o-", label=f"{it} updates")
ax[2].axhline(1 / 8, color="grey", ls=":"); ax[2].set_xlabel("expert rank"); ax[2].set_title("aux-loss-free bias balancing, layer 0")
ax[2].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
print("\nPART7 EXP05 PASS: router example, dispatch / compute / combine, fine-grained + shared, Qwen3.5 == Qwen3.6 MoE, "
      "grouped GEMM, MoE stage latency, EP on real routing, capacity, aux-loss-free balancing")
