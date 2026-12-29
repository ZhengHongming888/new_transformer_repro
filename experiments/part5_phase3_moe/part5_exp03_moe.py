"""Part 5 Phase 3 / Experiment 03: MiniGPT + MoE, integrated and fine-tuned.

Source: docs/english/part5_phase03_moe.md (Chinese: docs/chinese/part5_phase03_moe.md).
Needs: outputs/minigpt_pretrained.pth (part2_exp03), outputs/minigpt_sft.pth and outputs/sft_{train19k,val1k}.jsonl (part3_exp02).
Writes: outputs/part5_moe_sft.pth (used by part5_exp05).

    sec 1   only the FFN changes: state_dict keys of dense vs MoE block
    sec 2   the router example of this phase (0.35 / 0.20 -> 0.636 / 0.364)
    sec 3   shape trace at B = 8, T = 512: flatten, router, top-k, per-expert N_i
    sec 4   the lesson's MoEFeedForward (torch.where + index_add_): == all-experts reference == minigpt MoEFFN
    sec 5   in the Transformer block; the auxiliary loss joins the total loss
    sec 6   the lesson's imbalance example and the value of L_aux
    sec 7   SFT from the base model: dense (Part 3) vs MoE upcycled (with / without noise) vs MoE with random experts
    sec 8   execution: per-expert GEMMs vs one GEMM; time split router / dispatch / experts / combine
    sec 9   the four exercises
"""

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
from minigpt.config import BASE, CKPT, build_model, count_parameters, load_checkpoint  # noqa: E402
from minigpt.moe import MoEFFN, moe_layers, upcycle_dense_to_moe  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, pre_val, pretrain_val_docs, sft_val, train_sft  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
STEPS = int(os.environ.get("STEPS", 1500))
for p in (CKPT["pretrained"], CKPT["sft"]):
    assert os.path.exists(p)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


class Expert(nn.Module):                               # the lesson's code (Part 5 version)
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MoEFeedForward(nn.Module):                       # the lesson's code (Part 5 version)
    def __init__(self, d_model=256, d_ff=1024, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)                                            # flatten tokens
        logits = self.router(x_flat)                                         # router
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, self.top_k, dim=-1)     # top-k
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)       # normalise selected probabilities
        output = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):                    # dispatch to experts
            token_idx, slot_idx = torch.where(topk_indices == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_input = x_flat[token_idx]
            expert_output = expert(expert_input)
            weights = topk_probs[token_idx, slot_idx].unsqueeze(-1)
            output.index_add_(0, token_idx, expert_output * weights)
        return output.reshape(B, T, C)


tok = AutoTokenizer.from_pretrained("data/minimind")
D = load_sft_tensors(tok)
TX, TY = D["train"]; VX, VY = D["val"]
docs = pretrain_val_docs(tok)
dense_base = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]).eval()

# ============================================================
header("sec 1: only the FFN changes")
kd = set(ModernGPT(**BASE.model_kwargs()).state_dict()); km = set(build_model(ffn="moe").state_dict())
only_d = sorted(k for k in kd - km); only_m = sorted(k for k in km - kd)
print(f"dense keys {len(kd)}, MoE keys {len(km)}, shared {len(kd & km)} (embedding, attention, norms, LM head)")
print(f"  only dense: {len(only_d)}, all under .mlp: {all('.mlp.' in k for k in only_d)}  e.g. {only_d[0]}")
print(f"  only MoE:   {len(only_m)}, all under .mlp: {all('.mlp.' in k for k in only_m)}  e.g. {only_m[0]}, {only_m[1]}")
assert all(".mlp." in k for k in only_d + only_m)

# ============================================================
header("sec 2: the router")
p = torch.tensor([0.05, 0.10, 0.35, 0.08, 0.20, 0.07, 0.10, 0.05])
w, i = torch.topk(p, 2)
print(f"top-2 experts {i.tolist()}, renormalised {[round(v, 3) for v in (w / w.sum()).tolist()]}  -> y = 0.636 E_2(x) + 0.364 E_4(x)")
assert i.tolist() == [2, 4] and abs((w / w.sum())[0] - 0.636) < 1e-3

# ============================================================
header("sec 3: shape trace at B = 8, T = 512")
torch.manual_seed(0)
lm = MoEFeedForward()
x = torch.randn(8, 512, 256)
xf = x.reshape(-1, 256)
lg = lm.router(xf); pr = F.softmax(lg, -1); tw, ti = torch.topk(pr, 2, -1)
cnt = torch.bincount(ti.flatten(), minlength=8)
print(f"input {list(x.shape)} -> flatten {list(xf.shape)} -> router logits {list(lg.shape)} -> top-k {list(ti.shape)}; "
      f"{ti.numel():,} assignments (ideal N_i = {ti.numel() // 8:,})")
print(f"  N_i with a random router on random inputs: {cnt.tolist()}")
e0 = lm.experts[0]
xi = xf[torch.where(ti == 0)[0]]
print(f"  expert 0: input {list(xi.shape)} -> hidden {list(e0.fc1(xi).shape)} -> output {list(e0(xi).shape)}; final output "
      f"{list(lm(x).shape)}")
assert cnt.sum() == 8192

# ============================================================
header("sec 4: the lesson's MoEFeedForward")
xs = torch.randn(2, 4, 256)
out = lm(xs)
with torch.no_grad():
    xsf = xs.reshape(-1, 256)
    allx = torch.stack([e(xsf) for e in lm.experts], 1)                           # [8 tokens, 8 experts, 256]
    pw, pi = torch.topk(F.softmax(lm.router(xsf), -1), 2, -1)
    ref = (allx.gather(1, pi[..., None].expand(-1, -1, 256)) * (pw / pw.sum(-1, keepdim=True))[..., None]).sum(1)
print(f"lesson's MoE == every-expert reference: max diff {(out.reshape(-1, 256) - ref).abs().max().item():.1e}")
mine = MoEFFN(256, 1024, 8, 2, aux_coef=0)
mine.gate, mine.experts = lm.router, lm.experts
print(f"minigpt MoEFFN (sorted dispatch) with the same router + experts: max diff {(mine(xs) - out).abs().max().item():.1e}")
assert (mine(xs) - out).abs().max() < 1e-5
ex = torch.tensor([[2, 4], [1, 2], [4, 7]])
for e in (1, 2, 4, 7):
    tix, six = torch.where(ex == e)
    print(f"  the lesson's dispatch example, expert {e}: tokens {tix.tolist()}, slots {six.tolist()}")

# ============================================================
header("sec 5: the MoE block in MiniGPT")
mm = build_model(ffn="moe", d_ff_expert=1024)
print(f"block 0: attention {type(mm.blocks[0].attention).__name__}, norms {type(mm.blocks[0].input_norm).__name__}, "
      f"FFN {type(mm.blocks[0].mlp).__name__}; forward unchanged: x = x + attn(norm(x)); x = x + ffn(norm(x))")
mm.train(); ids = TX[:2]
logits = mm(ids)
aux = sum(m.aux_loss for m in moe_layers(mm))
print(f"logits {list(logits.shape)}; aux loss of 4 MoE layers (coefficient 0.01 each) {aux.item():.4f}; sft_runner adds it to the "
      f"LM loss on every step")

# ============================================================
header("sec 6: the lesson's imbalance example")
for name, c in (("lesson: 3000, 2000, 1000, 100, 50, 20, 10, 0", [3000, 2000, 1000, 100, 50, 20, 10, 0]),
                ("balanced", [775] * 8)):
    f = torch.tensor(c, dtype=torch.float) / sum(c)
    print(f"  {name:46s}: max share {f.max():.1%}, E * sum f_i P_i (with P = f) = {8 * (f * f).sum():.3f}")
print("  L_aux = 1 when f = P = 1/E; it grows with the imbalance (here 3.4x)")

# ============================================================
header("sec 7: SFT from the base model (1500 steps x batch 8 x 512, lr 3e-4, same as Part 3 Phase 02)")
evals = [("SFT val", lambda m: sft_val(m, VX, VY)), ("pretrain val", lambda m: pre_val(m, docs))]


def mk(kind):
    m = build_model(ffn="moe", d_ff_expert=1024, top_k=2, aux_coef=0.01)
    if kind == "random":
        torch.manual_seed(0)
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=0.02)
        m.load_state_dict(dense_base.state_dict(), strict=False)          # attention etc. pretrained, experts random
        return m
    return upcycle_dense_to_moe(dense_base, m, noise=0.01 if kind == "noise" else 0.0)


ref = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"])
runs = {}
for name, kind in (("MoE upcycled + 1% noise", "noise"), ("MoE upcycled, identical experts", "plain"),
                   ("MoE, pretrained attention + random experts", "random")):
    runs[name] = train_sft(name, mk(kind), TX, TY, 3e-4, STEPS, evals=evals)


@torch.no_grad()
def route_stats(m):
    m.eval(); share = []
    for li, L in enumerate(moe_layers(m)):
        c = torch.zeros(8)
        for b in range(0, 64, 8):
            m(VX[b:b + 8]); c += moe_layers(m)[li].last_counts.float()
        share.append(c / c.sum())
    return torch.stack(share)


def expert_spread(m):
    """Mean relative distance of each expert's weights from the mean expert (0 = all identical)."""
    v = []
    for L in moe_layers(m):
        W = torch.stack([torch.cat([p.flatten() for p in e.parameters()]) for e in L.experts])
        v.append(((W - W.mean(0)).norm(dim=1) / W.mean(0).norm()).mean().item())
    return sum(v) / len(v)


def step_time(m, n=4):
    ps = [p for p in m.parameters() if p.requires_grad]
    o = torch.optim.AdamW(ps, lr=1e-6); m.train()
    for i in range(n + 1):
        if i == 1:
            t = time.perf_counter()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lg_ = m(TX[i * 8:(i + 1) * 8])[:, :-1].float()
            l = F.cross_entropy(lg_.reshape(-1, 6400), TY[i * 8:(i + 1) * 8, 1:].reshape(-1), ignore_index=-100)
        o.zero_grad(set_to_none=True); l.backward(); o.step()
    return (time.perf_counter() - t) / n


st_d = step_time(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]))
print(f"\n{'run':<44s} {'total':>10s} {'active FFN':>10s} {'SFT val':>8s} {'pretrain':>9s} {'max share':>9s} {'spread':>7s} {'s/step':>7s}")
print(f"{'base model, no SFT':<44s} {5441792:>10,} {'':>10s} {sft_val(dense_base, VX, VY):8.3f} {pre_val(dense_base, docs):9.3f}")
print(f"{'dense full fine-tuning (Part 3)':<44s} {5441792:>10,} {3 * 256 * 1024 * 4:>10,} {sft_val(ref, VX, VY):8.3f} "
      f"{pre_val(ref, docs):9.3f} {'':>9s} {'':>7s} {st_d:7.2f}")
stats, st_m = {}, {}
for k, (m, h) in runs.items():
    sh = route_stats(m); sp = expert_spread(m); stats[k] = (sh, sp); st_m[k] = step_time(m)
    print(f"{k:<44s} {count_parameters(m)['total']:>10,} {2 * 3 * 256 * 1024 * 4:>10,} {h['SFT val'][-1]:8.3f} "
          f"{h['pretrain val'][-1]:9.3f} {sh.max():9.1%} {sp:7.3f} {st_m[k]:7.2f}")
H = {k: h for k, (_, h) in runs.items()}
for k, (sh, _) in stats.items():
    print(f"  {k}: layer 0 load {[round(v, 3) for v in sh[0].tolist()]}")
if STEPS >= 1000:
    up, rnd = H["MoE upcycled + 1% noise"], H["MoE, pretrained attention + random experts"]
    assert up["SFT val"][-1] < 1.975 - 0.05                                  # MoE beats dense full fine-tuning (Part 3)
    assert up["SFT val"][-1] < rnd["SFT val"][-1]                            # upcycling is at least as good on SFT
    assert up["pretrain val"][-1] < rnd["pretrain val"][-1] - 0.3            # and keeps far more of the pretraining skill
best = min(H, key=lambda k: H[k]["SFT val"][-1])
torch.save(runs[best][0].state_dict(), CKPT["moe"])
print(f"saved {CKPT['moe']} from '{best}' (build_model(ffn='moe', d_ff_expert=1024, top_k=2))")

# ============================================================
header("sec 8: execution, one layer of the fine-tuned MoE on [8, 512]")
bm = runs[best][0].eval()
L0 = moe_layers(bm)[0]
with torch.no_grad():
    bm(VX[:8])
    h0 = torch.randn(4096, 256)
cnt = L0.last_counts
print(f"per-expert M after SFT: {cnt.tolist()}")


def bench(f, n=10):
    with torch.no_grad():
        f(); t = time.perf_counter()
        for _ in range(n):
            f()
    return (time.perf_counter() - t) / n * 1000


W1 = torch.randn(1024, 256)
t_sep = bench(lambda: [F.linear(h0[:c], W1) for c in cnt.tolist()])
hall = torch.randn(int(cnt.sum()), 256)
t_one = bench(lambda: F.linear(hall, W1))
print(f"up-projection GEMMs: 8 separate [M_i, 256] x [256, 1024] {t_sep:.2f} ms vs one [8192, 256] x [256, 1024] {t_one:.2f} ms")
xf = torch.randn(4096, 256)
with torch.no_grad():
    t_r = bench(lambda: L0.route(xf))
    probs, wts, idx = L0.route(xf)
    t_d = bench(lambda: (torch.argsort(idx.reshape(-1), stable=True), torch.bincount(idx.reshape(-1), minlength=8)))
    order = torch.argsort(idx.reshape(-1), stable=True); c_ = torch.bincount(idx.reshape(-1), minlength=8)
    offs = torch.cumsum(c_, 0) - c_
    tokx = order // 2
    t_g = bench(lambda: xf[tokx])
    xs_sorted = xf[tokx]
    t_e = bench(lambda: [L0.experts[e](xs_sorted[offs[e]:offs[e] + c_[e]]) for e in range(8)])
    yexp = torch.randn(8192, 256)
    t_c = bench(lambda: torch.zeros_like(xf).index_add_(0, tokx, yexp))
    t_all = bench(lambda: L0(xf.view(8, 512, 256)))
print(f"MoE layer {t_all:.1f} ms = router {t_r:.2f} + sort / count {t_d:.2f} + gather {t_g:.2f} + experts {t_e:.1f} "
      f"+ combine {t_c:.2f} ms; dense SwiGLU {bench(lambda: dense_base.blocks[0].mlp(xf)):.1f} ms")

# ============================================================
header("sec 9: exercises")
print("Q1 B: 4096 tokens x top-2 = 8192 assignments (sec 3)")
print("Q2 C: only the FFN changes (sec 1: every differing key is under .mlp)")
print("Q3 A: dispatch sends each token to the experts it selected (sec 4)")
print(f"Q4 B: not guaranteed faster: a training step costs {st_m[best]:.2f} s vs {st_d:.2f} s dense (2x active FFN FLOPs, sec 7/8)")
print("\nPART5 EXP03 PASS: FFN-only change, router, shapes, lesson MoE, aux loss, upcycled SFT vs random experts, execution split")
