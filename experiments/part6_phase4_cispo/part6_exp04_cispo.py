"""Part 6 Phase 4 (lesson Phase 5) / Experiment 04: CISPO vs GRPO on MiniGPT.

Source: docs/english/part6_phase04_cispo.md (Chinese: docs/chinese/part6_phase04_cispo.md).
Needs: data/minimind/dpo.jsonl, outputs/minigpt_sft.pth, outputs/sft_val1k.jsonl (part3_exp02),
       outputs/part6_rm_{a,b}.pth (part6_exp02).

    sec 1   the lesson's ratio table; the GRPO example r 1.5, A 1 -> objective 1.2 with zero gradient
    sec 2/3 gradients: autograd vs the formulas, GRPO r A grad log pi (unclipped) vs CISPO sg(clip r) A grad log pi;
            a grid of ratios and advantage signs: where GRPO's gradient vanishes; on-policy (r = 1) both are equal;
            what happens without .detach()
    sec 5   tensor shapes at B 8, G 4
    sec 6   the lesson's compute_cispo_loss
    sec 7   which tokens get clipped in real rollouts: by their probability under the old policy
    sec 8   runs on the verifier task and the reward model: GRPO vs CISPO at 2 and 8 epochs per rollout, CISPO without
            detach; clip fraction, zero-gradient tokens, entropy, KL, gradient norm
    sec 9   the three exercises
"""

import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.cispo import compute_cispo_loss, zero_gradient_tokens  # noqa: E402
from minigpt.config import BASE, CKPT, load_checkpoint  # noqa: E402
from minigpt.dpo import RewardModel  # noqa: E402
from minigpt.grpo import compute_group_advantages, compute_grpo_loss, sample_group  # noqa: E402
from minigpt.ppo import action_logps, pack  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, sft_val  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
DPO = "data/minimind/dpo.jsonl"
RMA, RMB = "outputs/part6_rm_a.pth", "outputs/part6_rm_b.pth"
for p in (DPO, CKPT["sft"], RMA, RMB):
    assert os.path.exists(p), f"missing {p}: run part6_exp02 first"
ITERS = int(os.environ.get("ITERS", 400))
FIG = "docs/figures/part6_exp04_cispo.png"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained("data/minimind")
EOS = tok.eos_token_id


def sft_model():
    return load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"])


ref = sft_model().eval()
for p in ref.parameters():
    p.requires_grad = False


def load_rm(path):
    rm = RewardModel(ModernGPT(**BASE.model_kwargs()))
    rm.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); rm.eval()
    for p in rm.parameters():
        p.requires_grad = False
    return rm


rm_a, rm_b = load_rm(RMA), load_rm(RMB)


@torch.no_grad()
def rm_score(rm, prompts, responses):
    ids_, start_, mask_, _ = pack(prompts, responses)
    lab = torch.full_like(ids_, -100)
    for b in range(len(prompts)):
        n_ = int(mask_[b].sum())
        lab[b, start_[b]:start_[b] + n_] = ids_[b, start_[b]:start_[b] + n_]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return rm(ids_, lab).float()


# ============================================================
header("sec 1: ratios, and the GRPO example")
for t, po, pn in (("A", 0.20, 0.22), ("B", 0.10, 0.15), ("C", 0.20, 0.05)):
    print(f"  token {t}: old {po:.2f}, new {pn:.2f} -> ratio {pn / po:.2f}")
lp = torch.tensor([math.log(1.5)], requires_grad=True)
J = -compute_grpo_loss(lp, torch.zeros(1), torch.ones(1), torch.ones(1, 1)[0])
g_grpo, = torch.autograd.grad(-J, lp)
print(f"GRPO, eps 0.2, A 1, r 1.5: J = min(1.5, 1.2) = {J.item():.2f}, dJ/dlog pi = {-g_grpo.item():.1f}")
assert abs(J.item() - 1.2) < 1e-6 and g_grpo.item() == 0
lp2 = torch.tensor([math.log(1.5)], requires_grad=True)
g_c, = torch.autograd.grad(compute_cispo_loss(lp2, torch.zeros(1), torch.ones(1), torch.ones(1)), lp2)
print(f"CISPO, same token: J = sg(1.2) * A * log pi, dJ/dlog pi = {-g_c.item():.2f} = 1.2 * A")
assert abs(-g_c.item() - 1.2) < 1e-6

# ============================================================
header("sec 2/3: the gradients")
print(f"{'ratio':>6s} {'A':>4s} {'GRPO dJ/dlog pi':>16s} {'CISPO dJ/dlog pi':>17s} {'CISPO, no detach':>17s}")
grid = []
for A in (1.0, -1.0):
    for r in (0.5, 0.8, 0.95, 1.0, 1.1, 1.5, 3.0):
        out = []
        for kind in ("grpo", "cispo", "nodetach"):
            x = torch.tensor([math.log(r)], requires_grad=True)
            if kind == "grpo":
                loss = compute_grpo_loss(x, torch.zeros(1), torch.tensor([A]), torch.ones(1, 1)[0])
            else:
                loss = compute_cispo_loss(x, torch.zeros(1), torch.tensor([A]), torch.ones(1), detach=kind == "cispo")
            g, = torch.autograd.grad(loss, x)
            out.append(-g.item())
        grid.append((r, A, *out))
        print(f"{r:6.2f} {A:+4.0f} {out[0]:16.3f} {out[1]:17.3f} {out[2]:17.3f}")
for r, A, gg, gc, gn in grid:
    assert abs(gc - A * min(max(r, 0.8), 1.2)) < 1e-6                       # CISPO: sg(clip r) * A
    inside = 0.8 <= r <= 1.2
    expect = r * A if (inside or (A > 0 and r < 0.8) or (A < 0 and r > 1.2)) else 0.0
    assert abs(gg - expect) < 1e-6                                           # GRPO: r A unclipped, 0 when clipped
print("GRPO: r * A while the unclipped branch is the min, 0 for A > 0, r > 1.2 and A < 0, r < 0.8 (the 'stop moving' cases).")
print("CISPO: always clip(r) * A, never 0; at r = 1 (the first, on-policy epoch) both equal A exactly.")
print("Without .detach() an extra term r * A * log pi flows through the weight inside [0.8, 1.2]: a different gradient "
      "whose size depends on log pi itself (e.g. r 1.1, A +1 above).")
for lp_old in (-1.0, -5.0):
    for r in (0.9, 1.1):
        x = torch.tensor([lp_old + math.log(r)], requires_grad=True)
        g, = torch.autograd.grad(compute_cispo_loss(x, torch.tensor([lp_old]), torch.ones(1), torch.ones(1), detach=False), x)
        print(f"  no detach, A +1, log pi_old {lp_old:+.0f}, r {r}: dJ/dlog pi = r (1 + log pi) = {-g.item():+.3f} "
              f"(with detach: {r:+.3f})")
x = torch.tensor([-5.0 + math.log(1.1)], requires_grad=True)
g, = torch.autograd.grad(compute_cispo_loss(x, torch.tensor([-5.0]), torch.ones(1), torch.ones(1), detach=False), x)
assert -g.item() < 0                       # a positive advantage pushes a typical (log pi < -1) token DOWN without detach
torch.manual_seed(0)
N, T = 6, 10
lpn = (torch.randn(N, T) * 0.3 - 2).requires_grad_(True)
old = lpn.detach().clone()
A6 = torch.randn(N)
m6 = torch.ones(N, T)
ga, = torch.autograd.grad(compute_grpo_loss(lpn, old, A6, m6, reduction="token"), lpn)
gb, = torch.autograd.grad(compute_cispo_loss(lpn, old, A6, m6), lpn)
print(f"batch with new == old: GRPO and CISPO gradients equal: max diff {(ga - gb).abs().max():.1e}")
assert (ga - gb).abs().max() < 1e-7

# ============================================================
header("sec 5: tensor shapes at B 8, G 4")
lines = open(DPO, encoding="utf-8").readlines()
random.Random(0).shuffle(lines)
val_lines, train_lines = lines[:1000], lines[1000:]


def prompt_of(l):
    d = json.loads(l)
    if not re.search(r"[\u4e00-\u9fff]", d["chosen"][0]["content"]):
        return None
    return tok(tok.apply_chat_template(d["chosen"][:1], tokenize=False, add_generation_prompt=True)).input_ids


P_train = [p for p in (prompt_of(l) for l in train_lines) if p and len(p) <= 128]
P_val = [p for p in (prompt_of(l) for l in val_lines) if p and len(p) <= 128][:40]
gen = torch.Generator().manual_seed(0)
B, G = 8, 4
groups = [sample_group(ref, P_train[i], G, 384, EOS, generator=gen) for i in range(B)]
prompts = [P_train[i] for i in range(B) for _ in range(G)]
resp = [r_ for g_ in groups for r_ in g_]
ids, start, mask, act = pack(prompts, resp)
with torch.no_grad():
    lg = ref(ids)
olp = action_logps(ref, ids, start, act)
adv = compute_group_advantages(rm_score(rm_a, prompts, resp).view(B, G)).reshape(-1)
ratio = torch.exp(olp - olp)
for k, s_ in (("prompt_ids", [B, max(len(P_train[i]) for i in range(B))]), ("response_ids", list(act.shape)),
              ("input_ids", list(ids.shape)), ("logits", list(lg.shape)), ("new / old logps", list(olp.shape)),
              ("ratio, clipped ratio", list(ratio.shape)), ("advantage", f"{list(adv.shape)} -> {list(adv[:, None].shape)} -> {list(olp.shape)}"),
              ("action_mask", list(mask.shape)), ("loss", "scalar")):
    print(f"  {k:22s} {s_}")

# ============================================================
header("sec 6: the lesson's compute_cispo_loss")
x = olp.clone().requires_grad_(True)
loss = compute_cispo_loss(x, olp, adv, mask)
loss.backward()
manual = -(adv[:, None] * x.grad.new_ones(1) * olp * mask).sum() / mask.sum()
print(f"on-policy loss {loss.item():.4f} == -(sum A log pi) / tokens {manual.item():.4f}; gradient w.r.t. log pi = -A / tokens: "
      f"{torch.allclose(x.grad, -(adv[:, None] * mask) / mask.sum(), atol=1e-7)}")

# ============================================================
header("sec 7: which tokens does GRPO clip? (four GRPO epochs on one rollout)")
pol = sft_model(); pol.train()
opt = torch.optim.AdamW(pol.parameters(), lr=1e-5, weight_decay=0.0)
with torch.no_grad():
    o_ = action_logps(pol, ids, start, act)
for ep in range(4):
    nlp = action_logps(pol, ids, start, act)
    l_ = compute_grpo_loss(nlp, o_, adv, mask)
    opt.zero_grad(); l_.backward(); opt.step()
with torch.no_grad():
    nlp = action_logps(pol, ids, start, act)
r_ = torch.exp(nlp - o_)
zg = zero_gradient_tokens(r_, adv) & (mask > 0)
p_old = o_.exp()
print(f"after 4 GRPO epochs on one rollout of {int(mask.sum())} tokens: |r - 1| > 0.2 for {(((r_ - 1).abs() > 0.2) & (mask > 0)).sum().item()} "
      f"tokens, zero GRPO gradient for {zg.sum().item()}")
print(f"{'old prob':>12s} {'tokens':>7s} {'mean |log r|':>13s} {'clipped':>8s} {'zero grad (GRPO)':>17s}")
for lo, hi in ((0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 1.01)):
    sel = (p_old >= lo) & (p_old < hi) & (mask > 0)
    if sel.sum() == 0:
        continue
    print(f"{lo:5.2f}-{min(hi, 1):<5.2f} {sel.sum().item():7d} {(nlp - o_)[sel].abs().mean():13.3f} "
          f"{((r_ - 1).abs() > 0.2)[sel].float().mean():8.1%} {zg[sel].float().mean():17.1%}")
print("low-probability tokens move their log-prob most, so they leave the clip range first; under GRPO those with the "
      "'wrong' sign stop receiving gradient, under CISPO they keep clip(r) * A")

# ============================================================
header("sec 8: GRPO vs CISPO runs")
D = load_sft_tensors(tok)
SVX, SVY = D["val"][0][:100], D["val"][1][:100]
MAX_NEW = 64


def verifier(prompts_, rs):
    return torch.tensor([1.0 if (r__[-1] == EOS and len(r__) <= 32) else 0.0 for r__ in rs])


def rm_reward(prompts_, rs):
    return rm_score(rm_a, prompts_, rs)


@torch.no_grad()
def evaluate(policy, reward, k=4):
    policy.eval(); gg = torch.Generator().manual_seed(123)
    rs = [r__ for p_ in P_val for r__ in sample_group(policy, p_, k, MAX_NEW, EOS, generator=gg)]
    ps = [p_ for p_ in P_val for _ in range(k)]
    out = dict(task=reward(ps, rs).mean().item(), judge=rm_score(rm_b, ps, rs).mean().item(),
               length=sum(map(len, rs)) / len(rs), eos=sum(r__[-1] == EOS for r__ in rs) / len(rs))
    policy.train()
    return out


def run(name, reward, algo="grpo", epochs=2, detach=True, beta=0.04, lr=1e-5, G=4, Bp=2, iters=ITERS, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    policy = sft_model(); policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    gg = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ("reward", "clip", "zero", "entropy", "kl", "gnorm", "lowp_zero")}
    evals = [(0, evaluate(policy, reward))]
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        pr = random.sample(P_train, Bp)
        policy.eval()
        grp = [sample_group(policy, p_, G, MAX_NEW, EOS, generator=gg) for p_ in pr]
        policy.train()
        ps = [p_ for p_ in pr for _ in range(G)]
        rs = [r__ for g_ in grp for r__ in g_]
        ids_, start_, mask_, act_ = pack(ps, rs)
        with torch.no_grad():
            old, ent = action_logps(policy, ids_, start_, act_, return_entropy=True)
            rlp = action_logps(ref, ids_, start_, act_)
            rw = reward(ps, rs).view(Bp, G)
        A = compute_group_advantages(rw).reshape(-1)
        clip_s = zero_s = lowz = 0.0; gn = 0.0
        for ep in range(epochs):
            new = action_logps(policy, ids_, start_, act_)
            if algo == "grpo":
                loss = compute_grpo_loss(new, old, A, mask_, 0.2, ref_logps=rlp, beta=beta, reduction="token")
            else:
                loss = compute_cispo_loss(new, old, A, mask_, 0.2, 0.2, detach=detach, ref_logps=rlp, beta=beta)
            opt.zero_grad(set_to_none=True); loss.backward()
            gn += torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item() / epochs
            opt.step()
            with torch.no_grad():
                rr = torch.exp(new.detach() - old)
                valid = mask_ > 0
                clip_s += (((rr - 1).abs() > 0.2) & valid).sum().item() / valid.sum().item() / epochs
                z = zero_gradient_tokens(rr, A) & valid & (A[:, None] != 0)
                zero_s += z.sum().item() / valid.sum().item() / epochs
                low = valid & (old.exp() < 0.1)
                lowz += (z & low).sum().item() / max(low.sum().item(), 1) / epochs
        hist["reward"].append(rw.mean().item()); hist["clip"].append(clip_s); hist["zero"].append(zero_s)
        hist["lowp_zero"].append(lowz); hist["gnorm"].append(gn)
        hist["entropy"].append((ent * mask_).sum().item() / mask_.sum().item())
        hist["kl"].append(((old - rlp) * mask_).sum(1).mean().item())
        if it % 100 == 0 or it == iters:
            e = evaluate(policy, reward); evals.append((it, e))
            wv = lambda k: sum(hist[k][-50:]) / len(hist[k][-50:])
            print(f"  [{name}] iter {it:4d} reward {wv('reward'):+.3f} clip {wv('clip'):.1%} zero-grad (GRPO rule) {wv('zero'):.1%} "
                  f"entropy {wv('entropy'):.2f} KL/seq {wv('kl'):.2f} |g| {wv('gnorm'):.2f} | held-out task {e['task']:+.3f} "
                  f"judge {e['judge']:+.3f} len {e['length']:.0f} EOS {e['eos']:.0%} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return policy, dict(hist=hist, evals=evals, time=time.perf_counter() - t0)


CONF = [("verifier, GRPO, 2 epochs", verifier, dict(algo="grpo", epochs=2)),
        ("verifier, CISPO, 2 epochs", verifier, dict(algo="cispo", epochs=2)),
        ("verifier, GRPO, 8 epochs", verifier, dict(algo="grpo", epochs=8)),
        ("verifier, CISPO, 8 epochs", verifier, dict(algo="cispo", epochs=8)),
        ("verifier, CISPO, 8 epochs, no detach", verifier, dict(algo="cispo", epochs=8, detach=False)),
        ("RM-A, GRPO, 2 epochs, beta 0.04", rm_reward, dict(algo="grpo", epochs=2)),
        ("RM-A, CISPO, 2 epochs, beta 0.04", rm_reward, dict(algo="cispo", epochs=2))]
runs = {}
for name, rw_, kw in CONF:
    runs[name] = run(name, rw_, **kw)

print(f"\n{'run':<38s} {'task 0':>7s} {'task@100':>8s} {'task':>7s} {'judge':>7s} {'len':>4s} {'EOS':>5s} {'clip':>6s} "
      f"{'0-grad':>7s} {'0-grad p<.1':>11s} {'entropy':>12s} {'KL/seq':>7s} {'SFT val':>8s} {'min':>5s}")
R = {}
for k, (m, h) in runs.items():
    ev = dict(h["evals"])
    wv = lambda key, a=-50, b=None: sum(h["hist"][key][a:b]) / len(h["hist"][key][a:b])
    R[k] = dict(t0=ev[0]["task"], t100=ev[100]["task"] if 100 in ev else float("nan"), t=h["evals"][-1][1]["task"],
                judge=h["evals"][-1][1]["judge"], kl=wv("kl"), sv=sft_val(m, SVX, SVY), e0=wv("entropy", 0, 20), e1=wv("entropy"))
    e1 = h["evals"][-1][1]
    print(f"{k:<38s} {R[k]['t0']:+7.3f} {R[k]['t100']:+8.3f} {R[k]['t']:+7.3f} {e1['judge']:+7.3f} {e1['length']:4.0f} "
          f"{e1['eos']:5.0%} {wv('clip'):6.1%} {wv('zero'):7.1%} {wv('lowp_zero'):11.1%} {R[k]['e0']:5.2f}->{R[k]['e1']:5.2f} "
          f"{R[k]['kl']:7.2f} {R[k]['sv']:8.3f} {h['time'] / 60:5.1f}")
print("(task = verifier success or RM-A score on 4 samples x 40 held-out prompts; clip = tokens with |r - 1| > 0.2 in the update; "
      "0-grad = tokens where the GRPO surrogate has zero gradient (for CISPO runs: how many GRPO would have dropped); "
      "entropy = mean token entropy of the rollout policy, first 20 -> last 50 iterations)")
if ITERS >= 300:
    for e_ in ("2", "8"):
        assert R[f"verifier, CISPO, {e_} epochs"]["t"] > 0.5 and R[f"verifier, GRPO, {e_} epochs"]["t"] > 0.5
    zg8 = sum(runs["verifier, GRPO, 8 epochs"][1]["hist"]["zero"]) / ITERS
    zg2 = sum(runs["verifier, GRPO, 2 epochs"][1]["hist"]["zero"]) / ITERS
    assert zg8 > zg2                                              # more epochs per rollout -> more tokens lose their gradient

import json
with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump({k: {"evals": h["evals"], "hist": {kk: vv for kk, vv in h["hist"].items() if kk in ("zero", "kl", "entropy")}} for k, (_, h) in runs.items()}, f_)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 4, figsize=(18, 4))
sm = lambda x, k=20: [sum(x[max(0, i - k):i + 1]) / len(x[max(0, i - k):i + 1]) for i in range(len(x))]
for (k, (_, h)), c in zip(runs.items(), ("C0", "C3", "C1", "C2", "C7", "C4", "C5")):
    ls = "--" if "GRPO" in k else "-"
    ax[0].plot([i for i, _ in h["evals"]], [e["task"] for _, e in h["evals"]], ls, marker="o", ms=3, color=c, label=k)
    ax[1].plot(sm(h["hist"]["zero"]), ls, color=c, label=k)
    ax[2].plot(sm(h["hist"]["entropy"]), ls, color=c, label=k)
    ax[3].plot(sm(h["hist"]["kl"]), ls, color=c, label=k)
ax[3].set_yscale("symlog")
for a, t in zip(ax, ("held-out task reward", "tokens with zero GRPO gradient", "rollout token entropy", "KL(old || ref) per sequence")):
    a.set_title(t, fontsize=10); a.set_xlabel("iteration (2 prompts x G 4)"); a.grid(alpha=0.3)
ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")

# ============================================================
header("sec 9: exercises")
print("Q1 B: CISPO detaches the clipped importance weight but keeps the gradient of log pi (sec 2/3)")
print("Q2 C: clip(1.5, 0.8, 1.2) = 1.2, detached, multiplying grad log pi (sec 1)")
print("Q3 B: .detach() stops the gradient through the weight and keeps the one through log pi (sec 2/3: no-detach column)")
print("\nPART6 EXP04 PASS: ratios, gradients of GRPO vs CISPO, shapes, lesson loss, clipped tokens by probability, runs")
