"""Part 6 Phase 3 (lesson Phase 4) / Experiment 03: GRPO on MiniGPT.

Source: docs/english/part6_phase03_grpo.md (Chinese: docs/chinese/part6_phase03_grpo.md).
Needs: data/minimind/dpo.jsonl, outputs/minigpt_sft.pth, outputs/sft_val1k.jsonl (part3_exp02),
       outputs/part6_rm_{a,b}.pth (part6_exp02).

    sec 1   what GRPO removes: the critic (parameters, state, activations of Part 6 Phase 02's PPO)
    sec 3   group-relative advantage: the lesson's examples, all-equal groups, dim=1 vs a global normalisation
    sec 4   sequence-level reward broadcast to tokens
    sec 5   the clipped GRPO objective == PPO's with a broadcast advantage
    sec 6   the KL estimator r - log r - 1: non-negative, unbiased; vs -log r
    sec 7   tensor shapes at B 8, G 4 with real group sampling; the prompt-ordering pitfall
    sec 8/9 the lesson's compute_group_advantages / compute_grpo_loss; reductions and length weighting
    sec 10  GRPO runs: a binary verifier (G 2 / 4 / 8, with / without the std), the reward model (beta 0.04 / 0)
    sec 11  execution: rollout cost, shared prefill for a group, zero-signal groups
    sec 12  the five exercises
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
from minigpt.config import BASE, CKPT, count_parameters, load_checkpoint  # noqa: E402
from minigpt.dpo import RewardModel  # noqa: E402
from minigpt.grpo import compute_group_advantages, compute_grpo_loss, kl_k3, sample_group  # noqa: E402
from minigpt.ppo import action_logps, compute_ppo_policy_loss, pack, sample  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, sft_val  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
DPO = "data/minimind/dpo.jsonl"
RMA, RMB = "outputs/part6_rm_a.pth", "outputs/part6_rm_b.pth"
for p in (DPO, CKPT["sft"], RMA, RMB):
    assert os.path.exists(p), f"missing {p}: run part6_exp02 first"
ITERS = int(os.environ.get("ITERS", 500))
FIG = "docs/figures/part6_exp03_grpo.png"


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
    rm.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    rm.eval()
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
header("sec 1: what GRPO removes")
n = count_parameters(ref)["total"]
print(f"PPO (Part 6 Phase 02): actor + reference + reward model + critic = 4 x {n / 1e6:.2f} M; the critic alone costs "
      f"{16 * n / 2 ** 20:.0f} MiB of fp32 training state and 327 MiB of saved activations per 8 x 214 rollout")
print("GRPO: actor + reference (+ reward model or a rule-based verifier); no value loss, no GAE")

# ============================================================
header("sec 3: group-relative advantage")
rw = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
adv = compute_group_advantages(rw)
print(f"the lesson's test: rewards {rw.tolist()} -> advantages {[[round(v, 3) for v in r_] for r_ in adv.tolist()]}")
assert torch.allclose(adv, torch.tensor([[1.0, -1.0, 1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]]), atol=1e-3)
print(f"  all equal [1, 1, 1, 1] -> {compute_group_advantages(torch.ones(1, 4)).tolist()[0]} (no signal)")
pa, pb = torch.tensor([[0.9, 1.0, 0.95, 0.85]]), torch.tensor([[0.0, 0.0, 1.0, 1.0]])
for name, r_ in (("prompt A [0.9, 1.0, 0.95, 0.85]", pa), ("prompt B [0, 0, 1, 1]", pb)):
    print(f"  {name:34s}: r - mean {[round(v, 3) for v in compute_group_advantages(r_, scale=False)[0].tolist()]}, "
          f"/ std {[round(v, 2) for v in compute_group_advantages(r_)[0].tolist()]}")
both = torch.cat([pa, pb])
glob = (both - both.mean()) / both.std(unbiased=False)
print(f"  normalising over all 8 rewards instead of dim=1: prompt A gets {[round(v, 2) for v in glob[0].tolist()]} (all "
      f"positive: every A answer looks good because A is an easy prompt)")

# ============================================================
header("sec 4: sequence-level reward -> token-level advantage")
A_seq = torch.tensor([1.0, -1.0, 1.0, -1.0])
mask4 = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.float)
print(f"advantages {list(A_seq.shape)} -> unsqueeze {list(A_seq[:, None].shape)} -> broadcast with the mask {list(mask4.shape)}:")
print("  " + str((A_seq[:, None] * mask4).tolist()))

# ============================================================
header("sec 5: the GRPO objective is PPO's clipped objective with a per-response advantage")
torch.manual_seed(0)
nl, ol = torch.randn(4, 6) * 0.1, torch.randn(4, 6) * 0.1
g_tok = compute_grpo_loss(nl, ol, A_seq, mask4, reduction="token")
p_tok = compute_ppo_policy_loss(nl, ol, A_seq[:, None].expand(-1, 6), mask4)
print(f"compute_grpo_loss (token mean) {g_tok:.6f} == compute_ppo_policy_loss with A broadcast {p_tok:.6f}")
assert abs(g_tok - p_tok) < 1e-6

# ============================================================
header("sec 6: the KL estimator r - log r - 1")
torch.manual_seed(0)
P = F.softmax(torch.randn(50), -1); Q = F.softmax(torch.randn(50), -1)
true = (P * (P / Q).log()).sum().item()
x = torch.multinomial(P, 200000, replacement=True)
r_ = Q[x] / P[x]
k1, k3 = -r_.log(), r_ - r_.log() - 1
print(f"KL(P || Q) = {true:.4f}; samples from P: mean of -log r {k1.mean():.4f} (std {k1.std():.3f}, negative in "
      f"{(k1 < 0).float().mean():.0%} of samples); mean of r - log r - 1 {k3.mean():.4f} (std {k3.std():.3f}, min {k3.min():.4f})")
assert abs(k3.mean() - true) < 0.02 and k3.min() >= 0
Qc = F.softmax(P.log() + 0.1 * torch.randn(50), -1)                       # a policy close to the reference
rc = Qc[x] / P[x]
k1c, k3c = -rc.log(), rc - rc.log() - 1
print(f"  close distributions (KL {(P * (P / Qc).log()).sum():.5f}): -log r mean {k1c.mean():.5f} std {k1c.std():.4f}; "
      f"r - log r - 1 mean {k3c.mean():.5f} std {k3c.std():.4f}: the low-variance case GRPO is in")
assert k3c.std() < k1c.std()
print(f"  r = 1: {kl_k3(torch.zeros(1), torch.zeros(1)).item():.1f}; it penalises both directions: "
      f"log r = +1 -> {kl_k3(torch.zeros(1), torch.ones(1)).item():.3f}, log r = -1 -> {kl_k3(torch.zeros(1), -torch.ones(1)).item():.3f}")

# ============================================================
header("sec 7: tensor shapes at B 8, G 4 with real group sampling")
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
print(f"Chinese prompts with <= 128 tokens (the same split as part6_exp02): train {len(P_train):,}, held-out {len(P_val)}")
B, G = 8, 4
gen = torch.Generator().manual_seed(0)
t1 = time.perf_counter()
groups = [sample_group(ref, P_train[i], G, 384, EOS, generator=gen) for i in range(B)]
t_grp = time.perf_counter() - t1
prompts = [P_train[i] for i in range(B) for _ in range(G)]              # repeat_interleave: prompt b for its G rows
resp = [r_ for grp in groups for r_ in grp]
ids, start, mask, act = pack(prompts, resp)
with torch.no_grad():
    logits = ref(ids)
    olp = action_logps(ref, ids, start, act)
rewards = rm_score(rm_a, prompts, resp).view(B, G)
advs = compute_group_advantages(rewards)
for k, s_ in (("prompt_ids", [B, max(len(P_train[i]) for i in range(B))]), ("response_ids", [B, G, act.size(1)]),
              ("  flattened", list(act.shape)), ("input_ids", list(ids.shape)), ("logits", list(logits.shape)),
              ("old_logps", list(olp.shape)), ("rewards", list(rewards.shape)),
              ("mean / std", list(rewards.mean(1, keepdim=True).shape)), ("advantages", list(advs.shape)),
              ("  flattened, broadcast", [B * G, act.size(1)]), ("ratio", list(olp.shape))):
    print(f"  {k:24s} {s_}")
print(f"  {B * G} responses, {int(mask.sum())} generated tokens in {t_grp:.1f} s")
wrong = [P_train[i] for _ in range(G) for i in range(B)]                 # prompt_batch.repeat(G): the wrong order
pid = torch.tensor([i for i in range(B) for _ in range(G)], dtype=torch.float)
bad = torch.tensor([i for _ in range(G) for i in range(B)], dtype=torch.float)
print(f"ordering pitfall: with a reward that only depends on the prompt every group is constant, so all advantages "
      f"must be 0; repeat_interleave order -> max |A| {compute_group_advantages(pid.view(B, G)).abs().max():.1f}, "
      f"prompt_batch.repeat(G) order -> max |A| {compute_group_advantages(bad.view(B, G)).abs().max():.2f} (prompts mixed in a group)")
assert compute_group_advantages(pid.view(B, G)).abs().max() == 0 and wrong[1] != prompts[1]

# ============================================================
header("sec 8/9: reductions")
short_long = torch.zeros(2, 40); short_long[0, :4] = 1; short_long[1, :] = 1
A2 = torch.tensor([1.0, 1.0])
w = {}
for red in ("sequence", "token", "constant"):
    nl2 = torch.zeros(2, 40, requires_grad=True)
    compute_grpo_loss(nl2, torch.zeros(2, 40), A2, short_long, reduction=red).backward()
    w[red] = (nl2.grad[0, 0].abs().item(), nl2.grad[1, 0].abs().item())
    print(f"  {red:9s}: gradient weight per token, 4-token response {w[red][0]:.4f}, 40-token response {w[red][1]:.4f} "
          f"(ratio {w[red][0] / w[red][1]:.0f}x)")
print("  the lesson's per-response mean gives each token of a short answer 10x the weight of a long one's")

# ============================================================
header("sec 10: GRPO runs")
D = load_sft_tensors(tok)
SVX, SVY = D["val"][0][:100], D["val"][1][:100]
MAX_NEW = 64


def verifier(prompts_, rs):
    """Binary, rule-based: 1 if the reply ends with <|im_end|> within 32 tokens."""
    return torch.tensor([1.0 if (r_[-1] == EOS and len(r_) <= 32) else 0.0 for r_ in rs])


def rm_reward(prompts_, rs):
    return rm_score(rm_a, prompts_, rs)


@torch.no_grad()
def evaluate(policy, reward, k=4):
    policy.eval(); gg = torch.Generator().manual_seed(123)
    rs = [r_ for p_ in P_val for r_ in sample_group(policy, p_, k, MAX_NEW, EOS, generator=gg)]
    ps = [p_ for p_ in P_val for _ in range(k)]
    out = dict(task=reward(ps, rs).mean().item(), judge=rm_score(rm_b, ps, rs).mean().item(),
               length=sum(map(len, rs)) / len(rs), eos=sum(r_[-1] == EOS for r_ in rs) / len(rs))
    policy.train()
    return out, rs


def run_grpo(name, reward, G=4, Bp=2, beta=0.04, scale=True, epochs=2, lr=1e-5, iters=ITERS, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    policy = sft_model(); policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    gg = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ("reward", "zero", "kl", "length", "max_ratio")}
    evals = [(0, evaluate(policy, reward)[0])]
    T = {"rollout": 0.0, "score": 0.0, "update": 0.0}
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        pr = random.sample(P_train, Bp)
        t1 = time.perf_counter(); policy.eval()
        grp = [sample_group(policy, p_, G, MAX_NEW, EOS, generator=gg) for p_ in pr]
        policy.train(); T["rollout"] += time.perf_counter() - t1; t1 = time.perf_counter()
        prompts_ = [p_ for p_ in pr for _ in range(G)]
        rs = [r_ for g_ in grp for r_ in g_]
        ids_, start_, mask_, act_ = pack(prompts_, rs)
        with torch.no_grad():
            old = action_logps(policy, ids_, start_, act_)
            rlp = action_logps(ref, ids_, start_, act_)
            r_ = reward(prompts_, rs).view(Bp, G)
        A = compute_group_advantages(r_, scale=scale).reshape(-1)
        T["score"] += time.perf_counter() - t1; t1 = time.perf_counter()
        for _ in range(epochs):
            new = action_logps(policy, ids_, start_, act_)
            loss = compute_grpo_loss(new, old, A, mask_, 0.2, ref_logps=rlp, beta=beta)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        T["update"] += time.perf_counter() - t1
        with torch.no_grad():
            hist["reward"].append(r_.mean().item())
            hist["zero"].append((r_.std(1, unbiased=False) < 1e-6).float().mean().item())
            hist["kl"].append(((old - rlp) * mask_).sum(1).mean().item())
            hist["length"].append(mask_.sum(1).mean().item())
            hist["max_ratio"].append((torch.exp(new.detach() - old) * mask_).max().item())
        if it % 100 == 0 or it == iters:
            e, _ = evaluate(policy, reward); evals.append((it, e))
            wv = lambda k: sum(hist[k][-50:]) / len(hist[k][-50:])
            print(f"  [{name}] iter {it:4d} rollout reward {wv('reward'):+.3f} zero-signal groups {wv('zero'):.0%} KL/seq "
                  f"{wv('kl'):.2f} len {wv('length'):.0f} | held-out task {e['task']:+.3f} judge {e['judge']:+.3f} "
                  f"len {e['length']:.0f} EOS {e['eos']:.0%} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return policy, dict(hist=hist, evals=evals, time=time.perf_counter() - t0, T=T)


CONF = [("verifier, G 4 x 2 prompts", verifier, dict(G=4, Bp=2)),
        ("verifier, G 8 x 1 prompt", verifier, dict(G=8, Bp=1)),
        ("verifier, G 2 x 4 prompts", verifier, dict(G=2, Bp=4)),
        ("verifier, G 4, no std (r - mean)", verifier, dict(G=4, Bp=2, scale=False)),
        ("RM-A, G 4 x 2, beta 0.04", rm_reward, dict(G=4, Bp=2, beta=0.04)),
        ("RM-A, G 4 x 2, beta 0", rm_reward, dict(G=4, Bp=2, beta=0.0))]
p0 = evaluate(ref, verifier)[0]["task"]
zero_theory = {g_: p0 ** g_ + (1 - p0) ** g_ for g_ in (2, 4, 8)}
print(f"SFT model: verifier success {p0:.1%} on held-out prompts -> expected share of all-equal groups p^G + (1-p)^G: "
      + ", ".join(f"G {g_}: {v:.0%}" for g_, v in zero_theory.items()))
runs = {}
for name, rw_, kw in CONF:
    runs[name] = run_grpo(name, rw_, **kw)

print(f"\n{'run':<34s} {'task 0':>7s} {'task':>7s} {'judge 0':>8s} {'judge':>7s} {'len':>5s} {'EOS':>5s} {'zero grp':>8s} "
      f"{'KL/seq':>7s} {'max ratio':>9s} {'SFT val':>8s} {'min':>5s}")
R = {}
for k, (m, h) in runs.items():
    e0, e1 = h["evals"][0][1], h["evals"][-1][1]
    z0 = sum(h["hist"]["zero"][:50]) / 50 if len(h["hist"]["zero"]) >= 50 else h["hist"]["zero"][0]
    wv = lambda key: sum(h["hist"][key][-50:]) / len(h["hist"][key][-50:])
    R[k] = dict(e0=e0, e1=e1, kl=wv("kl"), z0=z0, z1=wv("zero"), sv=sft_val(m, SVX, SVY))
    print(f"{k:<34s} {e0['task']:+7.3f} {e1['task']:+7.3f} {e0['judge']:+8.3f} {e1['judge']:+7.3f} {e1['length']:5.0f} "
          f"{e1['eos']:5.0%} {z0:3.0%}->{R[k]['z1']:3.0%} {R[k]['kl']:7.2f} {max(h['hist']['max_ratio']):9.2f} {R[k]['sv']:8.3f} "
          f"{h['time'] / 60:5.1f}")
print("(task / judge: 4 samples for each of 40 held-out prompts; zero grp = share of training groups with identical rewards, "
      "first 50 -> last 50 iterations; PPO in Part 6 Phase 02 with the same RM-A reward and 8 responses per iteration: "
      "own reward +0.149 -> +0.220, KL 0.92)")
if ITERS >= 200:
    assert R["verifier, G 4 x 2 prompts"]["e1"]["task"] > R["verifier, G 4 x 2 prompts"]["e0"]["task"] + 0.2
    assert R["RM-A, G 4 x 2, beta 0.04"]["e1"]["task"] > R["RM-A, G 4 x 2, beta 0.04"]["e0"]["task"]
    assert R["RM-A, G 4 x 2, beta 0"]["kl"] > R["RM-A, G 4 x 2, beta 0.04"]["kl"]
for k in ("verifier, G 4 x 2 prompts", "RM-A, G 4 x 2, beta 0.04", "RM-A, G 4 x 2, beta 0"):
    _, rs = evaluate(runs[k][0], verifier, k=1)
    print(f"  {k}: {tok.decode(rs[0])[:60]!r} | {tok.decode(rs[2])[:50]!r}")

import json
with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump({k: {"evals": h["evals"], "hist": {kk: vv for kk, vv in h["hist"].items() if kk in ("zero", "kl", "entropy")}} for k, (_, h) in runs.items()}, f_)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 4, figsize=(18, 4))
sm = lambda x, k=20: [sum(x[max(0, i - k):i + 1]) / len(x[max(0, i - k):i + 1]) for i in range(len(x))]
for (k, (_, h)), c in zip(runs.items(), ("C0", "C1", "C2", "C7", "C3", "C4")):
    ax[0].plot([i for i, _ in h["evals"]], [e["task"] for _, e in h["evals"]], "o-", ms=3, color=c, label=k)
    ax[1].plot(sm(h["hist"]["zero"]), color=c, label=k)
    ax[2].plot(sm(h["hist"]["kl"]), color=c, label=k)
    ax[3].plot([i for i, _ in h["evals"]], [e["judge"] for _, e in h["evals"]], "o-", ms=3, color=c, label=k)
for a, t in zip(ax, ("held-out task reward (verifier: success rate; RM-A: score)", "share of all-equal groups (no signal)",
                     "KL(old || ref) per sequence", "held-out judge RM-B score")):
    a.set_title(t, fontsize=10); a.set_xlabel("GRPO iteration (8 responses)"); a.grid(alpha=0.3)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")

# ============================================================
header("sec 11: execution")
h = runs["verifier, G 4 x 2 prompts"][1]
tot = sum(h["T"].values())
print("time per iteration (2 prompts x G 4, <= 64 new tokens, 2 epochs): " + ", ".join(
    f"{k} {v / ITERS * 1000:.0f} ms ({v / tot:.0%})" for k, v in h["T"].items()))
pg = P_train[100]
gg = torch.Generator().manual_seed(5)
with torch.no_grad():
    t1 = time.perf_counter(); [sample(ref, pg, 64, EOS, generator=gg) for _ in range(8)]; t_seq = time.perf_counter() - t1
    t1 = time.perf_counter(); sample_group(ref, pg, 8, 64, EOS, generator=gg); t_grp = time.perf_counter() - t1
print(f"8 responses to one prompt: one at a time {t_seq * 1000:.0f} ms, as one group sharing the prefill and decoding 8 rows "
      f"together {t_grp * 1000:.0f} ms ({t_seq / t_grp:.1f}x)")
for G_, T_ in ((4, 384), (8, 2048)):
    print(f"  B 8, G {G_}, T_response {T_}: {8 * G_} rollouts, up to {8 * G_ * T_:,} generated tokens per step; KV cache "
          f"{8 * G_ * (128 + T_) * 4 * 2 * 2 * 32 * 2 / 2 ** 20:.0f} MiB in bf16 (4 layers x K, V x 2 KV heads x 32 dims)")
print(f"the group statistics: mean / std over [B, G] = {B * G} numbers per step; negligible next to the forwards")

# ============================================================
header("sec 12: exercises")
print("Q1 B: GRPO computes the advantage from group rewards, no separate critic (sec 1)")
print("Q2 B: rewards [B, G] are normalised along dim=1 (sec 3: a global normalisation mixes prompts)")
print("Q3 A: the reward is per sequence, the policy loss per token, so the advantage is broadcast (sec 4)")
print("Q4 B: an all-equal group has std 0 and gives no relative signal (sec 10: zero-signal groups)")
print("Q5 B: no critic does not mean no reference: the KL term still uses it (sec 6, sec 10 beta 0)")
print("\nPART6 EXP03 PASS: group advantage, broadcast, objective, k3 KL, shapes, ordering, reductions, GRPO runs, execution")
