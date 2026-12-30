"""Part 6 Phase 2 (lesson Phase 3) / Experiment 02: PPO on MiniGPT.

Source: docs/english/part6_phase02_ppo.md (Chinese: docs/chinese/part6_phase02_ppo.md).
Needs: data/minimind/dpo.jsonl, outputs/minigpt_sft.pth, outputs/sft_val1k.jsonl (part3_exp02).
Writes: outputs/part6_rm_a.pth, outputs/part6_rm_b.pth (two reward models on disjoint halves of the pairs).

    sec 1   the four roles: actor, reference, reward model, critic (parameters, frozen or not)
    sec 2   generation as an RL episode: states, actions, pi(a_t|s_t) == P(y_t|x, y<t)
    sec 3   two Bradley-Terry reward models on disjoint halves of dpo.jsonl (A for PPO, B as an independent judge)
    sec 4   reward shaping: the lesson's example, -beta (log pi_old - log pi_ref) per token + score on the last token
    sec 5   advantage: the lesson's V 1.8 / reward 2.4 example
    sec 6   GAE: the lesson's example (gamma = lambda = 1), lambda = 0, and a check against a direct sum
    sec 7   the clipped surrogate: the lesson's three cases, which gradients survive the clipping
    sec 8   tensor shapes of a rollout at B 8, T_prompt <= 128, T_response 384
    sec 9   PPO runs: a verifiable length reward, the reward model with beta 0.1 / 0, no clipping, no critic
    sec 10  execution: models in memory, time of rollout vs scoring vs update
    sec 11  the five exercises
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
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, CKPT, count_parameters, load_checkpoint  # noqa: E402
from minigpt.dpo import RewardModel, load_preference_tensors  # noqa: E402
from minigpt.ppo import (ValueModel, action_logps, build_token_rewards, compute_gae, compute_ppo_policy_loss,  # noqa: E402
                         compute_value_loss, masked_whiten, pack, sample, state_values)
from minigpt.sft_runner import load_sft_tensors, make_lambda, sft_val  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
DPO = "data/minimind/dpo.jsonl"
for p in (DPO, CKPT["sft"]):
    assert os.path.exists(p), f"missing {p}"
ITERS = int(os.environ.get("ITERS", 300))
RM_STEPS = int(os.environ.get("RM_STEPS", 1000))
FIG = "docs/figures/part6_exp02_ppo.png"
MAX_NEW = 64


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained("data/minimind")
EOS = tok.eos_token_id


def sft_model():
    return load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"])


ref = sft_model().eval()
for p in ref.parameters():
    p.requires_grad = False

# ============================================================
header("sec 1: the four roles")
roles = [("policy / actor", "trainable", "the Part 3 SFT model"), ("reference policy", "frozen", "a copy of the SFT model"),
         ("reward model", "frozen", "SFT backbone + scalar head (sec 3)"), ("value model / critic", "trainable", "SFT backbone + per-token head")]
n = count_parameters(ref)["total"]
for r_, s_, w in roles:
    print(f"  {r_:22s} {s_:9s} {w:38s} {n + (257 if 'head' in w else 0):,} parameters")
print(f"  4 Transformers of {n / 1e6:.2f} M: {4 * n * 2 / 2 ** 20:.1f} MiB of bf16 weights; the old policy is a log-prob snapshot, not a 5th model")

# ============================================================
header("sec 2: generation as an RL episode")
p_ids = tok(tok.apply_chat_template([{"role": "user", "content": "What is 17 × 23?"}], tokenize=False, add_generation_prompt=True)).input_ids
y = tok("17 × 23 = 391.", add_special_tokens=False).input_ids + [EOS]
ids, start, mask, act = pack([p_ids], [y])
lp = action_logps(ref, ids, start, act)
with torch.no_grad():
    lg, past = ref(torch.tensor([p_ids]), use_cache=True); steps = []
    for t in y:
        steps.append(F.log_softmax(lg[0, -1].float(), -1)[t].item())
        lg, past = ref(torch.tensor([[t]]), past_key_values=past, use_cache=True)
print(f"s_0 = prompt ({len(p_ids)} tokens); actions a_0..a_{len(y) - 1} = {[tok.decode([t]) for t in y[:4]]} ... <|im_end|>")
print(f"pi(a_t|s_t) from one forward over [prompt, response] == the per-step decode distribution: max diff "
      f"{(lp[0] - torch.tensor(steps)).abs().max():.1e}")
assert (lp[0] - torch.tensor(steps)).abs().max() < 1e-3

# ============================================================
header("sec 3: two Bradley-Terry reward models (A trains PPO, B is an independent judge)")
data, _ = load_preference_tensors(tok, DPO, 512)
CI, CL, RI, RL = data["train"]
VCI, VCL, VRI, VRL = data["val"]
half = len(CI) // 2


def train_rm(name, lo_, hi_, seed):
    torch.manual_seed(seed)
    rm = RewardModel(sft_model())
    opt = torch.optim.AdamW(rm.parameters(), lr=1e-5, weight_decay=0.01)
    sch = LambdaLR(opt, make_lambda(RM_STEPS, max(1, RM_STEPS // 20)))
    order = lo_ + torch.randperm(hi_ - lo_, generator=torch.Generator().manual_seed(seed))
    t1 = time.perf_counter(); rm.train()
    for step in range(1, RM_STEPS + 1):
        idx = order[((step - 1) * 8) % len(order):][:8]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            s = rm(torch.cat([CI[idx], RI[idx]]), torch.cat([CL[idx], RL[idx]])).float()
        loss = -F.logsigmoid(s[:len(idx)] - s[len(idx):]).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step(); sch.step()
    rm.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        sc = torch.cat([rm(VCI[i:i + 16], VCL[i:i + 16]).float() for i in range(0, len(VCI), 16)])
        sr = torch.cat([rm(VRI[i:i + 16], VRL[i:i + 16]).float() for i in range(0, len(VRI), 16)])
    print(f"  RM {name}: pairs {lo_:,}-{hi_:,}, {RM_STEPS} steps x 8, {time.perf_counter() - t1:.0f} s; held-out accuracy "
          f"{(sc > sr).float().mean():.1%}, score std {torch.cat([sc, sr]).std():.2f}", flush=True)
    for p_ in rm.parameters():
        p_.requires_grad = False
    return rm, sc, sr


rm_a, sca, sra = train_rm("A", 0, half, 1)
rm_b, scb, srb = train_rm("B", half, len(CI), 2)
torch.save(rm_a.state_dict(), "outputs/part6_rm_a.pth"); torch.save(rm_b.state_dict(), "outputs/part6_rm_b.pth")
agree = ((sca > sra) == (scb > srb)).float().mean().item()
print(f"A and B rank the same pair the same way in {agree:.1%} of the held-out pairs; score correlation "
      f"{torch.corrcoef(torch.stack([torch.cat([sca, sra]), torch.cat([scb, srb])]))[0, 1]:+.2f}")


@torch.no_grad()
def rm_score(rm, prompts, responses):
    ids_, start_, mask_, _ = pack(prompts, responses)
    lab = torch.full_like(ids_, -100)
    for b in range(len(prompts)):
        lab[b, start_[b]:start_[b] + int(mask_[b].sum())] = ids_[b, start_[b]:start_[b] + int(mask_[b].sum())]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return rm(ids_, lab).float()


# ============================================================
header("sec 4: reward shaping")
kl_ex = torch.tensor([[0.2, 0.3, 0.1, 0.4, 0.2]])
r_ex, _ = build_token_rewards(torch.tensor([2.4]), kl_ex, torch.zeros(1, 5), torch.ones(1, 5), beta=0.1)
print(f"the lesson's example: log pi_old - log pi_ref = {kl_ex[0].tolist()}, beta 0.1, final reward +2.4 -> token rewards "
      f"{[round(v, 2) for v in r_ex[0].tolist()]}")
assert [round(v, 2) for v in r_ex[0].tolist()] == [-0.02, -0.03, -0.01, -0.04, 2.38]

# ============================================================
header("sec 5: advantage")
print(f"V(s_t) = 1.8, return 2.4 -> A = {2.4 - 1.8:.1f} > 0: better than the critic expected, reinforce the action")

# ============================================================
header("sec 6: GAE")
r3, v3, m3 = torch.tensor([[0.0, 0.0, 2.0]]), torch.tensor([[0.5, 0.8, 1.0]]), torch.ones(1, 3)
for lam in (1.0, 0.0, 0.95):
    a3, ret3 = compute_gae(r3, v3, m3, gamma=1.0, lam=lam)
    print(f"  gamma 1, lambda {lam}: delta = [0.3, 0.2, 1.0], A = {[round(v, 3) for v in a3[0].tolist()]}, returns "
          f"{[round(v, 3) for v in ret3[0].tolist()]}")
a3, ret3 = compute_gae(r3, v3, m3, 1.0, 1.0)
assert [round(v, 3) for v in a3[0].tolist()] == [1.5, 1.2, 1.0]
assert [round(v, 3) for v in ret3[0].tolist()] == [2.0, 2.0, 2.0]
torch.manual_seed(0)
rr, vv = torch.randn(4, 9), torch.randn(4, 9)
mm = torch.ones(4, 9); mm[1, 6:] = 0; mm[3, 2:] = 0
aa, _ = compute_gae(rr, vv, mm, 0.99, 0.9)
ref_a = torch.zeros_like(aa)
for b in range(4):
    Lb = int(mm[b].sum())
    d = [rr[b, t] + 0.99 * (vv[b, t + 1] if t + 1 < Lb else 0) - vv[b, t] for t in range(Lb)]
    for t in range(Lb):
        ref_a[b, t] = sum((0.99 * 0.9) ** l * d[t + l] for l in range(Lb - t))
print(f"  batched GAE with padding == direct sum of (gamma lambda)^l delta: max diff {(aa - ref_a).abs().max():.1e}")
assert (aa - ref_a).abs().max() < 1e-5

# ============================================================
header("sec 7: the clipped surrogate")
for name, A, rho in (("A: A > 0, ratio up", 0.6, 1.5), ("B: A > 0, ratio down", 0.6, 0.9), ("C: A < 0, ratio up", -0.6, 1.5),
                     ("D: A < 0, ratio down", -0.6, 0.5)):
    lr_ = torch.tensor([math.log(rho)], requires_grad=True)
    loss = compute_ppo_policy_loss(lr_, torch.zeros(1), torch.tensor([A]), torch.ones(1), 0.2)
    g, = torch.autograd.grad(loss, lr_)
    print(f"  {name:22s} rho {rho}: rho A {rho * A:+.2f}, clip(rho) A {min(max(rho, 0.8), 1.2) * A:+.2f}, objective "
          f"{-loss.item():+.2f}, gradient {'0 (clipped)' if g.item() == 0 else f'{g.item():+.3f}'}")
print("  clipping removes the incentive to move further (A, D) but keeps the corrective gradient (B, C)")

# ============================================================
header("sec 8: tensor shapes of a rollout (B 8, T_prompt <= 128, T_response 384)")
lines = open(DPO, encoding="utf-8").readlines()
random.Random(0).shuffle(lines)
val_lines, train_lines = lines[:1000], lines[1000:]


def prompt_of(l):
    d = json.loads(l)
    if not re.search(r"[\u4e00-\u9fff]", d["chosen"][0]["content"]):
        return None                                                  # the SFT model was tuned on Chinese chat
    return tok(tok.apply_chat_template(d["chosen"][:1], tokenize=False, add_generation_prompt=True)).input_ids


P_train = [p for p in (prompt_of(l) for l in train_lines) if p and len(p) <= 128]
P_val = [p for p in (prompt_of(l) for l in val_lines) if p and len(p) <= 128][:40]
print(f"Chinese prompts with <= 128 tokens (same split as the reward models): train {len(P_train):,}, held-out {len(P_val)}")
g = torch.Generator().manual_seed(0)
crit0 = ValueModel(sft_model()).eval()
t1 = time.perf_counter()
resp = [sample(ref, P_train[i], 384, EOS, generator=g) for i in range(8)]
t_gen = time.perf_counter() - t1
ids, start, mask, act = pack(P_train[:8], resp)
with torch.no_grad():
    logits = ref(ids)
    olp = action_logps(ref, ids, start, act)
    vals = state_values(crit0, ids, start, act.size(1))
sc8 = rm_score(rm_a, P_train[:8], resp)
tr8, kl8 = build_token_rewards(sc8, olp, olp, mask, 0.1)
adv8, ret8 = compute_gae(tr8, vals, mask)
rows = [("prompt_ids (right-padded)", [8, max(len(p) for p in P_train[:8])]), ("response_ids", list(act.shape)),
        ("input_ids", list(ids.shape)), ("logits", list(logits.shape)), ("old_logps", list(olp.shape)),
        ("values", list(vals.shape)), ("sequence_rewards", list(sc8.shape)), ("kl", list(kl8.shape)),
        ("token_rewards", list(tr8.shape)), ("advantages / returns", list(adv8.shape)), ("ratio", list(olp.shape))]
for k, s_ in rows:
    print(f"  {k:26s} {s_}")
print(f"  response lengths {[len(r_) for r_ in resp]} (sampling 8 x up to 384 tokens took {t_gen:.1f} s); the ratio is "
      f"[B, T_response], never [B, T, V]")

# ============================================================
header("sec 9: PPO runs")
D = load_sft_tensors(tok)
SVX, SVY = D["val"][0][:100], D["val"][1][:100]


def length_reward(responses, target=24):
    """Verifiable: 1 - |L - target| / target when the reply ends with EOS, -0.5 otherwise."""
    return torch.tensor([1 - abs(len(r_) - target) / target if r_[-1] == EOS else -0.5 for r_ in responses])


def loops(s, n=6):
    gr = [tuple(s[i:i + n]) for i in range(len(s) - n + 1)]
    return len(gr) != len(set(gr))


@torch.no_grad()
def evaluate(policy, reward):
    policy.eval(); gg = torch.Generator().manual_seed(123)
    rs = [sample(policy, p_, MAX_NEW, EOS, generator=gg) for p_ in P_val]
    out = dict(task=reward(P_val, rs).mean().item(), judge=rm_score(rm_b, P_val, rs).mean().item(),
               rm=rm_score(rm_a, P_val, rs).mean().item(), length=sum(map(len, rs)) / len(rs),
               eos=sum(r_[-1] == EOS for r_ in rs), loops=sum(loops(r_) for r_ in rs))
    policy.train()
    return out, rs


def run_ppo(name, reward, beta=0.1, clip=0.2, epochs=2, lr=1e-5, use_critic=True, iters=ITERS, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    policy = sft_model(); policy.train()
    critic = ValueModel(sft_model()); critic.train()
    po = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    co = torch.optim.AdamW(critic.parameters(), lr=1e-5, weight_decay=0.0)
    gg = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ("score", "kl", "length", "clipfrac", "approx_kl", "max_ratio", "vloss", "ev")}
    evals = [(0, evaluate(policy, reward)[0])]
    T = {"rollout": 0.0, "score": 0.0, "update": 0.0}
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        prompts = random.sample(P_train, 8)
        t1 = time.perf_counter()
        policy.eval()
        responses = [sample(policy, p_, MAX_NEW, EOS, generator=gg) for p_ in prompts]
        policy.train()
        T["rollout"] += time.perf_counter() - t1; t1 = time.perf_counter()
        ids_, start_, mask_, act_ = pack(prompts, responses)
        with torch.no_grad():
            old = action_logps(policy, ids_, start_, act_)                 # the old-policy snapshot of this rollout
            rlp = action_logps(ref, ids_, start_, act_)
            vals_ = state_values(critic, ids_, start_, act_.size(1)) if use_critic else torch.zeros_like(old)
            scores = reward(prompts, responses)
        rew, kl = build_token_rewards(scores, old, rlp, mask_, beta)
        adv, ret = compute_gae(rew, vals_ * mask_, mask_, 1.0, 0.95)
        advw = masked_whiten(adv, mask_)
        T["score"] += time.perf_counter() - t1; t1 = time.perf_counter()
        for _ in range(epochs):
            new = action_logps(policy, ids_, start_, act_)
            pl = compute_ppo_policy_loss(new, old, advw, mask_, clip)
            po.zero_grad(set_to_none=True); pl.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); po.step()
            if use_critic:
                vl = compute_value_loss(state_values(critic, ids_, start_, act_.size(1)), ret, mask_)
                co.zero_grad(set_to_none=True); vl.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); co.step()
        with torch.no_grad():
            lr_ = (new.detach() - old) * mask_
            ratio = torch.exp(lr_) * mask_
            hist["clipfrac"].append((((ratio - 1).abs() > clip) * mask_).sum().item() / mask_.sum().item())
            hist["approx_kl"].append((-lr_).sum().item() / mask_.sum().item())
            hist["max_ratio"].append(ratio.max().item())
            if use_critic:
                hist["vloss"].append(vl.item())
                var_r = ret[mask_ > 0].var()
                hist["ev"].append(1 - ((ret - vals_) * mask_)[mask_ > 0].var().item() / var_r.item() if var_r > 0 else 0.0)
        T["update"] += time.perf_counter() - t1
        hist["score"].append(scores.mean().item()); hist["kl"].append(kl.sum(1).mean().item())
        hist["length"].append(mask_.sum(1).mean().item())
        if it % 50 == 0 or it == iters:
            e, _ = evaluate(policy, reward); evals.append((it, e))
            w = lambda k: sum(hist[k][-50:]) / len(hist[k][-50:])
            print(f"  [{name}] iter {it:4d} rollout score {w('score'):+.3f} KL/seq {w('kl'):.2f} len {w('length'):.0f} "
                  f"clip {w('clipfrac'):.1%} max ratio {max(hist['max_ratio'][-50:]):.2f} | held-out task {e['task']:+.3f} "
                  f"judge {e['judge']:+.3f} len {e['length']:.0f} EOS {e['eos']}/40 ({time.perf_counter() - t0:.0f} s)", flush=True)
    return policy, dict(hist=hist, evals=evals, time=time.perf_counter() - t0, T=T)


task_len = lambda prompts, rs: length_reward(rs)
task_rm = lambda prompts, rs: rm_score(rm_a, prompts, rs)
CONF = [("length reward, beta 0.05", task_len, dict(beta=0.05)),
        ("RM-A reward, beta 0.1 (lesson)", task_rm, dict(beta=0.1)),
        ("RM-A reward, beta 0 (no KL)", task_rm, dict(beta=0.0)),
        ("RM-A, beta 0.1, no clip, 4 epochs", task_rm, dict(beta=0.1, clip=1e9, epochs=4)),
        ("RM-A, beta 0.1, no critic", task_rm, dict(beta=0.1, use_critic=False))]
runs = {}
for name, rw, kw in CONF:
    runs[name] = run_ppo(name, rw, **kw)

print(f"\n{'run':<36s} {'task 0':>7s} {'task':>7s} {'judge 0':>8s} {'judge':>7s} {'len':>5s} {'EOS':>6s} {'loops':>6s} "
      f"{'KL/seq':>7s} {'clip':>6s} {'max ratio':>9s} {'SFT val':>8s} {'min':>5s}")
R = {}
for k, (m, h) in runs.items():
    e0, e1 = h["evals"][0][1], h["evals"][-1][1]
    w = lambda key: sum(h["hist"][key][-50:]) / len(h["hist"][key][-50:])
    R[k] = dict(e0=e0, e1=e1, kl=w("kl"), clip=w("clipfrac"), mr=max(h["hist"]["max_ratio"]), sv=sft_val(m, SVX, SVY))
    print(f"{k:<36s} {e0['task']:+7.3f} {e1['task']:+7.3f} {e0['judge']:+8.3f} {e1['judge']:+7.3f} {e1['length']:5.0f} "
          f"{e1['eos']:3d}/40 {e1['loops']:3d}/40 {R[k]['kl']:7.2f} {R[k]['clip']:6.1%} {R[k]['mr']:9.2f} {R[k]['sv']:8.3f} "
          f"{h['time'] / 60:5.1f}")
print(f"(task = the run's own reward on 40 held-out prompts, sampled at T 1, 64 new tokens; judge = RM-B; "
      f"SFT model SFT val {sft_val(ref, SVX, SVY):.3f})")
if ITERS >= 200:
    L = R["length reward, beta 0.05"]
    assert L["e1"]["task"] > L["e0"]["task"] + 0.3                                   # PPO optimises a known reward
    assert R["RM-A reward, beta 0.1 (lesson)"]["e1"]["task"] > R["RM-A reward, beta 0.1 (lesson)"]["e0"]["task"]
    assert R["RM-A reward, beta 0 (no KL)"]["kl"] > R["RM-A reward, beta 0.1 (lesson)"]["kl"]
    assert R["RM-A, beta 0.1, no clip, 4 epochs"]["mr"] > R["RM-A reward, beta 0.1 (lesson)"]["mr"]
for k, (m, h) in runs.items():
    if h["hist"]["ev"]:
        print(f"  {k}: critic explained variance first 50 iters {sum(h['hist']['ev'][:50]) / 50:+.2f}, last 50 "
              f"{sum(h['hist']['ev'][-50:]) / 50:+.2f}")
for k in ("length reward, beta 0.05", "RM-A reward, beta 0 (no KL)", "RM-A reward, beta 0.1 (lesson)"):
    _, rs = evaluate(runs[k][0], task_rm)
    print(f"  {k}: {tok.decode(rs[0])[:70]!r} | {tok.decode(rs[3])[:50]!r}")
_, rs0 = evaluate(ref, task_rm)
print(f"  SFT model: {tok.decode(rs0[0])[:70]!r} | {tok.decode(rs0[3])[:50]!r}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 4, figsize=(18, 4))
sm = lambda x, k=20: [sum(x[max(0, i - k):i + 1]) / len(x[max(0, i - k):i + 1]) for i in range(len(x))]
for (k, (_, h)), c in zip(runs.items(), ("C2", "C0", "C3", "C1", "C7")):
    ax[0].plot(sm(h["hist"]["score"]), color=c, label=k)
    ax[1].plot([i for i, _ in h["evals"]], [e["judge"] for _, e in h["evals"]], "o-", ms=3, color=c, label=k)
    ax[2].plot(sm(h["hist"]["kl"]), color=c, label=k)
    ax[3].plot(sm(h["hist"]["max_ratio"]), color=c, label=k)
for a, t in zip(ax, ("rollout reward (own reward, smoothed)", "held-out judge RM-B score", "KL(old || ref) per sequence",
                     "max ratio pi_new / pi_old in the update")):
    a.set_title(t, fontsize=10); a.set_xlabel("PPO iteration (8 prompts)"); a.grid(alpha=0.3)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")

# ============================================================
header("sec 10: execution")
h = runs["RM-A reward, beta 0.1 (lesson)"][1]
tot = sum(h["T"].values())
print("time per iteration (8 prompts, <= 64 new tokens, 2 PPO epochs): " + ", ".join(
    f"{k} {v / ITERS * 1000:.0f} ms ({v / tot:.0%})" for k, v in h["T"].items()))
print("rollout = token-by-token sampling with the KV cache (batch 1 per prompt here); score = old / ref / value / reward "
      "forwards + GAE; update = policy and critic forward + backward")
MiB = 2 ** 20


def saved_bytes(fn):
    t_ = [0]

    def pk(x):
        t_[0] += x.numel() * x.element_size(); return x
    with torch.autograd.graph.saved_tensors_hooks(pk, lambda x: x):
        fn()
    return t_[0]


pol = sft_model().train(); cr = ValueModel(sft_model()).train()
print(f"activations saved for backward on the 8 x {ids.size(1)} rollout of sec 8: policy update "
      f"{saved_bytes(lambda: action_logps(pol, ids, start, act)) / MiB:.0f} MiB, critic update "
      f"{saved_bytes(lambda: state_values(cr, ids, start, act.size(1))) / MiB:.0f} MiB, reference / reward / old policy under "
      f"no_grad {saved_bytes(lambda: torch.no_grad()(action_logps)(ref, ids, start, act)) / MiB:.0f} MiB")
print(f"trainable state (fp32 weights + grads + AdamW): actor {16 * n / MiB:.0f} MiB + critic {16 * n / MiB:.0f} MiB; "
      f"frozen reference + reward model {2 * 4 * n / MiB:.0f} MiB fp32")

# ============================================================
header("sec 11: exercises")
print("Q1 B: the actor generates tokens and its token probabilities are optimised")
print("Q2 B: the reference is the fixed KL anchor; the old policy is the snapshot that produced this rollout (sec 9: KL 0 at iter 1)")
print("Q3 A: A = Q - V, how much better the action is than the state's expectation (sec 5)")
print("Q4 B: lambda sets how far TD errors are accumulated: bias vs variance (sec 6)")
print("Q5 B: clipping limits the incentive of the surrogate; it does not bound the ratio (sec 9: max ratio)")
print("\nPART6 EXP02 PASS: roles, RL view, reward models, shaping, GAE, clipping, shapes, PPO runs, execution")
