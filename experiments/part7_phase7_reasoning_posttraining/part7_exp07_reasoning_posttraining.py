"""Part 7 Phase 7 / Experiment 07: reasoning post-training, MiniGPT vs MiniDeepSeek vs MiniQwen, SFT / DPO / PPO / GRPO / CISPO.

Source: docs/english/part7_phase07_reasoning_posttraining.md (Chinese: docs/chinese/part7_phase07_reasoning_posttraining.md).
Needs: Part 2 data (scripts/prepare_part2_data.sh). Uses: minigpt/deepseek.py, minigpt/qwen.py, minigpt/reasoning.py
(R1AdditionTask), minigpt/rl_pipeline.py (rollout / update, sample_group_batched), minigpt/ppo.py, minigpt/dpo.py.

Three backbones, pretrained from scratch on the same MiniMind text with the same budget (cached in outputs/):
    MiniGPT       dense ModernGPT, GQA 8 / 2, 4 layers, SwiGLU 1024                       (5.4 M)
    MiniDeepSeek  MLA (kv rank 64 + rope 8) + DeepSeekMoE 1 shared + 31 x 256, top-7, 4 layers  (27.5 M, 8.6 M active)
    MiniQwen      GGGAGGGA (Gated DeltaNet + gated attention) + MoE 1 shared + 15 x 256, top-3, 8 layers  (28.3 M, ~9.4 M active)
Then the same post-training on 3-digit addition in R1 format (Phase 03's task and strict verifier):
    A SFT only   B SFT + DPO   C SFT + PPO (critic)   D SFT + GRPO   E SFT + CISPO
with the lesson's experiment-B settings for the RL runs: G 4, lr 1e-6, beta 0.01, clip 0.2.

    sec 1-3  the SFT objective and shapes, assistant-only labels
    sec 4    DPO on reasoning: a preference pair with a wrong "chosen" reply moves the model the wrong way
    sec 5-7  GRPO / PPO / CISPO tensor shapes of the lesson; the same objective runs on all three backbones
    sec 8    rewards: math, sandboxed code, format, the strict reward; the format-only hack
    sec 9    cost: rollout tokens, full logits vs selected-token log-probs; per-backbone rollout / train time
    sec 10   experiments A-E on three backbones: accuracy, pass@k, steps, format, KL, entropy, clip, mixed groups,
             throughput, training memory, decode latency and cache per token
"""

import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE  # noqa: E402
from minigpt.deepseek import DeepSeekMoE, ds_aux_loss, ds_moe_layers, make_minideepseek  # noqa: E402
from minigpt.dpo import compute_dpo_loss, get_batch_log_probs  # noqa: E402
from minigpt.grpo import compute_group_advantages  # noqa: E402
from minigpt.ppo import (ValueModel, action_logps, build_token_rewards, compute_gae, compute_value_loss,  # noqa: E402
                         masked_whiten, pack, state_values)
from minigpt.qwen import MiniQwen  # noqa: E402
from minigpt.reasoning import R1AdditionTask  # noqa: E402
from minigpt.rl_pipeline import rollout, sample_group_batched, token_advantages, update  # noqa: E402
from minigpt.sft_runner import make_lambda  # noqa: E402
from minigpt.train_utils import compute_loss, get_lr, init_weights  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
PRE_STEPS = int(os.environ.get("PRE_STEPS", 1500))
SFT_STEPS = int(os.environ.get("SFT_STEPS", 400))
RL_ITERS = int(os.environ.get("RL_ITERS", 150))
DPO_STEPS = int(os.environ.get("DPO_STEPS", 200))
N_EVAL = int(os.environ.get("N_EVAL", 300))
FIG = "docs/figures/part7_exp07_reasoning_posttraining.png"
RL = dict(G=4, Bp=8, lr=1e-6, beta=0.01, clip=0.2, max_new=90, temp=0.7)        # the lesson's experiment-B settings


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


tok = AutoTokenizer.from_pretrained("data/minimind")
task = R1AdditionTask(tok)
EOS = task.eos
CFG = BASE.model_kwargs()
MLA_KW = dict(d_nope=32, d_rope=8, d_v=32, kv_rank=64, q_rank=64)
BACKBONES = {
    "MiniGPT": lambda: ModernGPT(**CFG),
    "MiniDeepSeek": lambda: make_minideepseek(CFG, "mla", "moe", mla_kw=MLA_KW,
                                              moe_kw=dict(d_expert=256, n_routed=31, n_shared=1, top_k=7)),
    "MiniQwen": lambda: MiniQwen(layout="GGGAGGGA", mlp_factory=lambda: DeepSeekMoE(256, d_expert=256, n_routed=15, n_shared=1, top_k=3)),
}


def active_params(m):
    t = n_params(m)
    for L in ds_moe_layers(m):
        t -= (L.E - L.k) * n_params(L.experts[0])
    return t


# ============================================================
header("sec 0: three backbones, pretrained on the same data")
texts = [json.loads(l)["text"] for l in open("data/minimind/pretrain_t2t_mini_head31k.jsonl", encoding="utf-8")]
stream = []
for t in texts[:30000]:
    stream += [tok.bos_token_id] + tok.encode(t, add_special_tokens=False) + [tok.eos_token_id]
chunks = torch.tensor(stream[:len(stream) // 512 * 512]).view(-1, 512)
val_docs = [torch.tensor([tok.bos_token_id] + tok.encode(t, add_special_tokens=False)[:510] + [tok.eos_token_id]) for t in texts[30000:30300]]


@torch.no_grad()
def eval_docs(model):
    model.eval(); tot = n_ = 0.0
    for d in val_docs:
        tot += F.cross_entropy(model(d[None])[0, :-1].float(), d[1:], reduction="sum").item(); n_ += len(d) - 1
    model.train()
    return tot / n_


def pretrain(name):
    path = f"outputs/part7_exp07_{name.lower()}_pre{PRE_STEPS}.pth"
    m = BACKBONES[name]()
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, weights_only=True))
        return m, dict(val=eval_docs(m), time=float("nan"), cached=True)
    torch.manual_seed(0); init_weights(m)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(0))
    t1 = time.perf_counter(); m.train()
    for step in range(1, PRE_STEPS + 1):
        ids = chunks[order[(step - 1) * 8 % len(chunks):][:8]]
        for g in opt.param_groups:
            g["lr"] = get_lr(step, PRE_STEPS, 3e-4, 0.05)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = compute_loss(m(ids), ids)
        a = ds_aux_loss(m)
        opt.zero_grad(set_to_none=True); (loss + a).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0 or step == PRE_STEPS:
            print(f"  [pretrain {name}] step {step:5d} train {loss.item():.3f} ({time.perf_counter() - t1:.0f} s)", flush=True)
    torch.save(m.state_dict(), path)
    return m, dict(val=eval_docs(m), time=time.perf_counter() - t1, cached=False)


PRE = {}
for name in BACKBONES:
    m, h = pretrain(name)
    PRE[name] = h
    print(f"  {name:12s} {n_params(m):>11,} parameters, {active_params(m):>10,} active; held-out pretraining loss {h['val']:.3f}"
          + ("" if h["cached"] else f" ({h['time'] / 60:.1f} min)"))
PRE_SD = {}

# ============================================================
header("sec 1-3: reasoning SFT")
X, Y = task.encode(task.train)
print(f"  R1-format data: {len(X):,} conversations padded to {X.size(1)} tokens; labels on the reply only: "
      f"{(Y != -100).float().mean():.1%} of positions (prompt and padding set to -100)")
print(f"  the lesson's shapes: input_ids [8, 512] -> logits [8, 512, 6400], labels [8, 512] -> scalar loss; here a batch "
      f"[16, {X.size(1)}] -> logits [16, {X.size(1)}, 6400]")
print(f"  example: {tok.decode(X[0][Y[0] != -100])!r}")


def sft(model, steps=SFT_STEPS, bs=16, lr=3e-4, seed=0, evals=()):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = LambdaLR(opt, make_lambda(steps, max(1, steps // 20)))
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    curve = []
    t1 = time.perf_counter(); model.train(); ntok = 0
    for step in range(1, steps + 1):
        idx = order[(step - 1) * bs % len(X):][:bs]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lg = model(X[idx])
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(), Y[idx, 1:].reshape(-1), ignore_index=-100)
        loss = loss + ds_aux_loss(model)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); ntok += X[idx].numel()
        if step % 100 == 0 or step == steps:
            curve.append((step, task.evaluate(model, task.test3, 100)["acc"]))
    return model, dict(time=time.perf_counter() - t1, tok_s=ntok / (time.perf_counter() - t1 - 0), curve=curve)


SFT_SD, SFT_INFO = {}, {}
for name in BACKBONES:
    m = BACKBONES[name](); m.load_state_dict(torch.load(f"outputs/part7_exp07_{name.lower()}_pre{PRE_STEPS}.pth", weights_only=True))
    m, info = sft(m)
    SFT_SD[name] = {k: v.clone() for k, v in m.state_dict().items()}; SFT_INFO[name] = info
    print(f"  [SFT {name}] {SFT_STEPS} steps x 16: held-out greedy accuracy (100 problems) by step {info['curve']} "
          f"({info['time'] / 60:.1f} min)", flush=True)


def from_sft(name):
    m = BACKBONES[name](); m.load_state_dict(SFT_SD[name]); return m


# ============================================================
header("sec 4: DPO on reasoning, and a wrong 'chosen'")


def sampler(m, p, G, n, eos, temperature=1.0, generator=None):
    return sample_group_batched(m, p, G, n, eos, temperature=temperature, generator=generator)


def build_pairs(model, pairs, G=8, seed=11):
    model.eval(); gg = torch.Generator().manual_seed(seed); out = []
    for a, b in pairs:
        rs = sampler(model, task.prompt_ids(a, b), G, 90, EOS, temperature=0.7, generator=gg)
        texts = [tok.decode(r[:-1] if r and r[-1] == EOS else r) for r in rs]
        good = [t for t in texts if task.verify(a, b, t)]; bad = [t for t in texts if not task.verify(a, b, t)]
        if bad:
            out.append((a, b, good[0] if good else task.r1_text(a, b), bad[0], bool(good)))
    model.train()
    return out


def dpo_tensors(items):
    Xc, Yc = task.encode_texts([(a, b, c) for a, b, c, _, _ in items])
    Xr, Yr = task.encode_texts([(a, b, r) for a, b, _, r, _ in items])
    return Xc, Yc, Xr, Yr


def run_dpo(model, ref, items, steps=DPO_STEPS, lr=1e-6, beta=0.5, seed=0):
    Xc, Yc, Xr, Yr = dpo_tensors(items)
    with torch.no_grad():
        rc = torch.cat([get_batch_log_probs(ref(Xc[i:i + 32]), Yc[i:i + 32]) for i in range(0, len(Xc), 32)])
        rr = torch.cat([get_batch_log_probs(ref(Xr[i:i + 32]), Yr[i:i + 32]) for i in range(0, len(Xr), 32)])
    torch.manual_seed(seed); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    order = torch.randperm(len(Xc), generator=torch.Generator().manual_seed(seed))
    t1 = time.perf_counter()
    for step in range(1, steps + 1):
        ix = order[(step - 1) * 8 % len(Xc):][:8]
        if len(ix) < 8:
            ix = order[:8]
        loss, marg = compute_dpo_loss(get_batch_log_probs(model(Xc[ix]), Yc[ix]), get_batch_log_probs(model(Xr[ix]), Yr[ix]),
                                      rc[ix], rr[ix], beta=beta)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    with torch.no_grad():
        dc = (get_batch_log_probs(model(Xc[:64]), Yc[:64]) - rc[:64]).mean().item()
        dr = (get_batch_log_probs(model(Xr[:64]), Yr[:64]) - rr[:64]).mean().item()
    return model, dict(time=time.perf_counter() - t1, dchosen=dc, drej=dr, pairs=len(Xc))


# a wrong chosen: swap the labels of every pair (the "longer but wrong" reply preferred)
m_ok = from_sft("MiniGPT"); ref0 = from_sft("MiniGPT").eval()
items0 = build_pairs(m_ok, task.rl[:300])
m_ok, i_ok = run_dpo(m_ok, ref0, items0, steps=150, lr=1e-5, beta=0.1)
m_bad = from_sft("MiniGPT")
m_bad, i_bad = run_dpo(m_bad, ref0, [(a, b, r, c, g) for a, b, c, r, g in items0], steps=150, lr=1e-5, beta=0.1)
e0, e_ok, e_bad = (task.evaluate(m, task.test3, 100)["acc"] for m in (ref0, m_ok, m_bad))
print(f"  MiniGPT SFT model, {len(items0)} on-policy pairs (chosen = a correct sample, rejected = a wrong one): held-out acc "
      f"{e0:.0%} -> DPO {e_ok:.0%}; with chosen / rejected swapped (the verifier's judgement inverted): {e_bad:.0%} "
      f"(lr 1e-5, beta 0.1, 150 steps, to make the direction visible)")

# ============================================================
header("sec 5-7: GRPO / PPO / CISPO shapes")
B_, G_, Tp, Tr = 8, 4, 128, 384
print(f"  lesson: prompt [{B_}, {Tp}] -> repeated [{B_ * G_}, {Tp}]; response [{B_ * G_}, {Tr}]; input [{B_ * G_}, {Tp + Tr}]; "
      f"logits [{B_ * G_}, {Tp + Tr}, 6400]; response log-prob [{B_ * G_}, {Tr}]; reward / advantage [{B_}, {G_}]; token "
      f"advantage [{B_ * G_}, {Tr}]; PPO values [{B_ * G_}, {Tr}], reward [{B_ * G_}], advantage [{B_ * G_}, {Tr}]")
print(f"  R = [1, 0, 1, 0] -> A = {[round(v, 3) for v in compute_group_advantages(torch.tensor([[1.0, 0, 1, 0]])).tolist()[0]]}")
pr = task.test3[:8]
for name in BACKBONES:
    m = from_sft(name)
    b = rollout(m, [task.prompt_ids(a, c) for a, c in pr], 4, 90, EOS, lambda i, r: task.verify(*pr[i], tok.decode(r)),
                temperature=0.7, generator=torch.Generator().manual_seed(0), sampler=sampler)
    print(f"  {name:12s} one GRPO rollout of 8 prompts x G 4: " + ", ".join(f"{k} {v}" for k, v in b.shapes().items()))

# ============================================================
header("sec 8: rewards")
a0, b0 = 457, 386
good = task.r1_text(a0, b0)
for name, t in (("correct, valid format", good), ("correct answer, format broken", "答案：843"),
                ("valid format, wrong answer", "<think>\nI will solve this carefully.\n</think>\n\n<answer>400</answer>")):
    acc, fm = task.accuracy(a0, b0, t), task.format_ok(t)
    print(f"  {name:32s} accuracy {acc:.0f} format {fm:.0f} | acc + 0.5 x format {acc + 0.5 * fm:.1f} | strict {task.verify(a0, b0, t):.0f}")
print("  (the sandboxed code reward is measured in Phase 03: pass rate with a 2 s timeout in a separate process)")

# ============================================================
header("sec 10: experiments A-E on three backbones")


@torch.no_grad()
def full_eval(m, n=N_EVAL):
    e = task.evaluate(m, task.test3, n)
    m.eval(); gg = torch.Generator().manual_seed(0); p1 = p8 = 0.0
    for a, b in task.test3[:50]:
        c = sum(task.verify(a, b, tok.decode(r)) for r in sampler(m, task.prompt_ids(a, b), 8, 90, EOS, temperature=0.7, generator=gg))
        p1 += c / 8; p8 += c > 0
    m.train()
    return dict(acc=e["acc"], fmt=e["fmt"], step_acc=e["step_acc"], tokens=e["tokens"], pass1=p1 / 50, pass8=p8 / 50)


def rl_run(name, algo, iters=RL_ITERS, seed=0):
    torch.manual_seed(seed); rnd = random.Random(seed)
    pol = from_sft(name); pol.train()
    ref = from_sft(name).eval()
    opt = torch.optim.AdamW(pol.parameters(), lr=RL["lr"], weight_decay=0.0)
    critic = copt = None
    if algo == "ppo":
        critic = ValueModel(from_sft(name)); critic.train()
        copt = torch.optim.AdamW(critic.parameters(), lr=1e-5, weight_decay=0.0)
    gg = torch.Generator().manual_seed(seed)
    M = {k: [] for k in ("reward", "mixed", "kl", "entropy", "clip", "len")}
    T = dict(rollout=0.0, logps=0.0, train=0.0); ntrain = 0
    for it in range(1, iters + 1):
        prs = rnd.sample(task.rl, RL["Bp"])
        b = rollout(pol, [task.prompt_ids(a, c) for a, c in prs], RL["G"], RL["max_new"], EOS,
                    lambda i, r: task.verify(*prs[i], tok.decode(r)), temperature=RL["temp"], generator=gg, ref=ref, sampler=sampler)
        T["rollout"] += b.timing["sample"] + b.timing["reward"]; T["logps"] += b.timing["logps"]
        with torch.no_grad():
            _, ent = action_logps(pol, b.ids, b.start, b.actions, return_entropy=True, temperature=RL["temp"])
        t1 = time.perf_counter()
        if algo == "ppo":
            with torch.no_grad():
                vals = state_values(critic, b.ids, b.start, b.actions.size(1))
            rew, _ = build_token_rewards(b.rewards.reshape(-1), b.old_logps, b.ref_logps, b.action_mask, RL["beta"])
            adv, ret = compute_gae(rew, vals * b.action_mask, b.action_mask, 1.0, 0.95)
            st = update(pol, opt, b, "ppo", masked_whiten(adv, b.action_mask), epochs=2, temperature=RL["temp"], clip_eps=RL["clip"])
            for _ in range(2):
                vl = compute_value_loss(state_values(critic, b.ids, b.start, b.actions.size(1)), ret, b.action_mask)
                copt.zero_grad(set_to_none=True); vl.backward(); copt.step()
        else:
            st = update(pol, opt, b, algo, token_advantages(b), epochs=2, temperature=RL["temp"], clip_eps=RL["clip"], beta=RL["beta"])
        T["train"] += time.perf_counter() - t1; ntrain += 2 * b.ids.numel()
        mk = b.action_mask
        M["reward"].append(b.rewards.mean().item()); M["mixed"].append((b.rewards.std(1) > 0).float().mean().item())
        M["kl"].append(((b.old_logps - b.ref_logps) * mk).sum(1).mean().item()); M["entropy"].append(((ent * mk).sum() / mk.sum()).item())
        M["clip"].append(st["clip"]); M["len"].append(mk.sum(1).mean().item())
        if it % 50 == 0 or it == iters:
            w = lambda k: sum(M[k][-50:]) / len(M[k][-50:])
            print(f"  [{name} + {algo.upper()}] iter {it:4d} reward {w('reward'):.3f} mixed {w('mixed'):.0%} KL/seq {w('kl'):.2f} "
                  f"entropy {w('entropy'):.3f} clip {w('clip'):.2%} | held-out acc {task.evaluate(pol, task.test3, 100)['acc']:.1%} "
                  f"({sum(T.values()):.0f} s)", flush=True)
    return pol, dict(M={k: sum(v) / len(v) for k, v in M.items()}, M_last={k: sum(v[-50:]) / len(v[-50:]) for k, v in M.items()},
                     T=T, train_tok_s=ntrain / T["train"], gen_tok_s=sum(M["len"]) * RL["G"] * RL["Bp"] / T["rollout"])


RES = {}
for name in BACKBONES:
    RES[name] = {}
    RES[name]["A: SFT only"] = (full_eval(from_sft(name)), None)
    t1 = time.perf_counter()
    items = build_pairs(from_sft(name), task.rl[:250])
    t_pairs = time.perf_counter() - t1
    md, idp = run_dpo(from_sft(name), from_sft(name).eval(), items)
    idp["pairs_time"] = t_pairs
    RES[name]["B: SFT + DPO"] = (full_eval(md), idp)
    print(f"  [{name} + DPO] {idp['pairs']} pairs ({t_pairs:.0f} s to sample), {DPO_STEPS} steps x 8, beta 0.5, lr 1e-6: "
          f"d log p chosen {idp['dchosen']:+.2f}, rejected {idp['drej']:+.2f} ({idp['time']:.0f} s)", flush=True)
    for label, algo in (("C: SFT + PPO", "ppo"), ("D: SFT + GRPO", "grpo"), ("E: SFT + CISPO", "cispo")):
        m, info = rl_run(name, algo)
        RES[name][label] = (full_eval(m), info)

print(f"\n{'backbone':12s} {'experiment':16s} {'3-digit':>7s} {'pass@1':>6s} {'pass@8':>6s} {'steps':>6s} {'format':>6s} "
      f"{'reward':>6s} {'mixed':>5s} {'KL/seq':>6s} {'entropy':>7s} {'clip':>6s}")
for name in BACKBONES:
    for label, (e, info) in RES[name].items():
        M = info["M"] if info and "M" in info else None
        print(f"{name:12s} {label:16s} {e['acc']:7.1%} {e['pass1']:6.1%} {e['pass8']:6.1%} {e['step_acc']:6.1%} {e['fmt']:6.1%} "
              + (f"{M['reward']:6.3f} {M['mixed']:5.0%} {M['kl']:6.2f} {M['entropy']:7.3f} {M['clip']:6.2%}" if M else f"{'':>6s} {'':>5s} {'':>6s} {'':>7s} {'':>6s}"))
print(f"(greedy on {N_EVAL} held-out 3-digit problems; pass@k: 8 samples at T 0.7 on 50; RL metrics averaged over the "
      f"{RL_ITERS} iterations: G {RL['G']} x {RL['Bp']} prompts, lr {RL['lr']}, beta {RL['beta']}, clip {RL['clip']})")

# ============================================================
header("sec 9: cost per backbone")
print(f"  lesson: B 8 x G 8 x 2,048 tokens = {64 * 2048:,} rollout tokens; logits [64, 2048, 6400] = {64 * 2048 * 6400:,} "
      f"elements = {64 * 2048 * 6400 * 2 / 2**30:.2f} GiB bf16 vs selected-token log-probs [64, 2048] = {64 * 2048 * 4 / 1024:.0f} KiB fp32")
print(f"{'backbone':12s} {'params':>10s} {'active':>10s} {'train MiB':>9s} {'SFT tok/s':>9s} {'GRPO: rollout':>13s} {'logps':>6s} "
      f"{'train':>6s} {'gen tok/s':>9s} {'TPOT@512':>9s} {'cache B/tok':>11s}")
COST = {}
for name in BACKBONES:
    m = from_sft(name).eval()
    info = RES[name]["D: SFT + GRPO"][1]; T = info["T"]; tot = sum(T.values())
    with torch.no_grad():
        xi = torch.randint(10, 6000, (1, 512))
        _, c1 = m(xi, use_cache=True)
        nt = torch.randint(10, 6000, (1, 1))
        for _ in range(3):
            m(nt, past_key_values=c1, use_cache=True)
        ts = []
        for _ in range(20):
            t0 = time.perf_counter(); m(nt, past_key_values=c1, use_cache=True); ts.append(time.perf_counter() - t0)
        _, c2 = m(torch.randint(10, 6000, (1, 513)), use_cache=True)

    def cache_numel(c):
        layers = c["layers"] if isinstance(c, dict) else c
        return sum(t.numel() for layer in layers for t in layer)
    per_tok = (cache_numel(c2) - cache_numel(c1)) * 2
    COST[name] = dict(T={k: v / tot for k, v in T.items()}, tpot=sorted(ts)[10], cache=per_tok, train_mib=n_params(m) * 16 / 2**20,
                      sft_tok_s=SFT_INFO[name]["tok_s"], gen_tok_s=info["gen_tok_s"])
    print(f"{name:12s} {n_params(m):>10,} {active_params(m):>10,} {COST[name]['train_mib']:9.0f} {COST[name]['sft_tok_s']:9.0f} "
          f"{T['rollout'] / tot:13.0%} {T['logps'] / tot:6.0%} {T['train'] / tot:6.0%} {info['gen_tok_s']:9.0f} "
          f"{sorted(ts)[10] * 1e3:7.2f}ms {per_tok:11,}")
print("(train MiB = weights + grads + AdamW m, v in fp32; cache B/tok = growth of the cache per extra token at bf16 (the "
      "MiniQwen GDN state is fixed and not counted); TPOT at batch 1, fp32, 512 cached tokens)")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump(dict(PRE=PRE, SFT=SFT_INFO, RES={n: {k: [e, i] for k, (e, i) in r.items()} for n, r in RES.items()}, COST=COST), f_)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
labels = list(RES["MiniGPT"])
for j, (name, c) in enumerate(zip(BACKBONES, ("C7", "C3", "C2"))):
    ax[0].bar([i + j * 0.27 - 0.27 for i in range(len(labels))], [RES[name][k][0]["acc"] for k in labels], width=0.27, color=c, label=name)
    ax[1].bar([i + j * 0.27 - 0.27 for i in range(len(labels))], [RES[name][k][0]["pass1"] for k in labels], width=0.27, color=c, label=name)
for a, t in zip(ax[:2], ("greedy 3-digit accuracy", "pass@1 (8 samples, T 0.7)")):
    a.set_xticks(range(len(labels))); a.set_xticklabels([l.split(":")[1].strip() for l in labels], fontsize=7, rotation=12)
    a.set_title(t); a.legend(fontsize=7)
for name, c in zip(BACKBONES, ("C7", "C3", "C2")):
    cv = SFT_INFO[name]["curve"]
    ax[2].plot([s for s, _ in cv], [v for _, v in cv], "o-", color=c, label=name)
ax[2].set_xlabel("reasoning SFT step (x 16)"); ax[2].set_ylabel("held-out accuracy (100)"); ax[2].set_title("reasoning SFT"); ax[2].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
print("\nPART7 EXP07 PASS: three backbones pretrained alike, reasoning SFT, DPO with a wrong chosen, GRPO / PPO / CISPO on all "
      "backbones, reward hacking, cost per backbone")
