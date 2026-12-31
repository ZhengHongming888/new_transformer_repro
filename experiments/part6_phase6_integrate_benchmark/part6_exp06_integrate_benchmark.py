"""Part 6 Phase 6 (lesson Phase 7) / Experiment 06: integrate DPO, PPO, GRPO and CISPO into one system and benchmark it.

Source: docs/english/part6_phase06_integrate_benchmark.md (Chinese: docs/chinese/part6_phase06_integrate_benchmark.md).
Needs: outputs/minigpt_sft.pth (part3_exp02), outputs/part6_exp05_cot_short.pth (part6_exp05).
Uses: minigpt/rl_pipeline.py (one rollout / reward / advantage / update path), minigpt/reasoning.py (the Phase 05 task).

    sec 1   the system's roles: policy, pi_old, pi_ref, reward model, verifier, critic: parameters and training memory
    sec 2   tensor shapes of the model, stage by stage (GQA: q/k/v are [B,T,256] / [B,T,64] / [B,T,64], not [B,T,768])
    sec 3   the unified rollout batch (B 8, G 4): shapes, response-only log-probs vs full logits, the action mask
    sec 4   four algorithms, one pipeline: the integrated GRPO / CISPO steps equal Phase 05's; what each algorithm needs
    sec 5   five training-loop pitfalls, measured: the lesson loop's old_logps with gradient, a moving pi_old,
            pi_ref confused with pi_old, no action mask, stale (asynchronous) rollouts
    sec 6   quality metrics: unbiased Pass@k, the lesson's 3-of-8 example, why sampling settings must be fixed
    sec 7   execution: time split of an RL iteration, where the time goes by operator class, an unfused vs fused loss
    sec 8   the benchmark: A model quality (base, SFT direct / CoT, DPO x 2, GRPO, GRPO + process, CISPO),
            B training efficiency, C inference efficiency (TTFT / TPOT / KV cache vs context, median and P95)
    sec 10  the final knowledge check (6 questions)
"""

import json
import math
import os
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.cispo import compute_cispo_loss  # noqa: E402
from minigpt.config import BASE, CKPT, count_parameters, load_checkpoint  # noqa: E402
from minigpt.dpo import compute_dpo_loss, get_batch_log_probs  # noqa: E402
from minigpt.grpo import compute_group_advantages, kl_k3, sample_group  # noqa: E402
from minigpt.ppo import (ValueModel, action_logps, build_token_rewards, compute_gae, compute_ppo_policy_loss,  # noqa: E402
                         compute_value_loss, masked_whiten, pack, state_values)
from minigpt.reasoning import AdditionTask  # noqa: E402
from minigpt.rl_pipeline import rollout, token_advantages, update  # noqa: E402
from minigpt.sft_runner import train_sft  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
COT_SHORT = "outputs/part6_exp05_cot_short.pth"
assert os.path.exists(CKPT["sft"]) and os.path.exists(COT_SHORT)
SFT_STEPS = int(os.environ.get("SFT_STEPS", 3000))
RL_ITERS = int(os.environ.get("RL_ITERS", 300))
FIG = "docs/figures/part6_exp06_integrate_benchmark.png"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained("data/minimind")
task = AdditionTask(tok)
EOS = task.eos
P = task.prompt_ids


def load(path):
    return load_checkpoint(ModernGPT(**BASE.model_kwargs()), path)


def sync():
    """Benchmarks must wait for the device: torch.xpu / torch.cuda run asynchronously; the CPU is synchronous."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def mib(n_bytes):
    return n_bytes / 2 ** 20


# ============================================================
header("sec 1: the roles of the system")
pol = load(COT_SHORT)
n = count_parameters(pol)["total"]
critic = ValueModel(load(COT_SHORT))
n_c = count_parameters(critic)["total"]
rows = [("policy pi_theta", n, True, "weights + grads + AdamW m, v"),
        ("pi_old (rollout snapshot)", 0, False, "no copy: its log-probs [N, R] are stored at rollout time"),
        ("reference pi_ref", n, False, "frozen weights"),
        ("reward model (BT head)", n + 257, False, "frozen weights (Phase 01 RM)"),
        ("critic V_psi (PPO only)", n_c, True, "weights + grads + AdamW m, v"),
        ("verifier", 0, False, "Python: the last '答案：' equals a + b")]
print(f"{'role':<28s} {'params':>10s} {'trained':>8s} {'fp32 MiB':>9s}  note")
need = {}
for name, p_, tr, note in rows:
    b = p_ * 4 * (4 if tr else 1)
    need[name] = b
    print(f"{name:<28s} {p_:>10,d} {str(tr):>8s} {mib(b):9.1f}  {note}")
algo_roles = {"DPO": ["policy pi_theta", "reference pi_ref"],
              "PPO (RM reward)": ["policy pi_theta", "reference pi_ref", "reward model (BT head)", "critic V_psi (PPO only)"],
              "GRPO / CISPO, verifier": ["policy pi_theta", "reference pi_ref", "verifier"],
              "GRPO / CISPO, verifier, beta 0": ["policy pi_theta", "verifier"]}
for k, v in algo_roles.items():
    print(f"  {k:<32s} model memory {mib(sum(need[r] for r in v)):6.1f} MiB  ({' + '.join(v)})")

# ============================================================
header("sec 2: tensor shapes, stage by stage")
shapes = {}
hooks = []
blk = pol.blocks[0]
for nm, mod in (("embedding", pol.token_embedding), ("q_proj", blk.attention.q_proj), ("k_proj", blk.attention.k_proj),
                ("v_proj", blk.attention.v_proj), ("attention output", blk.attention.out_proj), ("FFN hidden (gate)", blk.mlp.gate_proj),
                ("block output", blk), ("final norm", pol.final_norm), ("LM head", pol.lm_head)):
    hooks.append(mod.register_forward_hook(lambda m_, i_, o_, nm=nm: shapes.setdefault(nm, list((o_[0] if isinstance(o_, tuple) else o_).shape)) and None))
with torch.no_grad():
    pol(torch.randint(0, 6400, (2, 16)))
for h_ in hooks:
    h_.remove()
for k, v in shapes.items():
    print(f"  {k:<18s} {v}")
print(f"  (B 2, T 16; GQA with {BASE.n_heads} query heads and {BASE.n_kv_heads} KV heads of {BASE.head_dim}: "
      f"q {BASE.d_model} + k {BASE.n_kv_heads * BASE.head_dim} + v {BASE.n_kv_heads * BASE.head_dim} = "
      f"{BASE.d_model + 2 * BASE.n_kv_heads * BASE.head_dim} per token, the lesson's MHA has 3 x 256 = 768)")

# ============================================================
header("sec 3: the unified rollout batch (B 8 prompts x G 4)")
ref = load(COT_SHORT).eval()
for p_ in ref.parameters():
    p_.requires_grad_(False)
B, G = 8, 4
pairs3 = task.test3[:B]
gen = torch.Generator().manual_seed(0)
rew_fn = lambda prs: (lambda i, r: task.verify(*prs[i], tok.decode(r)))
batch = rollout(pol, [P(a, b) for a, b in pairs3], G, 80, EOS, rew_fn(pairs3), temperature=0.7, generator=gen, ref=ref)
for k, v in batch.shapes().items():
    print(f"  {k:<12s} {v}")
N, L = batch.ids.shape
R_ = batch.actions.size(1)
print(f"  N = B x G = {N}; L = prompt + longest response = {L}; R = longest response = {R_}; version {batch.version}")
print(f"  rewards {batch.rewards.tolist()}")
with torch.no_grad():
    full = F.log_softmax(pol(batch.ids).float() / 0.7, -1)                       # [N, L, V]
    idx = (batch.start[:, None] - 1 + torch.arange(R_)[None]).clamp(max=L - 1)
    sliced = full.gather(1, idx[..., None].expand(-1, -1, full.size(-1))).gather(-1, batch.actions[..., None]).squeeze(-1)
print(f"  response-only log-probs from the full [{N}, {L}, 6400] log-softmax == action_logps [{N}, {R_}]: "
      f"max |diff| {(sliced - batch.old_logps).abs().max().item():.1e}")
print(f"  memory: full log-probs {mib(full.numel() * 4):.1f} MiB vs response log-probs {mib(batch.old_logps.numel() * 4):.3f} MiB "
      f"({full.numel() // batch.old_logps.numel()}x); the forward still needs the prompt tokens as context")
assert (sliced - batch.old_logps).abs().max() < 1e-4
lens = batch.action_mask.sum(1)
r0 = int(lens.argmin())
print(f"  shortest response: {int(lens[r0])} tokens, mask {batch.action_mask[r0].int().tolist()[:int(lens[r0]) + 3]}..., "
      f"last valid token is EOS: {batch.actions[r0, int(lens[r0]) - 1].item() == EOS}")
print(f"  padding share of the [{N}, {R_}] response grid: {1 - batch.action_mask.mean().item():.1%}")

# ============================================================
header("sec 4: four algorithms, one pipeline")
A_tok = token_advantages(batch)
torch.manual_seed(0)
pa, pb = load(COT_SHORT), load(COT_SHORT)
oa = torch.optim.AdamW(pa.parameters(), lr=1e-5, weight_decay=0.0)
ob = torch.optim.AdamW(pb.parameters(), lr=1e-5, weight_decay=0.0)
for algo in ("grpo", "cispo"):
    st = update(pa, oa, batch, algo, A_tok, epochs=2, temperature=0.7)
    for _ in range(2):                                                         # Phase 05's inline code
        new = action_logps(pb, batch.ids, batch.start, batch.actions, temperature=0.7)
        if algo == "grpo":
            ratio = torch.exp(new - batch.old_logps)
            loss = -(torch.minimum(ratio * A_tok, ratio.clamp(0.8, 1.2) * A_tok) * batch.action_mask).sum() / batch.action_mask.sum()
        else:
            loss = compute_cispo_loss(new, batch.old_logps, A_tok, batch.action_mask)
        ob.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pb.parameters(), 1.0); ob.step()
    d = max((x - y).abs().max().item() for x, y in zip(pa.parameters(), pb.parameters()))
    print(f"  {algo}: pipeline update == Phase 05 inline update, max |weight diff| after 2 epochs {d:.1e}; "
          f"clip {st['clip']:.1%} max ratio {st['max_ratio']:.3f} grad norm {st['grad_norm']:.2f}")
    assert d == 0.0
print("  what one iteration needs (measured on this batch):")
print(f"  {'algorithm':<10s} {'rollout':>8s} {'pairs':>6s} {'reward':>12s} {'critic':>7s} {'group':>6s} {'ratio':>6s} {'clip':>16s} "
      f"{'forwards / iter':>16s}")
print(f"  {'DPO':<10s} {'no':>8s} {'yes':>6s} {'no (implicit)':>12s} {'no':>7s} {'no':>6s} {'no':>6s} {'no':>16s} {'4 (pi, ref x c/r)':>16s}")
print(f"  {'PPO':<10s} {'yes':>8s} {'no':>6s} {'RM or verif.':>12s} {'yes':>7s} {'no':>6s} {'yes':>6s} {'ratio':>16s} {'1+3+2e (+RM)':>16s}")
print(f"  {'GRPO':<10s} {'yes':>8s} {'no':>6s} {'RM or verif.':>12s} {'no':>7s} {'yes':>6s} {'yes':>6s} {'ratio (min)':>16s} {'1+2+e':>16s}")
print(f"  {'CISPO':<10s} {'yes':>8s} {'no':>6s} {'RM or verif.':>12s} {'no':>7s} {'yes':>6s} {'yes':>6s} {'weight, detached':>16s} {'1+2+e':>16s}")
print("  (forwards: 1 = sampling, then log pi_old, log pi_ref (+ V for PPO), and e epochs of forward + backward)")

# ============================================================
header("sec 5: training-loop pitfalls")
# 5.1 the lesson's loop computes old_logps with the gradient on, then new_logps from the same weights
pl_ = load(COT_SHORT); pl_.train()
old_g = action_logps(pl_, batch.ids, batch.start, batch.actions, temperature=0.7)              # no torch.no_grad()
new_g = action_logps(pl_, batch.ids, batch.start, batch.actions, temperature=0.7)
res51 = {}
for algo in ("grpo", "cispo"):
    pl_.zero_grad(set_to_none=True)
    if algo == "grpo":
        l_ = compute_ppo_policy_loss(new_g, old_g, A_tok, batch.action_mask)
    else:
        l_ = compute_cispo_loss(new_g, old_g, A_tok, batch.action_mask)
    l_.backward(retain_graph=True)
    gn_bug = math.sqrt(sum((p_.grad.norm() ** 2).item() for p_ in pl_.parameters() if p_.grad is not None))
    pl_.zero_grad(set_to_none=True)
    if algo == "grpo":
        l_ = compute_ppo_policy_loss(new_g, old_g.detach(), A_tok, batch.action_mask)
    else:
        l_ = compute_cispo_loss(new_g, old_g.detach(), A_tok, batch.action_mask)
    l_.backward(retain_graph=True)
    gn_ok = math.sqrt(sum((p_.grad.norm() ** 2).item() for p_ in pl_.parameters() if p_.grad is not None))
    res51[algo] = (gn_bug, gn_ok)
    print(f"  5.1 {algo}: old_logps with gradient -> grad norm {gn_bug:.2e}; old_logps detached -> {gn_ok:.3f}")
assert res51["grpo"][0] < 1e-6 < res51["grpo"][1]
print("      d/dtheta exp(new - old) = rho (d new - d old) = 0 when both come from the same weights: GRPO / PPO learn "
      "nothing; CISPO detaches its weight, so only the log pi term carries the gradient")


def rl_run(name, algo="grpo", mode="outcome", iters=RL_ITERS, G=8, Bp=4, lr=1e-5, temp=0.7, epochs=2, beta=0.0,
           ref_mode="true", old_mode="rollout", seed=0, log=True, eval_every=50):
    """Phase 05's RL loop on the integrated pipeline. ref_mode 'old': the KL term uses pi_old instead of pi_ref;
    old_mode 'per_epoch': the ratio's denominator is recomputed from the current weights before every epoch."""
    torch.manual_seed(seed); random.seed(seed)
    pol_ = load(COT_SHORT); pol_.train()
    ref_ = load(COT_SHORT).eval()
    opt_ = torch.optim.AdamW(pol_.parameters(), lr=lr, weight_decay=0.0)
    gg = torch.Generator().manual_seed(seed)
    h = dict(it=[0], **{k: [v] for k, v in task.evaluate(pol_, task.test3, 100).items()}, reward=[], clip=[], kl=[])
    T = dict(sample=0.0, reward=0.0, logps=0.0, train=0.0)
    gen_tokens = 0
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        pr_ = random.sample(task.rl, Bp)
        b_ = rollout(pol_, [P(a, b) for a, b in pr_], G, 80, EOS, rew_fn(pr_), temperature=temp, generator=gg,
                     ref=ref_ if beta > 0 or ref_mode == "true" else None, version=it)
        for k in ("sample", "reward", "logps"):
            T[k] += b_.timing[k]
        gen_tokens += int(b_.action_mask.sum())
        if ref_mode == "old":
            b_.ref_logps = b_.old_logps
        if mode == "outcome":
            adv = token_advantages(b_)
        else:                                                              # Phase 05's step-level process advantage
            Kmax = 5
            ab = [p for p in pr_ for _ in range(G)]
            texts = [tok.decode(r_) for r_ in b_.responses]
            sr = torch.zeros(len(texts), Kmax); sm = torch.zeros(len(texts), Kmax)
            for i, ((a, b), t) in enumerate(zip(ab, texts)):
                sc = task.check_steps(a, b, t)[:Kmax]
                sr[i, :len(sc)] = torch.tensor(sc); sm[i, :len(sc)] = 1
            srg, smg = sr.view(Bp, G, Kmax), sm.view(Bp, G, Kmax)
            mu = (srg * smg).sum(1, keepdim=True) / smg.sum(1, keepdim=True).clamp_min(1)
            sd = ((((srg - mu) * smg) ** 2).sum(1, keepdim=True) / smg.sum(1, keepdim=True).clamp_min(1)).sqrt()
            A_step = ((srg - mu) / (sd + 1e-4) * smg).view(len(texts), Kmax)
            A_t = torch.zeros_like(b_.action_mask)
            for i, r_ in enumerate(b_.responses):
                ks = task.token_step_index(r_)
                A_t[i, :len(r_)] = torch.tensor([A_step[i, min(k, Kmax - 1)].item() for k in ks])
            adv = (A_t + b_.advantages[:, None]) * b_.action_mask
        if old_mode == "per_epoch":
            st = dict(clip=0.0, max_ratio=0.0, train_time=0.0)
            for _ in range(epochs):
                with torch.no_grad():
                    b_.old_logps = action_logps(pol_, b_.ids, b_.start, b_.actions, temperature=temp)
                s1 = update(pol_, opt_, b_, algo, adv, epochs=1, temperature=temp, beta=beta)
                st["clip"] += s1["clip"] / epochs; st["max_ratio"] = max(st["max_ratio"], s1["max_ratio"])
                st["train_time"] += s1["train_time"]
        else:
            st = update(pol_, opt_, b_, algo, adv, epochs=epochs, temperature=temp, beta=beta)
        T["train"] += st["train_time"]
        h["reward"].append(b_.rewards.mean().item()); h["clip"].append(st["clip"])
        if b_.ref_logps is not None and ref_mode == "true":
            h["kl"].append(((b_.old_logps - b_.ref_logps) * b_.action_mask).sum(1).mean().item())
        if it % eval_every == 0 or it == iters:
            e = task.evaluate(pol_, task.test3, 100); h["it"].append(it)
            for k, v in e.items():
                h[k].append(v)
            if log:
                w = lambda k: sum(h[k][-eval_every:]) / max(1, len(h[k][-eval_every:]))
                print(f"  [{name}] iter {it:4d} rollout accuracy {w('reward'):.1%} clip {w('clip'):.2%} "
                      f"KL/seq {w('kl') if h['kl'] else 0:.2f} | held-out acc {e['acc']:.1%} step acc {e['step_acc']:.1%} "
                      f"tokens {e['tokens']:.0f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    h["time"] = time.perf_counter() - t0; h["T"] = T; h["gen_tokens"] = gen_tokens; h["iters"] = iters
    h["samples"] = iters * Bp * G
    return pol_, h


# 5.2 a moving pi_old: recompute the denominator before every epoch (8 epochs per rollout)
it52 = min(40, RL_ITERS)
_, h_ok = rl_run("8 epochs, pi_old = rollout", epochs=8, iters=it52, log=False, eval_every=it52)
_, h_bad = rl_run("8 epochs, pi_old recomputed", epochs=8, iters=it52, log=False, eval_every=it52, old_mode="per_epoch")
c_ok, c_bad = sum(h_ok["clip"]) / it52, sum(h_bad["clip"]) / it52
print(f"  5.2 8 epochs per rollout, {it52} iterations: clipped tokens {c_ok:.2%} with pi_old fixed at rollout time, "
      f"{c_bad:.2%} when pi_old is recomputed every epoch (the ratio restarts at 1, clipping never acts); "
      f"held-out acc {h_ok['acc'][-1]:.0%} vs {h_bad['acc'][-1]:.0%}")
assert c_bad < 1e-9 < c_ok

# 5.3 pi_ref confused with pi_old: the KL penalty measures the distance to the last snapshot, not to the start
it53 = min(100, RL_ITERS)
p_ref, h_ref = rl_run("beta 0.1, KL to pi_ref", beta=0.1, iters=it53, log=False, eval_every=it53)
p_old, h_old = rl_run("beta 0.1, KL to pi_old", beta=0.1, iters=it53, log=False, eval_every=it53, ref_mode="old")
p_b0, h_b0 = rl_run("beta 0", beta=0.0, iters=it53, log=False, eval_every=it53)


@torch.no_grad()
def kl_to_start(model, pairs):
    """KL(pi_theta || pi_start) per sequence, estimated on 4 samples per problem: sum over tokens of log pi - log pi_ref."""
    model.eval(); gg = torch.Generator().manual_seed(123)
    tot = 0.0
    for a, b in pairs:
        rs = sample_group(model, P(a, b), 4, 80, EOS, temperature=0.7, generator=gg)
        ids, st_, m_, act = pack([P(a, b)] * 4, rs)
        lp, lr_ = action_logps(model, ids, st_, act, temperature=0.7), action_logps(ref, ids, st_, act, temperature=0.7)
        tot += ((lp - lr_) * m_).sum(1).mean().item()
    model.train()
    return tot / len(pairs)


kl53 = {k: kl_to_start(m_, task.test3[:20]) for k, m_ in (("beta 0.1, KL to pi_ref", p_ref), ("beta 0.1, KL to pi_old", p_old),
                                                            ("beta 0", p_b0))}
print(f"  5.3 after {it53} iterations, KL(pi_theta || pi_start) per sequence: " +
      ", ".join(f"{k} {v:.2f}" for k, v in kl53.items()) +
      f"; held-out acc {h_ref['acc'][-1]:.0%} / {h_old['acc'][-1]:.0%} / {h_b0['acc'][-1]:.0%}")
print("      KL to pi_old is ~0 in the first epoch of every iteration: it regularises nothing, the run behaves like beta 0")

# 5.4 no action mask: padding tokens join the loss
lp_ = load(COT_SHORT); lp_.train()
new_ = action_logps(lp_, batch.ids, batch.start, batch.actions, temperature=0.7)
grads = []
for masked in (True, False):
    lp_.zero_grad(set_to_none=True)
    mk = batch.action_mask if masked else torch.ones_like(batch.action_mask)
    Aa = batch.advantages[:, None].expand(-1, R_) * mk
    l_ = compute_ppo_policy_loss(new_, batch.old_logps, Aa, mk)
    l_.backward(retain_graph=True)
    grads.append(torch.cat([p_.grad.flatten() for p_ in lp_.parameters() if p_.grad is not None]))
cos = F.cosine_similarity(grads[0], grads[1], 0).item()
print(f"  5.4 {1 - batch.action_mask.mean().item():.1%} of the response grid is padding; the gradient without the mask has "
      f"cosine {cos:.3f} to the correct one and norm ratio {grads[1].norm().item() / grads[0].norm().item():.2f}: "
      "short responses are pushed towards (or away from) PAD tokens they never generated")

# 5.5 stale rollouts: samples generated k updates ago, ratio against the right pi_old snapshot
torch.manual_seed(0); random.seed(0)
ps_ = load(COT_SHORT); ps_.train()
os_ = torch.optim.AdamW(ps_.parameters(), lr=1e-5, weight_decay=0.0)
gg5 = torch.Generator().manual_seed(5)
snaps = []
NST = min(32, RL_ITERS)
for it in range(NST):
    snaps.append({k: v.clone() for k, v in ps_.state_dict().items()})
    pr_ = random.sample(task.rl, 4)
    b_ = rollout(ps_, [P(a, b) for a, b in pr_], 8, 80, EOS, rew_fn(pr_), temperature=0.7, generator=gg5)
    update(ps_, os_, b_, "grpo", token_advantages(b_), epochs=2, temperature=0.7)
stale = {}
probe = task.test3[100:108]
for k in [k for k in (0, 1, 4, 16, 32) if k <= NST]:
    sn = load(COT_SHORT); sn.load_state_dict(snaps[-k] if k > 0 else ps_.state_dict()); sn.train()
    bk = rollout(sn, [P(a, b) for a, b in probe], 8, 80, EOS, rew_fn(probe), temperature=0.7,
                 generator=torch.Generator().manual_seed(9), version=NST - k)
    with torch.no_grad():
        cur = action_logps(ps_, bk.ids, bk.start, bk.actions, temperature=0.7)
    rr = torch.exp(cur - bk.old_logps)[bk.action_mask.bool()]
    stale[k] = (((rr - 1).abs() > 0.2).float().mean().item(), (rr.log().abs()).mean().item(), rr.max().item())
print("  5.5 rollouts generated k policy versions ago (32 GRPO updates, lr 1e-5); ratio = current / generating snapshot:")
for k, (cf, mlr, mx) in stale.items():
    print(f"      staleness {k:2d}: clipped tokens {cf:6.2%}  mean |log rho| {mlr:.4f}  max rho {mx:.2f}")

# ============================================================
header("sec 6: quality metrics: Pass@k")


def pass_at_k(n, c, k):
    """Unbiased estimator (Chen et al. 2021): 1 - C(n - c, k) / C(n, k)."""
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


print(f"  the lesson's example, 8 samples with 3 correct: pass@8 = {pass_at_k(8, 3, 8):.3f}, expected pass@1 = "
      f"{pass_at_k(8, 3, 1):.3f} (= 3/8), pass@4 = {pass_at_k(8, 3, 4):.3f}")


@torch.no_grad()
def sampled_eval(model, pairs, n_s=8, temp=0.7, seed=0):
    model.eval(); gg = torch.Generator().manual_seed(seed)
    p1 = p8 = 0.0
    for a, b in pairs:
        c = sum(task.verify(a, b, tok.decode(r)) for r in sample_group(model, P(a, b), n_s, 80, EOS, temperature=temp, generator=gg))
        p1 += pass_at_k(n_s, int(c), 1); p8 += pass_at_k(n_s, int(c), n_s)
    model.train()
    return p1 / len(pairs), p8 / len(pairs)


short = load(COT_SHORT)
temps = {}
for T_ in (0.3, 0.7, 1.0):
    temps[T_] = sampled_eval(short, task.test3[:100], temp=T_)
    print(f"  RL-start model, 100 problems x 8 samples at T {T_}: pass@1 {temps[T_][0]:.1%}  pass@8 {temps[T_][1]:.1%}")
print(f"  greedy accuracy of the same model: {task.evaluate(short, task.test3)['acc']:.1%} (300 problems)")

# ============================================================
header("sec 7: execution: where the time goes")
from torch.profiler import ProfilerActivity, profile  # noqa: E402

CLASS = {"GEMM": ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm"),
         "attention": ("aten::_scaled_dot_product_flash_attention_for_cpu", "aten::_scaled_dot_product_flash_attention_for_cpu_backward"),
         "softmax / log-softmax": ("aten::_log_softmax", "aten::_softmax", "aten::_log_softmax_backward_data", "aten::_softmax_backward_data"),
         "copy / cat / index": ("aten::copy_", "aten::cat", "aten::index", "aten::gather", "aten::index_select", "aten::embedding",
                                "aten::embedding_dense_backward", "aten::gather_backward", "aten::scatter_add_", "aten::contiguous",
                                "aten::clone", "aten::expand", "aten::index_add_", "aten::_unsafe_view")}


def op_classes(name, fn):
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    tot = {}
    top = sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)[:6]
    s_all = sum(e.self_cpu_time_total for e in prof.key_averages())
    print(f"  {name}, top ops by self CPU time: " + ", ".join(f"{e.key.replace('aten::', '')} {e.self_cpu_time_total / s_all:.0%}" for e in top))
    for e in prof.key_averages():
        cls = next((c for c, names in CLASS.items() if e.key in names), "elementwise / other")
        tot[cls] = tot.get(cls, 0.0) + e.self_cpu_time_total
    s = sum(tot.values())
    return {k: v / s for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}, s / 1e6


pp = load(COT_SHORT); pp.train()
oo = torch.optim.AdamW(pp.parameters(), lr=1e-5, weight_decay=0.0)
gpf = torch.Generator().manual_seed(3)
pr_ = task.rl[:4]
prof_r, t_r = op_classes("rollout", lambda: [sample_group(pp.eval(), P(a, b), 8, 80, EOS, temperature=0.7, generator=gpf) for a, b in pr_])
bb = rollout(pp, [P(a, b) for a, b in pr_], 8, 80, EOS, rew_fn(pr_), temperature=0.7, generator=gpf)
prof_t, t_t = op_classes("update", lambda: update(pp, oo, bb, "grpo", token_advantages(bb), epochs=2, temperature=0.7))
print(f"  rollout (4 prompts x G 8, decode with KV cache, {t_r:.2f} s self CPU):  " +
      ", ".join(f"{k} {v:.0%}" for k, v in prof_r.items()))
print(f"  policy update (2 epochs forward + backward + AdamW, {t_t:.2f} s): " +
      ", ".join(f"{k} {v:.0%}" for k, v in prof_t.items()))


def loss_unfused(nl, ol, a, m, eps=0.2):
    r = torch.exp(nl - ol)                       # kernel 1, 2
    c = torch.clamp(r, 1 - eps, 1 + eps)         # kernel 3
    l1, l2 = r * a, c * a                        # kernel 4, 5
    l_ = -torch.minimum(l1, l2) * m              # kernel 6, 7, 8
    return l_.sum() / m.sum()                    # reduction


def loss_fewer(nl, ol, a, m, eps=0.2):
    """The same math with in-place ops: 2 full-size intermediates instead of 7 (what a fused kernel saves on traffic)."""
    r = (nl - ol).exp_()
    c = r.clamp(1 - eps, 1 + eps).mul_(a)
    torch.minimum(r.mul_(a), c, out=r)
    return -r.mul_(m).sum() / m.sum()


def loss_tiled(nl, ol, a, m, eps=0.2, rows=64):
    """Tile by tile: the intermediates of a [rows, T] tile stay in cache (the role of GRF / SLM tiles on a GPU)."""
    s = torch.zeros(())
    for i in range(0, nl.size(0), rows):
        s += -loss_fewer(nl[i:i + rows], ol[i:i + rows], a[i:i + rows], m[i:i + rows], eps) * m[i:i + rows].sum()
    return -s / m.sum()


def bench(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    sync(); ts = []
    for _ in range(reps):
        t1 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t1)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


fus = {}
for shape in ((64, 4096), (512, 4096)):
    g_ = torch.Generator().manual_seed(0)
    x_ = [torch.randn(*shape, generator=g_) * 0.1 for _ in range(3)] + [(torch.rand(*shape, generator=g_) > 0.2).float()]
    v0 = loss_unfused(*x_).item()
    assert abs(v0 - loss_fewer(*x_).item()) < 1e-4 and abs(v0 - loss_tiled(*x_).item()) < 1e-4
    mu, _ = bench(lambda: loss_unfused(*x_)); mf, _ = bench(lambda: loss_fewer(*x_)); mt, _ = bench(lambda: loss_tiled(*x_))
    fus[shape] = (mu, mf, mt)
    print(f"  loss on {list(shape)} ({mib(x_[0].numel() * 4):.0f} MiB per tensor): unfused, 7 intermediates {mu * 1e3:.2f} ms; "
          f"in-place, 2 intermediates {mf * 1e3:.2f} ms; tiled 64 rows {mt * 1e3:.2f} ms; same value")
torch.set_num_threads(16)

# ============================================================
header("sec 8 A: model quality")
models = {"base: Part 3 SFT (no task data)": load(CKPT["sft"])}
for fmt in ("direct", "cot"):
    X, Y = task.encode(task.train, fmt)
    m_, _ = train_sft(f"SFT {fmt}", load(CKPT["sft"]), X, Y, 3e-4, SFT_STEPS, log_every=SFT_STEPS, bs=16)
    models[f"SFT {fmt}, {SFT_STEPS} steps"] = m_
models["SFT CoT, 160 steps (RL start)"] = load(COT_SHORT)

# DPO on the RL-start model: chosen = a correct sample (else the reference CoT), rejected = a wrong sample
t_dpo0 = time.perf_counter()
gd = torch.Generator().manual_seed(11)
pairs_dpo = []
start_m = load(COT_SHORT).eval()
N_DPO = 600 if RL_ITERS >= 100 else 40
for a, b in task.rl[:N_DPO]:
    rs = sample_group(start_m, P(a, b), 8, 80, EOS, temperature=0.7, generator=gd)
    good = [r for r in rs if task.verify(a, b, tok.decode(r))]
    bad = [r for r in rs if not task.verify(a, b, tok.decode(r))]
    if bad:
        ch = good[0] if good else tok(task.cot_text(a, b), add_special_tokens=False).input_ids + [EOS]
        pairs_dpo.append((P(a, b), ch, bad[0], bool(good)))
t_pairs = time.perf_counter() - t_dpo0
print(f"  DPO pairs from {N_DPO} problems x 8 samples (T 0.7): {len(pairs_dpo)} pairs, {sum(p[3] for p in pairs_dpo)} with an "
      f"on-policy correct reply, the rest with the reference CoT as chosen ({t_pairs:.0f} s)")


def dpo_tensors(rows):
    seqs, labs = [], []
    for p_, r_ in rows:
        seqs.append(p_ + r_); labs.append([-100] * len(p_) + r_)
    Lm = max(map(len, seqs))
    return (torch.tensor([s + [0] * (Lm - len(s)) for s in seqs]), torch.tensor([l + [-100] * (Lm - len(l)) for l in labs]))


CI, CL = dpo_tensors([(p_, c) for p_, c, _, _ in pairs_dpo])
RI, RL = dpo_tensors([(p_, r) for p_, _, r, _ in pairs_dpo])
with torch.no_grad():
    ref_c = torch.cat([get_batch_log_probs(ref(CI[i:i + 32]), CL[i:i + 32]) for i in range(0, len(CI), 32)])
    ref_r = torch.cat([get_batch_log_probs(ref(RI[i:i + 32]), RL[i:i + 32]) for i in range(0, len(RI), 32)])
DPO_STEPS = RL_ITERS
t_dpo_train = {}


def run_dpo(name, lr, beta):
    torch.manual_seed(0)
    pd = load(COT_SHORT); pd.train()
    od = torch.optim.AdamW(pd.parameters(), lr=lr, weight_decay=0.0)
    order = torch.randperm(len(CI), generator=torch.Generator().manual_seed(0))
    t1 = time.perf_counter()
    for step in range(1, DPO_STEPS + 1):
        ix = order[((step - 1) * 8) % len(CI):][:8]
        if len(ix) < 8:
            ix = order[:8]
        lc = get_batch_log_probs(pd(CI[ix]), CL[ix]); lr_ = get_batch_log_probs(pd(RI[ix]), RL[ix])
        loss, marg = compute_dpo_loss(lc, lr_, ref_c[ix], ref_r[ix], beta=beta)
        od.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pd.parameters(), 1.0); od.step()
        if step % 100 == 0 or step == DPO_STEPS:
            with torch.no_grad():
                vc = torch.cat([get_batch_log_probs(pd(CI[i:i + 32]), CL[i:i + 32]) for i in range(0, 128, 32)])
                vr = torch.cat([get_batch_log_probs(pd(RI[i:i + 32]), RL[i:i + 32]) for i in range(0, 128, 32)])
            print(f"  [{name}] step {step:4d} loss {loss.item():.4f} | first 128 pairs: d log p chosen "
                  f"{(vc - ref_c[:128]).mean().item():+.2f} rejected {(vr - ref_r[:128]).mean().item():+.2f} | held-out acc "
                  f"{task.evaluate(pd, task.test3, 100)['acc']:.1%} ({time.perf_counter() - t1:.0f} s)", flush=True)
    t_dpo_train[name] = time.perf_counter() - t1
    return pd


print(f"  reference log p per reply: chosen {ref_c.mean().item():.2f}, rejected {ref_r.mean().item():.2f}")
models["+ DPO, beta 0.1, lr 1e-5"] = run_dpo("DPO beta 0.1, lr 1e-5", 1e-5, 0.1)
models["+ DPO, beta 0.5, lr 1e-6"] = run_dpo("DPO beta 0.5, lr 1e-6", 1e-6, 0.5)

RUNS = {"+ GRPO, outcome reward": rl_run("GRPO outcome"),
        "+ GRPO, outcome + process": rl_run("GRPO outcome+process", mode="process"),
        "+ CISPO, outcome reward": rl_run("CISPO outcome", algo="cispo")}
for k, (m_, _) in RUNS.items():
    models[k] = m_


@torch.no_grad()
def latency_per_reply(model, pairs):
    model.eval(); t1 = time.perf_counter(); n_ = sum(len(task.greedy(model, P(a, b))) for a, b in pairs)
    return (time.perf_counter() - t1) / len(pairs), n_ / len(pairs)


QA = {}
print(f"\n{'model':<44s} {'greedy':>7s} {'4-digit':>7s} {'pass@1':>7s} {'pass@8':>7s} {'tokens':>7s} {'tok/correct':>11s} {'ms/correct':>10s}")
for k, m_ in models.items():
    e3, e4 = task.evaluate(m_, task.test3), task.evaluate(m_, task.test4)
    p1, p8 = sampled_eval(m_, task.test3[:100])
    lat, _ = latency_per_reply(m_, task.test3[:50])
    tpc = e3["tokens"] / e3["acc"] if e3["acc"] > 0 else float("inf")
    mpc = lat * 1e3 / e3["acc"] if e3["acc"] > 0 else float("inf")
    QA[k] = dict(acc=e3["acc"], acc4=e4["acc"], p1=p1, p8=p8, tokens=e3["tokens"], tpc=tpc, ms=lat * 1e3, mpc=mpc,
                 step_acc=e3["step_acc"])
    print(f"{k:<44s} {e3['acc']:7.1%} {e4['acc']:7.1%} {p1:7.1%} {p8:7.1%} {e3['tokens']:7.1f} {tpc:11.1f} {mpc:10.1f}")
print("(greedy: 300 held-out 3-digit problems, 4-digit: 200; pass@1 / pass@8: 8 samples at T 0.7 on 100 problems, unbiased "
      "estimator; tokens: mean greedy reply length incl. the template's empty think block; ms: greedy batch 1 on 50 problems)")
r_ = {k: QA[k]["acc"] for k in QA}
if RL_ITERS == 300 and SFT_STEPS == 3000:
    # the integrated pipeline reproduces Phase 05 exactly
    assert abs(QA["+ GRPO, outcome reward"]["acc"] - 0.373) < 2e-3, QA["+ GRPO, outcome reward"]["acc"]
    assert abs(QA["+ GRPO, outcome + process"]["acc"] - 0.530) < 2e-3
    assert abs(QA["+ CISPO, outcome reward"]["acc"] - 0.230) < 2e-3
    assert abs(QA[f"SFT direct, {SFT_STEPS} steps"]["acc"] - 0.803) < 2e-3 and QA[f"SFT cot, {SFT_STEPS} steps"]["acc"] > 0.99

# ============================================================
header("sec 8 B: training efficiency")
print(f"{'method':<28s} {'iters':>5s} {'samples':>8s} {'gen tok/s':>9s} {'sample':>7s} {'reward':>7s} {'logps':>7s} {'train':>7s} "
      f"{'total min':>9s} {'acc gain':>8s} {'pts / min':>9s}")
start_acc = QA["SFT CoT, 160 steps (RL start)"]["acc"]
EFF = {}
for k, (_, h) in RUNS.items():
    T = h["T"]; tot = sum(T.values())
    gain = (QA[k]["acc"] - start_acc) * 100
    EFF[k] = dict(T={kk: v / tot for kk, v in T.items()}, tot=tot, gain=gain)
    print(f"{k[2:]:<28s} {h['iters']:5d} {h['samples']:8d} {h['gen_tokens'] / T['sample']:9.0f} "
          + " ".join(f"{T[x] / tot:7.0%}" for x in ("sample", "reward", "logps", "train"))
          + f" {tot / 60:9.1f} {gain:+8.1f} {gain / (tot / 60):+9.1f}")
for dk in ("+ DPO, beta 0.5, lr 1e-6", "+ DPO, beta 0.1, lr 1e-5"):
    tt = t_dpo_train[dk.replace("+ ", "").replace(", beta", " beta")]
    tot_d = t_pairs + tt
    gain_d = (QA[dk]["acc"] - start_acc) * 100
    EFF[dk] = dict(T=dict(sample=t_pairs / tot_d, reward=0.0, logps=0.0, train=tt / tot_d), tot=tot_d, gain=gain_d)
    print(f"{dk[2:]:<28s} {DPO_STEPS:5d} {DPO_STEPS * 8:8d} {'':>9s} {t_pairs / tot_d:7.0%} {'0%':>7s} {'-':>7s} "
          f"{tt / tot_d:7.0%} {tot_d / 60:9.1f} {gain_d:+8.1f} {gain_d / (tot_d / 60):+9.1f}")
# PPO with a critic, 20 iterations, for its time split (same task, verifier reward on the last token, beta 0.05)
torch.manual_seed(0); random.seed(0)
ppol = load(COT_SHORT); ppol.train(); crit = ValueModel(load(COT_SHORT)); crit.train()
po = torch.optim.AdamW(ppol.parameters(), lr=1e-5, weight_decay=0.0); co = torch.optim.AdamW(crit.parameters(), lr=1e-5, weight_decay=0.0)
gp = torch.Generator().manual_seed(0)
TP = dict(sample=0.0, reward=0.0, logps=0.0, train=0.0)
N_PPO = min(20, RL_ITERS)
for it in range(N_PPO):
    pr_ = random.sample(task.rl, 4)
    b_ = rollout(ppol, [P(a, b) for a, b in pr_], 8, 80, EOS, rew_fn(pr_), temperature=0.7, generator=gp, ref=ref)
    for k in ("sample", "reward", "logps"):
        TP[k] += b_.timing[k]
    t1 = time.perf_counter()
    with torch.no_grad():
        vals = state_values(crit, b_.ids, b_.start, b_.actions.size(1))
    rew, _ = build_token_rewards(b_.rewards.reshape(-1), b_.old_logps, b_.ref_logps, b_.action_mask, 0.05)
    adv, ret = compute_gae(rew, vals * b_.action_mask, b_.action_mask, 1.0, 0.95)
    TP["logps"] += time.perf_counter() - t1
    st = update(ppol, po, b_, "ppo", masked_whiten(adv, b_.action_mask), epochs=2, temperature=0.7)
    t1 = time.perf_counter()
    for _ in range(2):
        vl = compute_value_loss(state_values(crit, b_.ids, b_.start, b_.actions.size(1)), ret, b_.action_mask)
        co.zero_grad(set_to_none=True); vl.backward(); co.step()
    TP["train"] += st["train_time"] + time.perf_counter() - t1
tp = sum(TP.values())
EFF["PPO (critic)"] = dict(T={k: v / tp for k, v in TP.items()}, tot=tp / N_PPO * RL_ITERS, gain=None)
print(f"{'PPO + critic':<28s} {N_PPO:5d} {N_PPO * 32:8d} {'':>9s} " + " ".join(f"{TP[x] / tp:7.0%}" for x in ("sample", "reward", "logps", "train"))
      + f" {tp / 60:9.2f}   (per iteration {tp / N_PPO:.2f} s vs GRPO {EFF['+ GRPO, outcome reward']['tot'] / RL_ITERS:.2f} s)")
print("(sample = rollout decode; reward = verifier; logps = log pi_old, log pi_ref (+ V and GAE for PPO); train = epochs of "
      "forward + backward + AdamW; gain = held-out greedy accuracy points over the RL start, 41.0%)")

# ============================================================
header("sec 8 C: inference efficiency (dense model, KV cache, fp32)")
inf_m = load(CKPT["sft"]).eval()
kv_per_tok = 2 * BASE.n_layers * BASE.n_kv_heads * BASE.head_dim * 4
INF = {}
print(f"{'batch':>5s} {'context':>7s} {'TTFT ms (median / P95)':>23s} {'TPOT ms (median / P95)':>23s} {'KV cache MiB':>12s}")
for Bc in (1, 8):
    for ctx in (64, 128, 256, 448):
        x_ = torch.randint(10, 6000, (Bc, ctx), generator=torch.Generator().manual_seed(ctx))
        with torch.no_grad():
            ttft = bench(lambda: inf_m(x_, use_cache=True), reps=20, warm=3)
            _, past = inf_m(x_, use_cache=True)
            nt = torch.randint(10, 6000, (Bc, 1))
            tpot = bench(lambda: inf_m(nt, past_key_values=past, use_cache=True), reps=50, warm=5)
        kv = kv_per_tok * Bc * (ctx + 1)
        INF[(Bc, ctx)] = (ttft, tpot, kv)
        print(f"{Bc:5d} {ctx:7d} {ttft[0] * 1e3:11.2f} / {ttft[1] * 1e3:6.2f} {tpot[0] * 1e3:11.2f} / {tpot[1] * 1e3:6.2f} {mib(kv):12.2f}")
x_ = torch.randint(10, 6000, (1, 128))
cold_m = load(CKPT["sft"]).eval()
with torch.no_grad():
    t1 = time.perf_counter(); cold_m(x_, use_cache=True); sync(); cold = time.perf_counter() - t1
print(f"  first call without warm-up (fresh model, 1 x 128): {cold * 1e3:.2f} ms vs warm median {INF[(1, 128)][0][0] * 1e3:.2f} ms")
print(f"  KV cache per token: 2 x {BASE.n_layers} layers x {BASE.n_kv_heads} KV heads x {BASE.head_dim} x 4 bytes = {kv_per_tok} bytes "
      f"(GQA: 1/{BASE.n_heads // BASE.n_kv_heads} of MHA); the lesson's 8 GiB example is the same formula at 32 layers, 64 x 4096 tokens")
dq, cq = QA[f"SFT direct, {SFT_STEPS} steps"], QA[f"SFT cot, {SFT_STEPS} steps"]
print(f"  the lesson's model A vs model B, measured: direct {dq['acc']:.1%} at {dq['tokens']:.1f} tokens ({dq['tpc']:.1f} tokens, "
      f"{dq['mpc']:.1f} ms per correct answer) vs CoT {cq['acc']:.1%} at {cq['tokens']:.1f} tokens ({cq['tpc']:.1f} tokens, "
      f"{cq['mpc']:.1f} ms per correct answer)")

# ============================================================
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump(dict(QA=QA, EFF={k: v for k, v in EFF.items()}, INF={f"{k[0]}x{k[1]}": v for k, v in INF.items()},
                   stale={str(k): v for k, v in stale.items()},
                   rl={k: dict(it=h["it"], acc=h["acc"]) for k, (_, h) in RUNS.items()}), f_)
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5)); ax = ax.ravel()
for k, q in QA.items():
    if q["acc"] > 0:
        ax[0].scatter(q["tokens"], q["acc"], s=40); ax[0].annotate(k.replace(" (no task data)", ""),
                                                                     (q["tokens"], q["acc"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
ax[0].set_xlabel("greedy reply length (tokens)"); ax[0].set_ylabel("held-out 3-digit accuracy"); ax[0].set_title("A: quality vs tokens")
names = list(EFF)
bottom = [0.0] * len(names)
for part, c in (("sample", "C0"), ("reward", "C2"), ("logps", "C1"), ("train", "C3")):
    v = [EFF[k]["T"][part] for k in names]
    ax[1].bar(range(len(names)), v, bottom=bottom, color=c, label=part); bottom = [x + y for x, y in zip(bottom, v)]
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels([k.replace("+ ", "").replace(", outcome reward", "").replace("outcome + process", "process") for k in names],
                                                         fontsize=7, rotation=15)
ax[1].set_title("B: share of time per iteration"); ax[1].legend(fontsize=7)
for Bc, c in ((1, "C0"), (8, "C3")):
    xs = [64, 128, 256, 448]
    ax[2].plot(xs, [INF[(Bc, x)][1][0] * 1e3 for x in xs], "o-", color=c, label=f"TPOT, batch {Bc}")
    ax[2].plot(xs, [INF[(Bc, x)][0][0] * 1e3 for x in xs], "s--", color=c, label=f"TTFT, batch {Bc}")
ax[2].set_yscale("log"); ax[2].set_xlabel("context length"); ax[2].set_ylabel("ms (median)"); ax[2].set_title("C: inference latency"); ax[2].legend(fontsize=7)
ks = list(stale)
ax[3].plot(ks, [stale[k][0] for k in ks], "o-", color="C3")
ax[3].set_xlabel("staleness (policy versions)"); ax[3].set_ylabel("clipped tokens"); ax[3].set_title("stale rollouts: clipped share")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")

# ============================================================
header("sec 10: final knowledge check")
print("Q1 B: pi_old gives the importance-sampling denominator, pi_ref the KL / reference regulariser (sec 5.3: confusing them "
      "removes the KL)")
print(f"Q2 C: N = B x G = 8 x 4 = 32 (sec 3: responses {list(batch.actions.shape)})")
print("Q3 B: the ratio's denominator no longer belongs to the policy that sampled the tokens (sec 5.2 / 5.5)")
print("Q4 B: rollout, reward and training all take time; here the rollout decode dominates (sec 8 B)")
print(f"Q5 A: DPAS executes matrix multiplications (GEMM); sec 7: GEMMs are {prof_t.get('GEMM', 0):.0%} of the update's CPU "
      f"time, {prof_r.get('GEMM', 0):.0%} of the decode-bound rollout; the rest is not DPAS work")
print("Q6 B: accuracy, latency and tokens / s all move with output length and sampling settings (sec 6: pass@1 "
      f"{temps[0.3][0]:.0%} at T 0.3 vs {temps[1.0][0]:.0%} at T 1.0 for one model)")
print("\nPART6 EXP06 PASS: roles, shapes, unified rollout batch, one pipeline for GRPO / CISPO / PPO, DPO, five pitfalls, "
      "Pass@k, execution profile, benchmark A / B / C")
