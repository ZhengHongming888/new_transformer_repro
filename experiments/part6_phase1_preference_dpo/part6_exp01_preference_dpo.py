"""Part 6 Phase 1 (lesson Phases 1 + 2) / Experiment 01: preference alignment fundamentals and DPO from scratch.

Source: docs/english/part6_phase01_preference_dpo.md (Chinese: docs/chinese/part6_phase01_preference_dpo.md).
Needs: data/minimind/dpo.jsonl (scripts/prepare_part2_data.sh), outputs/minigpt_sft.pth and outputs/sft_val1k.jsonl (part3_exp02).

  lesson Phase 1
    sec 1   the policy: log P(y|x) = sum of token log-probs (token-by-token decode == one forward + gather)
    sec 2   Bradley-Terry: sigma(r_w - r_l), the loss, the lesson's +2.4 / -1.2 example
    sec 3   the KL-regularised objective on a toy response space: closed-form optimum, beta sweep
    sec 4   tensor shapes for DPO and for GRPO (G sampled responses per prompt)
  lesson Phase 2
    sec 5   MiniMind's dpo.jsonl: languages, lengths, truncation at 512, length of chosen vs rejected
    sec 6   the derivation checked numerically: r = beta log(pi*/pi_ref) + beta log Z; C(x) cancels
    sec 7   the lesson's get_batch_log_probs on real pairs; MiniMind's form; sum vs mean
    sec 8   the lesson's compute_dpo_loss: ln 2 at the start, the gradient sigma(-beta Delta)
    sec 9   a Bradley-Terry reward model on the SFT backbone: accuracy vs a length baseline
    sec 10  DPO runs from the SFT model (beta, lr, MiniMind's lr) vs SFT on the chosen replies
    sec 11  execution: logits memory, cached reference log-probs, chosen + rejected in one batch
    sec 12  the exercises of both phases
"""

import json
import math
import os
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
from minigpt.config import BASE, CKPT, load_checkpoint  # noqa: E402
from minigpt.dpo import RewardModel, compute_dpo_loss, get_batch_log_probs, load_preference_tensors  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, make_lambda, sft_val  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
DPO = "data/minimind/dpo.jsonl"
for p in (DPO, CKPT["sft"]):
    assert os.path.exists(p), f"missing {p}"
STEPS = int(os.environ.get("STEPS", 500))
RM_STEPS = int(os.environ.get("RM_STEPS", 1000))
FIG = "docs/figures/part6_exp01_preference_dpo.png"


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
header("sec 1: the policy, log P(y|x) as a sum of token log-probs")
msgs = [{"role": "user", "content": "What is 17 × 23?"}, {"role": "assistant", "content": "17 × 23 = 391."}]
prompt_ids = tok(tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)).input_ids
resp_ids = tok("17 × 23 = 391.", add_special_tokens=False).input_ids + [EOS]
print(f"'17 × 23 = 391.' -> {len(resp_ids) - 1} tokens {[tok.decode([t]) for t in resp_ids[:-1]]} + <|im_end|>")
with torch.no_grad():
    lg, past = ref(torch.tensor([prompt_ids]), use_cache=True)
    steps = []
    for t in resp_ids:                                          # token by token, as generation computes it
        steps.append(F.log_softmax(lg[0, -1].float(), -1)[t].item())
        lg, past = ref(torch.tensor([[t]]), past_key_values=past, use_cache=True)
    ids = torch.tensor([prompt_ids + resp_ids])
    labels = torch.tensor([[-100] * len(prompt_ids) + resp_ids])
    one = get_batch_log_probs(ref(ids), labels).item()
print("  token log-probs: " + ", ".join(f"{v:.2f}" for v in steps))
print(f"  sum token by token {sum(steps):.4f} == one forward + gather {one:.4f}; P(y|x) = {math.exp(one):.2e}")
assert abs(sum(steps) - one) < 1e-3

# ============================================================
header("sec 2: Bradley-Terry preference model")
for rw, rl in ((2.4, -1.2), (0.0, 0.0), (-1.2, 2.4)):
    p = torch.sigmoid(torch.tensor(rw - rl)).item()
    print(f"  r_w {rw:+.1f}, r_l {rl:+.1f}: P(y_w > y_l) = {p:.3f}, L_RM = -log sigma = {-math.log(p):.3f}")
print(f"  equal rewards give 0.5 and ln 2 = {math.log(2):.4f}")

# ============================================================
header("sec 3: the KL-regularised objective on a toy response space")
torch.manual_seed(0)
pi_ref = F.softmax(torch.randn(8), -1)
r = torch.tensor([2.0, 0.5, -1.0, 1.5, 0.0, -0.5, 1.0, -2.0])


def objective(pi, beta):
    return (pi * r).sum() - beta * (pi * (pi / pi_ref).log()).sum()


for beta in (0.1, 0.5, 1.0, 5.0):
    star = pi_ref * torch.exp(r / beta); star = star / star.sum()
    z = torch.zeros(8, requires_grad=True)                     # gradient ascent from pi_ref
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(3000):
        pi = F.softmax(pi_ref.log() + z, -1)
        (-objective(pi, beta)).backward(); opt.step(); opt.zero_grad()
    pi = F.softmax(pi_ref.log() + z, -1).detach()
    kl = (star * (star / pi_ref).log()).sum()
    print(f"  beta {beta:3.1f}: closed form pi* = pi_ref exp(r / beta) / Z: E[r] {(star * r).sum():.3f}, KL {kl:.3f}; "
          f"gradient ascent reaches |pi - pi*| = {(pi - star).abs().max():.1e}")
    assert (pi - star).abs().max() < 1e-3
print(f"  pi_ref: E[r] {(pi_ref * r).sum():.3f}; best single response r = {r.max():.1f}")

# ============================================================
header("sec 4: tensor shapes")
data, dropped = load_preference_tensors(tok, DPO, 512)
CI, CL, RI, RL = data["train"]
VCI, VCL, VRI, VRL = data["val"]
with torch.no_grad():
    lc = ref(CI[:8])
lp = get_batch_log_probs(lc, CL[:8])
print(f"DPO: chosen_input_ids {list(CI[:8].shape)}, rejected_input_ids {list(RI[:8].shape)} -> logits {list(lc.shape)} each "
      f"-> log pi(y|x) {list(lp.shape)}; policy and reference -> 4 x [8] -> loss scalar")
G = 4
with torch.no_grad():
    pr = torch.tensor([prompt_ids]).repeat(G, 1)
    lg, past = ref(pr, use_cache=True); outs = []
    g = torch.Generator().manual_seed(0)
    for _ in range(24):
        nt = torch.multinomial(F.softmax(lg[:, -1].float() / 1.0, -1), 1, generator=g)
        outs.append(nt); lg, past = ref(nt, past_key_values=past, use_cache=True)
    resp = torch.cat(outs, 1)
print(f"GRPO: prompt [1, {len(prompt_ids)}] -> G = {G} sampled responses {list(resp.shape)} -> rewards [{G}] -> advantages [{G}] "
      f"or [{G}, {resp.size(1)}]; e.g. {tok.decode(resp[0, :12])!r}")

# ============================================================
header("sec 5: MiniMind's dpo.jsonl")
raw = [json.loads(l) for l in open(DPO, encoding="utf-8")]
cjk = lambda s: len(re.findall(r"[\u4e00-\u9fff]", s)) > 10
zh = sum(cjk(d["chosen"][-1]["content"]) or cjk(d["chosen"][0]["content"]) for d in raw)
print(f"{len(raw):,} pairs, every one a single user turn + one reply; prompt identical in chosen / rejected: "
      f"{sum(d['chosen'][:-1] == d['rejected'][:-1] for d in raw):,}; Chinese {zh / len(raw):.0%}, otherwise English")
ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
sample = raw[:3000]
lc_t = [ntok(d["chosen"][-1]["content"]) for d in sample]; lr_t = [ntok(d["rejected"][-1]["content"]) for d in sample]
lp_t = [ntok(d["chosen"][0]["content"]) for d in sample]
print(f"first 3,000 pairs, tokens: prompt median {sorted(lp_t)[1500]}, chosen median {sorted(lc_t)[1500]}, rejected median "
      f"{sorted(lr_t)[1500]}; chosen longer in {sum(a > b for a, b in zip(lc_t, lr_t)) / 3000:.1%}")
over = sum(p_ + max(a, b) + 20 > 512 for p_, a, b in zip(lp_t, lc_t, lr_t))
_, dr_p3 = load_preference_tensors(tok, DPO, 512, keep_truncated=False)
print(f"pairs where a reply is cut by max_length 512: {over / 3000:.1%}. With Part 3's generate_labels (needs the EOS) "
      f"{dr_p3['train'][0] + dr_p3['val'][0]:,} of {len(raw):,} pairs ({(dr_p3['train'][0] + dr_p3['val'][0]) / len(raw):.0%}) "
      f"would lose all labels; labelling cut replies up to the cut (MiniMind's DPODataset) drops "
      f"{dropped['train'][0] + dropped['val'][0]}")
nl = lambda L: (L[:, 1:] != -100).sum(1).float()
print(f"labelled tokens after truncation: chosen {nl(CL).mean():.0f}, rejected {nl(RL).mean():.0f} on average; "
      f"chosen has more labelled tokens in {(nl(CL) > nl(RL)).float().mean():.1%} of train pairs")

# ============================================================
header("sec 6: the derivation, numerically")
beta = 0.5
Z = (pi_ref * torch.exp(r / beta)).sum()
star = pi_ref * torch.exp(r / beta) / Z
rec = beta * (star / pi_ref).log() + beta * Z.log()
print(f"r = beta log(pi*/pi_ref) + beta log Z: max |recovered - r| = {(rec - r).abs().max():.1e}")
assert (rec - r).abs().max() < 1e-5
for C in (0.0, 3.0, -7.0):
    d = (beta * (star / pi_ref).log()[0] + C) - (beta * (star / pi_ref).log()[3] + C)
    print(f"  C(x) = {C:+.0f}: r(y_0) - r(y_3) = {d:.4f} (= {r[0] - r[3]:.4f}), sigma = {torch.sigmoid(d):.4f}")

# ============================================================
header("sec 7: get_batch_log_probs on real pairs")
i0 = 0
L = CL[i0:i0 + 1]; X = CI[i0:i0 + 1]
pos = (L[0] != -100).nonzero().flatten()
with torch.no_grad():
    full = ref(X)
lp_lesson = get_batch_log_probs(full, L).item()
manual = sum(F.log_softmax(full[0, t - 1].float(), -1)[L[0, t]].item() for t in pos.tolist())
print(f"pair 0 chosen: {len(pos)} reply tokens; lesson's get_batch_log_probs {lp_lesson:.3f} == manual loop {manual:.3f}")
assert abs(lp_lesson - manual) < 1e-2
with torch.no_grad():
    pc, prj = get_batch_log_probs(ref(VCI[:16]), VCL[:16]), get_batch_log_probs(ref(VRI[:16]), VRL[:16])
    pca, pra = get_batch_log_probs(ref(VCI[:16]), VCL[:16], True), get_batch_log_probs(ref(VRI[:16]), VRL[:16], True)
print(f"reference on 16 val pairs: summed log P chosen {pc.mean():.1f}, rejected {prj.mean():.1f}; per-token mean "
      f"{pca.mean():.3f} / {pra.mean():.3f}. Sum is what DPO uses; the mean changes the scale by the reply length")
print("MiniMind's dpo_loss: (pi_c - pi_r) - (ref_c - ref_r) == the lesson's (pi_c - ref_c) - (pi_r - ref_r): same margin")

# ============================================================
header("sec 8: compute_dpo_loss")
loss0, m0 = compute_dpo_loss(pc, prj, pc, prj, beta=0.1)
print(f"policy == reference: margins {m0.abs().max():.1f}, loss {loss0:.4f} = ln 2")
assert abs(loss0 - math.log(2)) < 1e-6
d = torch.tensor([2.0, -1.0, 0.0], requires_grad=True)
for b in (0.1, 0.5):
    lo, _ = compute_dpo_loss(d, torch.zeros(3), torch.zeros(3), torch.zeros(3), beta=b)
    gr, = torch.autograd.grad(lo, d)
    print(f"  beta {b}: Delta {d.tolist()} -> dL/dDelta {[round(v, 4) for v in gr.tolist()]} = -beta sigma(-beta Delta) / N "
          f"{[round(v, 4) for v in (-b * torch.sigmoid(-b * d.detach()) / 3).tolist()]}")

# ============================================================
header("sec 9: a Bradley-Terry reward model on the SFT backbone")


def rm_scores(rm, I, L, bs=16):
    rm.eval(); out = []
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(I), bs):
            out.append(rm(I[i:i + bs], L[i:i + bs]).float())
    rm.train()
    return torch.cat(out)


rm = RewardModel(sft_model())
opt = torch.optim.AdamW(rm.parameters(), lr=1e-5, weight_decay=0.01)
sch = LambdaLR(opt, make_lambda(RM_STEPS, max(1, RM_STEPS // 20)))
order = torch.randperm(len(CI), generator=torch.Generator().manual_seed(1))
t1 = time.perf_counter(); rm.train(); hist_rm = []
for step in range(1, RM_STEPS + 1):
    idx = order[((step - 1) * 8) % len(CI):][:8]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s = rm(torch.cat([CI[idx], RI[idx]]), torch.cat([CL[idx], RL[idx]])).float()
    lo = -F.logsigmoid(s[:8] - s[8:]).mean()
    opt.zero_grad(set_to_none=True); lo.backward(); torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0); opt.step(); sch.step()
    hist_rm.append(lo.item())
    if step % 250 == 0 or step == RM_STEPS:
        print(f"  [RM] step {step:5d} train loss {sum(hist_rm[-100:]) / len(hist_rm[-100:]):.3f} ({time.perf_counter() - t1:.0f} s)", flush=True)
sc, sr = rm_scores(rm, VCI, VCL), rm_scores(rm, VRI, VRL)
acc_rm = (sc > sr).float().mean().item()
lb = (nl(VCL) > nl(VRL)).float().mean().item()
lens = torch.cat([nl(VCL), nl(VRL)]); scores = torch.cat([sc, sr])
corr = torch.corrcoef(torch.stack([lens, scores]))[0, 1].item()
print(f"held-out {len(VCI)} pairs: RM accuracy {acc_rm:.1%}, val loss {-F.logsigmoid(sc - sr).mean():.3f}; "
      f"length baselines: longer wins {lb:.1%}, shorter wins {(nl(VCL) < nl(VRL)).float().mean():.1%}; corr(score, reply length) {corr:+.2f}")
zh_mask = torch.tensor([bool(re.search(r"[\u4e00-\u9fff]", tok.decode(VCI[i][:60]))) for i in range(len(VCI))])
print(f"  accuracy on Chinese pairs {(sc > sr)[zh_mask].float().mean():.1%} ({zh_mask.sum()}), English {(sc > sr)[~zh_mask].float().mean():.1%} ({(~zh_mask).sum()})")

# ============================================================
header("sec 10: DPO from the SFT model (policy = reference = Part 3 SFT model at step 0)")
D = load_sft_tensors(tok)
SVX, SVY = D["val"][0][:200], D["val"][1][:200]
NV = 500
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    ref_v = [torch.cat([get_batch_log_probs(ref(I[i:i + 16]), Lb[i:i + 16]) for i in range(0, NV, 16)])
             for I, Lb in ((VCI, VCL), (VRI, VRL))]


@torch.no_grad()
def dpo_eval(m, beta):
    m.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pc_ = torch.cat([get_batch_log_probs(m(VCI[i:i + 16]), VCL[i:i + 16]) for i in range(0, NV, 16)])
        pr_ = torch.cat([get_batch_log_probs(m(VRI[i:i + 16]), VRL[i:i + 16]) for i in range(0, NV, 16)])
    _, mg = compute_dpo_loss(pc_, pr_, ref_v[0], ref_v[1], beta=1.0)
    kl = tot = 0.0
    for i in range(0, 64, 16):                                   # KL(policy || ref) per assistant token on SFT val
        a, b_ = m(SVX[i:i + 16])[:, :-1].float(), ref(SVX[i:i + 16])[:, :-1].float()
        mk = SVY[i:i + 16, 1:] != -100
        la, lb_ = F.log_softmax(a[mk], -1), F.log_softmax(b_[mk], -1)
        kl += (la.exp() * (la - lb_)).sum().item(); tot += mk.sum().item()
    m.train()
    return dict(acc=(mg > 0).float().mean().item(), margin=mg.mean().item(), dc=(pc_ - ref_v[0]).mean().item(),
                dr=(pr_ - ref_v[1]).mean().item(), kl=kl / tot)


# cache the reference log-probs of the training pairs once (the reference is frozen)
NT = STEPS * 8
order = torch.randperm(len(CI), generator=torch.Generator().manual_seed(0))[:NT]
t1 = time.perf_counter()
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    ref_t = [torch.cat([get_batch_log_probs(ref(I[order[i:i + 16]]), Lb[order[i:i + 16]]) for i in range(0, NT, 16)])
             for I, Lb in ((CI, CL), (RI, RL))]
t_cache = time.perf_counter() - t1
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    online = get_batch_log_probs(ref(CI[order[:8]]), CL[order[:8]])
print(f"reference log-probs of {NT:,} training pairs cached in {t_cache:.0f} s; cached == online: "
      f"{(online - ref_t[0][:8]).abs().max():.1e}")


def train_dpo(name, beta, lr, kind="dpo", steps=STEPS):
    torch.manual_seed(0)
    m = sft_model(); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    sch = LambdaLR(opt, make_lambda(steps, max(1, steps // 10)))
    hist = dict(step=[0], **{k: [v] for k, v in dpo_eval(m, beta).items()}, loss=[])
    t1 = time.perf_counter()
    for step in range(1, steps + 1):
        sl = slice((step - 1) * 8, step * 8); idx = order[sl]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            if kind == "dpo":
                lg_ = m(torch.cat([CI[idx], RI[idx]]))                  # chosen + rejected in one batch
                lp_ = get_batch_log_probs(lg_, torch.cat([CL[idx], RL[idx]]))
                loss, _ = compute_dpo_loss(lp_[:8], lp_[8:], ref_t[0][sl], ref_t[1][sl], beta=beta)
            else:                                                        # SFT on the chosen replies only
                lg_ = m(CI[idx])[:, :-1].float()
                loss = F.cross_entropy(lg_.reshape(-1, 6400), CL[idx][:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        hist["loss"].append(loss.item())
        if step % 100 == 0 or step == steps:
            e = dpo_eval(m, beta); hist["step"].append(step)
            for k, v in e.items():
                hist[k].append(v)
            print(f"  [{name}] step {step:4d} loss {sum(hist['loss'][-50:]) / len(hist['loss'][-50:]):.4f}  val pref acc {e['acc']:.1%} "
                  f"margin {e['margin']:+.2f}  dlogp chosen {e['dc']:+.1f} rejected {e['dr']:+.1f}  KL {e['kl']:.4f}  "
                  f"({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1
    return m, hist


e0 = dpo_eval(ref, 0.1)
print(f"SFT model (= reference) on {NV} held-out pairs: every margin is 0 (policy == reference), accuracy undefined")
ref_acc_raw = (ref_v[0] > ref_v[1]).float().mean().item()
print(f"SFT model ranks chosen above rejected by raw summed log-prob in {ref_acc_raw:.1%} of the pairs "
      f"(per-token mean: {((torch.cat([get_batch_log_probs(ref(VCI[i:i+16]), VCL[i:i+16], True) for i in range(0, NV, 16)]) > torch.cat([get_batch_log_probs(ref(VRI[i:i+16]), VRL[i:i+16], True) for i in range(0, NV, 16)])).float().mean()):.1%})")
CONF = [("DPO beta 0.1, lr 1e-6", 0.1, 1e-6, "dpo"), ("DPO beta 0.1, lr 1e-5", 0.1, 1e-5, "dpo"),
        ("DPO beta 0.5, lr 1e-5", 0.5, 1e-5, "dpo"), ("DPO beta 0.15, lr 4e-8 (MiniMind)", 0.15, 4e-8, "dpo"),
        ("SFT on chosen, lr 1e-5", 0.1, 1e-5, "sft")]
runs = {}
for name, b, lr, kind in CONF:
    runs[name] = train_dpo(name, b, lr, kind)


@torch.no_grad()
def gen_eval(m, n=40, max_new=160):
    """Greedy replies to held-out DPO prompts: reward-model score, length, EOS rate."""
    m.eval(); scores, lens, stops = [], [], 0
    for i in range(n):
        ids = VCI[i]; lab = VCL[i]
        start = (lab != -100).nonzero()[0].item()
        p = ids[:start].tolist()
        lg, past = m(torch.tensor([p]), use_cache=True); out = []
        for _ in range(max_new):
            nt = lg[:, -1].argmax(-1, keepdim=True)
            out.append(nt.item())
            if nt.item() == EOS:
                stops += 1; break
            lg, past = m(nt, past_key_values=past, use_cache=True)
        full = torch.tensor([(p + out + [0] * 512)[:512]])
        labl = torch.tensor([([-100] * len(p) + out + [-100] * 512)[:512]])
        scores.append(rm_scores(rm, full, labl).item()); lens.append(len(out))
    return sum(scores) / n, sum(lens) / n, stops


g_ref = gen_eval(ref)
print(f"\n{'run':<36s} {'pref acc':>8s} {'margin':>7s} {'dlogp_w':>8s} {'dlogp_l':>8s} {'KL/tok':>7s} {'SFT val':>8s} "
      f"{'RM score':>8s} {'len':>5s} {'EOS':>6s}")
print(f"{'SFT model (reference)':<36s} {'tie':>8s} {0:+7.2f} {0:+8.1f} {0:+8.1f} {0:7.4f} {sft_val(ref, SVX, SVY):8.3f} "
      f"{g_ref[0]:+8.2f} {g_ref[1]:5.0f} {g_ref[2]:3d}/40")
RES = {}
for k, (m, h) in runs.items():
    g_ = gen_eval(m)
    RES[k] = (h, g_)
    print(f"{k:<36s} {h['acc'][-1]:8.1%} {h['margin'][-1]:+7.2f} {h['dc'][-1]:+8.1f} {h['dr'][-1]:+8.1f} {h['kl'][-1]:7.4f} "
          f"{sft_val(m, SVX, SVY):8.3f} {g_[0]:+8.2f} {g_[1]:5.0f} {g_[2]:3d}/40")
H = {k: h for k, (h, _) in RES.items()}
if STEPS >= 300:
    assert H["DPO beta 0.1, lr 1e-5"]["acc"][-1] > e0["acc"] + 0.05                 # DPO learns the preference
    assert H["DPO beta 0.15, lr 4e-8 (MiniMind)"]["kl"][-1] < 1e-3                   # MiniMind's lr barely moves it
    assert H["DPO beta 0.1, lr 1e-5"]["acc"][-1] > H["SFT on chosen, lr 1e-5"]["acc"][-1]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for (k, h), c in zip(H.items(), ("C0", "C1", "C2", "C7", "C3")):
    ax[0].plot(h["step"], h["acc"], "o-", ms=3, color=c, label=k)
    ax[1].plot(h["step"], h["dc"], "o-", ms=3, color=c, label=k + " chosen")
    ax[1].plot(h["step"], h["dr"], "x--", ms=3, color=c)
    ax[2].plot(h["step"], h["kl"], "o-", ms=3, color=c, label=k)
ax[0].set_title("held-out preference accuracy (implicit reward)"); ax[1].set_title("change of summed log p: chosen (o), rejected (x)")
ax[2].set_title("KL(policy || reference) per SFT-val token")
for a in ax:
    a.set_xlabel("step (8 pairs x 512)"); a.grid(alpha=0.3)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")

# ============================================================
header("sec 11: execution")
MiB = 2 ** 20
print(f"one [8, 512, 6400] logits tensor bf16 {8 * 512 * 6400 * 2 / MiB:.0f} MiB; chosen + rejected for policy and reference "
      f"= 4 tensors {4 * 8 * 512 * 6400 * 2 / MiB:.0f} MiB")


def saved_bytes(fn):
    tot = [0]

    def pack(t):
        tot[0] += t.numel() * t.element_size(); return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return tot[0]


pol = sft_model().train()
idx = order[:8]
with torch.autocast("cpu", dtype=torch.bfloat16):
    a_pol = saved_bytes(lambda: get_batch_log_probs(pol(torch.cat([CI[idx], RI[idx]])), torch.cat([CL[idx], RL[idx]])))
    a_ref = saved_bytes(lambda: torch.no_grad()(ref)(torch.cat([CI[idx], RI[idx]])))
print(f"activations saved for backward, 8 pairs: policy {a_pol / MiB:.0f} MiB, reference under no_grad {a_ref / MiB:.0f} MiB")


def tm(f, n=3):
    f(); t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n * 1000


with torch.no_grad():
    t_two = tm(lambda: (ref(CI[idx]), ref(RI[idx])))
    t_one = tm(lambda: ref(torch.cat([CI[idx], RI[idx]])))
print(f"reference forward, chosen and rejected as two batches of 8: {t_two:.0f} ms; concatenated into one batch of 16: {t_one:.0f} ms")
print(f"caching the reference log-probs removes the reference forward from every step ({t_cache / (NT / 8) * 1000:.0f} ms per step, "
      f"paid once)")

# ============================================================
header("sec 12: exercises")
print("Phase 1  Q1 A: the policy is the language model being optimised")
print("         Q2 B: the reference keeps the policy from drifting far from the SFT model (sec 3: KL term)")
print("         Q3 B: PPO's value model estimates values / advantages to lower the variance")
print("         Q4 B: GRPO uses group-relative rewards as the baseline, no separate critic (sec 4: [G] rewards)")
print("         Q5 B: CISPO clips the importance-sampling weights")
print("Phase 2  Q1 B: the reward difference is expressed by policy / reference log-ratios; Z(x) cancels (sec 6)")
print("         Q2 B: the reference is the fixed baseline policy (sec 8: loss ln 2 at the start)")
print("         Q3 A: logits at t predict token t + 1 (sec 7)")
print("         Q4 B: the reference is frozen, no backward (sec 11: 0 MiB saved)")
print("         Q5 B: beta sets the strength of the KL constraint and the scale of the preference logit (sec 10)")
print("\nPART6 EXP01 PASS: log-probs, Bradley-Terry, KL objective, shapes, DPO data, derivation, lesson code, reward model, DPO runs")
