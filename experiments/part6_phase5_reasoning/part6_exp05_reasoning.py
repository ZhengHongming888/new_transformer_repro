"""Part 6 Phase 5 (lesson Phase 6) / Experiment 05: reasoning / thinking model training on a verifiable task.

Source: docs/english/part6_phase05_reasoning.md (Chinese: docs/chinese/part6_phase05_reasoning.md).
Needs: outputs/minigpt_sft.pth (part3_exp02).

Task: 3-digit addition "计算：457+386=？" in two reply formats
    direct  "答案：843"
    CoT     "7+6+0=13，写3进1；5+8+1=14，写4进1；4+3+1=8，写8进0；答案：843"   (z = digit steps, a = answer)

    sec 1   P(z, a | x) = P(z | x) P(a | x, z): the CoT reply's log-prob splits into thinking and answer tokens
    sec 3   cold-start SFT, direct vs CoT (same steps), accuracy in distribution and on 4-digit problems
    sec 4   outcome verifier: the lesson's [1, 0, 1, 0] group; outcome reward cannot tell a correct-but-wrong-steps reply
    sec 5   process reward: a rule-based step checker; a learned PRM (BCE on step-end hidden states); step segmentation
    sec 6   tensor shapes: outcome [32] vs process [32, K] -> token-level [32, T]
    sec 8   the lesson's PRM -> GRPO pipeline code
    sec 7/9 RL from an under-trained CoT model: GRPO with outcome reward vs outcome + step-level process advantage, CISPO
    sec 10  the four challenges: a lenient verifier, CoT cost and the lesson's KV-cache numbers, a format-only PRM,
            reasoning tokens vs real reasoning (faithfulness)
    sec 12  the five exercises
"""

import math
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.cispo import compute_cispo_loss  # noqa: E402
from minigpt.config import BASE, CKPT, load_checkpoint  # noqa: E402
from minigpt.grpo import compute_group_advantages, sample_group  # noqa: E402
from minigpt.ppo import action_logps, pack  # noqa: E402
from minigpt.sft import generate_labels  # noqa: E402
from minigpt.sft_runner import train_sft  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
assert os.path.exists(CKPT["sft"])
SFT_STEPS = int(os.environ.get("SFT_STEPS", 3000))
RL_ITERS = int(os.environ.get("RL_ITERS", 300))
FIG = "docs/figures/part6_exp05_reasoning.png"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained("data/minimind")
EOS = tok.eos_token_id


def sft_model():
    return load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"])


# ---------------------------------------------------------------- the task
def cot_text(a, b):
    da, db = str(a)[::-1], str(b)[::-1]
    n = max(len(da), len(db)); c = 0; steps = []
    for i in range(n):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        s = x + y + c
        steps.append(f"{x}+{y}+{c}={s}，写{s % 10}进{s // 10}")
        c = s // 10
    return "；".join(steps) + f"；答案：{a + b}"


def direct_text(a, b):
    return f"答案：{a + b}"


def prompt_ids(a, b):
    return tok(tok.apply_chat_template([{"role": "user", "content": f"计算：{a}+{b}=？"}], tokenize=False,
                                       add_generation_prompt=True)).input_ids


ANS = re.compile(r"答案：(\d+)")


def answer_of(text):
    m = ANS.findall(text)
    return int(m[-1]) if m else None


def check_steps(a, b, text):
    """Rule-based process reward: 1 / 0 for every step, the last 'step' is the answer."""
    parts = [p for p in text.split("；")]
    ref = cot_text(a, b).split("；")
    out = []
    for k, p in enumerate(parts):
        out.append(1.0 if k < len(ref) and p.strip() == ref[k] else 0.0)
    return out


random.seed(0)
seen = set()


def problems(n, lo=100, hi=999, rng=random):
    out = []
    while len(out) < n:
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if (a, b) not in seen:
            seen.add((a, b)); out.append((a, b))
    return out


TEST3 = problems(300)
TEST4 = problems(200, 1000, 9999)
TRAIN = problems(40000)
RL_P = problems(5000)


def encode(pairs, fmt):
    header_ids = tok(tok.bos_token + "assistant\n", add_special_tokens=False).input_ids
    eos_ids = tok(tok.eos_token, add_special_tokens=False).input_ids
    xs, ys, L = [], [], 0
    rows = []
    for a, b in pairs:
        reply = cot_text(a, b) if fmt == "cot" else direct_text(a, b)
        ids = tok(tok.apply_chat_template([{"role": "user", "content": f"计算：{a}+{b}=？"},
                                           {"role": "assistant", "content": reply}], tokenize=False)).input_ids
        rows.append(ids); L = max(L, len(ids))
    for ids in rows:
        lab = generate_labels(ids, header_ids, eos_ids)
        xs.append(ids + [0] * (L - len(ids))); ys.append(lab + [-100] * (L - len(ids)))
    return torch.tensor(xs), torch.tensor(ys)


@torch.no_grad()
def greedy(model, p, n=80):
    lg, past = model(torch.tensor([p]), use_cache=True); out = []
    for _ in range(n):
        nt = lg[:, -1].argmax(-1, keepdim=True)
        if nt.item() == EOS:
            break
        out.append(nt.item()); lg, past = model(nt, past_key_values=past, use_cache=True)
    return out


@torch.no_grad()
def evaluate(model, pairs, n=None):
    model.eval(); ok = steps_ok = steps_n = faithful_bad = toks = 0
    pairs = pairs[:n] if n else pairs
    for a, b in pairs:
        out = greedy(model, prompt_ids(a, b), 80 if len(str(a)) <= 3 else 100)
        t = tok.decode(out); toks += len(out)
        good = answer_of(t) == a + b; ok += good
        if "；" in t:
            st = check_steps(a, b, t)[:-1]
            steps_ok += sum(st); steps_n += len(st)
            faithful_bad += good and len(st) > 0 and min(st) == 0
    model.train()
    return dict(acc=ok / len(pairs), step_acc=steps_ok / max(steps_n, 1), unfaithful=faithful_bad / len(pairs),
                tokens=toks / len(pairs))


# ============================================================
header("sec 1: thinking tokens z and answer tokens a")
a0, b0 = 457, 386
print(f"prompt '计算：{a0}+{b0}=？' ({len(prompt_ids(a0, b0))} tokens)")
print(f"  direct reply {direct_text(a0, b0)!r}: {len(tok(direct_text(a0, b0), add_special_tokens=False).input_ids)} tokens")
ct = cot_text(a0, b0)
print(f"  CoT reply    {ct!r}: {len(tok(ct, add_special_tokens=False).input_ids)} tokens")
print(f"  the tokenizer splits numbers irregularly: {[tok.decode([i]) for i in tok('457+386', add_special_tokens=False).input_ids]}")

# ============================================================
header("sec 3: cold-start SFT, direct vs CoT (from the Part 3 SFT model, same data and steps)")
models, hist = {}, {}
for fmt in ("direct", "cot"):
    X, Y = encode(TRAIN, fmt)
    print(f"  {fmt}: {len(X):,} training conversations, padded to {X.size(1)} tokens")
    m = sft_model()
    evals = [("acc3", lambda mm: evaluate(mm, TEST3, 100)["acc"])]
    models[fmt], hist[fmt] = train_sft(f"SFT {fmt}", m, X, Y, 3e-4, SFT_STEPS, evals=evals, log_every=max(1, SFT_STEPS // 6), bs=16)
X_cot, Y_cot = encode(TRAIN, "cot")
weak = None
for n_short in (80, 120, 160, 200, 300, 400):                 # an RL start that is right sometimes, not always
    torch.manual_seed(0)
    cand, _ = train_sft(f"SFT cot, {n_short} steps", sft_model(), X_cot, Y_cot, 3e-4, n_short, bs=16, log_every=n_short)
    acc_c = evaluate(cand, TEST3, 100)["acc"]
    print(f"  CoT SFT with {n_short} steps: 3-digit accuracy {acc_c:.0%}", flush=True)
    weak = cand
    if 0.15 <= acc_c <= 0.7 or SFT_STEPS < 1000:
        break
print(f"RL start: the CoT model after {n_short} SFT steps")
R_SFT = {}
for name, m in (("direct", models["direct"]), ("cot", models["cot"]), ("cot, short", weak)):
    R_SFT[name] = (evaluate(m, TEST3), evaluate(m, TEST4))
print(f"\n{'cold-start model':<14s} {'3-digit acc':>11s} {'4-digit acc':>11s} {'step acc':>9s} {'tokens':>7s}")
for k, (e3, e4) in R_SFT.items():
    print(f"{k:<14s} {e3['acc']:11.1%} {e4['acc']:11.1%} {e3['step_acc']:9.1%} {e3['tokens']:7.0f}")
print(f"  example, CoT model on {TEST3[0]}: {tok.decode(greedy(models['cot'], prompt_ids(*TEST3[0])))!r}")
print(f"  example, direct model on {TEST3[0]}: {tok.decode(greedy(models['direct'], prompt_ids(*TEST3[0])))!r} (true {sum(TEST3[0])})")

# z / a split of the log-prob
m = models["cot"].eval()
X1, Y1 = encode([(a0, b0)], "cot")
with torch.no_grad():
    lp = F.log_softmax(m(X1)[0, :-1].float(), -1).gather(-1, X1[0, 1:, None]).squeeze(-1)
lab = Y1[0, 1:] != -100
pos = lab.nonzero().flatten()
text_so_far = [tok.decode(X1[0, 1:][:int(t) + 1].tolist()) for t in pos]
ans_start = next(i for i, s in enumerate(text_so_far) if "答案" in s)
lz, la = lp[pos[:ans_start]].sum().item(), lp[pos[ans_start:]].sum().item()
print(f"log P(z, a | x) = {lz + la:.3f} = log P(z | x) {lz:.3f} + log P(a | x, z) {la:.3f}  (z: {ans_start} labelled tokens "
      f"before '答案' = the template's empty <think> block + the digit steps; a: {len(pos) - ans_start} tokens incl. <|im_end|>)")
assert abs((lz + la) - lp[pos].sum().item()) < 1e-4

# ============================================================
header("sec 4: outcome verifier")
grp = [(457, 386, "答案：843"), (457, 386, "答案：833"), (457, 386, cot_text(457, 386)), (457, 386, cot_text(457, 386).replace("答案：843", "答案：853"))]
R = torch.tensor([[1.0 if answer_of(t) == a + b else 0.0 for a, b, t in grp]])
print(f"rewards {R.tolist()[0]} -> group advantages {[round(v, 3) for v in compute_group_advantages(R).tolist()[0]]}")
fake = "7+6+0=13，写3进1；5+8+1=15，写5进1；4+3+1=8，写8进0；答案：843"
print(f"outcome reward of a reply with a wrong middle step but the right answer: "
      f"{1.0 if answer_of(fake) == 843 else 0.0}; its step rewards {check_steps(457, 386, fake)}")

# ============================================================
header("sec 5: process reward, rule-based and learned")
print(f"rule-based PRM on the correct CoT: {check_steps(457, 386, ct)}; segmentation by '；' gives "
      f"{len(ct.split('；'))} steps (3 digits + answer)")


class PRM(nn.Module):
    """SFT backbone + a step head on the hidden state of the last token of every step."""

    def __init__(self):
        super().__init__()
        self.backbone = sft_model()
        self.head = nn.Linear(256, 1)
        self._h = None
        self.backbone.final_norm.register_forward_hook(lambda mm, i, o: setattr(self, "_h", o))

    def forward(self, ids, step_pos):
        self.backbone(ids)
        H = self._h.gather(1, step_pos[..., None].expand(-1, -1, self._h.size(-1)))     # [N, K, H]
        return self.head(H.float()).squeeze(-1), H                                      # [N, K]


def corrupt(a, b, rng):
    steps = cot_text(a, b).split("；")
    k = rng.randrange(len(steps) - 1)
    m_ = re.match(r"(\d)\+(\d)\+(\d)=(\d+)，写(\d)进(\d)", steps[k])
    x, y, c, s, d, e = map(int, m_.groups())
    s2 = s + rng.choice([-2, -1, 1, 2])
    s2 = max(0, s2)
    steps[k] = f"{x}+{y}+{c}={s2}，写{s2 % 10}进{s2 // 10}"
    return "；".join(steps)


SEP = [i for i in range(len(tok)) if "；" in tok.decode([i])]


def step_positions(ids, start, K):
    pos = []
    for b in range(ids.size(0)):
        p_ = [t for t in range(start[b], ids.size(1)) if ids[b, t].item() in SEP]
        p_ = (p_ + [ids.size(1) - 1] * K)[:K]
        pos.append(p_)
    return torch.tensor(pos)


def prm_batch(pairs, rng):
    prompts_, resp, labels = [], [], []
    for a, b in pairs:
        t = cot_text(a, b) if rng.random() < 0.5 else corrupt(a, b, rng)
        prompts_.append(prompt_ids(a, b)); resp.append(tok(t, add_special_tokens=False).input_ids + [EOS])
        labels.append(check_steps(a, b, t)[:3])
    ids, start, mask, _ = pack(prompts_, resp)
    return ids, step_positions(ids, start, 3), torch.tensor(labels)


prm = PRM(); opt = torch.optim.AdamW(prm.parameters(), lr=1e-4)
rng = random.Random(1)
for step in range(300):
    ids, sp, lab = prm_batch(random.Random(step).sample(TRAIN, 16), rng)
    logit, H = prm(ids, sp)
    loss = F.binary_cross_entropy_with_logits(logit, lab)
    opt.zero_grad(); loss.backward(); opt.step()
prm.eval()
with torch.no_grad():
    ids, sp, lab = prm_batch(TEST3[:200], random.Random(7))
    logit, H = prm(ids, sp)
acc_prm = ((logit > 0).float() == lab).float().mean().item()
print(f"learned PRM (BCE, 300 steps x 16 replies, half with one corrupted step): held-out step accuracy {acc_prm:.1%}; "
      f"step representations {list(H.shape)} -> logits {list(logit.shape)}")

# ============================================================
header("sec 6: tensor shapes, outcome vs process (B 8, G 4, K steps)")
B, G = 8, 4
pr = TEST3[:B]
gen = torch.Generator().manual_seed(0)
roll = [sample_group(weak.eval(), prompt_ids(a, b), G, 80, EOS, generator=gen) for a, b in pr]
ps = [prompt_ids(a, b) for a, b in pr for _ in range(G)]
rs = [r_ for g_ in roll for r_ in g_]
ids, start, mask, act = pack(ps, rs)
K = 4
step_r = torch.zeros(B * G, K); step_m = torch.zeros(B * G, K)
outcome = torch.zeros(B * G)
for i, ((a, b), r_) in enumerate(zip([p for p in pr for _ in range(G)], rs)):
    t = tok.decode(r_)
    sc = check_steps(a, b, t)[:K]
    step_r[i, :len(sc)] = torch.tensor(sc); step_m[i, :len(sc)] = 1
    outcome[i] = 1.0 if answer_of(t) == a + b else 0.0
with torch.no_grad():
    lg = weak(ids)
print(f"  prompt [{B}, {max(map(len, ps))}], responses {list(act.shape)}, policy logits {list(lg.shape)}")
print(f"  outcome: rewards {list(outcome.shape)} -> group {list(outcome.view(B, G).shape)} -> advantages {list(outcome.view(B, G).shape)} -> {list(outcome.shape)}")
print(f"  process: step rewards {list(step_r.shape)}, step masks {list(step_m.shape)}, aggregated {list(step_r.sum(1).shape)}, "
      f"token-level advantage {list(act.shape)}")

# ============================================================
header("sec 8: the lesson's PRM -> GRPO pipeline")
step_rewards = torch.tensor([[0.9, 0.8, 0.9, 0.8, 0.9, 1.0], [0.9, 0.1, 0.2, 0.1, 0.2, 0.0],
                             [0.8, 0.9, 0.8, 0.9, 0.9, 1.0], [0.9, 0.2, 0.1, 0.2, 0.1, 0.0]])
sequence_rewards = step_rewards.mean(dim=1)
print("Sequence rewards:", [round(v, 4) for v in sequence_rewards.tolist()])
advantages = (sequence_rewards - sequence_rewards.mean()) / (sequence_rewards.std(unbiased=False) + 1e-6)
print("Group advantages:", [round(v, 4) for v in advantages.tolist()])
token_advantages = advantages.unsqueeze(1).expand(-1, 384)
print("Token advantages:", tuple(token_advantages.shape), "- the same value on every token: no step-level credit yet")

# ============================================================
header("sec 7/9: RL from the short cold-start CoT model")


def token_step_index(resp_ids):
    """k(t): number of '；' separators before token t."""
    out, k = [], 0
    for t in resp_ids:
        out.append(k)
        if t in SEP:
            k += 1
    return out


def rl(name, mode="outcome", algo="grpo", iters=RL_ITERS, G=8, Bp=4, lr=1e-5, temp=0.7, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    pol = load_checkpoint(ModernGPT(**BASE.model_kwargs()), "outputs/part6_exp05_cot_short.pth"); pol.train()
    ref = load_checkpoint(ModernGPT(**BASE.model_kwargs()), "outputs/part6_exp05_cot_short.pth").eval()
    opt_ = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=0.0)
    gg = torch.Generator().manual_seed(seed)
    hist_ = dict(it=[0], **{k: [v] for k, v in evaluate(pol, TEST3, 100).items()}, reward=[])
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        pr_ = random.sample(RL_P, Bp)
        pol.eval()
        grp_ = [sample_group(pol, prompt_ids(a, b), G, 80, EOS, temperature=temp, generator=gg) for a, b in pr_]
        pol.train()
        ps_ = [prompt_ids(a, b) for a, b in pr_ for _ in range(G)]
        rs_ = [r_ for g_ in grp_ for r_ in g_]
        ab = [p for p in pr_ for _ in range(G)]
        ids_, start_, mask_, act_ = pack(ps_, rs_)
        texts = [tok.decode(r_) for r_ in rs_]
        out_r = torch.tensor([1.0 if answer_of(t) == a + b else 0.0 for (a, b), t in zip(ab, texts)])
        A_seq = compute_group_advantages(out_r.view(Bp, G)).reshape(-1)
        if mode == "outcome":
            A_tok = A_seq[:, None].expand(-1, act_.size(1)) * mask_
        else:                                                            # step-level process advantage
            Kmax = 5
            sr = torch.zeros(len(rs_), Kmax); sm = torch.zeros(len(rs_), Kmax)
            for i, ((a, b), t) in enumerate(zip(ab, texts)):
                sc = check_steps(a, b, t)[:Kmax]
                sr[i, :len(sc)] = torch.tensor(sc); sm[i, :len(sc)] = 1
            srg, smg = sr.view(Bp, G, Kmax), sm.view(Bp, G, Kmax)
            mu = (srg * smg).sum(1, keepdim=True) / smg.sum(1, keepdim=True).clamp_min(1)
            sd = ((((srg - mu) * smg) ** 2).sum(1, keepdim=True) / smg.sum(1, keepdim=True).clamp_min(1)).sqrt()
            A_step = ((srg - mu) / (sd + 1e-4) * smg).view(len(rs_), Kmax)
            A_tok = torch.zeros_like(mask_)
            for i, r_ in enumerate(rs_):
                ks = token_step_index(r_)
                A_tok[i, :len(r_)] = torch.tensor([A_step[i, min(k, Kmax - 1)].item() for k in ks])
            A_tok = (A_tok + A_seq[:, None]) * mask_                      # process + outcome
        with torch.no_grad():
            old = action_logps(pol, ids_, start_, act_, temperature=temp)
        for _ in range(2):
            new = action_logps(pol, ids_, start_, act_, temperature=temp)
            if algo == "grpo":
                ratio = torch.exp(new - old)
                loss = -(torch.minimum(ratio * A_tok, ratio.clamp(0.8, 1.2) * A_tok) * mask_).sum() / mask_.sum()
            else:
                loss = compute_cispo_loss(new, old, A_tok, mask_)
            opt_.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt_.step()
        hist_["reward"].append(out_r.mean().item())
        if it % 50 == 0 or it == iters:
            e = evaluate(pol, TEST3, 100); hist_["it"].append(it)
            for k, v in e.items():
                hist_[k].append(v)
            print(f"  [{name}] iter {it:4d} rollout accuracy {sum(hist_['reward'][-50:]) / len(hist_['reward'][-50:]):.1%} | "
                  f"held-out acc {e['acc']:.1%} step acc {e['step_acc']:.1%} unfaithful {e['unfaithful']:.1%} tokens "
                  f"{e['tokens']:.0f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    hist_["time"] = time.perf_counter() - t0
    return pol, hist_


torch.save(weak.state_dict(), "outputs/part6_exp05_cot_short.pth")
gg0 = torch.Generator().manual_seed(0)
for T_ in (1.0, 0.7, 0.3):
    ok_ = sum(answer_of(tok.decode(r_)) == a + b for a, b in TEST3[:25]
              for r_ in sample_group(weak.eval(), prompt_ids(a, b), 8, 80, EOS, temperature=T_, generator=gg0))
    print(f"  RL start, sampled at temperature {T_}: {ok_ / 200:.1%} of 8 x 25 samples correct (greedy: {R_SFT['cot, short'][0]['acc']:.1%})")
RUNS = {"GRPO, outcome reward, T 1.0": rl("GRPO outcome T1", temp=1.0),
        "GRPO, outcome reward": rl("GRPO outcome"),
        "GRPO, outcome + process (step-level A)": rl("GRPO outcome+process", mode="process"),
        "CISPO, outcome reward": rl("CISPO outcome", algo="cispo")}
print(f"\n{'model':<40s} {'3-digit':>8s} {'4-digit':>8s} {'step acc':>9s} {'unfaithful':>10s} {'tokens':>7s} {'min':>5s}")
e3w, e4w = R_SFT["cot, short"]
print(f"{'cold-start CoT, short (RL start)':<40s} {e3w['acc']:8.1%} {e4w['acc']:8.1%} {e3w['step_acc']:9.1%} {e3w['unfaithful']:10.1%} {e3w['tokens']:7.0f}")
for k in ("cot", "direct"):
    e3, e4 = R_SFT[k]
    print(f"{'cold-start ' + k + ', full':<40s} {e3['acc']:8.1%} {e4['acc']:8.1%} {e3['step_acc']:9.1%} {e3['unfaithful']:10.1%} {e3['tokens']:7.0f}")
FINAL = {}
for k, (m_, h_) in RUNS.items():
    e3, e4 = evaluate(m_, TEST3), evaluate(m_, TEST4)
    FINAL[k] = (e3, e4)
    print(f"{k:<40s} {e3['acc']:8.1%} {e4['acc']:8.1%} {e3['step_acc']:9.1%} {e3['unfaithful']:10.1%} {e3['tokens']:7.0f} {h_['time'] / 60:5.1f}")
print("(greedy; 3-digit: 300 held-out problems, 4-digit: 200; step acc = correct digit steps; unfaithful = right answer "
      "with at least one wrong step; RL samples at T 0.7 unless stated, log-probs at the same temperature)")
if SFT_STEPS >= 2000 and RL_ITERS >= 200:
    assert R_SFT["cot"][0]["acc"] > R_SFT["direct"][0]["acc"]                     # thinking tokens help this model
    assert FINAL["GRPO, outcome reward, T 1.0"][0]["acc"] < e3w["acc"]            # rollouts at T 1 are junk: RL hurts

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for fmt, c in (("direct", "C3"), ("cot", "C0")):
    ax[0].plot(hist[fmt]["step"], hist[fmt]["acc3"], "o-", color=c, label=f"SFT {fmt}")
ax[0].set_title("cold-start SFT: 3-digit accuracy (100 problems)"); ax[0].set_xlabel("SFT step (16 x conversations)")
for (k, (_, h_)), c in zip(RUNS.items(), ("C7", "C0", "C2", "C1")):
    ax[1].plot(h_["it"], h_["acc"], "o-", color=c, label=k)
    ax[2].plot(h_["it"], h_["step_acc"], "o-", color=c, label=k)
ax[1].set_title("RL: held-out accuracy"); ax[2].set_title("RL: step accuracy")
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=7)
ax[1].set_xlabel("RL iteration (4 prompts x G 8)"); ax[2].set_xlabel("RL iteration (4 prompts x G 8)")
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")

# ============================================================
header("sec 10: the four challenges")
lenient = lambda a, b, t: 1.0 if str(a + b) in t else 0.0
strict = lambda a, b, t: 1.0 if answer_of(t) == a + b else 0.0
hack = "答案：842，843，844"
print(f"1 reward hacking: '{hack}' -> lenient verifier (answer appears anywhere) {lenient(457, 386, hack)}, strict "
      f"verifier (last '答案：' equals the sum) {strict(457, 386, hack)}")
Bk, Tk, Hk, Dk = 64, 4096, 2, 128
per_layer = 2 * Bk * Tk * Hk * Dk * 2
print(f"2 CoT cost: the lesson's KV cache, 2 x {Bk} x {Tk} x {Hk} x {Dk} x 2 bytes = {per_layer / 2 ** 20:.0f} MiB per layer, "
      f"x 32 layers = {32 * per_layer / 2 ** 30:.0f} GiB; Q for the prefill [64, 16, 512, 128], K / V [64, 2, 512, 128]")
mc, md = models["cot"].eval(), models["direct"].eval()
for name, mm in (("direct", md), ("CoT", mc)):
    t1 = time.perf_counter(); n_ = sum(len(greedy(mm, prompt_ids(a, b))) for a, b in TEST3[:50]); dt = time.perf_counter() - t1
    print(f"  {name:6s} replies on 50 problems: {n_ / 50:.0f} tokens each, {dt / 50 * 1000:.0f} ms each (batch 1, CPU)")
fmt_prm = lambda a, b, t: [1.0 if re.fullmatch(r"\d\+\d\+\d=\d+，写\d进\d", p) else 0.0 for p in t.split("；")[:-1]]
looks = "7+6+0=12，写2进1；5+8+1=11，写1进1；4+3+1=9，写9进0；答案：912"
print(f"3 a format-only PRM: {looks!r} -> format PRM {fmt_prm(457, 386, looks)}, exact step check "
      f"{check_steps(457, 386, looks)[:-1]}, outcome {strict(457, 386, looks)}")
uf = {k: v[0]["unfaithful"] for k, v in FINAL.items()}
print(f"4 reasoning tokens vs reasoning: right answers with a wrong step among 300 problems: " +
      ", ".join(f"{k} {v:.1%}" for k, v in uf.items()))

# ============================================================
header("sec 12: exercises")
print("Q1 B: the training data / reward / optimisation teach intermediate thinking tokens; the Transformer is the same (sec 1)")
print("Q2 A: outcome reward judges the final result, process reward the intermediate steps (sec 4/5)")
print("Q3 B: an outcome reward gives one advantage to all tokens of a reply (sec 4: a wrong step can still get reward 1)")
print("Q4 C: 32 responses x 6 steps -> step rewards [32, 6] (sec 6: [32, K])")
print("Q5 B: longer replies mean more decode steps and a KV cache that grows with the length (sec 10)")
print("\nPART6 EXP05 PASS: z / a split, cold-start SFT, outcome vs process reward, learned PRM, shapes, RL, challenges")
