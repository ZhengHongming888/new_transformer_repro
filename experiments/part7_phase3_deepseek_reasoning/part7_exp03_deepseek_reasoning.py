"""Part 7 Phase 3 / Experiment 03: DeepSeek reasoning training, MiniDeepSeek-R0 (R1-Zero style) -> MiniDeepSeek-R1.

Source: docs/english/part7_phase03_deepseek_reasoning.md (Chinese: docs/chinese/part7_phase03_deepseek_reasoning.md).
Needs: outputs/minigpt_sft.pth (part3_exp02). Uses: minigpt/reasoning.py (R1AdditionTask: the Phase 05 problems in
DeepSeek-R1's <think> ... </think> <answer> ... </answer> format), minigpt/rl_pipeline.py (rollout / GRPO update).
The model is the dense MiniGPT: Track A trains reasoning on an unchanged architecture first (Phase 01).

    sec 2   next-token prediction has no verifier: does the SFT model prefer 17 x 23 = 391 over 381?
    sec 3   policy, trajectory, reward: log P(y|x) = sum of token log-probs; a math verifier; a sandboxed code verifier
            (pass rate, exception, timeout)
    sec 4   R1-Zero: rule-based accuracy + format rewards, additive vs strict; direct RL from the base model on 3-digit
            sums (no signal) and on 1-digit sums with a lenient and a strict verifier (reward hacking)
    sec 5   the GRPO tensor flow of the lesson, zero-signal groups, mixed-group share vs the model's accuracy
    sec 6/7 the R1 pipeline: cold-start SFT -> GRPO -> rejection sampling (1000 x 8) -> SFT v2 -> final RL, against
            cold start only, rejection-sampling fine-tuning without RL, and the lesson's experiment-1 hyper-parameters
    sec 8   cost: rollout tokens, the [64, 2048, 6400] logits tensor, response-only chunked log-probs (equal, smaller),
            where the time goes
    sec 9   the monitoring metrics of the lesson for one GRPO run
"""

import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, CKPT, load_checkpoint  # noqa: E402
from minigpt.grpo import compute_group_advantages, sample_group  # noqa: E402
from minigpt.ppo import action_logps, pack  # noqa: E402
from minigpt.reasoning import R1AdditionTask  # noqa: E402
from minigpt.rl_pipeline import rollout, token_advantages, update  # noqa: E402
from minigpt.sft_runner import train_sft  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
assert os.path.exists(CKPT["sft"])
RL_ITERS = int(os.environ.get("RL_ITERS", 300))
COLD_STEPS = int(os.environ.get("COLD_STEPS", 160))
N_RS = int(os.environ.get("N_RS", 1000))
FIG = "docs/figures/part7_exp03_deepseek_reasoning.png"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained("data/minimind")
task = R1AdditionTask(tok)
EOS = task.eos


def base():
    return load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"])


def chat_prompt(q):                                                          # MiniMind's own generation prompt
    return tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)).input_ids


@torch.no_grad()
def seq_logp(model, prompt, reply):
    ids = torch.tensor([prompt + reply])
    lp = F.log_softmax(model(ids)[0, :-1].float(), -1).gather(-1, ids[0, 1:, None]).squeeze(-1)
    return lp[len(prompt) - 1:]


# ============================================================
header("sec 1: three models")
v3 = json.load(open("experiments/part7_phase1_architecture/configs/deepseek_v3_config.json"))
r1 = json.load(open("experiments/part7_phase1_architecture/configs/deepseek_r1_config.json"))
print(f"DeepSeek-V3-Base -> R1-Zero (direct RL) and -> R1 (cold start + RL + rejection sampling + SFT + RL): one "
      f"architecture (configs differ only in {[k for k in v3 if v3[k] != r1.get(k)]}, Phase 01)")

# ============================================================
header("sec 2: next-token prediction has no verifier")
m0 = base().eval()
p = chat_prompt("What is 17 × 23?")
lp_r, lp_w = seq_logp(m0, p, tok("17 × 23 = 391.", add_special_tokens=False).input_ids), \
    seq_logp(m0, p, tok("17 × 23 = 381.", add_special_tokens=False).input_ids)
print(f"Part 3 SFT model, prompt 'What is 17 × 23?': log P('17 × 23 = 391.') = {lp_r.sum():.2f}, "
      f"log P('17 × 23 = 381.') = {lp_w.sum():.2f}")
rng = random.Random(0)
prefer = n_ = 0
gaps = []
for _ in range(200):
    a, b = rng.randint(11, 99), rng.randint(11, 99)
    wrong = a * b + rng.choice([-10, 10, -1, 1, -100, 100])
    pp = chat_prompt(f"What is {a} × {b}?")
    r_ = seq_logp(m0, pp, tok(f"{a} × {b} = {a * b}.", add_special_tokens=False).input_ids).sum().item()
    w_ = seq_logp(m0, pp, tok(f"{a} × {b} = {wrong}.", add_special_tokens=False).input_ids).sum().item()
    prefer += r_ > w_; n_ += 1; gaps.append(r_ - w_)
print(f"200 random 2-digit products, correct vs a near miss (±1 / ±10 / ±100): the model prefers the correct reply in "
      f"{prefer / n_:.1%}; mean log-prob gap {sum(gaps) / len(gaps):+.2f} nats -> a language model scores plausibility, "
      f"not correctness")

# ============================================================
header("sec 3: policy, trajectory, reward")
a0, b0 = 457, 386
y0 = task.r1_text(a0, b0)
y_ids = tok(y0, add_special_tokens=False).input_ids
lp_tok = seq_logp(m0, task.prompt_ids(a0, b0), y_ids)
print(f"trajectory y = {y0!r}: {len(y_ids)} actions a_t = y_t, states s_t = (x, y_<t); "
      f"log P(y|x) = sum_t log pi(a_t|s_t) = {lp_tok.sum():.2f} (base model: it has never seen this format)")
for t in (y0, y0.replace("843", "833"), "答案：843", "<think>\nI will solve this carefully.\n</think>\n\n<answer>999</answer>"):
    print(f"  math verifier: {t[-40:]!r:46s} extracted {task.answer_of(t)}, accuracy {task.accuracy(a0, b0, t):.0f}, "
          f"format {task.format_ok(t):.0f}")


def code_verifier(code, tests, timeout=2.0):
    """Run the candidate in a separate Python process with a timeout; reward = share of passed tests."""
    prog = code + "\nimport sys\nok = 0\n" + "".join(f"try:\n    ok += ({t})\nexcept Exception:\n    pass\n" for t in tests) + \
        "print(ok)\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog)
    try:
        out = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=timeout)
        return (int(out.stdout.strip() or 0) / len(tests), "ok") if out.returncode == 0 else (0.0, "crash")
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"
    finally:
        os.unlink(f.name)


tests = ["add(1, 2) == 3", "add(-5, 5) == 0", "add(457, 386) == 843"]
for name, code in (("correct", "def add(a, b):\n    return a + b"), ("off by one", "def add(a, b):\n    return a + b + (a > 100)"),
                   ("raises", "def add(a, b):\n    raise ValueError"), ("infinite loop", "def add(a, b):\n    while True: pass"),
                   ("syntax error", "def add(a, b) return a + b")):
    t0 = time.perf_counter(); r_, st = code_verifier(code, tests)
    print(f"  code verifier, {name:14s}: reward {r_:.3f} ({st}, {time.perf_counter() - t0:.2f} s)")

# ============================================================
header("sec 4: R1-Zero: rule-based rewards and direct RL from the base model")
examples = [("correct, valid format", y0), ("correct, no format", "答案：843"),
            ("wrong, valid format (the lesson's 999)", "<think>\nI will solve this carefully.\n</think>\n\n<answer>999</answer>"),
            ("wrong, no format", "答案：833")]
print(f"  {'response':40s} {'accuracy':>8s} {'format':>6s} {'acc + format':>12s} {'strict':>6s}")
for name, t in examples:
    acc, fm = task.accuracy(a0, b0, t), task.format_ok(t)
    print(f"  {name:40s} {acc:8.0f} {fm:6.0f} {acc + fm:12.0f} {task.verify(a0, b0, t):6.0f}")


def lenient_1d(a, b, t):
    """Answer appears anywhere in the reply (after the think block)."""
    return 1.0 if str(a + b) in re.findall(r"\d+", t.split("</think>")[-1]) else 0.0


def strict_1d(a, b, t):
    """The reply (after the think block) contains exactly one number and it is the sum."""
    nums = re.findall(r"\d+", t.split("</think>")[-1])
    return 1.0 if nums == [str(a + b)] else 0.0


def grpo_run(name, policy, pairs_pool, prompt_fn, reward_fn, iters, G=8, Bp=4, lr=1e-5, temp=0.7, beta=0.0, max_new=80,
             eval_fn=None, eval_every=50, seed=0, log=True):
    """Phase 05 / 06 GRPO on rl_pipeline, with the lesson's monitoring metrics."""
    torch.manual_seed(seed); rnd = random.Random(seed)
    ref = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"]).eval()
    ref.load_state_dict(policy.state_dict())
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    gg = torch.Generator().manual_seed(seed)
    M = {k: [] for k in ("reward", "mixed", "len", "kl", "entropy", "clip", "group_acc")}
    h = dict(it=[0], ev=[eval_fn(policy)] if eval_fn else [])
    T = dict(sample=0.0, reward=0.0, logps=0.0, train=0.0)
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        pr = rnd.sample(pairs_pool, Bp)
        b = rollout(policy, [prompt_fn(a, c) for a, c in pr], G, max_new, EOS,
                    lambda i, r: reward_fn(*pr[i], tok.decode(r)), temperature=temp, generator=gg, ref=ref)
        for k in ("sample", "reward", "logps"):
            T[k] += b.timing[k]
        with torch.no_grad():
            _, ent = action_logps(policy, b.ids, b.start, b.actions, return_entropy=True, temperature=temp)
        st = update(policy, opt, b, "grpo", token_advantages(b), epochs=2, temperature=temp, beta=beta)
        T["train"] += st["train_time"]
        m = b.action_mask
        M["reward"].append(b.rewards.mean().item()); M["mixed"].append((b.rewards.std(1) > 0).float().mean().item())
        M["len"].append(m.sum(1).mean().item()); M["clip"].append(st["clip"])
        M["kl"].append(((b.old_logps - b.ref_logps) * m).sum(1).mean().item())
        M["entropy"].append(((ent * m).sum() / m.sum()).item())
        if eval_fn and (it % eval_every == 0 or it == iters):
            h["it"].append(it); h["ev"].append(eval_fn(policy))
            if log:
                w = lambda k: sum(M[k][-eval_every:]) / len(M[k][-eval_every:])
                e = h["ev"][-1]
                print(f"  [{name}] iter {it:4d} reward {w('reward'):.3f} mixed groups {w('mixed'):.0%} len {w('len'):.0f} "
                      f"KL/seq {w('kl'):.2f} entropy {w('entropy'):.2f} clip {w('clip'):.2%} | held-out "
                      + " ".join(f"{k} {v:.1%}" if k != "tokens" else f"{k} {v:.0f}" for k, v in e.items())
                      + f" ({time.perf_counter() - t0:.0f} s)", flush=True)
    h["M"] = M; h["T"] = T; h["time"] = time.perf_counter() - t0
    return policy, h


R0 = {}
# (a) 3-digit sums, R1 format, strict and additive reward, straight from the base model
ev3 = lambda m: {k: v for k, v in task.evaluate(m, task.test3, 100).items() if k in ("acc", "fmt")}
for rname, rf in (("strict", task.verify), ("acc + format", lambda a, b, t: task.accuracy(a, b, t) + task.format_ok(t))):
    _, h = grpo_run(f"R1-Zero 3-digit, {rname}", base(), task.rl, task.prompt_ids, rf, min(50, RL_ITERS), temp=1.0,
                    eval_fn=ev3, eval_every=min(50, RL_ITERS))
    R0[f"3-digit, {rname}"] = h
    print(f"  R1-Zero on 3-digit sums, {rname} reward: mean rollout reward {sum(h['M']['reward']) / len(h['M']['reward']):.4f}, "
          f"groups with any signal {sum(h['M']['mixed']) / len(h['M']['mixed']):.1%} -> held-out acc "
          f"{h['ev'][-1]['acc']:.1%}, format {h['ev'][-1]['fmt']:.1%}")
# (b) 1-digit sums with MiniMind's own prompt (empty think block pre-filled): lenient vs strict verifier
ONE = [(a, b) for a in range(1, 10) for b in range(1, 10)]
p1 = lambda a, b: chat_prompt(f"{a}+{b}等于多少？")


@torch.no_grad()
def eval_1d(m, temp=None):
    m.eval(); ok_l = ok_s = multi = toks = 0
    for a, b in ONE:
        t = tok.decode(task.greedy(m, p1(a, b), 40))
        ok_l += lenient_1d(a, b, t); ok_s += strict_1d(a, b, t); toks += len(tok(t, add_special_tokens=False).input_ids)
        multi += len(re.findall(r"\d+", t)) >= 3
    m.train()
    return dict(lenient=ok_l / 81, strict=ok_s / 81, many_numbers=multi / 81, tokens=toks / 81)


e_base = eval_1d(base())
print(f"base model on all 81 one-digit sums (greedy): lenient {e_base['lenient']:.1%}, strict {e_base['strict']:.1%}, "
      f"replies with >= 3 numbers {e_base['many_numbers']:.1%}, {e_base['tokens']:.0f} tokens")
R0_1D = {}
for rname, rf in (("lenient: sum appears anywhere", lenient_1d), ("strict: exactly one number, the sum", strict_1d)):
    m_, h = grpo_run(f"R1-Zero 1-digit, {rname.split(':')[0]}", base(), ONE, p1, rf, min(150, RL_ITERS), temp=1.0, max_new=40,
                     eval_fn=eval_1d, eval_every=min(50, RL_ITERS))
    R0_1D[rname] = h
    print(f"  example after RL ({rname.split(':')[0]}): 3+5 -> {tok.decode(task.greedy(m_, p1(3, 5), 40))!r}")

# ============================================================
header("sec 5: the GRPO tensor flow")
B_, G_, Tp, Tr, V = 8, 4, 128, 384, 6400
print(f"lesson: B {B_}, G {G_}, T_prompt {Tp}, T_response {Tr}: N = {B_ * G_}; X [{B_}, {Tp}] -> repeated [{B_ * G_}, {Tp}]; "
      f"Y [{B_ * G_}, {Tr}]; input [{B_ * G_}, {Tp + Tr}]; logits [{B_ * G_}, {Tp + Tr}, {V}]; new / old log p [{B_ * G_}, {Tr}]; "
      f"R [{B_}, {G_}] -> mu, sigma [{B_}, 1] -> A [{B_}, {G_}] -> [{B_ * G_}] -> A_token [{B_ * G_}, {Tr}] -> ratio "
      f"[{B_ * G_}, {Tr}] -> loss []")
for r_ in ([0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 1, 0]):
    print(f"  rewards {r_} -> advantages {[round(v, 3) for v in compute_group_advantages(torch.tensor([r_], dtype=torch.float)).tolist()[0]]}")
print("  share of groups with a learning signal if each of G samples is right with probability p: 1 - p^G - (1-p)^G")
for pp_ in (0.01, 0.1, 0.5, 0.9, 0.99):
    print(f"    p {pp_:4.2f}: G 4 {1 - pp_ ** 4 - (1 - pp_) ** 4:6.1%}   G 8 {1 - pp_ ** 8 - (1 - pp_) ** 8:6.1%}")

# ============================================================
header("sec 6/7: the R1 pipeline on 3-digit sums")
EV = lambda m: task.evaluate(m, task.test3, 100)


@torch.no_grad()
def full_eval(m):
    e3, e4 = task.evaluate(m, task.test3), task.evaluate(m, task.test4)
    m.eval(); gg = torch.Generator().manual_seed(0); p1_ = p8 = 0.0
    for a, b in task.test3[:100]:
        c = sum(task.verify(a, b, tok.decode(r)) for r in sample_group(m, task.prompt_ids(a, b), 8, 90, EOS, temperature=0.7, generator=gg))
        p1_ += c / 8; p8 += c > 0
    m.train()
    return dict(acc=e3["acc"], fmt=e3["fmt"], step_acc=e3["step_acc"], tokens=e3["tokens"], acc4=e4["acc"], pass1=p1_ / 100, pass8=p8 / 100)


STAGE = {}
STAGE["base: Part 3 SFT"] = full_eval(base())
t_cs = time.perf_counter()
Xc, Yc = task.encode(task.train)
cold, _ = train_sft("cold start SFT", base(), Xc, Yc, 3e-4, COLD_STEPS, bs=16, log_every=COLD_STEPS)
t_cs = time.perf_counter() - t_cs
cold_sd = {k: v.clone() for k, v in cold.state_dict().items()}
STAGE[f"cold start: R1-format CoT SFT, {COLD_STEPS} steps"] = full_eval(cold)


def from_cold():
    m = base(); m.load_state_dict(cold_sd); return m


pol_a, H_A = grpo_run("model A: lr 1e-5, G 8", from_cold(), task.rl, task.prompt_ids, task.verify, RL_ITERS, eval_fn=EV)
STAGE["+ GRPO, lr 1e-5, G 8 (model A)"] = full_eval(pol_a)
LESSON = dict(G=4, Bp=8, lr=1e-6, beta=0.01, max_new=128)                 # the lesson's experiment-1 settings
pol_l, H_L = grpo_run("lesson config: lr 1e-6, beta 0.01, G 4", from_cold(), task.rl, task.prompt_ids, task.verify, RL_ITERS,
                      eval_fn=EV, **LESSON)
STAGE["+ GRPO, lesson config (lr 1e-6, beta 0.01, G 4) (model L)"] = full_eval(pol_l)


def rejection_sample(model, pairs, n=8, temp=0.7, seed=3, steps_ok=False):
    """Keep correct answers in a valid format, duplicates removed; steps_ok=True also requires every digit step right."""
    model.eval(); gg = torch.Generator().manual_seed(seed)
    kept, gen, right, fmt_ok, per_problem = [], 0, 0, 0, []
    t0 = time.perf_counter()
    for a, b in pairs:
        rs = sample_group(model, task.prompt_ids(a, b), n, 90, EOS, temperature=temp, generator=gg)
        texts = [tok.decode(r[:-1] if r and r[-1] == EOS else r) for r in rs]
        gen += len(texts); right += sum(task.accuracy(a, b, t) for t in texts); fmt_ok += sum(task.format_ok(t) for t in texts)
        good = sorted({t for t in texts if task.verify(a, b, t) and task.format_ok(t)
                       and (not steps_ok or min(task.check_steps(a, b, t) or [0]) == 1)})
        per_problem.append(len(good))
        kept += [(a, b, t) for t in good]
    model.train()
    return kept, dict(generated=gen, correct=right, format=fmt_ok, kept=len(kept), problems=len(pairs),
                      solved=sum(c > 0 for c in per_problem), time=time.perf_counter() - t0,
                      steps_wrong=sum(1 for a, b, t in kept if min(task.check_steps(a, b, t) or [1]) == 0))


RS_PAIRS = task.rl[-N_RS:]
kept_a, rs_a = rejection_sample(pol_a, RS_PAIRS)
print(f"rejection sampling from model A with the lesson's filter (correct + format): {rs_a['problems']} problems x 8 = "
      f"{rs_a['generated']:,} samples; correct {rs_a['correct']:,.0f}, valid format {rs_a['format']:,.0f}; kept (duplicates "
      f"removed) {rs_a['kept']:,} from {rs_a['solved']} solved problems, {rs_a['steps_wrong']} of them with a wrong digit step "
      f"({rs_a['time']:.0f} s)")


def sft_on(kept, start_sd, name, epochs=2):
    m = base()
    if start_sd is not None:
        m.load_state_dict(start_sd)
    if not kept:
        return m, 0
    X_, Y_ = task.encode_texts(kept)
    steps = max(1, epochs * len(X_) // 16)
    m, _ = train_sft(name, m, X_, Y_, 3e-4, steps, bs=16, log_every=steps)
    return m, steps


v2a, st_v2a = sft_on(kept_a, None, "SFT v2 (base + model A samples)")
STAGE["SFT v2: base + model A samples (lesson filter)"] = full_eval(v2a)
RS2 = task.rl[-3 * N_RS:-N_RS]
kept_q, rs_q = rejection_sample(pol_l, RS2, steps_ok=True)
print(f"rejection sampling from model L with a quality filter (correct + format + every step right): {rs_q['problems']} "
      f"problems x 8 = {rs_q['generated']:,}; correct {rs_q['correct']:,.0f}; kept {rs_q['kept']:,} from {rs_q['solved']} "
      f"problems ({rs_q['time']:.0f} s)")
v2, st_v2 = sft_on(kept_q, None, "SFT v2 (base + model L samples, quality filter)", epochs=3)
STAGE["SFT v2: base + model L samples (quality filter)"] = full_eval(v2)
r1m, H_F = grpo_run("final RL", v2, task.rl, task.prompt_ids, task.verify, max(1, RL_ITERS // 2), eval_fn=EV, **LESSON)
STAGE["MiniDeepSeek-R1: SFT v2 + final GRPO (lesson config)"] = full_eval(r1m)
kept_c, rs_c = rejection_sample(from_cold(), RS_PAIRS)
print(f"rejection sampling from the cold-start model (no RL): {rs_c['generated']:,} samples, correct {rs_c['correct']:,}, kept "
      f"{rs_c['kept']:,} from {rs_c['solved']} problems ({rs_c['time']:.0f} s)")
rft, st_rft = sft_on(kept_c, cold_sd, "RFT (cold start + its own correct samples)")
STAGE["RFT: cold start + SFT on its own correct samples (no RL)"] = full_eval(rft)

print(f"\n{'stage':60s} {'3-digit':>7s} {'format':>6s} {'steps':>6s} {'pass@1':>6s} {'pass@8':>6s} {'4-digit':>7s} {'tokens':>6s}")
for k, e in STAGE.items():
    print(f"{k:60s} {e['acc']:7.1%} {e['fmt']:6.1%} {e['step_acc']:6.1%} {e['pass1']:6.1%} {e['pass8']:6.1%} {e['acc4']:7.1%} {e['tokens']:6.0f}")
print(f"(greedy on 300 held-out 3-digit / 200 4-digit problems; pass@k: 8 samples at T 0.7 on 100 problems; strict reward = "
      f"right answer in a valid <think> / <answer> format; cold start {t_cs:.0f} s; SFT v2 {st_v2} steps on {len(kept_q):,} "
      f"samples (quality filter; lesson filter {st_v2a} steps on {len(kept_a):,}); RFT {st_rft} steps on {len(kept_c):,})")

# ============================================================
header("sec 8: cost")
print(f"rollout: B 8 x G 8 = 64 responses x 2,048 tokens = {64 * 2048:,} generated tokens per iteration")
n_el = 64 * 2048 * 6400
print(f"full logits [64, 2048, 6400] = {n_el:,} elements = {n_el * 2 / 2**30:.4f} GiB in bf16, {n_el * 4 / 2**30:.3f} GiB in fp32")


def chunked_logps(model, ids, start, actions, temperature=1.0, rows=8):
    """log pi of the response tokens only: run the trunk once, apply the LM head to the response positions in row chunks."""
    x = model.token_embedding(ids)
    pos = torch.arange(ids.size(1))
    for blk in model.blocks:
        x = blk(x, pos)
    x = model.final_norm(x)                                                     # [N, L, C]
    idx = (start[:, None] - 1 + torch.arange(actions.size(1))[None]).clamp(max=ids.size(1) - 1)
    hr = x.gather(1, idx[..., None].expand(-1, -1, x.size(-1)))                 # [N, R, C]
    out = []
    for i in range(0, hr.size(0), rows):
        lg = model.lm_head(hr[i:i + rows]).float() / temperature                # [rows, R, V]
        out.append(F.log_softmax(lg, -1).gather(-1, actions[i:i + rows, :, None]).squeeze(-1))
    return torch.cat(out)


bb = rollout(cold, [task.prompt_ids(a, b) for a, b in task.test3[:8]], 8, 90, EOS, lambda i, r: 0.0, temperature=0.7,
             generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    full = action_logps(cold, bb.ids, bb.start, bb.actions, temperature=0.7)
    ch = chunked_logps(cold, bb.ids, bb.start, bb.actions, temperature=0.7)
N_, L_ = bb.ids.shape
R_ = bb.actions.size(1)
print(f"this batch: ids [{N_}, {L_}], responses [{N_}, {R_}]: full logits [{N_}, {L_}, 6400] = {N_ * L_ * 6400 * 4 / 2**20:.1f} MiB "
      f"fp32; response-only in chunks of 8 rows [8, {R_}, 6400] = {8 * R_ * 6400 * 4 / 2**20:.1f} MiB; stored old log-probs "
      f"[{N_}, {R_}] = {N_ * R_ * 4 / 1024:.1f} KiB; max |diff| {(full - ch).abs().max().item():.1e}")
assert (full - ch).abs().max() < 1e-4
T = H_A["T"]; tot = sum(T.values())
print("time of the model-A GRPO run: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in T.items()) + f" of {tot / 60:.1f} min; "
      f"mean response {sum(H_A['M']['len']) / len(H_A['M']['len']):.0f} tokens")

# ============================================================
header("sec 9: monitoring one GRPO run (model A, means over 50-iteration windows)")
M = H_A["M"]
print(f"{'iters':>9s} {'reward':>7s} {'mixed':>6s} {'length':>6s} {'KL/seq':>6s} {'entropy':>7s} {'clip':>6s}")
for s in range(0, RL_ITERS, max(1, RL_ITERS // 6)):
    w = lambda k: sum(M[k][s:s + RL_ITERS // 6]) / max(1, len(M[k][s:s + RL_ITERS // 6]))
    print(f"{s + 1:4d}-{min(RL_ITERS, s + RL_ITERS // 6):4d} {w('reward'):7.3f} {w('mixed'):6.0%} {w('len'):6.1f} {w('kl'):6.2f} "
          f"{w('entropy'):7.3f} {w('clip'):6.2%}")
if RL_ITERS >= 200:
    assert STAGE["+ GRPO, lr 1e-5, G 8 (model A)"]["pass1"] > STAGE[f"cold start: R1-format CoT SFT, {COLD_STEPS} steps"]["pass1"]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump(dict(STAGE=STAGE, A=H_A, L=H_L, F=H_F, R0_1D=R0_1D, rs_a=rs_a, rs_q=rs_q, rs_c=rs_c), f_)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for (name, h), c in ((("model A: lr 1e-5, G 8", H_A), "C0"), (("model L: lesson config", H_L), "C7"), (("final RL from SFT v2", H_F), "C3")):
    ax[0].plot(h["it"], [e["acc"] for e in h["ev"]], "o-", color=c, label=name)
ax[0].set_xlabel("GRPO iteration"); ax[0].set_ylabel("held-out greedy accuracy (100)"); ax[0].set_title("R1 pipeline: RL stages"); ax[0].legend(fontsize=7)
for (name, h), c in zip(R0_1D.items(), ("C1", "C2")):
    ax[1].plot(h["it"], [e["strict"] for e in h["ev"]], "o-", color=c, label=f"{name.split(':')[0]}: strict accuracy")
    ax[1].plot(h["it"], [e["many_numbers"] for e in h["ev"]], "x--", color=c, label=f"{name.split(':')[0]}: replies with >= 3 numbers")
ax[1].set_xlabel("GRPO iteration"); ax[1].set_title("R1-Zero on 1-digit sums (81 problems)"); ax[1].legend(fontsize=7)
names = list(STAGE)
short = ["base", "cold start", "+GRPO A", "+GRPO L", "v2 (A)", "v2 (L)", "R1", "RFT"]
ax[2].bar(range(len(names)), [STAGE[k]["acc"] for k in names], color="C0", label="greedy")
ax[2].plot(range(len(names)), [STAGE[k]["pass8"] for k in names], "ko", label="pass@8")
ax[2].set_xticks(range(len(names))); ax[2].set_xticklabels(short[:len(names)], fontsize=8, rotation=15)
ax[2].set_title("3-digit accuracy by stage"); ax[2].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
print("\nPART7 EXP03 PASS: LM has no verifier, math / code verifiers, R1-Zero rewards and direct RL, GRPO tensor flow, "
      "cold start -> GRPO -> rejection sampling -> SFT v2 -> final RL, RFT, cost, monitoring")
