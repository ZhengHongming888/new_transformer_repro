"""Re-draw the experiment curves used in the book from the result logs, sized for the 5.25in text width.

Every figure is drawn at a width of 6.3in and scaled to the text width, so 8.5pt fonts print at about 7pt.
Panels carry letters (a), (b), ... that the captions refer to. Per-iteration RL curves (GRPO, CISPO) come
from the *_hist.json files that the experiment scripts write next to their own figures.
"""
import re, os, json, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(R, "book", "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 6.5, "legend.framealpha": 0.85, "figure.dpi": 200,
                     "lines.linewidth": 1.3, "lines.markersize": 3})
W = 6.3

def parse(log, pat):
    d = collections.OrderedDict()
    for l in open(os.path.join(R, "result_logs", log), encoding="utf-8"):
        m = re.search(pat, l)
        if m:
            g = m.groupdict(); name = g.pop("name").strip()
            d.setdefault(name, []).append({k: float(v) for k, v in g.items()})
    return d

def rename(n):
    return (n.replace(" (lesson)", " (baseline)").replace("lesson A init", "0.01 N(0,1) A init"))

def titles(ax, ts, xlabel=None):
    for i, (a, t) in enumerate(zip(ax, ts)):
        a.set_title(f"({chr(97 + i)}) {t}"); a.grid(alpha=0.3)
        if xlabel: a.set_xlabel(xlabel)

def bottom_legend(fig, ax, ncol=3, rect_b=0.16, **kw):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, **kw)
    fig.tight_layout(pad=0.4, w_pad=1.0, h_pad=0.8, rect=(0, rect_b, 1, 1))

def save(fig, name, tight=True):
    if tight:
        fig.tight_layout(pad=0.4, w_pad=1.0, h_pad=0.8)
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)
    print("wrote", name)

sm = lambda x, k=20: [sum(x[max(0, i - k):i + 1]) / len(x[max(0, i - k):i + 1]) for i in range(len(x))]

# ---------- part3_exp02: SFT learning-rate study
d = parse("part3_exp02_sft_training.log", r"\[(?P<name>[^\]]+)\] step\s+(?P<step>\d+) lr \S+ train \S+\s+SFT val (?P<sft>[\d.]+)\s+pretrain val (?P<pre>[\d.]+)")
lab = {"base 5e-5": "from base, lr 5e-5", "base 3e-4": "from base, lr 3e-4", "base 1e-5": "from base, lr 1e-5", "scratch 3e-4": "random init, lr 3e-4"}
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
for (k, v), c in zip(d.items(), ("C0", "C3", "C2", "C7")):
    v = ([{"step": 0, "sft": 5.078, "pre": 3.822}] if k.startswith("base") else []) + v
    for i, key in enumerate(("sft", "pre")):
        ax[i].plot([x["step"] for x in v], [x[key] for x in v], "o-", color=c, label=lab.get(k, k))
ax[1].axhline(3.822, color="grey", ls=":", lw=1)
titles(ax, ("SFT validation loss", "pretraining validation loss"), "SFT step (batch 8 x 512)")
ax[0].legend()
save(fig, "sft_lr_study.png")

# ---------- part4_exp01: LoRA runs
d = parse("part4_exp01_lora.log", r"\[(?P<name>[^\]]+)\] step\s+(?P<step>\d+) lr \S+ SFT val (?P<sft>[\d.]+)\s+pretrain val (?P<pre>[\d.]+)")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
for (k, v), c in zip(d.items(), ("C0", "C1", "C2", "C3", "C4", "C5")):
    v = [{"step": 0, "sft": 5.078, "pre": 3.822}] + v
    for i, key in enumerate(("sft", "pre")):
        ax[i].plot([x["step"] for x in v], [x[key] for x in v], "o-", color=c, label=rename(k))
ax[0].axhline(1.975, color="k", ls="--", lw=1, label="full fine-tuning (final)")
ax[1].axhline(4.803, color="k", ls="--", lw=1)
titles(ax, ("SFT validation loss", "pretraining validation loss"), "SFT step (batch 8 x 512)")
fig.set_size_inches(W, 3.2); bottom_legend(fig, ax[0], ncol=3, rect_b=0.17)
save(fig, "lora_runs.png", tight=False)

# ---------- part4_exp03: distillation runs
d = parse("part4_exp03_distillation.log", r"\[(?P<name>[^\]]+)\] step\s+(?P<step>\d+) val CE (?P<ce>[\d.]+) KL\(T\|\|S\) (?P<kl>[\d.]+)")
fig, ax = plt.subplots(1, 2, figsize=(W, 3.0))
for (k, v), c in zip(d.items(), ("k", "C0", "C1", "C2", "C3", "C4", "C5", "C7", "C6")):
    ls = "--" if k.startswith("1k") else "-"
    for i, key in enumerate(("ce", "kl")):
        ax[i].plot([x["step"] for x in v], [x[key] for x in v], ls, marker="o", color=c, label=rename(k))
ax[0].axhline(1.976, color="grey", ls=":", lw=1, label="teacher")
titles(ax, ("student validation CE", "KL(teacher || student), validation"), "step (batch 8 x 512)")
fig.set_size_inches(W, 3.4); bottom_legend(fig, ax[0], ncol=3, rect_b=0.2)
save(fig, "distill_runs.png", tight=False)

# ---------- part4_exp02: MoE pretraining
d = parse("part4_exp02_moe.log", r"\[(?P<name>[^\]]+)\] step\s+(?P<step>\d+) train \S+ aux \S+ held-out (?P<val>[\d.]+)")
sh = collections.OrderedDict()
for l in open(os.path.join(R, "result_logs", "part4_exp02_moe.log"), encoding="utf-8"):
    m = re.match(r"\s+(.+): load share per expert, layer 0 \[(.+)\], layer 3 \[(.+)\]", l)
    if m:
        sh[m.group(1)] = [[float(x) for x in m.group(i).split(",")] for i in (2, 3)]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.7))
for (k, v), c in zip(d.items(), ("k", "C0", "C3", "C7", "C2")):
    ax[0].plot([x["step"] for x in v], [x["val"] for x in v], "o-", color=c, label=k)
bc = {"MoE 8 x d_ff 512, top-2, aux 0.01": "C0", "MoE 8 x d_ff 512, top-2, no aux": "C3",
      "MoE 8 x d_ff 1024, top-1, no router grad": "C7", "MoE 8 x d_ff 1024, top-1, ST + aux 0.01": "C2"}
for j, (k, (l0, l3)) in enumerate(sh.items()):
    s = sorted([(a + b) / 2 for a, b in zip(l0, l3)], reverse=True)
    ax[1].bar([e + j * 0.2 - 0.3 for e in range(8)], s, width=0.2, color=bc.get(k), label=k)
ax[1].axhline(1 / 8, color="grey", ls=":", lw=1)
titles(ax, ("held-out pretraining loss", "expert load share, sorted"))
ax[0].set_xlabel("step (batch 8 x 512)"); ax[1].set_xlabel("expert rank (busiest first)")
ax[0].legend()
save(fig, "moe_runs.png")

# ---------- part5_exp05: the four deployed models
names = ["dense (full FT)", "LoRA (merged)", "MoE (upcycled)", "student (distilled)"]
rows = {}
for l in open(os.path.join(R, "result_logs", "part5_exp05_evaluation.log"), encoding="utf-8"):
    for key in ("total params", "active params / token", "SFT val loss", "decode TPOT batch 1"):
        if l.startswith(key) and key not in rows:
            rows[key] = [float(x) for x in re.findall(r"(\d+\.\d+)", l[len(key):])][:4]
base = 5.078
fig, ax = plt.subplots(1, 3, figsize=(W, 2.5))
cols = ["C0", "C1", "C2", "C3"]
short = ["dense", "LoRA", "MoE", "student"]
ax[0].bar(short, rows["SFT val loss"], color=cols); ax[0].axhline(base, ls=":", color="grey")
ax[1].bar(short, rows["total params"], color=cols, alpha=0.35); ax[1].bar(short, rows["active params / token"], color=cols)
ax[2].bar(short, rows["decode TPOT batch 1"], color=cols)
titles(ax, ("SFT validation loss", "parameters (M)", "decode TPOT, batch 1 (ms)"))
for a in ax:
    a.grid(alpha=0.3, axis="x", visible=False)
save(fig, "eval_models.png")

# ---------- part6_exp01: DPO
d = parse("part6_exp01_preference_dpo.log", r"\[(?P<name>(?:DPO|SFT on)[^\]]+)\] step\s+(?P<step>\d+) loss \S+\s+val pref acc (?P<acc>[\d.]+)% margin \S+\s+dlogp chosen (?P<dc>[-+\d.]+) rejected (?P<dr>[-+\d.]+)\s+KL (?P<kl>[\d.]+)")
fig, ax = plt.subplots(1, 3, figsize=(W, 2.6))
for (k, v), c in zip(d.items(), ("C0", "C1", "C2", "C7", "C3")):
    st = [0] + [x["step"] for x in v]
    ax[0].plot(st[1:], [x["acc"] / 100 for x in v], "o-", color=c, label=k)
    ax[1].plot(st, [0] + [x["dc"] for x in v], "o-", color=c)
    ax[1].plot(st, [0] + [x["dr"] for x in v], "x--", color=c)
    ax[2].plot(st, [0] + [x["kl"] for x in v], "o-", color=c)
ax[1].set_yscale("symlog", linthresh=10)
titles(ax, ("preference accuracy", "change of log p", "KL to reference"), "step (8 pairs)")
fig.set_size_inches(W, 2.9); bottom_legend(fig, ax[0], ncol=3, rect_b=0.15)
save(fig, "dpo_runs.png", tight=False)

# ---------- part6_exp02: PPO runs (every 50 iterations)
d = parse("part6_exp02_ppo.log", r"\[(?P<name>[^\]]+)\] iter\s+(?P<it>\d+) rollout score (?P<score>[-+\d.]+) KL/seq (?P<kl>[\d.]+) len \S+ clip \S+ max ratio (?P<mr>[\d.]+) \| held-out task (?P<task>[-+\d.]+) judge (?P<judge>[-+\d.]+)")
fig, ax = plt.subplots(2, 2, figsize=(W, 4.4)); ax = ax.ravel()
for (k, v), c in zip(d.items(), ("C2", "C0", "C3", "C1", "C7")):
    it = [x["it"] for x in v]
    for i, key in enumerate(("task", "judge", "kl", "mr")):
        ax[i].plot(it, [x[key] for x in v], "o-", color=c, label=rename(k))
titles(ax, ("held-out reward (each run's own)", "held-out judge RM-B score", "KL(old || ref) per sequence",
            "max ratio in the update (last 50 iters)"), "PPO iteration")
ax[2].set_yscale("symlog"); ax[0].legend()
save(fig, "ppo_runs.png")

# ---------- part6_exp03: GRPO
hj = os.path.join(R, "docs", "figures", "part6_exp03_grpo_hist.json")
if os.path.exists(hj):
    runs = json.load(open(hj))
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.4)); ax = ax.ravel()
    for (k, h), c in zip(runs.items(), ("C0", "C1", "C2", "C7", "C3", "C4")):
        ax[0].plot([i for i, _ in h["evals"]], [e["task"] for _, e in h["evals"]], "o-", color=c, label=k)
        ax[1].plot(sm(h["hist"]["zero"]), color=c, lw=1)
        ax[2].plot(sm(h["hist"]["kl"]), color=c, lw=1)
        ax[3].plot([i for i, _ in h["evals"]], [e["judge"] for _, e in h["evals"]], "o-", color=c)
    titles(ax, ("held-out task reward", "share of all-equal groups (no signal)", "KL(old || ref) per sequence",
                "held-out judge RM-B score"), "GRPO iteration")
    fig.set_size_inches(W, 4.9); bottom_legend(fig, ax[0], ncol=3, rect_b=0.08)
    save(fig, "grpo_runs.png", tight=False)

# ---------- part6_exp04: CISPO vs GRPO
hj = os.path.join(R, "docs", "figures", "part6_exp04_cispo_hist.json")
if os.path.exists(hj):
    runs = json.load(open(hj))
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.4)); ax = ax.ravel()
    for (k, h), c in zip(runs.items(), ("C0", "C3", "C1", "C2", "C7", "C4", "C5")):
        ls = "--" if "GRPO" in k else "-"
        ax[0].plot([i for i, _ in h["evals"]], [e["task"] for _, e in h["evals"]], ls, marker="o", color=c, label=k)
        ax[1].plot(sm(h["hist"]["zero"]), ls, color=c, lw=1)
        ax[2].plot(sm(h["hist"]["entropy"]), ls, color=c, lw=1)
        ax[3].plot(sm(h["hist"]["kl"]), ls, color=c, lw=1)
    ax[3].set_yscale("symlog")
    titles(ax, ("held-out task reward", "tokens with zero GRPO gradient", "rollout token entropy",
                "KL(old || ref) per sequence"), "iteration (2 prompts x G 4)")
    fig.set_size_inches(W, 5.0); bottom_legend(fig, ax[0], ncol=3, rect_b=0.1)
    save(fig, "cispo_runs.png", tight=False)

# ---------- part6_exp05: reasoning
sft = parse("part6_exp05_reasoning.log", r"\[(?P<name>SFT (?:direct|cot))\] step\s+(?P<step>\d+) lr \S+ train \S+\s+acc3 (?P<acc>[\d.]+)")
rl = parse("part6_exp05_reasoning.log", r"\[(?P<name>[^\]]+)\] iter\s+(?P<it>\d+) rollout accuracy \S+ \| held-out acc (?P<acc>[\d.]+)% step acc (?P<sa>[\d.]+)%")
lab = {"GRPO outcome T1": "GRPO, outcome, T 1.0", "GRPO outcome": "GRPO, outcome",
       "GRPO outcome+process": "GRPO, outcome + process", "CISPO outcome": "CISPO, outcome"}
fig, ax = plt.subplots(1, 3, figsize=(W, 2.6))
for k, c in (("SFT direct", "C3"), ("SFT cot", "C0")):
    v = sft[k]; ax[0].plot([0] + [x["step"] for x in v], [0] + [x["acc"] for x in v], "o-", color=c, label=k.replace("cot", "CoT"))
for (k, v), c in zip(rl.items(), ("C7", "C0", "C2", "C1")):
    ax[1].plot([0] + [x["it"] for x in v], [0.38] + [x["acc"] / 100 for x in v], "o-", color=c, label=lab.get(k, k))
    ax[2].plot([x["it"] for x in v], [x["sa"] / 100 for x in v], "o-", color=c)
titles(ax, ("cold-start SFT, 3-digit acc.", "RL: held-out accuracy", "RL: step accuracy"))
ax[0].set_xlabel("SFT step"); ax[1].set_xlabel("RL iteration"); ax[2].set_xlabel("RL iteration")
ax[0].legend(loc="lower right")
fig.set_size_inches(W, 2.8); bottom_legend(fig, ax[1], ncol=4, rect_b=0.09)
save(fig, "reasoning_runs.png", tight=False)

# ---------- exp05: toy-cycle training (per-step losses from the experiment's JSON)
import math
def smooth(v, k):
    return [sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]
F = lambda n: os.path.join(R, "docs", "figures", n)
if os.path.exists(F("exp05_training_hist.json")):
    h = json.load(open(F("exp05_training_hist.json")))
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.7))
    for i, hs in enumerate(h["seeds"]):
        ax[0].plot(hs, color=f"C{i}", alpha=0.25, lw=0.6)
        ax[0].plot(smooth(hs, 10), color=f"C{i}", lw=1.2, label=f"seed {i}")
    ax[0].axhline(math.log(100), color="grey", ls="--", lw=0.8)
    ax[0].text(300, math.log(100) + 0.1, "ln 100 = 4.61", ha="right", color="grey", fontsize=7)
    ax[0].set_ylim(0, 5); ax[0].set_ylabel("cross-entropy loss"); ax[0].legend(loc="lower left")
    ax[1].plot(h["long"], color="C0", alpha=0.25, lw=0.6)
    ax[1].plot(smooth(h["long"], 20), color="C0", lw=1.2)
    ax[1].axvline(300, color="grey", ls=":", lw=0.8); ax[1].text(330, 1.5, "step 300", color="grey", fontsize=7)
    ax[1].set_yscale("log")
    titles(ax, ("300 steps, five seeds", "one seed, 2,000 steps (log scale)"), "step")
    save(fig, "train_toy.png")

# ---------- part2_exp01: first pretraining run
if os.path.exists(F("part2_exp01_pretrain_hist.json")):
    h = json.load(open(F("part2_exp01_pretrain_hist.json")))
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.8))
    for key, c, name in (("a", "C3", "A: PyTorch default init, tied N(0,1) embedding"), ("b", "C0", "B: all weights N(0, 0.02)")):
        hist, vals = h[key]
        ax.plot(range(1, len(hist) + 1), smooth(hist, 50), color=c, lw=1.1, label=f"{name}, train")
        ax.plot([s_ for s_, _ in vals], [v for _, v in vals], "o--", color=c, lw=0.9, label=f"{name}, held-out")
    ax.axhline(math.log(6400), color="grey", ls=":", lw=0.8)
    ax.text(h["steps"], math.log(6400) * 1.08, "ln 6400 = 8.76", ha="right", color="grey", fontsize=7)
    ax.set_yscale("log"); ax.set_xlabel("step (batch 32 x 127 tokens)"); ax.set_ylabel("cross-entropy loss")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    save(fig, "pretrain_first.png")

# ---------- part2_exp02: the upgraded training loop
if os.path.exists(F("part2_exp02_training_loop_hist.json")):
    import sys; sys.path.insert(0, R)
    from minigpt.train_utils import get_lr_minimind
    h = json.load(open(F("part2_exp02_training_loop_hist.json")))
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.6))
    x = range(1, 20001, 20)
    ax[0].plot(x, [get_lr_minimind(s_, 20000, 5e-4, 0.05) * 1e4 for s_ in x], label="warm-up 5%")
    ax[0].plot(x, [get_lr_minimind(s_, 20000, 5e-4, 0.0) * 1e4 for s_ in x], "--", label="no warm-up")
    ax[0].set_xlabel("step"); ax[0].set_ylabel(r"learning rate ($10^{-4}$)"); ax[0].legend()
    lab = {"baseline": "basic loop", "phase2": "upgraded loop", "batch256": "batch 256"}
    for k_, c in (("baseline", "C3"), ("phase2", "C0"), ("batch256", "C2")):
        r = h["runs"][k_]; per = h["samples"] / len(r["hist"]) / 1000
        ax[1].plot([s_ * per for s_, _ in r["vals"]], [v for _, v in r["vals"]], "o-", color=c, label=lab[k_])
        ax[2].plot([i * per for i in range(len(r["norms"]))], r["norms"], color=c, lw=0.4, alpha=0.7)
    ax[1].legend(); ax[2].axhline(1.0, color="grey", ls=":"); ax[2].set_yscale("log")
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ax[2].yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2])); ax[2].yaxis.set_major_formatter(FixedFormatter(["0.3", "0.5", "1", "2"]))
    ax[2].yaxis.set_minor_locator(NullLocator())
    titles(ax, ("MiniMind schedule", "held-out loss", "grad norm, pre-clip"))
    ax[1].set_xlabel("samples seen (k)"); ax[2].set_xlabel("samples seen (k)")
    save(fig, "pretrain_loop.png")

# ---------- part2_exp03: padded vs packed (from the log)
d = parse("part2_exp03_packing_pretrain.log", r"\[(?P<name>padded|packed)\] step\s+(?P<step>\d+) train (?P<tr>[\d.]+)\s+held-out docs (?P<val>[\d.]+)")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [2, 1]})
for k, c in (("padded", "C3"), ("packed", "C0")):
    v = d[k]
    ax[0].plot([x["step"] for x in v], [x["tr"] for x in v], "-", color=c, alpha=0.5, label=f"{k}: train")
    ax[0].plot([x["step"] for x in v], [x["val"] for x in v], "o-", color=c, label=f"{k}: held-out")
ax[0].legend(); ax[0].set_xlabel("step (batch 8 x 512)"); ax[0].set_ylabel("loss")
ax[1].bar(["padded", "packed"], [4.90, 12.26], color=["C3", "C0"]); ax[1].set_ylabel("M tokens")
titles(ax, ("same compute: padded vs packed", "real target tokens"))
save(fig, "packing.png")
print("figures written to", OUT)
