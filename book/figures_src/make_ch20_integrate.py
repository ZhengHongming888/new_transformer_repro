"""Book figures for Chapter 20 (One Pipeline for Alignment). All numbers come from
docs/figures/part6_exp06_integrate_benchmark_hist.json and result_logs/part6_exp06_integrate_benchmark.log.

Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch20_integrate.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
OUT = os.path.join(R, "book", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 6.5, "legend.framealpha": 0.85, "figure.dpi": 200,
                     "lines.linewidth": 1.3, "lines.markersize": 3})
W = 6.3
H = json.load(open(os.path.join(R, "docs", "figures", "part6_exp06_integrate_benchmark_hist.json")))


def titles(ax, ts):
    for i, (a, t) in enumerate(zip(ax, ts)):
        a.set_title(f"({chr(97 + i)}) {t}")
        a.grid(alpha=0.3)


# ---------------------------------------------------------------- quality
fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(width_ratios=[1.0, 1.55, 0.75]))
cols = {"+ GRPO, outcome reward": ("C0", "GRPO, outcome"), "+ GRPO, outcome + process": ("C2", "GRPO, outcome + process"),
        "+ CISPO, outcome reward": ("C3", "CISPO, outcome")}
for k, (c, lab) in cols.items():
    v = H["rl"][k]
    ax[0].plot(v["it"], [100 * a for a in v["acc"]], "o-", color=c, label=lab)
ax[0].set_xlabel("RL iteration")
ax[0].set_ylabel("held-out accuracy (%)")
ax[0].legend(loc="upper left")
ax[0].set_ylim(0, 95)

QA = H["QA"]
names = [("SFT direct, 3000 steps", "SFT\ndir."), ("SFT cot, 3000 steps", "SFT\nCoT"),
         ("SFT CoT, 160 steps (RL start)", "RL\nstart"), ("+ DPO, beta 0.5, lr 1e-6", "DPO"),
         ("+ GRPO, outcome reward", "GRPO\nout."), ("+ GRPO, outcome + process", "GRPO\n+proc"),
         ("+ CISPO, outcome reward", "CISPO")]
x = list(range(len(names)))
ax[1].bar([i - 0.27 for i in x], [100 * QA[k]["acc"] for k, _ in names], 0.27, color="C7", label="greedy")
ax[1].bar(x, [100 * QA[k]["p1"] for k, _ in names], 0.27, color="C0", label="pass@1")
ax[1].bar([i + 0.27 for i in x], [100 * QA[k]["p8"] for k, _ in names], 0.27, color="C1", label="pass@8")
ax[1].set_xticks(x)
ax[1].set_xticklabels([n for _, n in names], fontsize=6.3)
ax[1].set_ylabel("3-digit problems solved (%)")
ax[1].legend(loc="upper right", ncol=3, fontsize=6)
ax[1].set_ylim(0, 122)

# pass@k vs temperature for the RL-start model (log, sec 6)
temps = [0.3, 0.7, 1.0]
p1 = [30.2, 14.6, 5.9]
p8 = [63.0, 60.0, 37.0]
ax[2].plot(temps, p1, "o-", color="C0", label="pass@1")
ax[2].plot(temps, p8, "s-", color="C1", label="pass@8")
ax[2].axhline(41.0, color="C7", ls="--", lw=1, label="greedy")
ax[2].set_xlabel("temperature $T$")
ax[2].set_ylim(0, 75)
ax[2].legend(loc="lower left")
titles(ax, ("accuracy during RL", "quality of each model", "RL start vs $T$"))
fig.tight_layout(pad=0.4, w_pad=0.8)
fig.savefig(os.path.join(OUT, "ch20_integrate_quality.png"))
plt.close(fig)

# ---------------------------------------------------------------- cost
fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.9]))
E = H["EFF"]
meth = [("+ GRPO, outcome reward", "GRPO\nout."), ("+ GRPO, outcome + process", "GRPO\n+proc."),
        ("+ CISPO, outcome reward", "CISPO"), ("PPO (critic)", "PPO\n+critic"), ("+ DPO, beta 0.5, lr 1e-6", "DPO")]
bot = [0.0] * len(meth)
for part, c, lab in (("sample", "C0", "rollout decode"), ("reward", "C2", "verifier"),
                     ("logps", "C1", r"log $\pi_{old}$, $\pi_{ref}$ (+V)"), ("train", "C3", "update")):
    v = [100 * E[k]["T"][part] for k, _ in meth]
    ax[0].bar(range(len(meth)), v, 0.62, bottom=bot, color=c, label=lab)
    bot = [a + b for a, b in zip(bot, v)]
ax[0].set_xticks(range(len(meth)))
ax[0].set_xticklabels([n for _, n in meth], fontsize=6.3)
ax[0].set_ylabel("share of wall time (%)")
ax[0].set_ylim(0, 135)
ax[0].legend(loc="upper center", ncol=2, fontsize=5.8)

I = H["INF"]
ctx = [64, 128, 256, 448]
for b, c in ((1, "C0"), (8, "C3")):
    ax[1].plot(ctx, [1e3 * I[f"{b}x{t}"][0][0] for t in ctx], "s--", color=c, label=f"TTFT, batch {b}")
    ax[1].plot(ctx, [1e3 * I[f"{b}x{t}"][1][0] for t in ctx], "o-", color=c, label=f"TPOT, batch {b}")
ax[1].set_yscale("log")
ax[1].set_xlabel("prompt length (tokens)")
ax[1].set_ylabel("ms (median)")
ax[1].legend(loc="upper left", fontsize=5.8)

S = H["stale"]
ks = [0, 1, 4, 16, 32]
ax[2].plot(range(len(ks)), [100 * S[str(k)][0] for k in ks], "o-", color="C3")
ax[2].set_xticks(range(len(ks)))
ax[2].set_xticklabels([str(k) for k in ks])
ax[2].set_xlabel("staleness $k$ (versions)")
ax[2].set_ylabel("clipped tokens (%)")
titles(ax, ("time per RL iteration", "inference latency", "stale rollouts"))
fig.tight_layout(pad=0.4, w_pad=0.8)
fig.savefig(os.path.join(OUT, "ch20_integrate_cost.png"))
plt.close(fig)
print("wrote ch20_integrate_quality.png, ch20_integrate_cost.png")
