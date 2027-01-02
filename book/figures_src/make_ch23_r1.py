"""Figures for Chapter 23 (DeepSeek-R1-style reasoning training), drawn from the companion logs.

Numbers: docs/figures/part7_exp03_deepseek_reasoning_hist.json (per-iteration metrics, held-out checks, stage table),
identical to result_logs/part7_exp03_deepseek_reasoning.log.
Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch23_r1.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "..", "figures")
INK, ACC, WARN, GOOD, HW, GREY, RED = "#1F2A44", "#2B6CB0", "#B7791F", "#2F855A", "#6B46C1", "#8A94A6", "#C0392B"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})
H = json.load(open(os.path.join(ROOT, "docs/figures/part7_exp03_deepseek_reasoning_hist.json")))


def smooth(xs, w=10):
    out = []
    for i in range(len(xs)):
        s = xs[max(0, i - w + 1):i + 1]
        out.append(sum(s) / len(s))
    return out


# ---------------------------------------------------------------- figure 1: R1-Zero on 1-digit sums
LEN, STR = H["R0_1D"]["lenient: sum appears anywhere"], H["R0_1D"]["strict: exactly one number, the sum"]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.35))
it = list(range(1, 151))
ax[0].plot(it, smooth(LEN["M"]["reward"]), color=RED, label="lenient verifier")
ax[0].plot(it, smooth(STR["M"]["reward"]), color=GOOD, label="strict verifier")
ax[0].set_xlabel("GRPO iteration"); ax[0].set_ylabel("training reward (10-it. mean)")
ax[0].set_title("(a) What the verifier sees", loc="left"); ax[0].set_ylim(0, 0.8)
ax[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.33), frameon=False)
for h, c, lab in ((LEN, RED, "lenient"), (STR, GOOD, "strict")):
    ax[1].plot(h["it"], [100 * e["strict"] for e in h["ev"]], "o-", ms=3.5, color=c, label=f"{lab}: correct")
    ax[1].plot(h["it"], [100 * e["many_numbers"] for e in h["ev"]], "x--", ms=4, color=c, label=f"{lab}: \u22653 numbers")
ax[1].set_xlabel("GRPO iteration"); ax[1].set_ylabel("% of 81 held-out sums (greedy)")
ax[1].set_title("(b) What actually happens", loc="left"); ax[1].set_ylim(-3, 110); ax[1].set_xticks([0, 50, 100, 150])
ax[1].legend(loc="center right", bbox_to_anchor=(1.02, 0.64), frameon=False, fontsize=6.5)
ax[2].plot(it, smooth(LEN["M"]["kl"]), color=RED, label="lenient")
ax[2].plot(it, smooth(STR["M"]["kl"]), color=GOOD, label="strict")
ax[2].set_xlabel("GRPO iteration"); ax[2].set_ylabel("KL to the start, per sequence")
ax[2].set_title("(c) Drift", loc="left"); ax[2].legend(loc="upper left", frameon=False)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(w_pad=0.6)
fig.savefig(os.path.join(OUT, "ch23_r1_zero_hacking.png"), dpi=200)

# ---------------------------------------------------------------- figure 2: the R1 pipeline
A, L, Fi = H["A"], H["L"], H["F"]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.45]))
ax[0].plot(A["it"], [100 * e["acc"] for e in A["ev"]], "o-", ms=3, color=RED, label="A: answers")
ax[0].plot(A["it"], [100 * e["step_acc"] for e in A["ev"]], "o--", ms=2.5, color=RED, alpha=0.6, label="A: steps")
ax[0].plot(L["it"], [100 * e["acc"] for e in L["ev"]], "s-", ms=3, color=ACC, label="L: answers")
ax[0].plot(L["it"], [100 * e["step_acc"] for e in L["ev"]], "s--", ms=2.5, color=ACC, alpha=0.6, label="L: steps")
ax[0].set_xlabel("GRPO iteration"); ax[0].set_ylabel("% on 100 held-out problems")
ax[0].set_title("(a) Answers vs steps", loc="left"); ax[0].set_ylim(0, 128); ax[0].set_yticks([0, 20, 40, 60, 80, 100]); ax[0].set_xticks([0, 100, 200, 300])
ax[0].legend(loc="upper center", ncol=2, frameon=False, fontsize=5.8, borderaxespad=0.1, handlelength=1.5, columnspacing=0.6)
it = list(range(1, 301))
ax[1].plot(it, smooth(A["M"]["kl"]), color=RED, label="model A")
ax[1].plot(it, smooth(L["M"]["kl"]), color=ACC, label="model L")
ax[1].set_yscale("log"); ax[1].set_ylim(0.01, 30)
ax[1].set_xlabel("GRPO iteration"); ax[1].set_ylabel("KL per sequence (10-it. mean)")
ax[1].set_title("(b) Drift from the cold start", loc="left"); ax[1].legend(loc="lower right", frameon=False)
ax[1].set_xticks([0, 100, 200, 300])
order = ["cold start: R1-format CoT SFT, 160 steps", "+ GRPO, lr 1e-5, G 8 (model A)",
         "+ GRPO, lesson config (lr 1e-6, beta 0.01, G 4) (model L)", "SFT v2: base + model A samples (lesson filter)",
         "SFT v2: base + model L samples (quality filter)", "MiniDeepSeek-R1: SFT v2 + final GRPO (lesson config)",
         "RFT: cold start + SFT on its own correct samples (no RL)"]
short = ["cold", "A", "L", "v2A", "v2L", "R1", "RFT"]
S = H["STAGE"]
x = range(len(order))
w = 0.27
ax[2].bar([i - w for i in x], [100 * S[k]["acc"] for k in order], width=w, color=INK, label="greedy")
ax[2].bar([i for i in x], [100 * S[k]["pass1"] for k in order], width=w, color=ACC, label="pass@1")
ax[2].bar([i + w for i in x], [100 * S[k]["step_acc"] for k in order], width=w, color=GOOD, label="correct steps")
ax[2].set_xticks(list(x)); ax[2].set_xticklabels(short, fontsize=6.5)
ax[2].set_ylabel("% (3-digit, held-out)"); ax[2].set_ylim(0, 118)
ax[2].set_title("(c) Every stage", loc="left")
ax[2].legend(loc="upper left", frameon=False, ncol=3, fontsize=6.5, handlelength=1, columnspacing=0.8)
for a in ax:
    a.grid(alpha=0.3, axis="y" if a is ax[2] else "both")
fig.tight_layout(w_pad=0.5)
fig.savefig(os.path.join(OUT, "ch23_r1_pipeline_runs.png"), dpi=200)
print("ok")
