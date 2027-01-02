"""Book figures for ch27_posttrain (Reasoning Post-training Across Architectures).

Numbers come from docs/figures/part7_exp07_reasoning_posttraining_hist.json, written by
experiments/part7_phase7_reasoning_posttraining/part7_exp07_reasoning_posttraining.py
(see result_logs/part7_exp07_reasoning_posttraining.log). The "homogeneous prediction" in the mixed-group panel is
computed here from the logged mean rollout reward p with 1 - p^G - (1 - p)^G, G = 4.
Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch27_posttrain.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "..", "figures")
H = json.load(open(os.path.join(ROOT, "docs/figures/part7_exp07_reasoning_posttraining_hist.json")))

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})
BLUE, RED, GREEN, GREY, INK, PURPLE, GOLD = "#2B6CB0", "#C53030", "#2F855A", "#718096", "#1F2A44", "#6B46C1", "#B7791F"
BB = ["MiniGPT", "MiniDeepSeek", "MiniQwen"]
COL = {"MiniGPT": GREY, "MiniDeepSeek": BLUE, "MiniQwen": GREEN}
EXP = ["A: SFT only", "B: SFT + DPO", "C: SFT + PPO", "D: SFT + GRPO", "E: SFT + CISPO"]
XL = ["A", "B", "C", "D", "E"]
RES = H["RES"]

# ------------------------------------------------------------------ figure 1: SFT and experiments A-E
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5), gridspec_kw=dict(width_ratios=[0.85, 1.2, 1.2]))
for b in BB:
    cv = H["SFT"][b]["curve"]
    ax[0].plot([s for s, _ in cv], [100 * v for _, v in cv], "o-", color=COL[b], label=b, ms=4)
ax[0].set_xlabel("reasoning SFT step (batch 16)")
ax[0].set_ylabel("held-out accuracy (%)")
ax[0].set_xticks([100, 200, 300, 400])
ax[0].set_ylim(0, 102)
ax[0].set_title("(a) reasoning SFT")

w = 0.26
for j, b in enumerate(BB):
    ax[1].bar([i + (j - 1) * w for i in range(5)], [100 * RES[b][e][0]["acc"] for e in EXP], width=w, color=COL[b], label=b)
ax[1].set_ylim(70, 100)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(XL)
ax[1].set_ylabel("greedy accuracy (%)")
ax[1].set_xlabel("experiment")
ax[1].set_title("(b) greedy, 300 problems")

for b in BB:
    ax[2].plot(range(5), [100 * RES[b][e][0]["pass1"] for e in EXP], "o-", color=COL[b], ms=4)
    ax[2].plot(range(5), [100 * RES[b][e][0]["pass8"] for e in EXP], "s--", color=COL[b], ms=3.5, mfc="white")
ax[2].plot([], [], "o-", color=INK, label="pass@1"); ax[2].plot([], [], "s--", color=INK, mfc="white", label="pass@8")
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(XL)
ax[2].set_ylim(0, 105)
ax[2].set_ylabel("% of 50 problems")
ax[2].set_xlabel("experiment")
ax[2].set_title("(c) pass@1 and pass@8")
ax[2].legend(loc="lower right", frameon=False, fontsize=6.8)
ax[0].legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.2, borderaxespad=0.2)
for a in ax:
    a.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(os.path.join(OUT, "ch27_posttrain_results.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: mixed groups and cost
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
G = 4
RL = ["C: SFT + PPO", "D: SFT + GRPO", "E: SFT + CISPO"]
for b in BB:
    ps = [RES[b][e][1]["M"]["reward"] for e in RL]
    ms = [100 * RES[b][e][1]["M"]["mixed"] for e in RL]
    ax[0].scatter(ps, ms, color=COL[b], s=18, zorder=3, label=b)
import numpy as np  # noqa: E402
pp = np.linspace(0.01, 0.99, 200)
ax[0].plot(pp, 100 * (1 - pp ** G - (1 - pp) ** G), color=INK, lw=1, ls=":", label="$1 - p^4 - (1-p)^4$")
ax[0].set_xlabel("mean rollout reward $p$")
ax[0].set_ylabel("mixed groups (%)")
ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 100)
ax[0].set_title("(a) mixed groups, G = 4")
ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=6.8)

C = H["COST"]
x = range(3)
ax[1].bar([i - 0.2 for i in x], [C[b]["sft_tok_s"] for b in BB], width=0.38, color=[COL[b] for b in BB], label="SFT")
ax[1].bar([i + 0.2 for i in x], [C[b]["gen_tok_s"] for b in BB], width=0.38, color=[COL[b] for b in BB], alpha=0.45,
          hatch="///", edgecolor="white", label="rollout")
for i, b in enumerate(BB):
    ax[1].text(i - 0.2, C[b]["sft_tok_s"] + 90, f"{C[b]['sft_tok_s']:.0f}", ha="center", fontsize=5.8)
    ax[1].text(i + 0.21, C[b]["gen_tok_s"] + 90, f"{C[b]['gen_tok_s']:.0f}", ha="center", fontsize=5.8)
ax[1].set_xticks(list(x)); ax[1].set_xticklabels(["MiniGPT", "Mini-\nDeepSeek", "MiniQwen"])
ax[1].set_ylabel("tokens / s (CPU)")
ax[1].set_ylim(0, 8000)
ax[1].set_title("(b) throughput")
ax[1].legend(loc="upper right", frameon=False)

ax[2].bar(list(x), [1e3 * C[b]["tpot"] for b in BB], width=0.55, color=[COL[b] for b in BB])
for i, b in enumerate(BB):
    ax[2].text(i, 1e3 * C[b]["tpot"] + 0.15, f"{1e3 * C[b]['tpot']:.2f} ms\n{C[b]['cache']:,} B/tok", ha="center", fontsize=6.5)
ax[2].set_xticks(list(x)); ax[2].set_xticklabels(["MiniGPT", "Mini-\nDeepSeek", "MiniQwen"])
ax[2].set_ylabel("time per token (ms)")
ax[2].set_ylim(0, 11.5)
ax[2].set_title("(c) decode, 512 cached")
for a in ax:
    a.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(os.path.join(OUT, "ch27_posttrain_signal_cost.png"), dpi=200)
plt.close(fig)
print("saved ch27_posttrain_results.png, ch27_posttrain_signal_cost.png")
