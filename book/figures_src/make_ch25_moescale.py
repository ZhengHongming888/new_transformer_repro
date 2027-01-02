"""Book figures for ch25_moescale (Mixture of Experts at Scale).

All numbers come from docs/figures/part7_exp05_advanced_moe_hist.json (written by
experiments/part7_phase5_advanced_moe/part7_exp05_advanced_moe.py, see result_logs/part7_exp05_advanced_moe.log).
Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch25_moescale.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "..", "figures")
H = json.load(open(os.path.join(ROOT, "docs/figures/part7_exp05_advanced_moe_hist.json")))

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})
BLUE, RED, GREEN, GREY, INK, ORANGE, PURPLE = "#2B6CB0", "#C53030", "#2F855A", "#718096", "#1F2A44", "#B7791F", "#6B46C1"

# ------------------------------------------------------------------ grouped GEMM + stage breakdown
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw=dict(width_ratios=[1.15, 1.1]))
labels = list(H["GG"])
short = ["decode-like\n32 rows", "medium\n1,024", "prefill-like\n16,384"]
x = np.arange(3)
for i, (key, nm, c) in enumerate((("loop", "8 separate GEMMs", RED), ("pad", "padded batched GEMM", ORANGE),
                                  ("one", "one dense GEMM, all rows", GREY))):
    v = [H["GG"][l][key] * 1e6 for l in labels]
    ax[0].bar(x + (i - 1) * 0.27, v, 0.27, color=c, label=nm)
    for xx, vv in zip(x + (i - 1) * 0.27, v):
        ax[0].text(xx, vv * 1.12, f"{vv:,.0f}", ha="center", va="bottom", fontsize=5.5, rotation=90)
ax[0].set_yscale("log"); ax[0].set_ylim(8, 3e7)
ax[0].set_xticks(x); ax[0].set_xticklabels(short)
ax[0].set_ylabel("time (us, CPU)")
ax[0].set_title("(a) expert up-projection 256 -> 1024")
ax[0].legend(frameon=False, loc="upper left", fontsize=6.5, ncol=1)

Ns = sorted(int(n) for n in H["STG"])
stages = list(H["STG"][str(Ns[0])])
names = ["router GEMM", "softmax + top-k", "dispatch", "expert FFNs", "combine"]
cols = [GREY, PURPLE, ORANGE, BLUE, RED]
bottom = np.zeros(len(Ns))
for st, nm, c in zip(stages, names, cols):
    v = np.array([H["STG"][str(n)][st] / sum(H["STG"][str(n)].values()) * 100 for n in Ns])
    ax[1].bar(range(len(Ns)), v, 0.6, bottom=bottom, color=c, label=nm)
    for j, (b, vv) in enumerate(zip(bottom, v)):
        if vv >= 8:
            ax[1].text(j, b + vv / 2, f"{vv:.0f}%", ha="center", va="center", fontsize=6.5, color="white")
    bottom += v
for j, n in enumerate(Ns):
    ax[1].text(j, 101.5, f"{sum(H['STG'][str(n)].values()) * 1e6:,.0f} us", ha="center", va="bottom", fontsize=6.5)
ax[1].set_xticks(range(len(Ns))); ax[1].set_xticklabels([f"{n:,}" for n in Ns])
ax[1].set_xlabel("tokens in the layer")
ax[1].set_ylabel("share of layer time (%)")
ax[1].set_ylim(0, 110)
ax[1].set_title("(b) one MoE layer by stage")
ax[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
for a in ax:
    a.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(os.path.join(OUT, "ch25_moescale_time.png"), dpi=200)

# ------------------------------------------------------------------ routing + bias balancing
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.35))
lc = [BLUE, RED, GREEN, ORANGE]
for li in range(4):
    sh = np.array(H["EP"][str(li)]["share"]) * 100
    ax[0].bar(np.arange(8) + (li - 1.5) * 0.2, sh, 0.2, color=lc[li], label=f"layer {li}")
ax[0].axhline(12.5, color=INK, ls=":", lw=1)
ax[0].set_xticks(range(8)); ax[0].set_xlabel("expert"); ax[0].set_ylabel("share of assignments (%)")
ax[0].set_title("(a) routing of the trained model")
ax[0].legend(frameon=False, ncol=4, loc="upper center", fontsize=6.5, bbox_to_anchor=(0.5, 1.0), columnspacing=0.8,
             handlelength=1.2)
ax[0].set_ylim(0, 25)
bc = {0: RED, 10: ORANGE, 50: GREEN, 100: BLUE, 300: PURPLE}
for it, sh in H["BAL"]:
    if it == 300:
        continue
    ax[1].plot(range(1, 9), sorted(np.array(sh) * 100, reverse=True), "o-", ms=3.5, color=bc[it],
               label=f"{it} updates")
ax[1].axhline(12.5, color=INK, ls=":", lw=1)
ax[1].set_xticks(range(1, 9)); ax[1].set_xlabel("expert, busiest first"); ax[1].set_ylabel("share (%)")
ax[1].set_title("(b) bias balancing, layer 0")
ax[1].legend(frameon=False, fontsize=7, loc="upper right")
ax[1].set_ylim(0, 25)
for a in ax:
    a.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4, w_pad=1.5)
fig.savefig(os.path.join(OUT, "ch25_moescale_routing.png"), dpi=200)
print("saved ch25_moescale_time.png, ch25_moescale_routing.png")
