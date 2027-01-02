"""Book figures for ch26_mtp (Multi-Token Prediction and Speculative Decoding).

Numbers come from docs/figures/part7_exp06_mtp_hist.json and result_logs/part7_exp06_mtp.log (MoE verification
timings, sec 8), both written by experiments/part7_phase6_mtp/part7_exp06_mtp.py.
Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch26_mtp.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "..", "figures")
H = json.load(open(os.path.join(ROOT, "docs/figures/part7_exp06_mtp_hist.json")))

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})
BLUE, RED, GREEN, GREY, INK, PURPLE, GOLD = "#2B6CB0", "#C53030", "#2F855A", "#718096", "#1F2A44", "#6B46C1", "#B7791F"

TR, SPEC = H["TR"], H["SPEC"]
RUNS = ["no MTP", "sequential MTP, depth 1", "sequential MTP, depth 2", "parallel heads, depth 2"]
SHORT = {"no MTP": "no MTP", "sequential MTP, depth 1": "sequential\nD = 1", "sequential MTP, depth 2": "sequential\nD = 2",
         "parallel heads, depth 2": "parallel\nD = 2"}
COL = {"no MTP": GREY, "sequential MTP, depth 1": BLUE, "sequential MTP, depth 2": GREEN, "parallel heads, depth 2": RED}

# ------------------------------------------------------------------ figure 1: joint pretraining
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
ce = [TR[r]["ce"][0] for r in RUNS]
ax[0].bar(range(4), ce, color=[COL[r] for r in RUNS], width=0.6)
for i, v in enumerate(ce):
    ax[0].text(i, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
ax[0].set_ylim(4.43, 4.495)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels([SHORT[r] for r in RUNS])
ax[0].set_ylabel("held-out CE of the main head")
ax[0].set_title("(a) next-token loss after 1,500 steps (zoomed)")

for r, m in zip(RUNS, ("s", "o", "o", "^")):
    acc = [100 * a for a in TR[r]["acc"]]
    ax[1].plot(range(len(acc)), acc, marker=m, color=COL[r], label=SHORT[r].replace("\n", " "))
ax[1].set_xticks([0, 1, 2]); ax[1].set_xticklabels(["main head\n$x_{t+1}$", "depth 1\n$x_{t+2}$", "depth 2\n$x_{t+3}$"])
ax[1].set_ylabel("held-out top-1 accuracy (%)")
ax[1].set_ylim(0, 30)
ax[1].set_title("(b) accuracy by prediction depth")
ax[1].legend(loc="lower left", frameon=False)
for a in ax:
    a.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4, w_pad=1.8)
fig.savefig(os.path.join(OUT, "ch26_mtp_pretrain.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: decoding cost
SR = ["sequential MTP, depth 1", "sequential MTP, depth 2", "parallel heads, depth 2"]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
x = list(range(len(SR) + 1))
labels = ["greedy"] + [SHORT[r].replace("sequential", "seq.").replace("parallel", "par.") for r in SR]
cols = [GREY] + [COL[r] for r in SR]
calls = [SPEC[SR[0]]["calls_g"]] + [SPEC[r]["calls_s"] for r in SR]
ax[0].bar(x, calls, color=cols, width=0.6)
for i, c in enumerate(calls):
    ax[0].text(i, c + 40, f"{c:,}", ha="center", va="bottom", fontsize=7)
ax[0].set_ylabel("main-model forwards")
ax[0].set_ylim(0, 3000)
ax[0].set_title("(a) forwards for 40 x 64 tokens")
tg = [SPEC[SR[0]]["tg"]] + [SPEC[r]["ts"] for r in SR]
ax[1].bar(x, tg, color=cols, width=0.6)
for i, t in enumerate(tg):
    ax[1].text(i, t + 0.1, f"{t:.1f}", ha="center", va="bottom", fontsize=7)
ax[1].set_ylabel("CPU time (s)")
ax[1].set_ylim(0, 8)
ax[1].set_title("(b) wall-clock time")
for a in ax[:2]:
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=7)

ntok = [1, 2, 3, 8, 24]
us = [225, 339, 456, 985, 1313]          # result_logs/part7_exp06_mtp.log, sec 8
hit = [2, 3, 4, 8, 8]
ax[2].plot(ntok, us, "o-", color=PURPLE)
for n, u, h in zip(ntok, us, hit):
    ax[2].annotate(f"{u}", (n, u), textcoords="offset points", xytext=(-3, 6), ha="right", fontsize=7, color=INK)
    ax[2].annotate(f"{h}E", (n, u), textcoords="offset points", xytext=(4, -10), ha="left", fontsize=7, color=PURPLE)
ax[2].set_xscale("log", base=2)
ax[2].set_xticks(ntok); ax[2].set_xticklabels([str(n) for n in ntok])
ax[2].set_xlabel("tokens in one pass")
ax[2].set_ylabel("time (µs, CPU)")
ax[2].set_ylim(0, 1550); ax[2].set_xlim(0.6, 36)
ax[2].set_title("(c) one MoE layer, top-2")
for a in ax:
    a.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(os.path.join(OUT, "ch26_mtp_decode.png"), dpi=200)
plt.close(fig)
print("saved ch26_mtp_pretrain.png, ch26_mtp_decode.png")
