"""Book figures for ch24_hybrid (Gated DeltaNet and Hybrid Attention).

All numbers come from docs/figures/part7_exp04_qwen_hybrid_hist.json (written by
experiments/part7_phase4_qwen_hybrid/part7_exp04_qwen_hybrid.py, see result_logs/part7_exp04_qwen_hybrid.log).
Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch24_hybrid.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "..", "figures")
H = json.load(open(os.path.join(ROOT, "docs/figures/part7_exp04_qwen_hybrid_hist.json")))

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})
BLUE, RED, GREEN, GREY, INK = "#2B6CB0", "#C53030", "#2F855A", "#718096", "#1F2A44"

# ------------------------------------------------------------------ capacity and prefill
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.45))
Ns = sorted(int(n) for n in H["CAP"])
ax[0].plot(Ns, [H["CAP"][str(n)][0] for n in Ns], "o-", color=GREEN, label="delta-rule state, random keys")
orth = [n for n in Ns if n <= 32]
ax[0].plot(orth, [H["CAP"][str(n)][2] for n in orth], "^-", color=INK, label="delta-rule state, orthogonal keys")
ax[0].plot(Ns, [H["CAP"][str(n)][1] for n in Ns], "s-", color=BLUE, label="softmax attention over the cache")
ax[0].axvline(32, color=GREY, ls=":", lw=1)
ax[0].set_xscale("log", base=2)
ax[0].set_xticks(Ns); ax[0].set_xticklabels([str(n) for n in Ns])
ax[0].set_xlabel("key/value pairs written $N$")
ax[0].set_ylabel("relative recall error")
ax[0].set_title("(a) a 32 x 32 state vs a cache")
ax[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.22), frameon=False, fontsize=7)
ax[0].set_yscale("log"); ax[0].set_ylim(1e-17, 1e3)
ax[0].set_yticks([1e-15, 1e-10, 1e-5, 1])

Ts = sorted(int(t) for t in H["PRE_T"])
rec = [H["PRE_T"][str(t)][0] * 1e3 for t in Ts]
chk = [H["PRE_T"][str(t)][1] * 1e3 for t in Ts]
ax[1].plot(Ts, rec, "o-", color=RED, label="token by token (recurrent)")
ax[1].plot(Ts, chk, "s-", color=BLUE, label="chunkwise, chunk 64")
for t, r, c in zip(Ts, rec, chk):
    ax[1].annotate(f"{r:.1f}", (t, r), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7, color=RED)
    ax[1].annotate(f"{c:.1f}", (t, c), textcoords="offset points", xytext=(0, -11), ha="center", fontsize=7, color=BLUE)
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log")
ax[1].set_xticks(Ts); ax[1].set_xticklabels([str(t) for t in Ts])
ax[1].set_xlabel("prefill length $T$ (4 heads x 32)")
ax[1].set_ylabel("time (ms, CPU)")
ax[1].set_ylim(1, 900)
ax[1].set_title("(b) one rule, two schedules")
ax[1].legend(loc="upper left", frameon=False)
for a in ax:
    a.grid(alpha=0.25)
fig.tight_layout(pad=0.4, w_pad=1.5)
fig.savefig(os.path.join(OUT, "ch24_hybrid_capacity.png"), dpi=200)

# ------------------------------------------------------------------ three layouts
names = ["all gated attention AAAAAAAA", "MiniQwen hybrid GGGAGGGA", "all GDN GGGGGGGG"]
short = ["AAAAAAAA", "GGGAGGGA", "GGGGGGGG"]
cols = [BLUE, RED, GREEN]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
for n, s, c in zip(names, short, cols):
    h = H["PT"][n]
    ax[0].plot(h["step"][1:], h["val"][1:], "o-", color=c, label=s)
    ax[0].annotate(f"{h['val'][-1]:.3f}", (h["step"][-1], h["val"][-1]), textcoords="offset points",
                   xytext=(5, -3), fontsize=7, color=c)
ax[0].set_xlim(400, 1850)
ax[0].set_xticks([500, 1000, 1500])
ax[0].set_xlabel("step (batch 8 x 512)")
ax[0].set_ylabel("held-out loss")
ax[0].set_title("(a) pretraining, same data")
ax[0].legend(frameon=False, loc="upper right")
import numpy as np  # noqa: E402

x = np.arange(2)
for i, (n, s, c) in enumerate(zip(names, short, cols)):
    b = H["BEN"][n]
    tp = [b[0][1] * 1e3, b[1][1] * 1e3]
    ca = [(b[0][2] + b[0][3]) / 1024, (b[1][2] + b[1][3]) / 1024]
    ax[1].bar(x + (i - 1) * 0.27, tp, 0.27, color=c, label=s)
    ax[2].bar(x + (i - 1) * 0.27, ca, 0.27, color=c, label=s)
    for xx, v in zip(x + (i - 1) * 0.27, tp):
        ax[1].text(xx, v + 0.1, f"{v:.2f}", ha="center", fontsize=6, rotation=90, va="bottom")
    for xx, v in zip(x + (i - 1) * 0.27, ca):
        ax[2].text(xx, v * 1.15, f"{v:,.0f}", ha="center", fontsize=6, rotation=90, va="bottom")
for a in ax[1:]:
    a.set_xticks(x); a.set_xticklabels(["512", "4,096"]); a.set_xlabel("cached tokens")
ax[1].set_ylabel("ms per token"); ax[1].set_ylim(0, 10.5)
ax[1].set_title("(b) decode time per token")
ax[2].set_yscale("log"); ax[2].set_ylim(40, 60000); ax[2].set_ylabel("KiB per sequence")
ax[2].set_title("(c) KV cache + state")
for a in ax:
    a.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4, w_pad=1.2)
fig.savefig(os.path.join(OUT, "ch24_hybrid_layouts.png"), dpi=200)
print("saved ch24_hybrid_capacity.png, ch24_hybrid_layouts.png")
