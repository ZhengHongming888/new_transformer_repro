"""Figures for Chapter 22 (MLA and DeepSeekMoE), drawn from the companion logs.

Numbers: docs/figures/part7_exp02_deepseek_hist.json (held-out losses) and result_logs/part7_exp02_deepseek.log
(ablations, decode timings, cache sizes), copied exactly.
Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch22_deepseek.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "..", "figures")
INK, ACC, WARN, GOOD, HW, GREY = "#1F2A44", "#2B6CB0", "#B7791F", "#2F855A", "#6B46C1", "#8A94A6"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})

H = json.load(open(os.path.join(ROOT, "docs/figures/part7_exp02_deepseek_hist.json")))

# ---------------------------------------------------------------- figure 1: losses and ablations
runs = [("v0: MHA + dense 1024", "v0: MHA + dense 1024", GREY),
        ("MHA + dense 2048 (same active FFN)", "MHA + dense 2048", GREY),
        ("MHA + MoE 8 x 1024, top-2", "MoE 8 x 1024, top-2", ACC),
        ("MHA + fine-grained 32 x 256, top-8", "fine-grained 32 x 256, top-8", ACC),
        ("v1: MHA + DeepSeekMoE (1 + 31 x 256, top-7)", "v1: DeepSeekMoE 1 + 31 x 256", ACC),
        ("v1, V3 routing: sigmoid + bias, no aux", "v1, V3 routing (no aux loss)", ACC),
        ("MLA + dense 1024", "MLA + dense 1024", WARN),
        ("v2: MLA + DeepSeekMoE", "v2: MLA + DeepSeekMoE", WARN)]
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.45), gridspec_kw=dict(width_ratios=[1.05, 1]))
y = list(range(len(runs)))[::-1]
vals = [H[k]["val"] for k, _, _ in runs]
ax[0].barh(y, [v - 4.1 for v in vals], left=4.1, color=[c for _, _, c in runs], height=0.65)
for yy, v in zip(y, vals):
    ax[0].text(v + 0.005, yy, f"{v:.3f}", va="center", fontsize=7)
ax[0].set_yticks(y); ax[0].set_yticklabels([s for _, s, _ in runs], fontsize=7)
ax[0].set_xlim(4.1, 4.62); ax[0].set_xlabel("held-out loss after 1,500 steps (lower is better)")
ax[0].set_title("(a) Same data, same steps", loc="left")
ax[0].grid(axis="x", alpha=0.3)
# ablations (result_logs/part7_exp02_deepseek.log, "ablations on held-out loss")
abl = [("8 x 1024: busiest 1/8 off", 0.332, ACC), ("8 x 1024: busiest 1/4 off", 0.499, ACC),
       ("32 x 256: busiest 1/8 off", 0.062, GOOD), ("32 x 256: busiest 1/4 off", 0.192, GOOD),
       ("v1: busiest 1/8 routed off", 0.050, HW), ("v1: busiest 1/4 routed off", 0.145, HW),
       ("v1: busiest single routed off", 0.007, HW), ("v1: shared expert off", 0.177, WARN)]
y2 = list(range(len(abl)))[::-1]
ax[1].barh(y2, [v for _, v, _ in abl], color=[c for _, _, c in abl], height=0.65)
for yy, (_, v, _) in zip(y2, abl):
    ax[1].text(v + 0.006, yy, f"+{v:.3f}", va="center", fontsize=7)
ax[1].set_yticks(y2); ax[1].set_yticklabels([s for s, _, _ in abl], fontsize=7)
ax[1].set_xlim(0, 0.6); ax[1].set_xlabel("increase of held-out loss")
ax[1].set_title("(b) Switching experts off", loc="left")
ax[1].grid(axis="x", alpha=0.3)
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(OUT, "ch22_deepseek_runs.png"), dpi=200)

# ---------------------------------------------------------------- figure 2: MLA cost
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5), gridspec_kw=dict(width_ratios=[0.8, 1.1, 1.1]))
names = ["MHA\n8/8", "GQA\n8/2", "MLA"]
kv = [4096, 1024, 576]
ax[0].bar(names, kv, color=[GREY, ACC, WARN], width=0.6)
for i, v in enumerate(kv):
    ax[0].text(i, v + 60, f"{v:,}", ha="center", fontsize=7)
ax[0].set_ylabel("bytes per token"); ax[0].set_ylim(0, 4600)
ax[0].set_title("(a) Cache, 4 layers, bf16", loc="left")
S = [512, 2048, 8192]
exp_us, abs_us = [325, 553, 1233], [309, 454, 935]
exp_fl, abs_fl = [34.2, 136.8, 547.4], [1.2, 4.5, 17.9]
ax[1].plot(S, exp_us, "o-", color=GREY, label="expand K, V")
ax[1].plot(S, abs_us, "s-", color=WARN, label="absorbed")
for s, a, b, fa, fb in zip(S, exp_us, abs_us, exp_fl, abs_fl):
    ax[1].annotate(f"{fa:g}", (s, a), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5, color=GREY, bbox=dict(fc="white", ec="none", pad=0.5))
    ax[1].annotate(f"{fb:g}", (s, b), textcoords="offset points", xytext=(0, -10), ha="center", fontsize=6.5, color=WARN)
ax[1].set_xscale("log", base=2); ax[1].set_xticks(S); ax[1].set_xticklabels([str(s) for s in S])
ax[1].set_ylim(0, 1500); ax[1].set_xlim(380, 11000)
ax[1].set_xlabel("cached tokens"); ax[1].set_ylabel("\u03bcs per step, one layer")
ax[1].set_title("(b) Absorption (labels: MFLOP)", loc="left"); ax[1].legend(loc="upper left", frameon=False, fontsize=7)
ax[1].grid(alpha=0.3)
models = ["MHA", "GQA", "MLA\nexpand", "MLA\nabsorb"]
t512, t2048 = [1.97, 2.45, 2.91, 2.46], [3.13, 4.11, 4.58, 4.08]
xx = range(len(models))
ax[2].bar([i - 0.2 for i in xx], t512, width=0.4, color=ACC, label="512")
ax[2].bar([i + 0.2 for i in xx], t2048, width=0.4, color=INK, label="2,048 cached")
ax[2].set_xticks(list(xx)); ax[2].set_xticklabels(models, fontsize=7)
ax[2].set_ylabel("ms per decoded token"); ax[2].set_ylim(0, 6.0)
ax[2].set_title("(c) Full decode step", loc="left"); ax[2].legend(loc="upper left", frameon=False, ncol=2, fontsize=7, handlelength=1, columnspacing=0.8)
ax[2].grid(axis="y", alpha=0.3)
fig.tight_layout(w_pad=0.8)
fig.savefig(os.path.join(OUT, "ch22_deepseek_mla_cost.png"), dpi=200)
print("ok")
