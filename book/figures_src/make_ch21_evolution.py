"""Book figures for Chapter 21 (From MiniGPT to DeepSeek and Qwen). Numbers come from
result_logs/part7_exp01_architecture.log and the config.json files in experiments/part7_phase1_architecture/configs/
(the per-token cache sizes are the formulas of part7_exp01_architecture.py, sec 4).

Run: /home/hongming/03_others/tools/.venv/bin/python book/figures_src/make_ch21_evolution.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
OUT = os.path.join(R, "book", "figures")
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 6.5, "legend.framealpha": 0.85, "figure.dpi": 200,
                     "lines.linewidth": 1.3, "lines.markersize": 3})
W = 6.3

# bytes per token (bf16) from the log, sec 4: elements x 2
kv = {"MiniGPT, GQA 8/2": (512 * 2, 0, "C0", "o-"),
      "DeepSeek-V3, MLA latent": (35136 * 2, 0, "C3", "o-"),
      "DeepSeek-V3, per-head K/V": (2498560 * 2, 0, "C7", "o--"),
      "Qwen3.6, 10 attn layers + GDN state": (10240 * 2, 30 * (32 * 128 * 128 * 4 + 8192 * 3 * 2), "C2", "o-")}
ctx = [2 ** i for i in range(9, 18)]          # 512 ... 131072
fig, ax = plt.subplots(1, 3, figsize=(W, 2.85), gridspec_kw=dict(width_ratios=[1.15, 1.0, 0.95]))
for k, (b, extra, c, st) in kv.items():
    ax[0].plot(ctx, [(b * t + extra) / 2 ** 30 for t in ctx], st, color=c, label=k)
ax[0].set_xscale("log", base=2)
ax[0].set_yscale("log")
ax[0].set_xticks([2 ** 9, 2 ** 11, 2 ** 13, 2 ** 15, 2 ** 17])
ax[0].set_xticklabels(["512", "2K", "8K", "32K", "128K"])
ax[0].set_xlabel("context length (tokens)")
ax[0].set_ylabel("GiB per sequence (bf16)")
ax[0].set_ylim(3e-4, 2e3)

# decode step, sec 5 (d)
T = [512, 2048, 8192, 32768]
att = [28.2, 45.9, 142.0, 764.8]
gdn = [66.4, 66.5, 66.3, 66.4]
ax[1].plot(T, att, "o-", color="C3", label="softmax attention\n(reads the KV cache)")
ax[1].plot(T, gdn, "s-", color="C2", label="gated delta rule\n(updates $S$)")
ax[1].set_xscale("log", base=2)
ax[1].set_yscale("log")
ax[1].set_xticks(T)
ax[1].set_xticklabels(["512", "2K", "8K", "32K"])
ax[1].set_xlabel("context length (tokens)")
ax[1].set_ylabel(r"$\mu$s per decode step")
ax[1].set_yticks([30, 100, 300, 1000])
ax[1].set_yticklabels(["30", "100", "300", "1000"])
ax[1].minorticks_off()
ax[1].legend(loc="upper left", fontsize=5.8)

# total vs active parameters, sec 2-4
names = ["MiniGPT", "DeepSeek\nV3 / R1", "Qwen3.6\n35B-A3B"]
tot = [5441792, 671026419200, 34660610688]
act = [5441792, 36625618432, 2946429568]
ax[2].bar(range(3), tot, 0.6, color="C7", alpha=0.45, label="total")
ax[2].bar(range(3), act, 0.6, color="C0", label="active per token")
for i, (t, a) in enumerate(zip(tot, act)):
    ax[2].text(i, t * 1.6, f"{100 * a / t:.1f}%" if i else "100%", ha="center", fontsize=6.5)
ax[2].set_yscale("log")
ax[2].set_ylim(1e6, 3e14)
ax[2].set_xticks(range(3))
ax[2].set_xticklabels(names, fontsize=6.0)
ax[2].set_ylabel("parameters")
ax[2].legend(loc="upper left", fontsize=5.8)
for i, (a, t) in enumerate(zip(ax, ("KV cache / state per sequence", "one decode step (toy)",
                                    "total vs active"))):
    a.set_title(f"({chr(97 + i)}) {t}")
    a.grid(alpha=0.3)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6.3)
fig.tight_layout(pad=0.4, w_pad=0.8, rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(OUT, "ch21_evolution_costs.png"))
plt.close(fig)
print("wrote ch21_evolution_costs.png")
