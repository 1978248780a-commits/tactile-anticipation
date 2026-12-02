# -*- coding: utf-8 -*-
"""论文主图：前兆视界曲线（AUC vs 提前时间）。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = r"C:\Users\lenovo\Documents\deepseek-harness\default-workspace\experiment"
OUT = r"C:\Users\lenovo\Documents\deepseek-harness\default-workspace\paper-wm\figures"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.dpi": 300,
})

rows = json.load(open(os.path.join(HERE, "horizon.json")))
dt = np.array([r["delta_steps"] for r in rows], float)
ms = dt / 240.0 * 1000.0                       # 仿真步 1/240 s
auc = np.array([r["auc_tactile"] for r in rows])
npos = np.array([r["n_pos"] for r in rows])

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})

# 左：视界曲线
ax[0].axhline(0.8, color="tab:red", ls="--", lw=1.0, label="AUC = 0.8 (usable)")
ax[0].axhline(0.5, color="gray", ls=":", lw=0.9, label="chance")
ax[0].plot(ms, auc, "o-", color="tab:blue", ms=4, lw=1.6)
ax[0].axvspan(0, 17, color="tab:green", alpha=0.10)
ax[0].annotate("horizon\n~17 ms", xy=(17, 0.85), xytext=(60, 0.90),
               fontsize=8, color="tab:green",
               arrowprops=dict(arrowstyle="->", color="tab:green", lw=1.0))
ax[0].set_xscale("symlog", linthresh=10)
ax[0].set_xlabel("time before slip onset (ms)")
ax[0].set_ylabel("AUC of slip prediction")
ax[0].set_ylim(0.45, 1.0)
ax[0].set_xticks([0, 8, 17, 33, 58, 125, 250])
ax[0].set_xticklabels(["0", "8", "17", "33", "58", "125", "250"])
ax[0].legend(loc="lower left", frameon=False)
ax[0].grid(alpha=0.25)

# 右：滑移起始时间分布（说明为什么远距离样本少）
on = np.array([r["n_pos"] for r in rows])
ax[1].bar(np.arange(len(dt)), npos, color="tab:gray", width=0.7)
ax[1].set_xticks(np.arange(len(dt)))
ax[1].set_xticklabels([str(int(d)) for d in dt], fontsize=7)
ax[1].set_xlabel("$\\Delta$ (sim steps)")
ax[1].set_ylabel("usable slipped trials")
ax[1].set_title("Sample loss at long horizons", fontsize=8)
ax[1].grid(alpha=0.25, axis="y")

plt.tight_layout()
p = os.path.join(OUT, "fig_horizon.png")
plt.savefig(p)
print("saved", p, flush=True)
