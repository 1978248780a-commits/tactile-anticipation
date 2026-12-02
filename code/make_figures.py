# -*- coding: utf-8 -*-
"""
论文图表生成：从 wm_results.json 生成投稿级图。

产出（论文用）：
  fig1_sameframe.png   同帧号误差对比（事件特异性，核心图）
  fig2_control.png     逐帧控制价值：预测 / 残差 / 预测+残差 / 真值
  fig3_underpred.png   滑移帧的欠预测分布
  fig4_summary.png     各模型族的 R² 与恢复率汇总
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def get(results, kind, tag="ALL"):
    for r in results.get(kind, []):
        if r.get("tag") == tag:
            return r
    return None


def fig_sameframe(res, out):
    """同帧号误差比：滑脱 / 抓住"""
    kinds = [k for k in res.keys() if get(res, k)]
    if not kinds:
        return
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.2 * len(kinds), 2.8), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        r = get(res, kind)
        pf = r.get("per_frame", [])
        if not pf:
            continue
        fr = [p["frame"] for p in pf]
        ratio = [p["ratio"] for p in pf]
        pvals = [p["p"] for p in pf]
        colors = ["tab:red" if p < 0.01 else "tab:gray" for p in pvals]
        ax.bar(fr, ratio, color=colors, alpha=0.85)
        ax.axhline(1.0, color="k", ls="--", lw=0.8)
        ax.set_xlabel("frame index")
        ax.set_ylabel("error ratio (slipped / held)")
        ax.set_title(kind)
        ax.set_yscale("log")
    fig.suptitle("Same-frame prediction error: elevation confined to the transition", y=1.02)
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def fig_control(res, out):
    """逐帧控制价值：预测 / 残差 / 预测+残差 / 真值"""
    r = get(res, list(res.keys())[0])
    if not r or "bacc_per_frame" not in r:
        print("skip fig2: 无逐帧 bacc 数据")
        return
    pf = r["bacc_per_frame"]
    fr = pf["frames"]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.plot(fr, pf["pred"], "o-", label=r"$\hat z$ (prediction)", color="tab:red", ms=3)
    ax.plot(fr, pf["resid"], "s--", label=r"$r=z-\hat z$ (residual)", color="tab:orange", ms=3)
    ax.plot(fr, pf["pred_resid"], "^-", label=r"$[\hat z, r]$", color="tab:green", ms=4, lw=1.8)
    ax.plot(fr, pf["true"], "k:", label=r"$z$ (oracle)", lw=1.2)
    ax.set_xlabel("frame index")
    ax.set_ylabel("balanced accuracy")
    ax.set_title("Control value of feature sets")
    ax.legend(loc="lower right")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def fig_underpred(res, out):
    """各模型族的欠预测中位数"""
    kinds, vals, r2s, persist = [], [], [], []
    for k in res:
        r = get(res, k)
        if r and "under_median" in r:
            kinds.append(k)
            vals.append(r["under_median"])
            r2s.append(r.get("r2", np.nan))
            persist.append(r.get("r2_persistence", np.nan))
    if not kinds:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    x = np.arange(len(kinds))
    axes[0].bar(x, vals, color="tab:purple", alpha=0.85)
    axes[0].axhline(1.0, color="k", ls="--", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(kinds)
    axes[0].set_ylabel("predicted / true change at onset")
    axes[0].set_title("Under-prediction of transitions")

    w = 0.35
    axes[1].bar(x - w / 2, r2s, w, label="model", color="tab:blue", alpha=0.85)
    axes[1].bar(x + w / 2, persist, w, label="persistence", color="tab:orange", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(kinds)
    axes[1].set_ylabel(r"$R^2$")
    axes[1].set_title("Model vs. persistence baseline")
    axes[1].legend()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def fig_summary(res, out):
    """各模型族的 gap 与恢复率"""
    kinds, gap_pred, gap_ps, rec = [], [], [], []
    for k in res:
        r = get(res, k)
        if r and "gap_pred" in r:
            kinds.append(k)
            gap_pred.append(r["gap_pred"])
            gap_ps.append(r["gap_ps"])
            rec.append(r.get("recovery", np.nan))
    if not kinds:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    x = np.arange(len(kinds))
    w = 0.35
    ax.bar(x - w / 2, gap_pred, w, label="prediction only", color="tab:red", alpha=0.85)
    ax.bar(x + w / 2, gap_ps, w, label="prediction + residual", color="tab:green", alpha=0.85)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(kinds)
    ax.set_ylabel("control loss vs. oracle")
    ax.set_title("Residual closes the control gap")
    ax.legend()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="wm_results.json")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with open(args.results) as f:
        data = json.load(f)
    res = data["results"]
    print("models:", list(res.keys()))
    for k in res:
        r = get(res, k)
        if r:
            print("  {}: R2={:.3f} onset={:.2f} recovery={:.0%}".format(
                k, r.get("r2", np.nan), r.get("onset_ratio", np.nan),
                r.get("recovery", np.nan)))

    fig_sameframe(res, os.path.join(args.outdir, "fig1_sameframe.png"))
    fig_control(res, os.path.join(args.outdir, "fig2_control.png"))
    fig_underpred(res, os.path.join(args.outdir, "fig3_underpred.png"))
    fig_summary(res, os.path.join(args.outdir, "fig4_summary.png"))


if __name__ == "__main__":
    main()
