# -*- coding: utf-8 -*-
"""
量化「前兆视界」：滑移前多少步，触觉还能可靠预测？

方法
----
1. 每个滑脱样本定位精确的滑移起始步 t_on（高度首次下降 > 5mm）
2. 按「距滑移还有 Δ 步」对齐：取 t = t_on - Δ 的那一帧
3. 负样本：抓住的样本在**相同绝对步数 t** 的帧（控制载荷进度相同）
4. 在每个 Δ 上训练分类器，报告 AUC

判定
----
视界 = 满足 AUC >= 0.8 的最大 Δ。
    Δ <= 4 步  → 前兆几乎不存在，预期性控制在物理上没有空间
    Δ >= 20 步 → 前兆存在，方向成立
"""
import argparse
import glob
import json
import os

import deepdish as dd
import numpy as np

DS = (24, 32)


def down(d):
    H, W = d.shape
    h, w = H // DS[0], W // DS[1]
    o = d[:h * DS[0], :w * DS[1]]
    return o.reshape(DS[0], h, DS[1], w).mean(axis=(1, 3)).astype(np.float32)


def pca_fit(X, n):
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    cov = Xc.T @ Xc / max(len(Xc) - 1, 1)
    ev, evec = np.linalg.eigh(cov)
    return mu, evec[:, np.argsort(ev)[::-1][:int(min(n, evec.shape[1]))]].T


def auc_score(scores, labels):
    labels = np.asarray(labels)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    auc = 0.0
    for p in pos:
        auc += (p > neg).sum() + 0.5 * (p == neg).sum()
    return auc / (len(pos) * len(neg))


def logistic_cv(X, y, folds, l2=1e-2, iters=500):
    scores = np.zeros(len(y))
    for i in range(len(folds)):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xtr = np.hstack([(X[tr] - mu) / sd, np.ones((len(tr), 1))])
        Xte = np.hstack([(X[te] - mu) / sd, np.ones((len(te), 1))])
        w = np.zeros(Xtr.shape[1])
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-np.clip(Xtr @ w, -30, 30)))
            w -= 1.0 * (Xtr.T @ (p - y[tr]) / len(tr) + l2 * w)
        scores[te] = 1.0 / (1.0 + np.exp(-np.clip(Xte @ w, -30, 30)))
    return scores


def folds_strat(y, k=5, seed=0):
    rng = np.random.RandomState(seed)
    kk = int(min(k, max(2, min(np.bincount(y)))))
    fs = [[] for _ in range(kk)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            fs[i % kk].append(j)
    return [np.array(x, dtype=int) for x in fs if len(x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\dsh-python\src\tacto-main\experiments\grasp_stability\data\highrate")
    ap.add_argument("--n_comp", type=int, default=20)
    ap.add_argument("--deltas", type=int, nargs="+",
                    default=[0, 2, 4, 6, 8, 10, 14, 18, 24, 30, 40, 60])
    ap.add_argument("--stable_mm", type=float, default=5.0)
    ap.add_argument("--out", default="horizon.json")
    args = ap.parse_args()

    thr = args.stable_mm / 1000.0
    recs = []
    for f in sorted(glob.glob(os.path.join(args.dir, "*.h5"))):
        try:
            r = dd.io.load(f)
            recs.append(dict(depth=np.asarray(r["depth"]), z=np.asarray(r["objPos"])[:, 2],
                             steps=np.asarray(r["steps"]), label=int(r["label"])))
        except Exception:
            continue
    print("载入 {} 个样本".format(len(recs)))

    # 统一到步数网格（除首帧外都是 stride 2）
    lens = [len(r["steps"]) for r in recs]
    T = int(np.median(lens))
    D, Zs, SS, LAB = [], [], [], []
    for r in recs:
        k = min(T, len(r["steps"]))
        D.append(np.stack([down(d) for d in r["depth"][:k]]))
        Zs.append(r["z"][:k]); SS.append(r["steps"][:k]); LAB.append(r["label"])
    D, Zs, SS, LAB = np.stack(D), np.stack(Zs), np.stack(SS), np.array(LAB)
    n = len(LAB)
    print("对齐后: {} 样本 x {} 帧 | 抓住 {} 滑脱 {}".format(
        n, T, int((LAB == 1).sum()), int((LAB == 0).sum())))

    # drop：相对「抬升后的峰值」。注意机械臂 IK 有跟踪滞后，采样窗口开头
    # 物体可能还在缓慢上升，因此只从**峰值帧之后**开始判定滑移起始。
    peak_idx = np.argmax(Zs[:, 1:], axis=1) + 1
    peak = Zs[np.arange(n), peak_idx]
    drop = peak[:, None] - Zs
    stable = drop <= thr
    stable[:, 0] = False

    onset = np.full(n, -1)
    for i in range(n):
        seg = drop[i, peak_idx[i] + 1:]
        hit = np.where(seg > thr)[0]
        if len(hit) > 0:
            onset[i] = int(hit[0]) + peak_idx[i] + 1
    slipped = (LAB == 0) & (onset >= 0)
    held = (LAB == 1)
    print("有效滑脱（有明确起始）: {} | 抓住: {}".format(int(slipped.sum()), int(held.sum())))
    on_steps = SS[np.arange(n), np.clip(onset, 0, T - 1)]
    print("滑移起始步数分布: {}".format(
        np.percentile(on_steps[slipped], [10, 50, 90]).round(0).astype(int)))

    # PCA（展平到 24*32=768 维）
    flat = D.reshape(-1, int(np.prod(D.shape[2:])))
    mu, comps = pca_fit(flat, args.n_comp)
    Zf = ((flat - mu) @ comps.T).reshape(n, T, comps.shape[0])

    print("\n{:<6} {:>7} {:>7} {:>9} {:>9}".format("Δ(步)", "n_pos", "n_neg", "AUC触觉", "AUC变化量"))
    rows = []
    for dlt in args.deltas:
        pos_idx, neg_idx = [], []
        for i in range(n):
            if slipped[i]:
                j = onset[i] - max(1, dlt // 2)   # 帧索引（每帧=2步）
                if j >= 1 and stable[i, j]:
                    pos_idx.append((i, j))
            elif held[i]:
                # 与正样本在相同绝对步数上配对
                pos_steps = [SS[i2, j2] for i2, j2 in pos_idx
                             if i2 != i][-60:]
                if pos_steps:
                    tgt = int(np.median(pos_steps))
                    cand = np.where((SS[i] == tgt) & stable[i])[0]
                    if len(cand):
                        neg_idx.append((i, int(cand[0])))
        if len(pos_idx) < 25 or len(neg_idx) < 25:
            print("{:<6} {:>7} {:>7}  样本不足".format(dlt, len(pos_idx), len(neg_idx)))
            continue
        X = np.stack([Zf[i, j] for i, j in pos_idx] + [Zf[i, j] for i, j in neg_idx])
        Xd = np.stack([np.linalg.norm(Zf[i, j] - Zf[i, max(j - 1, 0)])
                       for i, j in pos_idx] +
                      [np.linalg.norm(Zf[i, j] - Zf[i, max(j - 1, 0)])
                       for i, j in neg_idx]).reshape(-1, 1)
        y = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
        folds = folds_strat(y, 5, 0)
        s = logistic_cv(X, y, folds)
        sd_ = logistic_cv(Xd, y, folds)
        a, ad = auc_score(s, y), auc_score(sd_, y)
        rows.append(dict(delta_steps=dlt, n_pos=len(pos_idx), n_neg=len(neg_idx),
                         auc_tactile=float(a), auc_delta=float(ad)))
        print("{:<6} {:>7} {:>7} {:>9.3f} {:>9.3f}".format(dlt, len(pos_idx), len(neg_idx), a, ad))

    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    ok = [r for r in rows if r["auc_tactile"] >= 0.8]
    if ok:
        print("\n>>> 前兆视界: {} 步（AUC >= 0.8）".format(max(r["delta_steps"] for r in ok)))
    else:
        print("\n>>> AUC 从未达到 0.8，前兆视界 < 最小测试 Δ")
    print("saved", args.out)


if __name__ == "__main__":
    main()
