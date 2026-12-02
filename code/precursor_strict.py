# -*- coding: utf-8 -*-
"""
严格版前兆检验：**当前仍稳定时**，能否预测下一帧会滑？

条件筛选
    样本：drop[t] <= 5mm（此刻还没滑）
    标签：drop[t+1] > 5mm（下一帧滑了）
这样排除了「已经在滑→继续滑」的平凡预测。

对照
    A. 仅帧号      （时间基线）
    B. 仅触觉
    C. 帧号 + 触觉
    D. 仅当前状态幅度 ||z_t - z_{t-1}||  （一个不用模型的简单基线）
"""
import argparse
import glob
import json
import os

import deepdish as dd
import numpy as np

DS = (24, 32)


def downsample_arr(dep):
    n, T, H, W = dep.shape
    h, w = H // DS[0], W // DS[1]
    o = dep[:, :, :h * DS[0], :w * DS[1]]
    return o.reshape(n, T, DS[0], h, DS[1], w).mean(axis=(3, 5)).reshape(n, T, -1).astype(np.float32)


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


def logistic_cv(X, y, folds, l2=1e-2):
    scores = np.zeros(len(y))
    for i in range(len(folds)):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xtr = np.hstack([(X[tr] - mu) / sd, np.ones((len(tr), 1))])
        Xte = np.hstack([(X[te] - mu) / sd, np.ones((len(te), 1))])
        w = np.zeros(Xtr.shape[1])
        for _ in range(400):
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
    ap.add_argument("--dirs", nargs="+",
                    default=[r"D:\dsh-python\src\tacto-main\experiments\grasp_stability\data\grasp_slip_multi_b"])
    ap.add_argument("--n_comp", type=int, default=20)
    ap.add_argument("--stable_mm", type=float, default=5.0)
    ap.add_argument("--out", default="precursor_strict.json")
    args = ap.parse_args()

    D_, Z_, L_ = [], [], []
    for d in args.dirs:
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            b = os.path.basename(f)
            if not all(os.path.exists(os.path.join(f, "{}_{}.h5".format(b, k)))
                       for k in ("depthL", "objPos", "label")):
                continue
            try:
                D_.append(np.asarray(dd.io.load(os.path.join(f, b + "_depthL.h5"))))
                Z_.append(np.asarray(dd.io.load(os.path.join(f, b + "_objPos.h5"))))
                L_.append(np.asarray(dd.io.load(os.path.join(f, b + "_label.h5"))))
            except Exception:
                continue
    depth = np.concatenate(D_)
    zobj = np.concatenate(Z_)[:, :, 2]
    y = np.concatenate(L_).astype(int)
    lift = (zobj.max(1) - zobj[:, 0]) > 0.10
    depth, y, zobj = depth[lift], y[lift], zobj[lift]
    n, T = len(y), depth.shape[1]

    drop = zobj.max(1, keepdims=True) - zobj
    flat = downsample_arr(depth)
    mu, comps = pca_fit(flat.reshape(-1, flat.shape[-1]), args.n_comp)
    Z = ((flat.reshape(-1, flat.shape[-1]) - mu) @ comps.T).reshape(n, T, comps.shape[0])
    print("抬起 {} | 触觉维度 {}".format(n, comps.shape[0]))

    print("\n条件：当前 drop[t] <= {:.0f}mm（仍稳定），预测 drop[t+1] > {:.0f}mm".format(
        args.stable_mm, args.stable_mm))
    print("{:<4} {:>6} {:>6} {:>8} {:>8} {:>8} {:>9} {:>8}".format(
        "t", "n", "n_pos", "A:frame", "B:tactile", "C:both", "D:delta", "C-A"))

    rows = []
    thr = args.stable_mm / 1000.0
    for t in range(T - 1):
        ok = drop[:, t] <= thr
        lab = (drop[:, t + 1] > thr).astype(int)
        lab, ok2 = lab[ok], None
        idx = np.where(ok)[0]
        if len(idx) < 60 or lab.sum() < 15 or (len(lab) - lab.sum()) < 15:
            continue
        folds = folds_strat(lab, 5, 0)
        Xf = np.full((len(idx), 1), float(t))
        Xt = Z[idx, t, :]
        Xd = np.linalg.norm(Z[idx, t, :] - Z[idx, max(t - 1, 0), :], axis=1, keepdims=True)
        sA = logistic_cv(Xf, lab, folds)
        sB = logistic_cv(Xt, lab, folds)
        sC = logistic_cv(np.hstack([Xf, Xt]), lab, folds)
        sD = logistic_cv(Xd, lab, folds)
        aA, aB = auc_score(sA, lab), auc_score(sB, lab)
        aC, aD = auc_score(sC, lab), auc_score(sD, lab)
        rows.append(dict(t=t, n=len(idx), n_pos=int(lab.sum()), auc_frame=float(aA),
                         auc_tactile=float(aB), auc_both=float(aC), auc_delta=float(aD)))
        print("{:<4} {:>6} {:>6} {:>8.3f} {:>8.3f} {:>8.3f} {:>9.3f} {:>8.3f}".format(
            t, len(idx), int(lab.sum()), aA, aB, aC, aD, aC - aA))

    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
