# -*- coding: utf-8 -*-
"""
机制检验：残差的增益是否随「事件突然程度」增长？

假设
----
若残差的价值来自「被平滑掉的状态转换」，那么转换越剧烈（越突然），
世界模型欠预测越严重，残差的补救作用就越大。

做法
----
1. 对每个样本计算「突然程度」= 相邻帧间最大状态变化量
2. 按突然程度分成四分位
3. 在每一档内分别用 ẑ 与 [ẑ, r] 做控制判别，比较增益
"""
import argparse
import glob
import json
import os

import deepdish as dd
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

DS = (24, 32)
K_FOLD = 5


def downsample(f):
    N, T, H, W = f.shape
    h, w = H // DS[0], W // DS[1]
    o = f[:, :, :h * DS[0], :w * DS[1]]
    return o.reshape(N, T, DS[0], h, DS[1], w).mean(axis=(3, 5)).astype(np.float32)


def folds_strat(y, k=K_FOLD, seed=0):
    rng = np.random.RandomState(seed)
    kk = int(min(k, max(2, min(np.bincount(y)))))
    fs = [[] for _ in range(kk)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            fs[i % kk].append(j)
    return [np.array(x, dtype=int) for x in fs if len(x)]


def pca_fit(X, n):
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    cov = Xc.T @ Xc / max(len(Xc) - 1, 1)
    ev, evec = np.linalg.eigh(cov)
    return mu, evec[:, np.argsort(ev)[::-1][:int(min(n, evec.shape[1]))]].T


class GRUWM(nn.Module):
    def __init__(self, d, hidden=128):
        super().__init__()
        self.enc = nn.Linear(d, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.dec = nn.Linear(hidden, d)
        nn.init.zeros_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)

    def forward(self, z):
        out, _ = self.gru(torch.relu(self.enc(z)))
        return z + self.dec(out)


def lda_bacc(X, y, k=K_FOLD, seed=0):
    fs = folds_strat(y, k, seed)
    if len(fs) < 2:
        return np.nan
    sc = []
    for i in range(len(fs)):
        te = fs[i]
        tr = np.concatenate([fs[j] for j in range(len(fs)) if j != i])
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        c0, c1 = ytr == 0, ytr == 1
        if c0.sum() < 2 or c1.sum() < 2:
            continue
        mu0, mu1 = Xtr[c0].mean(0), Xtr[c1].mean(0)
        S0 = np.cov(Xtr[c0].T).reshape(X.shape[1], X.shape[1])
        S1 = np.cov(Xtr[c1].T).reshape(X.shape[1], X.shape[1])
        Sw = (S0 * (c0.sum() - 1) + S1 * (c1.sum() - 1)) / max(c0.sum() + c1.sum() - 2, 1)
        Sw += np.eye(X.shape[1]) * 1e-3 * (np.trace(Sw) / X.shape[1] + 1e-8)
        try:
            w = np.linalg.solve(Sw, mu1 - mu0)
        except np.linalg.LinAlgError:
            w = mu1 - mu0
        b = -0.5 * w @ (mu0 + mu1)
        pred = (Xte @ w + b > 0).astype(int)
        tpr = (pred[yte == 1] == 1).mean() if (yte == 1).any() else 0.0
        tnr = (pred[yte == 0] == 0).mean() if (yte == 0).any() else 0.0
        sc.append(0.5 * (tpr + tnr))
    return float(np.mean(sc)) if sc else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=[r"D:\dsh-python\src\tacto-main\experiments\grasp_stability\data\grasp_slip_multi_b"])
    ap.add_argument("--n_comp", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1200)
    ap.add_argument("--out", default="residual_vs_abruptness.json")
    args = ap.parse_args()

    D_, Z_, L_ = [], [], []
    for d in args.dirs:
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            b = os.path.basename(f)
            if not all(os.path.exists(os.path.join(f, "{}_{}.h5".format(b, k)))
                       for k in ("depthL", "objPos", "label")):
                continue
            try:
                raw = np.asarray(dd.io.load(os.path.join(f, b + "_depthL.h5")))
                D_.append(downsample(raw))
                del raw
                Z_.append(np.asarray(dd.io.load(os.path.join(f, b + "_objPos.h5"))))
                L_.append(np.asarray(dd.io.load(os.path.join(f, b + "_label.h5"))))
            except Exception:
                continue
    depth = np.concatenate(D_)
    zobj = np.concatenate(Z_)[:, :, 2]
    y = np.concatenate(L_).astype(int)
    lift = (zobj.max(1) - zobj[:, 0]) > 0.10
    depth, y, zobj = depth[lift], y[lift], zobj[lift]
    print("抬起 {} | 抓住 {} | 滑脱 {}".format(len(y), int((y == 1).sum()), int((y == 0).sum())))

    D = depth.reshape(len(y), depth.shape[1], -1)
    T = depth.shape[1]
    mu, comps = pca_fit(D.reshape(-1, D.shape[-1]), args.n_comp)
    Z = ((D.reshape(-1, D.shape[-1]) - mu) @ comps.T).reshape(len(y), T, comps.shape[0])
    nc = comps.shape[0]

    folds = folds_strat(y, K_FOLD, 0)
    Z_hat = np.zeros_like(Z)
    for i in range(len(folds)):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        torch.manual_seed(0)
        net = GRUWM(nc)
        opt = torch.optim.Adam(net.parameters(), lr=5e-3)
        X = torch.tensor(Z[tr, :-1], dtype=torch.float32)
        Y = torch.tensor(Z[tr, 1:], dtype=torch.float32)
        net.train()
        for _ in range(args.epochs):
            opt.zero_grad()
            ((net(X) - Y) ** 2).mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            Z_hat[te, 1:] = net(torch.tensor(Z[te, :-1], dtype=torch.float32)).numpy()
            Z_hat[te, 0] = Z[te, 0]
    R = Z - Z_hat

    # 突然程度：相邻帧最大变化量
    abrupt = np.linalg.norm(np.diff(Z, axis=1), axis=2).max(axis=1)
    qs = np.quantile(abrupt, [0.25, 0.5, 0.75])
    bins = np.digitize(abrupt, qs)
    labels = ["Q1 (smoothest)", "Q2", "Q3", "Q4 (most abrupt)"]

    print("\n{:<18} {:>5} {:>10} {:>10} {:>10} {:>10}".format(
        "quartile", "n", "bacc(pred)", "bacc(+res)", "gain", "held%"))
    out = []
    for b in range(4):
        s = bins == b
        if s.sum() < 30:
            continue
        bp = np.nanmean([lda_bacc(Z_hat[s, t, :], y[s]) for t in range(1, T)])
        bps = np.nanmean([lda_bacc(np.hstack([Z_hat[s, t, :], R[s, t, :]]), y[s])
                          for t in range(1, T)])
        rec = {"quartile": labels[b], "n": int(s.sum()),
               "bacc_pred": float(bp), "bacc_pred_resid": float(bps),
               "gain": float(bps - bp), "held_pct": float((y[s] == 1).mean() * 100),
               "abruptness_max": float(abrupt[s].max())}
        out.append(rec)
        print("{:<18} {:>5} {:>10.3f} {:>10.3f} {:>10.3f} {:>9.0f}%".format(
            labels[b], int(s.sum()), bp, bps, bps - bp, rec["held_pct"]))

    with open(args.out, "w") as f:
        json.dump({"n": int(len(y)), "quartiles": out}, f, indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
