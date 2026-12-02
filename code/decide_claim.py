# -*- coding: utf-8 -*-
"""
决定性实验：核心 claim 到底是「残差有价值」还是「预测提供上下文」？

关键数学：r = z − ẑ，所以
    [ẑ, r]  ≡  [ẑ, z]        （可逆线性变换，张成同一空间）

若 bacc([ẑ, r]) == bacc([ẑ, z])，则「残差」只是一个重新参数化，
真正的增益来自「多给了预测 ẑ」，与残差无关。

同时测试「不需要世界模型」的替代方案：
    [z_{t-1}, z_t]   两帧观测直接拼接

若两帧观测也能到 0.605，世界模型就是多余的。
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
    ap.add_argument("--out", default="decide_claim.json")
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
                D_.append(downsample(raw)); del raw
                Z_.append(np.asarray(dd.io.load(os.path.join(f, b + "_objPos.h5"))))
                L_.append(np.asarray(dd.io.load(os.path.join(f, b + "_label.h5"))))
            except Exception:
                continue
    depth = np.concatenate(D_)
    zobj = np.concatenate(Z_)[:, :, 2]
    y = np.concatenate(L_).astype(int)
    lift = (zobj.max(1) - zobj[:, 0]) > 0.10
    depth, y = depth[lift], y[lift]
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

    # 上一帧状态
    Z_prev = np.zeros_like(Z)
    Z_prev[:, 1:] = Z[:, :-1]
    Z_prev[:, 0] = Z[:, 0]

    sets = {
        "z_t (observation)": Z,
        "z_hat (prediction)": Z_hat,
        "r (residual only)": R,
        "[z_hat, r]": np.concatenate([Z_hat, R], axis=2),
        "[z_hat, z_t]  <-- 等价于上一行": np.concatenate([Z_hat, Z], axis=2),
        "[z_{t-1}, z_t]  <-- 不用世界模型": np.concatenate([Z_prev, Z], axis=2),
        "[z_{t-1}, z_t, z_hat]": np.concatenate([Z_prev, Z, Z_hat], axis=2),
    }

    print("\n{:<34} {:>8} {:>8} {:>8}".format("feature set", "frame4", "frame5", "mean"))
    out = {}
    for name, X in sets.items():
        per = {t: lda_bacc(X[:, t, :], y) for t in range(1, T)}
        vals = [v for v in per.values() if not np.isnan(v)]
        mean = float(np.mean(vals))
        out[name] = {"per_frame": {int(k): float(v) for k, v in per.items()}, "mean": mean}
        print("{:<34} {:>8.3f} {:>8.3f} {:>8.3f}".format(
            name, per.get(4, np.nan), per.get(5, np.nan), mean))

    with open(args.out, "w") as f:
        json.dump({"n": int(len(y)), "results": out}, f, indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
