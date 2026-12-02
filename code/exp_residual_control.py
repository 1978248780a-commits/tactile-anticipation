# -*- coding: utf-8 -*-
"""
对照实验：残差的增益来自「信息」还是来自「多了几个特征维度」？

三种特征集对比（同一世界模型、同一探针、同一交叉验证）
    A. ẑ                  仅预测
    B. [ẑ, r]             预测 + 真实残差
    C. [ẑ, r_shuffled]    预测 + 打乱后的残差（分布相同，与样本的对应关系被破坏）
    D. [ẑ, noise]         预测 + 同维度高斯噪声

判定
----
若 B > C ≈ A，则增益来自残差携带的**信息**，不是维度。
若 B ≈ C，则说明只是增加了特征维度，我们的解释不成立。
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
    kk = int(min(k, min(np.bincount(y))))
    if kk < 2:
        return []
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
    n = int(min(n, evec.shape[1]))
    return mu, evec[:, np.argsort(ev)[::-1][:n]].T


class GRUWM(nn.Module):
    def __init__(self, d, hidden=128):
        super().__init__()
        self.enc = nn.Linear(d, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.dec = nn.Linear(hidden, d)
        nn.init.zeros_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)

    def forward(self, z):
        h = torch.relu(self.enc(z))
        out, _ = self.gru(h)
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
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--out", default="residual_control.json")
    args = ap.parse_args()

    device = torch.device("cpu")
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
        net = GRUWM(nc).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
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
    print("世界模型 R^2 = {:.3f}".format(
        1 - ((Z[:, 1:] - Z_hat[:, 1:]) ** 2).sum() /
        ((Z[:, 1:] - Z[:, 1:].mean(0, keepdims=True)) ** 2).sum()))

    rng = np.random.RandomState(0)
    perm = rng.permutation(len(y))
    R_shuf = R[perm]                                   # 打乱：破坏对应关系，保留分布
    noise = rng.randn(*R.shape).astype(np.float32) * R.std()

    sets = {
        "pred only (z_hat)": Z_hat,
        "pred + true residual": np.concatenate([Z_hat, R], axis=2),
        "pred + SHUFFLED residual": np.concatenate([Z_hat, R_shuf], axis=2),
        "pred + gaussian noise": np.concatenate([Z_hat, noise], axis=2),
        "raw state (z)": Z,
    }

    print("\n{:<28} {:>10} {:>10} {:>10}".format("feature set", "frame4", "frame5", "mean"))
    out = {}
    for name, X in sets.items():
        per = {}
        for t in range(1, T):
            per[t] = lda_bacc(X[:, t, :], y)
        vals = [v for v in per.values() if not np.isnan(v)]
        mean = float(np.mean(vals))
        out[name] = {"per_frame": {int(k): float(v) for k, v in per.items()}, "mean": mean}
        print("{:<28} {:>10.3f} {:>10.3f} {:>10.3f}".format(
            name, per.get(4, np.nan), per.get(5, np.nan), mean))

    with open(args.out, "w") as f:
        json.dump({"n": int(len(y)), "results": out}, f, indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
