# -*- coding: utf-8 -*-
"""
证伪实验：事件加权 MSE 能否改善控制？

用修正后的采集协议重做 IMPACT 式的事件加权：
    w_t = 1 + λ·‖z_{t+1} − z_t‖ / mean(‖Δ‖)
    loss = mean( w_t · (ẑ_{t+1} − z_{t+1})² )

对每个 λ，报告：
  R²（整体预测质量，加权通常变差）
  欠预测中位数（加权应当修好）
  bacc_pred（仅用预测）与 bacc_true（oracle）—— 关键：控制是否改善

结论预期：λ 增大 → 欠预测被修好 → 但 bacc_pred 不变。
"""
import argparse
import glob
import json
import os

import deepdish as dd
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

# 小模型上多线程的开销大于收益（实测 6 核满载反而更慢），强制单线程
torch.set_num_threads(1)

DS = (24, 32)
K_FOLD = 5
SLIP_DROP = 0.005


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


def lda_bacc(X, y, k=K_FOLD, seed=0):
    fs = folds_strat(y, k, seed)
    if len(fs) < 2:
        return float("nan")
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
    return float(np.mean(sc)) if sc else float("nan")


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


def train_weighted(Ztr, lam, device, epochs, lr):
    torch.manual_seed(0)
    net = GRUWM(Ztr.shape[-1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X = torch.tensor(Ztr[:, :-1], dtype=torch.float32, device=device)
    Y = torch.tensor(Ztr[:, 1:], dtype=torch.float32, device=device)
    delta = (Y - X).norm(dim=2)
    w = (1.0 + lam * (delta / max(delta.mean().item(), 1e-9))).unsqueeze(-1)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = (w * (net(X) - Y) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, Zte, device):
    X = torch.tensor(Zte[:, :-1], dtype=torch.float32, device=device)
    out = np.zeros_like(Zte)
    out[:, 1:] = net(X).cpu().numpy()
    out[:, 0] = Zte[:, 0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=["D:\\dsh-python\\src\\tacto-main\\experiments\\grasp_stability\\data\\grasp_slip_multi_b"])
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 3.0, 10.0])
    ap.add_argument("--n_comp", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--out", default="reweight_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    D_, Z_, L_ = [], [], []
    for d in args.dirs:
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            b = os.path.basename(f)
            need = ("depthL", "objPos", "label")
            if not all(os.path.exists(os.path.join(f, "{}_{}.h5".format(b, k))) for k in need):
                continue
            try:
                D_.append(np.asarray(dd.io.load(os.path.join(f, b + "_depthL.h5"))))
                Z_.append(np.asarray(dd.io.load(os.path.join(f, b + "_objPos.h5"))))
                L_.append(np.asarray(dd.io.load(os.path.join(f, b + "_label.h5"))))
            except Exception:
                continue
    depth = np.concatenate(D_)
    zobj = np.concatenate(Z_)[:, :, 2]
    lab = np.concatenate(L_)
    lift = (zobj.max(1) - zobj[:, 0]) > 0.10
    depth, zobj, lab = depth[lift], zobj[lift], lab[lift]
    y = lab.astype(int)
    print("抬起 {} | 抓住 {} | 滑脱 {}".format(len(y), int((y == 1).sum()), int((y == 0).sum())))

    D = downsample(depth).reshape(len(y), depth.shape[1], -1)
    T = depth.shape[1]
    mu, comps = pca_fit(D.reshape(-1, D.shape[-1]), args.n_comp)
    Z = ((D.reshape(-1, D.shape[-1]) - mu) @ comps.T).reshape(len(y), T, comps.shape[0])

    # 滑移起始帧
    onset = np.full(len(y), -1, dtype=int)
    for i in range(len(y)):
        pk = int(np.argmax(zobj[i]))
        after = np.where(zobj[i] < zobj[i].max() - SLIP_DROP)[0]
        after = after[after > pk]
        if len(after):
            onset[i] = int(after[0])

    folds = folds_strat(y, K_FOLD, 0)
    out = []
    for lam in args.lambdas:
        Z_hat = np.zeros_like(Z)
        for i in range(len(folds)):
            te = folds[i]
            tr = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
            net = train_weighted(Z[tr], lam, device, args.epochs, args.lr)
            Z_hat[te] = predict(net, Z[te], device)

        ssr = ((Z[:, 1:] - Z_hat[:, 1:]) ** 2).sum()
        sst = ((Z[:, 1:] - Z[:, 1:].mean(0, keepdims=True)) ** 2).sum()
        r2 = float(1 - ssr / max(sst, 1e-12))

        err = ((Z - Z_hat) ** 2).mean(2)
        on_e, quiet_e = [], []
        for i in range(len(y)):
            t = onset[i]
            if 1 <= t < T:
                on_e.append(err[i, t])
            pk = int(np.argmax(zobj[i]))
            for tt in range(1, max(pk, 2)):
                quiet_e.append(err[i, tt])
        on_e, quiet_e = np.array(on_e), np.array(quiet_e)
        ratio = float(on_e.mean() / max(quiet_e.mean(), 1e-15)) if len(on_e) else float("nan")

        rs = []
        for i in range(len(y)):
            t = onset[i]
            if 1 <= t < T:
                tv = np.linalg.norm(Z[i, t] - Z[i, t - 1])
                if tv > 1e-4:
                    rs.append(np.linalg.norm(Z_hat[i, t] - Z[i, t - 1]) / tv)
        under = float(np.median(rs)) if rs else float("nan")

        b_pred = np.nanmean([lda_bacc(Z_hat[:, t, :], y) for t in range(1, T)])
        b_true = np.nanmean([lda_bacc(Z[:, t, :], y) for t in range(1, T)])
        rec = {"lambda": lam, "r2": r2, "onset_ratio": ratio, "under_median": under,
               "bacc_pred": float(b_pred), "bacc_true": float(b_true),
               "gap": float(b_true - b_pred)}
        out.append(rec)
        print("  lam={:.1f}: R2={:.3f} onset={:.2f} under={:.3f} bacc_pred={:.3f} (true {:.3f}) gap={:+.3f}".format(
            lam, r2, ratio, under, b_pred, b_true, b_true - b_pred), flush=True)

    with open(args.out, "w") as f:
        json.dump({"n": int(len(y)), "results": out}, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
