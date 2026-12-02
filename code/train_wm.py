# -*- coding: utf-8 -*-
"""
触觉世界模型训练与评测（GPU/CPU 自适应）。

这是论文的核心实验脚本，一次跑完：
  模型族   : linear(ridge) / gru / transformer   —— 验证机制与模型族无关
  数据源   : 可合并多个采集目录
  分组     : 合并评估 + 逐物体评估               —— 验证跨几何稳健性
  指标     : R²、滑移帧/平静帧误差比、同帧号对照、欠预测、控制 bacc（预测/预测+残差/真值）

用法：
  python train_wm.py --dirs data/grasp_slip_multi data/grasp_slip_multi_b \
      --models linear gru transformer --out wm_results.json
"""
import argparse
import glob
import json
import os
import time

import deepdish as dd
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

# 小模型上多线程的开销大于收益（实测 6 核满载反而更慢），强制单线程
torch.set_num_threads(1)

DS = (24, 32)
N_COMP = 30
K_FOLD = 5
SLIP_DROP = 0.005
MIN_DELTA = 1e-4
MIN_GROUP = 150


# ---------------- 数据 ----------------
def downsample(f):
    N, T, H, W = f.shape
    h, w = H // DS[0], W // DS[1]
    o = f[:, :, :h * DS[0], :w * DS[1]]
    return o.reshape(N, T, DS[0], h, DS[1], w).mean(axis=(3, 5)).astype(np.float32)


def load_dirs(dirs):
    """加载并**立即降采样**。

    关键：不要先攒完整 320x240 深度图再统一降采样——3000 组需要约 6.9 GiB，
    再叠加一份就 OOM。逐文件降采样后内存降约 40 倍。
    """
    D, Z, L, NM = [], [], [], []
    n_files = 0
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            b = os.path.basename(f)
            need = ("depthL", "objPos", "label")
            if not all(os.path.exists(os.path.join(f, "{}_{}.h5".format(b, k)))
                       for k in need):
                continue
            try:
                raw = np.asarray(dd.io.load(os.path.join(f, b + "_depthL.h5")))
                D.append(downsample(raw))          # 立即降到 24x32
                del raw
                Z.append(np.asarray(dd.io.load(os.path.join(f, b + "_objPos.h5"))))
                L.append(np.asarray(dd.io.load(os.path.join(f, b + "_label.h5"))))
                npth = os.path.join(f, b + "_obj_name.h5")
                if os.path.exists(npth):
                    NM.append(np.asarray(dd.io.load(npth)))
                else:
                    NM.append(np.array(["single"] * len(L[-1])))
                n_files += 1
            except Exception:
                continue
    if not D:
        return None
    return (np.concatenate(D), np.concatenate(Z), np.concatenate(L),
            np.concatenate(NM), n_files)


# ---------------- 工具 ----------------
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
    """PCA 降维（不做标准化）。

    注意：标准化会把低方差的噪声维度放大到与主成分同尺度，实测显著变差。
    真正的关键变量是 n（分量数）：30 维会严重过拟合，5–10 维才打得过持续性基线。
    """
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    cov = Xc.T @ Xc / max(len(Xc) - 1, 1)
    ev, evec = np.linalg.eigh(cov)
    n = int(min(n, evec.shape[1]))
    return mu, evec[:, np.argsort(ev)[::-1][:n]].T


def pca_transform(X, mu, comps):
    return (X - mu) @ comps.T


def ridge_fit(X, Y, alpha):
    mx, my = X.mean(0, keepdims=True), Y.mean(0, keepdims=True)
    Xc, Yc = X - mx, Y - my
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    coef = np.linalg.solve(A, Xc.T @ Yc)
    return coef, my - mx @ coef


def lda_bacc(X, y, k=K_FOLD, seed=0, reg=1e-3):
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
        Sw += np.eye(X.shape[1]) * reg * (np.trace(Sw) / X.shape[1] + 1e-8)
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


# ---------------- 模型 ----------------
class GRUWM(nn.Module):
    """残差式 GRU：ẑ_{t+1} = z_t + f(z_t)"""

    def __init__(self, d_in, hidden=128, layers=1):
        super().__init__()
        self.enc = nn.Linear(d_in, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        self.dec = nn.Linear(hidden, d_in)
        nn.init.zeros_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)

    def forward(self, z):
        h = torch.relu(self.enc(z))
        out, _ = self.gru(h)
        return z + self.dec(out)


class TransformerWM(nn.Module):
    """因果 Transformer 残差动力学。

    掩码在首次调用时缓存。每次前向重建上三角掩码是主要性能瓶颈
    （实测使训练时间增加数倍）。
    """

    def __init__(self, d_in, hidden=128, heads=4, layers=2, dropout=0.0):
        super().__init__()
        self.enc = nn.Linear(d_in, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers=layers)
        self.dec = nn.Linear(hidden, d_in)
        nn.init.zeros_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)
        self._mask = None
        self._mask_T = -1

    def _causal_mask(self, T, device):
        if self._mask is None or self._mask_T != T or self._mask.device != device:
            self._mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()
            self._mask_T = T
        return self._mask

    def forward(self, z):
        h = torch.relu(self.enc(z))
        mask = self._causal_mask(h.size(1), h.device)
        out = self.tf(h, mask=mask)
        return z + self.dec(out)


def train_torch(model, Ztr, device, epochs, lr, batch=None):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.tensor(Ztr[:, :-1], dtype=torch.float32, device=device)
    Y = torch.tensor(Ztr[:, 1:], dtype=torch.float32, device=device)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(X) - Y) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_torch(model, Zte, device):
    Z = torch.tensor(Zte[:, :-1], dtype=torch.float32, device=device)
    out = np.zeros_like(Zte)
    out[:, 1:] = model(Z).cpu().numpy()
    out[:, 0] = Zte[:, 0]
    return out


# ---------------- 评测 ----------------
def evaluate(Z, Z_hat, zobj, y, tag):
    N, T, _ = Z.shape
    res = {"tag": tag, "n": int(N), "held": int((y == 1).sum()),
           "slipped": int((y == 0).sum())}
    if N < 30 or len(np.unique(y)) < 2:
        res["note"] = "样本或类别不足"
        return res

    ssr = ((Z[:, 1:] - Z_hat[:, 1:]) ** 2).sum()
    sst = ((Z[:, 1:] - Z[:, 1:].mean(0, keepdims=True)) ** 2).sum()
    res["r2"] = float(1 - ssr / max(sst, 1e-12))

    # 持续性基线
    Zp = np.zeros_like(Z)
    Zp[:, 1:] = Z[:, :-1]
    Zp[:, 0] = Z[:, 0]
    res["r2_persistence"] = float(
        1 - ((Z[:, 1:] - Zp[:, 1:]) ** 2).sum() / max(sst, 1e-12))

    onset = np.full(N, -1, dtype=int)
    for i in range(N):
        pk = int(np.argmax(zobj[i]))
        after = np.where(zobj[i] < zobj[i].max() - SLIP_DROP)[0]
        after = after[after > pk]
        if len(after):
            onset[i] = int(after[0])

    err = ((Z - Z_hat) ** 2).mean(2)
    on_e, quiet_e = [], []
    for i in range(N):
        t = onset[i]
        if 1 <= t < T:
            on_e.append(err[i, t])
        pk = int(np.argmax(zobj[i]))
        for tt in range(1, max(pk, 2)):
            quiet_e.append(err[i, tt])
    if len(on_e) > 5 and quiet_e:
        on_e, quiet_e = np.array(on_e), np.array(quiet_e)
        tt, pp = stats.ttest_ind(on_e, quiet_e, equal_var=False)
        res["onset_ratio"] = float(on_e.mean() / max(quiet_e.mean(), 1e-15))
        res["onset_p"] = float(pp)

    # 同帧号对照
    per_frame = []
    for t in range(1, T):
        a, b = err[y == 1, t], err[y == 0, t]
        if len(a) > 3 and len(b) > 3:
            tt, pp = stats.ttest_ind(b, a, equal_var=False)
            per_frame.append({"frame": int(t), "held_err": float(a.mean()),
                              "slipped_err": float(b.mean()),
                              "ratio": float(b.mean() / max(a.mean(), 1e-15)),
                              "p": float(pp)})
    res["per_frame"] = per_frame

    rs = []
    for i in range(N):
        t = onset[i]
        if 1 <= t < T:
            tv = np.linalg.norm(Z[i, t] - Z[i, t - 1])
            if tv > MIN_DELTA:
                rs.append(np.linalg.norm(Z_hat[i, t] - Z[i, t - 1]) / tv)
    if rs:
        res["under_median"] = float(np.median(rs))
        res["under_n"] = int(len(rs))

    R = Z - Z_hat
    # 逐帧控制价值（论文表 IV / 图 2）
    pf_pred, pf_res, pf_ps, pf_true = [], [], [], []
    for t in range(1, T):
        pf_pred.append(lda_bacc(Z_hat[:, t, :], y))
        pf_res.append(lda_bacc(R[:, t, :], y))
        pf_ps.append(lda_bacc(np.hstack([Z_hat[:, t, :], R[:, t, :]]), y))
        pf_true.append(lda_bacc(Z[:, t, :], y))
    res["bacc_per_frame"] = {
        "pred": [float(v) for v in pf_pred],
        "resid": [float(v) for v in pf_res],
        "pred_resid": [float(v) for v in pf_ps],
        "true": [float(v) for v in pf_true],
        "frames": list(range(1, T)),
    }
    b_pred = np.nanmean(pf_pred)
    b_ps = np.nanmean(pf_ps)
    b_res = np.nanmean(pf_res)
    b_true = np.nanmean(pf_true)
    res.update({"bacc_pred": float(b_pred), "bacc_resid": float(b_res),
                "bacc_ps": float(b_ps), "bacc_true": float(b_true)})
    gap_pred = b_true - b_pred
    gap_ps = b_true - b_ps
    res["gap_pred"] = float(gap_pred)
    res["gap_ps"] = float(gap_ps)
    res["recovery"] = float((gap_pred - gap_ps) / gap_pred) if abs(gap_pred) > 1e-9 else float("nan")
    return res


def fit_predict(kind, Z, y, device, epochs, lr):
    """交叉拟合，返回 Z_hat"""
    N, T, nc = Z.shape
    Z_hat = np.zeros_like(Z)
    folds = folds_strat(y, K_FOLD, 0)
    if not folds:
        return None
    for i in range(len(folds)):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        if kind == "linear":
            # 内层选 alpha
            best = None
            inner = folds_strat(y[tr], 3, 1)
            for a in [1e-4, 1e-3, 1e-2, 1e-1]:
                v = 0.0
                if inner:
                    for k in range(len(inner)):
                        ite = inner[k]
                        itr = np.concatenate([inner[j] for j in range(len(inner)) if j != k])
                        co, ic = ridge_fit(Z[tr][itr, :-1].reshape(-1, nc),
                                           Z[tr][itr, 1:].reshape(-1, nc), a)
                        pr = (Z[tr][ite, :-1].reshape(-1, nc) @ co + ic)
                        v -= ((Z[tr][ite, 1:].reshape(-1, nc) - pr) ** 2).mean()
                if best is None or v > best[1]:
                    best = (a, v)
            a = best[0] if best else 1e-3
            co, ic = ridge_fit(Z[tr, :-1].reshape(-1, nc), Z[tr, 1:].reshape(-1, nc), a)
            Z_hat[te, 1:] = (Z[te, :-1].reshape(-1, nc) @ co + ic).reshape(len(te), T - 1, nc)
            Z_hat[te, 0] = Z[te, 0]
        else:
            torch.manual_seed(0)
            if kind == "gru":
                net = GRUWM(nc)
            elif kind == "transformer":
                net = TransformerWM(nc)
            else:
                raise ValueError(kind)
            net = train_torch(net, Z[tr], device, epochs, lr)
            Z_hat[te] = predict_torch(net, Z[te], device)
    return Z_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=["data/grasp_slip_multi", "data/grasp_slip_multi_b"])
    ap.add_argument("--models", nargs="+", default=["linear", "gru", "transformer"])
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--n_comp", type=int, default=8,
                    help="PCA 分量数；30 会严重过拟合，5–10 才打得过持续性基线")
    ap.add_argument("--out", default="wm_results.json")
    ap.add_argument("--per_object", action="store_true", default=True)
    ap.add_argument("--skip_per_object", action="store_true",
                    help="只跑合并组（Transformer 逐物体训练较慢时用）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0), flush=True)

    got = load_dirs(args.dirs)
    if got is None:
        print("无数据")
        return
    depth, objpos, lab, names, nf = got
    zobj = objpos[:, :, 2]
    print("文件 {} | 样本 {}".format(nf, len(depth)), flush=True)

    lift = (zobj.max(1) - zobj[:, 0]) > 0.10
    depth, zobj, lab, names = depth[lift], zobj[lift], lab[lift], names[lift]
    y = lab.astype(int)
    print("抬起 {} ({:.1%}) | 抓住 {} | 滑脱 {}".format(
        len(y), lift.mean(), int((y == 1).sum()), int((y == 0).sum())), flush=True)

    # depth 在 load_dirs 中已降采样到 (24,32)
    D = depth.reshape(len(y), depth.shape[1], -1)
    T = depth.shape[1]

    out = {"n_lifted": int(len(y)), "n_held": int((y == 1).sum()),
           "n_slipped": int((y == 0).sum()), "device": str(device), "results": {}}

    for kind in args.models:
        print("\n=== {} ===".format(kind), flush=True)
        st = time.time()
        mu, comps = pca_fit(D.reshape(-1, D.shape[-1]), args.n_comp)
        Z = pca_transform(D.reshape(-1, D.shape[-1]), mu, comps).reshape(
            len(y), T, comps.shape[0])

        Z_hat = fit_predict(kind, Z, y, device, args.epochs, args.lr)
        if Z_hat is None:
            print("  折数不足，跳过")
            continue
        all_res = evaluate(Z, Z_hat, zobj, y, "ALL")
        all_res["seconds"] = round(time.time() - st, 1)
        out["results"].setdefault(kind, []).append(all_res)
        print("  ALL: R2={:.3f} onset={:.2f}x under={:.3f} bacc {:.3f}->{:.3f} (true {:.3f}) recovery={:.0%}".format(
            all_res.get("r2", float("nan")), all_res.get("onset_ratio", float("nan")),
            all_res.get("under_median", float("nan")), all_res["bacc_pred"],
            all_res["bacc_ps"], all_res["bacc_true"],
            all_res.get("recovery", float("nan"))), flush=True)

        if args.per_object and not args.skip_per_object:
            for nm in sorted(set(names.tolist())):
                m = names == nm
                if m.sum() < MIN_GROUP or len(np.unique(y[m])) < 2:
                    continue
                mu2, c2 = pca_fit(D[m].reshape(-1, D.shape[-1]), args.n_comp)
                Z2 = pca_transform(D[m].reshape(-1, D.shape[-1]), mu2, c2).reshape(
                    int(m.sum()), T, c2.shape[0])
                Zh2 = fit_predict(kind, Z2, y[m], device, args.epochs, args.lr)
                if Zh2 is None:
                    continue
                r = evaluate(Z2, Zh2, zobj[m], y[m], nm)
                out["results"][kind].append(r)
                print("  {}: n={} R2={:.3f} onset={:.2f}x under={:.3f} recovery={:.0%}".format(
                    nm, r["n"], r.get("r2", float("nan")),
                    r.get("onset_ratio", float("nan")),
                    r.get("under_median", float("nan")),
                    r.get("recovery", float("nan"))), flush=True)
        torch.cuda.empty_cache() if device.type == "cuda" else None

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
