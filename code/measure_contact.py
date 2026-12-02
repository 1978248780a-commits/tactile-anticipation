# -*- coding: utf-8 -*-
"""测量某个数据目录的触觉接触覆盖率（用于标定验证）。"""
import sys

import deepdish as dd
import numpy as np
import glob
import os

d = sys.argv[1]
nm, first, lift = [], [], []
for f in sorted(glob.glob(os.path.join(d, "*"))):
    b = os.path.basename(f)
    ks = [os.path.join(f, b + "_" + k + ".h5") for k in ("obj_name", "depthL", "lifted")]
    if all(os.path.exists(x) for x in ks):
        try:
            nm.append(np.asarray(dd.io.load(ks[0])))
            first.append(np.asarray(dd.io.load(ks[1]))[:, 0, :, :])
            lift.append(np.asarray(dd.io.load(ks[2])))
        except Exception:
            pass
if not nm:
    print("no data")
    raise SystemExit(0)

nm = np.concatenate(nm)
first = np.concatenate(first)
lift = np.concatenate(lift)
sel = lift > 0
nm, first = nm[sel], first[sel]
print("{:<10} {:>5} {:>12} {:>12}".format("object", "n", "contact_px%", "mean_depth_mm"))
for k in sorted(set(nm.tolist())):
    s = (nm == k)
    dep = first[s]
    print("{:<10} {:>5} {:>12.1f} {:>12.3f}".format(
        k, int(s.sum()), float((dep > 0.0005).mean() * 100), float(dep.mean()) * 1000))
