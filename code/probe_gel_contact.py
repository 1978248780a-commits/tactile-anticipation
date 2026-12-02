# -*- coding: utf-8 -*-
"""
标定探针：为每种物体找到「能让物体压进凝胶」的抓取高度。

背景
----
诊断发现 cube 的触觉首帧有 13.4% 接触像素，而 cylinder/plate/tallbox 只有 0~0.2%——
物体被夹住了，但没压到指尖凝胶，传感器几乎什么也没拍到。这不是物体本质难学，
而是抓取高度不对。

方法
----
对每种物体，扫描抓取高度偏移量 offset（grasp_z = 落定中心高度 + offset），
在抓取时刻测量触觉深度图的接触像素占比与平均深度，选出接触最强的 offset。
"""
import argparse

import numpy as np
import pybullet as pb
import pybullet_data
import tacto
from robot import Robot
from tacto import renderer as _tr

_tr.Renderer._add_noise = lambda self, img: img

ROOT = r"D:\dsh-python\src\tacto-main"
_EX = ROOT + r"\examples\objects"

OBJ_CFG = {
    "cube": dict(urdf="setup/objects/cube_small.urdf", scale=0.6, close_width=0.028),
    "cylinder": dict(urdf=_EX + r"\generated\cylinder.urdf", scale=1.0, close_width=0.040),
    "plate": dict(urdf=_EX + r"\generated\plate.urdf", scale=1.0, close_width=0.062),
    "tallbox": dict(urdf=_EX + r"\generated\tallbox.urdf", scale=1.0, close_width=0.046),
}
FAR = [5.0, 5.0, 5.0]

ap = argparse.ArgumentParser()
ap.add_argument("--objects", nargs="+", default=["cube", "cylinder", "plate", "tallbox"])
ap.add_argument("--offsets", type=float, nargs="+",
                default=[0.09, 0.11, 0.13, 0.145, 0.16, 0.175])
ap.add_argument("--trials", type=int, default=6)
args = ap.parse_args()

pb.connect(pb.DIRECT)
pb.setAdditionalSearchPath(pybullet_data.getDataPath())
pb.setGravity(0, 0, -9.81)
digits = tacto.Sensor(width=240, height=320, visualize_gui=False)
pb.loadURDF("plane.urdf")
robotID = pb.loadURDF("setup/robots/sawyer_wsg50.urdf", useFixedBase=True)
rob = Robot(robotID)
rob.go(rob.pos, wait=True)
lk = rob.get_id_by_name(["joint_finger_tip_left", "joint_finger_tip_right"])
digits.add_camera(robotID, lk)

ids = {}
for name in args.objects:
    cfg = OBJ_CFG[name]
    oid = digits.loadURDF(cfg["urdf"], FAR, pb.getQuaternionFromEuler([0, 0, 0]),
                          globalScaling=cfg["scale"])
    pb.changeDynamics(oid, -1, mass=0.12, lateralFriction=0.5,
                      spinningFriction=0.25, rollingFriction=0.0)
    ids[name] = oid

print("{:<10} {:>8} {:>12} {:>12}".format("object", "offset", "contact_px%", "mean_depth_mm"),
      flush=True)

best = {}
for name in args.objects:
    oid = ids[name]
    for off in args.offsets:
        vals_px, vals_dp = [], []
        for _ in range(args.trials):
            rob.reset_robot()
            for o in ids.values():
                pb.resetBasePositionAndOrientation(o, FAR, [0, 0, 0, 1])
            op = [0.50 + 0.1 * np.random.random(), -0.15 + 0.3 * np.random.random(), 0.05]
            oo = pb.getQuaternionFromEuler([0, 0, 2 * np.pi * np.random.random()])
            pb.resetBasePositionAndOrientation(oid, op, oo)
            for _ in range(30):
                pb.stepSimulation()
            oz = pb.getBasePositionAndOrientation(oid)[0][2]
            pos = [op[0], op[1], oz + off]
            rob.go(np.array(pos) + np.array([0, 0, 0.1]),
                   ori=[0, np.pi, 2 * np.pi * np.random.random()], width=0.11)
            for _ in range(80):
                pb.stepSimulation()
            # ★ 完全复刻采集时序：先开爪移到 pos（50 步），再闭爪（150 步）★
            for _ in range(50):
                rob.go(pos, width=0.11)
                pb.stepSimulation()
            for _ in range(150):
                rob.go(pos, width=OBJ_CFG[name]["close_width"], gripForce=10.0)
                pb.stepSimulation()
            _, dep = digits.render()
            d = np.asarray(dep[0])
            vals_px.append(float((d > 0.0005).mean() * 100))
            vals_dp.append(float(d.mean() * 1000))
        px, dp = float(np.mean(vals_px)), float(np.mean(vals_dp))
        print("{:<10} {:>8.3f} {:>12.1f} {:>12.3f}".format(name, off, px, dp), flush=True)
        if name not in best or px > best[name][1]:
            best[name] = (off, px, dp)

print("\n=== 推荐 offset（按接触像素占比最大）===", flush=True)
for k, v in best.items():
    print("  {:<10} offset={:.3f}  contact_px={:.1f}%  mean_depth={:.3f}mm".format(k, v[0], v[1], v[2]),
          flush=True)

pb.disconnect()
