# -*- coding: utf-8 -*-
"""
多物体时序接触采集：抓取 → 抬升 → 渐变载荷 → 滑脱。

相对 collect_slip.py 的改动
--------------------------
1. 支持 5 种物体（方块/球/圆柱/薄板/高方块），轮换采样
2. 所有物体一次性加载并停放在远处 [5,5,5]，每轮只把激活物体移入工作区
   （避免 TACTO 每次重载物体）
3. 抓取宽度/质量按物体分别配置
4. 标签改为「相对初始高度」的抬升量，与物体尺寸无关

运行：
  python collect_slip_multi.py --n_samples 2500
"""
import argparse
import logging
import os

import deepdish as dd
import numpy as np
import pybullet as pb
import pybullet_data
import tacto
from robot import Robot

ap = argparse.ArgumentParser()
ap.add_argument("--n_samples", type=int, default=2500)
ap.add_argument("--friction", type=float, default=0.5)
ap.add_argument("--alpha_max", type=float, default=8.0)
ap.add_argument("--objects", nargs="+",
                default=["cube", "sphere", "cylinder", "plate", "tallbox"])
ap.add_argument("--out_dir", default="data/grasp_slip_multi",
                help="输出目录（多次采集合到不同目录，分析时合并）")
ap.add_argument("--start_id", type=int, default=0,
                help="文件编号起点，避免覆盖已有数据")
ap.add_argument("--grasp_z_override", type=float, default=None,
                help="强制指定抓取高度（跳过标定）。用于落定高度双峰的物体，"
                     "例如薄板平放 0.007 / 立起 0.036，标定可能抽到错误模式")
ap.add_argument("--perturb_start", type=int, default=280)
ap.add_argument("--ramp_steps", type=int, default=120)
args = ap.parse_args()

# 物体配置：urdf 路径、缩放、夹爪目标宽度（须略小于物体宽度以形成挤压）、质量
ROOT = r"D:\dsh-python\src\tacto-main"
_EX = os.path.join(ROOT, "examples", "objects")
OBJ_CFG = {
    "cube": dict(urdf="setup/objects/cube_small.urdf", scale=0.6,
                 close_width=0.028, mass=0.12),
    "sphere": dict(urdf=os.path.join(_EX, "sphere_small.urdf"), scale=1.0,
                   close_width=0.054, mass=0.12),
    "cylinder": dict(urdf=os.path.join(_EX, "generated", "cylinder.urdf"), scale=1.0,
                     close_width=0.040, mass=0.12),
    "plate": dict(urdf=os.path.join(_EX, "generated", "plate.urdf"), scale=1.0,
                  close_width=0.062, mass=0.12),
    "tallbox": dict(urdf=os.path.join(_EX, "generated", "tallbox.urdf"), scale=1.0,
                    close_width=0.046, mass=0.12),
}

CAPTURE_TIMES = [200, 240, 280, 320, 360, 400, 440, 480]
END_STEP = 500
LIFT_RISE = 0.10          # 抬升量 > 10cm 视为成功抬起
FAR = [5.0, 5.0, 5.0]
GRASP_Z = 0.205           # 夹爪目标高度（跨样本恒定，与单物体有效协议一致）

logging.basicConfig(filename="logs_slip_multi.log", level=logging.DEBUG)


def get_forces(bodyA=None, bodyB=None, linkIndexA=None, linkIndexB=None):
    kw = {"bodyA": bodyA, "bodyB": bodyB, "linkIndexA": linkIndexA, "linkIndexB": linkIndexB}
    kw = {k: v for k, v in kw.items() if v is not None}
    pts = pb.getContactPoints(**kw)
    nf, lf = 0.0, np.zeros(3)
    for pt in pts:
        nf += pt[9]
        lf += np.asarray(pt[11], dtype=float) * pt[10] + np.asarray(pt[13], dtype=float) * pt[12]
    return nf, lf


class Log:
    def __init__(self, d, id=0):
        self.dirName, self.id = d, id
        self.dataList, self.batch_size = [], 100
        os.makedirs(d, exist_ok=True)

    def save(self, rec):
        self.dataList.append(rec)
        if len(self.dataList) >= self.batch_size:
            id_str = "{:07d}".format(self.id)
            out = os.path.join(self.dirName, id_str)
            os.makedirs(out, exist_ok=True)
            keys = self.dataList[0].keys()
            new = {k: [] for k in keys}
            for d in self.dataList:
                for k in keys:
                    new[k].append(d[k])
            for k in keys:
                dd.io.save(os.path.join(out, "{}_{}.h5".format(id_str, k)), new[k])
            print("\n[saved {}]".format(id_str), flush=True)
            self.dataList, self.id = [], self.id + 1


target_files = (args.n_samples + 99) // 100
log = Log(args.out_dir, id=args.start_id)

physicsClient = pb.connect(pb.DIRECT)
pb.setAdditionalSearchPath(pybullet_data.getDataPath())
pb.setGravity(0, 0, -9.81)
digits = tacto.Sensor(width=240, height=320, visualize_gui=False)
pb.loadURDF("plane.urdf")
robotID = pb.loadURDF("setup/robots/sawyer_wsg50.urdf", useFixedBase=True)
rob = Robot(robotID)
rob.go(rob.pos, wait=True)
sensorLinkL, sensorLinkR = rob.get_id_by_name(
    ["joint_finger_tip_left", "joint_finger_tip_right"])
digits.add_camera(robotID, [sensorLinkL, sensorLinkR])

# 一次性加载全部物体，停放在远处
OBJ_IDS = {}
for name in args.objects:
    cfg = OBJ_CFG[name]
    oid = digits.loadURDF(cfg["urdf"], FAR, pb.getQuaternionFromEuler([0, 0, 0]),
                          globalScaling=cfg["scale"])
    pb.changeDynamics(oid, -1, mass=cfg["mass"], lateralFriction=args.friction,
                      spinningFriction=args.friction * 0.5, rollingFriction=0.0)
    OBJ_IDS[name] = oid
print("loaded objects: {}".format(list(OBJ_IDS.keys())), flush=True)

# ★ 标定每种物体的「恒定抓取高度」★
#   要求：(a) 适配不同物体高度  (b) 同一物体跨样本完全一致
#   做法：对该物体做数次标准投放，取平均落定中心高度，加固定偏移 0.16
#   （0.16 由已验证有效的单物体协议标定：cube 中心 0.045 → pos_z 0.205）
CALIB_OFFSET = 0.16
GRASP_Z_BY_OBJ = {}
if args.grasp_z_override is not None:
    for name in args.objects:
        GRASP_Z_BY_OBJ[name] = float(args.grasp_z_override)
    print("  grasp_z 强制指定为 {:.4f}（跳过标定）".format(args.grasp_z_override), flush=True)
else:
    for name in args.objects:
        oid = OBJ_IDS[name]
        zs = []
        for _ in range(8):
            op = [0.50 + 0.1 * np.random.random(), -0.15 + 0.3 * np.random.random(), 0.05]
            oo = pb.getQuaternionFromEuler([0, 0, 2 * np.pi * np.random.random()])
            pb.resetBasePositionAndOrientation(oid, op, oo)
            for _ in range(40):
                pb.stepSimulation()
            zs.append(pb.getBasePositionAndOrientation(oid)[0][2])
        cz = float(np.median(zs))
        GRASP_Z_BY_OBJ[name] = cz + CALIB_OFFSET
        print("  calib {}: center_z={:.4f} -> grasp_z={:.4f}".format(
            name, cz, GRASP_Z_BY_OBJ[name]), flush=True)
        pb.resetBasePositionAndOrientation(oid, FAR, [0, 0, 0, 1])
g_ref = 9.81 * 0.12

cur = {"name": None, "obj": None, "cw": 0.028, "alpha": 0.0}
state = {"t": 0, "pos": [0.50, 0, 0.205], "gf": 10.0, "z0": None,
         "buf": None, "obj0": None}


def park_all():
    for oid in OBJ_IDS.values():
        pb.resetBasePositionAndOrientation(oid, FAR, [0, 0, 0, 1])


def reset_trial(fresh=True):
    state["t"] = 0
    state["buf"] = {k: [] for k in
                    ["depthL", "depthR", "objPos", "normalForce", "lateralForce"]}
    state["z0"] = None
    rob.reset_robot()
    park_all()

    name = np.random.choice(args.objects)
    cfg = OBJ_CFG[name]
    oid = OBJ_IDS[name]
    cur.update({"name": name, "obj": oid, "cw": cfg["close_width"],
                "alpha": np.random.random() * args.alpha_max})

    op = [0.50 + 0.1 * np.random.random(), -0.15 + 0.3 * np.random.random(), 0.06]
    oo = pb.getQuaternionFromEuler([0, 0, 2 * np.pi * np.random.random()])
    pb.resetBasePositionAndOrientation(oid, op, oo)
    for _ in range(30):
        pb.stepSimulation()

    op_now = np.array(pb.getBasePositionAndOrientation(oid)[0])
    # 使用该物体预先标定的恒定高度，保证跨样本一致
    pos = [op_now[0], op_now[1], GRASP_Z_BY_OBJ[name]]
    state["pos"] = pos
    state["gf"] = 10.0
    ori = [0, np.pi, 2 * np.pi * np.random.random()]
    rob.go(np.array(pos) + np.array([0, 0, 0.1]), ori=ori, width=0.11)
    for _ in range(80):
        pb.stepSimulation()


reset_trial()
print("start collecting {} samples\n".format(args.n_samples), flush=True)

while True:
    state["t"] += 1
    t = state["t"]
    oid = cur["obj"]
    pos = state["pos"]
    cw = cur["cw"]
    gf = state["gf"]

    if t in CAPTURE_TIMES:
        _, dep = digits.render()
        state["buf"]["depthL"].append(dep[0].astype(np.float32))
        state["buf"]["depthR"].append(dep[1].astype(np.float32))
        wp = np.array(pb.getBasePositionAndOrientation(oid)[0])
        state["buf"]["objPos"].append(wp)
        nf0, lf0 = get_forces(robotID, oid, sensorLinkR, -1)
        nf1, lf1 = get_forces(robotID, oid, sensorLinkL, -1)
        state["buf"]["normalForce"].append([nf0, nf1])
        state["buf"]["lateralForce"].append([lf0, lf1])
        if t == 200:
            state["z0"] = float(wp[2])

    if t <= 50:
        rob.go(pos, width=0.11)
    elif t < 200:
        rob.go(pos, width=cw, gripForce=gf)
    elif t <= 260:
        pos[-1] += 0.003
        rob.go(pos, width=cw, gripForce=gf)
    elif t >= args.perturb_start:
        frac = min(1.0, (t - args.perturb_start) / max(args.ramp_steps, 1))
        F = frac * cur["alpha"] * g_ref
        pb.applyExternalForce(oid, -1, [0, 0, -F], [0, 0, 0], pb.WORLD_FRAME)
        rob.go(pos, width=cw, gripForce=gf)

    if t >= END_STEP:
        zs = np.array([p[2] for p in state["buf"]["objPos"]], dtype=float)
        z0 = state["z0"] if state["z0"] is not None else zs[0]
        rise = zs - z0
        peak_rise = float(rise.max())
        final_rise = float(rise[-1])
        lifted = peak_rise > LIFT_RISE
        held = final_rise > LIFT_RISE
        label = int(held)

        log.save({
            "depthL": np.stack(state["buf"]["depthL"]).astype(np.float32),
            "depthR": np.stack(state["buf"]["depthR"]).astype(np.float32),
            "objPos": np.stack(state["buf"]["objPos"]),
            "normalForce": np.array(state["buf"]["normalForce"], dtype=np.float32),
            "lateralForce": np.array(state["buf"]["lateralForce"], dtype=np.float32),
            "gripForce": np.float32(gf),
            "alpha": np.float32(cur["alpha"]),
            "close_width": np.float32(cw),
            "label": np.int32(label),
            "lifted": np.int32(lifted),
            "peak_rise": np.float32(peak_rise),
            "final_rise": np.float32(final_rise),
            "obj_name": np.str_(cur["name"]),
        })
        n = log.id * log.batch_size + len(log.dataList)
        print("\r{} sample {} obj={} lifted={} held={}".format(
            n, n, cur["name"], int(lifted), label), end="", flush=True)

        if log.id >= target_files:
            print("\nDone {} files".format(log.id), flush=True)
            break
        reset_trial()

    pb.stepSimulation()

pb.disconnect()
