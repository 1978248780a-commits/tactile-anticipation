# -*- coding: utf-8 -*-
"""
高频触觉采集：用于测量「滑移前兆能提前多久」。

与 collect_slip_multi.py 的区别
-------------------------------
物理协议完全一致（相同夹取高度、相同载荷斜坡、相同判断标准），只改采样：
    原版：40 步一帧，共 8 帧（t=200,240,...,480）
    本版：从载荷开始（t=280）起，**每 --stride 步采一帧**，直到 t=480

为什么
------
前兆滑移（incipient slip）发生在毫秒级。40 步的间隔会把前兆整个跳过，
导致「事件不可预测」的假象。

存储
----
触觉图降到 96×72 保存（原始 320×240）。每帧 27.6 KB，
约 100 帧/样本 ≈ 2.8 MB，500 样本约 1.4 GB。
"""
import argparse
import os

import numpy as np
import pybullet as pb
import pybullet_data
import tacto
from robot import Robot
from tacto import renderer as _tr
import deepdish as dd

_tr.Renderer._add_noise = lambda self, img: img

# ---------- 物体 ----------
_EX = r"D:\dsh-python\src\tacto-main\examples\objects"
OBJ_CFG = {
    "cube": dict(urdf="setup/objects/cube_small.urdf", scale=0.6,
                 close_width=0.028, mass=0.12),
    "cylinder": dict(urdf=os.path.join(_EX, "generated", "cylinder.urdf"), scale=1.0,
                     close_width=0.040, mass=0.12),
    "plate": dict(urdf=os.path.join(_EX, "generated", "plate.urdf"), scale=1.0,
                  close_width=0.062, mass=0.12),
    "tallbox": dict(urdf=os.path.join(_EX, "generated", "tallbox.urdf"), scale=1.0,
                    close_width=0.046, mass=0.12),
    "p_A": dict(urdf=os.path.join(_EX, "generated", "p_A.urdf"), scale=1.0,
                close_width=0.050, mass=0.12),
    "q_A": dict(urdf=os.path.join(_EX, "generated", "q_A.urdf"), scale=1.0,
                close_width=0.048, mass=0.12),
}
FAR = [5.0, 5.0, 5.0]
LIFT_RISE = 0.06
OUT_W, OUT_H = 72, 96          # 保存分辨率

ap = argparse.ArgumentParser()
ap.add_argument("--n_samples", type=int, default=500)
ap.add_argument("--out_dir", default="data/highrate")
ap.add_argument("--objects", nargs="+", default=["cube", "p_A", "q_A"])
ap.add_argument("--stride", type=int, default=2, help="采样间隔（仿真步）")
ap.add_argument("--lift_end", type=int, default=300, help="抬升结束步")
ap.add_argument("--lift_dz", type=float, default=0.0008, help="每步抬升量（米）")
ap.add_argument("--sample_start", type=int, default=360, help="开始密集采样的步数（抬升后需静置）")
ap.add_argument("--perturb_start", type=int, default=360, help="开始加载的步数")
ap.add_argument("--end_step", type=int, default=610)
ap.add_argument("--ramp_steps", type=int, default=160)
ap.add_argument("--alpha_max", type=float, default=8.0)
ap.add_argument("--friction", type=float, default=0.5)
ap.add_argument("--calib_offset", type=float, default=0.16)
ap.add_argument("--batch_size", type=int, default=50)
args = ap.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

# ---------- 仿真 ----------
pb.connect(pb.DIRECT)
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

OBJ_IDS = {}
for name in args.objects:
    cfg = OBJ_CFG[name]
    oid = digits.loadURDF(cfg["urdf"], FAR, pb.getQuaternionFromEuler([0, 0, 0]),
                          globalScaling=cfg["scale"])
    pb.changeDynamics(oid, -1, mass=cfg["mass"], lateralFriction=args.friction,
                      spinningFriction=args.friction * 0.5, rollingFriction=0.0)
    OBJ_IDS[name] = oid
print("loaded: {}".format(list(OBJ_IDS)), flush=True)

# ---------- 标定抓取高度（与主数据集相同协议） ----------
GRASP_Z_BY_OBJ = {}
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
    GRASP_Z_BY_OBJ[name] = cz + args.calib_offset
    print("  calib {}: center_z={:.4f} -> grasp_z={:.4f}".format(
        name, cz, GRASP_Z_BY_OBJ[name]), flush=True)
    pb.resetBasePositionAndOrientation(oid, FAR, [0, 0, 0, 1])

g_ref = 9.81 * 0.12
CAPTURE = set([200]) | set(range(args.sample_start, args.end_step + 1, args.stride))


def down(d):
    """320x240 -> 96x72"""
    H, W = d.shape
    h, w = H // OUT_H, W // OUT_W
    o = d[:h * OUT_H, :w * OUT_W]
    return o.reshape(OUT_H, h, OUT_W, w).mean(axis=(1, 3)).astype(np.float32)


cur = {"name": None, "obj": None, "cw": 0.028, "alpha": 0.0}
state = {"t": 0, "pos": [0.50, 0, 0.205], "gf": 10.0, "z0": None,
         "buf": None}


def park_all():
    for oid in OBJ_IDS.values():
        pb.resetBasePositionAndOrientation(oid, FAR, [0, 0, 0, 1])


def reset_trial():
    state["t"] = 0
    state["buf"] = {k: [] for k in ("depth", "objPos", "t")}
    state["z0"] = None
    rob.reset_robot()
    park_all()

    name = np.random.choice(args.objects)
    cfg = OBJ_CFG[name]
    oid = OBJ_IDS[name]
    cur.update({"name": name, "obj": oid,
                "cw": cfg["close_width"],
                "alpha": np.random.random() * args.alpha_max})

    op = [0.50 + 0.1 * np.random.random(), -0.15 + 0.3 * np.random.random(), 0.06]
    oo = pb.getQuaternionFromEuler([0, 0, 2 * np.pi * np.random.random()])
    pb.resetBasePositionAndOrientation(oid, op, oo)
    for _ in range(30):
        pb.stepSimulation()

    op_now = np.array(pb.getBasePositionAndOrientation(oid)[0])
    pos = [op_now[0], op_now[1], GRASP_Z_BY_OBJ[name]]
    state["pos"] = pos
    state["gf"] = 10.0
    ori = [0, np.pi, 2 * np.pi * np.random.random()]
    rob.go(np.array(pos) + np.array([0, 0, 0.1]), ori=ori, width=0.11)
    for _ in range(80):
        pb.stepSimulation()


reset_trial()
print("start high-rate collection: {} samples, stride={}, capture {} frames/trial\n".format(
    args.n_samples, args.stride, len(CAPTURE)), flush=True)

idx = 0
while True:
    state["t"] += 1
    t = state["t"]
    oid = cur["obj"]
    pos = state["pos"]
    cw = cur["cw"]
    gf = state["gf"]

    if t in CAPTURE:
        _, dep = digits.render()
        state["buf"]["depth"].append(down(dep[0]))
        wp = np.array(pb.getBasePositionAndOrientation(oid)[0])
        state["buf"]["objPos"].append(wp)
        state["buf"]["t"].append(t)
        if t == 200:
            state["z0"] = float(wp[2])

    if t <= 50:
        rob.go(pos, width=0.11)
    elif t < 200:
        rob.go(pos, width=cw, gripForce=gf)
    elif t <= args.lift_end:
        # ★ 缓慢抬升：太快会在抬升阶段把物体甩掉，导致绝大多数「滑脱」
        #   其实发生在加载之前，无法用于研究载荷诱发的滑移。
        pos[-1] += args.lift_dz
        rob.go(pos, width=cw, gripForce=gf)
    elif t >= args.perturb_start:
        frac = min(1.0, (t - args.perturb_start) / max(args.ramp_steps, 1))
        F = frac * cur["alpha"] * g_ref
        pb.applyExternalForce(oid, -1, [0, 0, -F], [0, 0, 0], pb.WORLD_FRAME)
        rob.go(pos, width=cw, gripForce=gf)

    if t >= args.end_step:
        zs = np.array([p[2] for p in state["buf"]["objPos"]], dtype=float)
        z0 = state["z0"] if state["z0"] is not None else zs[0]
        rise = zs - z0
        peak_rise = float(rise.max())
        final_rise = float(rise[-1])
        lifted = peak_rise > LIFT_RISE
        label = int(final_rise > LIFT_RISE)

        if lifted:
            rec = {
                "depth": np.stack(state["buf"]["depth"]),
                "objPos": np.stack(state["buf"]["objPos"]),
                "steps": np.array(state["buf"]["t"], dtype=np.int32),
                "alpha": np.float32(cur["alpha"]),
                "close_width": np.float32(cw),
                "label": np.int32(label),
                "peak_rise": np.float32(peak_rise),
                "final_rise": np.float32(final_rise),
                "obj_name": np.str_(cur["name"]),
            }
            path = os.path.join(args.out_dir, "hr_{:05d}.h5".format(idx))
            dd.io.save(path, rec)
            idx += 1
            print("\r{} lifted-saved (obj={} alpha={:.2f} label={})".format(
                idx, cur["name"], cur["alpha"], label), end="", flush=True)
            if idx >= args.n_samples:
                print("\nDone {} samples".format(idx), flush=True)
                break
        reset_trial()

    pb.stepSimulation()

pb.disconnect()
