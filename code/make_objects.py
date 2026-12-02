# -*- coding: utf-8 -*-
"""
生成额外物体网格 + URDF，并验证 TACTO 能否加载渲染。

现有物体只有 cube_small / sphere_small 两种形状，审稿人会挑「只测一种几何」。
本脚本用 trimesh 生成三种额外形状：
    cylinder  圆柱   r=0.022, h=0.070
    plate     薄板   0.070 x 0.014 x 0.070
    tallbox   高方块 0.050 x 0.050 x 0.080
输出到 examples/objects/generated/，并为每个形状写一个 URDF。
"""
import os

import numpy as np
import trimesh

OUT = r"D:\dsh-python\src\tacto-main\examples\objects\generated"
os.makedirs(OUT, exist_ok=True)

SPECS = {
    "cylinder": dict(kind="cylinder", radius=0.022, height=0.070),
    "plate": dict(kind="box", extents=(0.070, 0.014, 0.070)),
    "tallbox": dict(kind="box", extents=(0.050, 0.050, 0.080)),
}

URDF_TMPL = """<?xml version="1.0"?>
<robot name="{name}">
  <link name="baseLink">
    <contact>
      <lateral_friction value="1.0"/>
      <spinning_friction value="0.5"/>
      <rolling_friction value="0.0"/>
    </contact>
    <inertial>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <mass value="0.12"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>
    </inertial>
    <visual>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <geometry>
        <mesh filename="{mesh}" scale="1 1 1"/>
      </geometry>
      <material name="white">
        <color rgba="0.7 0.7 0.7 1"/>
      </material>
    </visual>
    <collision>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <geometry>
        <mesh filename="{mesh}" scale="1 1 1"/>
      </geometry>
    </collision>
  </link>
</robot>
"""

made = {}
for name, spec in SPECS.items():
    if spec["kind"] == "cylinder":
        m = trimesh.creation.cylinder(radius=spec["radius"], height=spec["height"],
                                      sections=48)
    else:
        m = trimesh.creation.box(extents=spec["extents"])
    mesh_path = os.path.join(OUT, name + ".obj")
    m.export(mesh_path)
    urdf_path = os.path.join(OUT, name + ".urdf")
    with open(urdf_path, "w", encoding="utf-8") as f:
        f.write(URDF_TMPL.format(name=name, mesh=name + ".obj"))
    ext = m.bounds[1] - m.bounds[0]
    made[name] = {"mesh": mesh_path, "urdf": urdf_path,
                  "extents": np.round(ext, 4).tolist()}
    print("{}: extents={} verts={}".format(name, np.round(ext, 4), len(m.vertices)))

# 验证 TACTO 能否加载
print("\n=== TACTO 加载测试 ===")
import pybullet as pb
import pybullet_data
import tacto
from tacto import renderer as _tr

_tr.Renderer._add_noise = lambda self, img: img

cid = pb.connect(pb.DIRECT)
pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
digits = tacto.Sensor(width=120, height=160, visualize_gui=False, cid=cid)
pb.setGravity(0, 0, 0, physicsClientId=cid)
for name, info in made.items():
    try:
        oid = digits.loadURDF(info["urdf"], [0, 0, 0.5],
                              pb.getQuaternionFromEuler([0, 0, 0]))
        print("  {} -> OK (body {})".format(name, oid))
    except Exception as e:
        print("  {} -> FAILED: {}".format(name, e))
pb.disconnect(physicsClientId=cid)
