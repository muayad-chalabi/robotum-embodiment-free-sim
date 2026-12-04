"""Convert the TRLC DK-1 follower URDF into a single-arm MJCF.

- Visual GLBs are split per base colour into OBJ files (MuJoCo can't read GLB).
- Collision STLs are kept (MuJoCo uses their convex hulls); finger pads are added as boxes.
- Adds position actuators, coupled fingers, a `tcp` site and the URDF wrist `camera` frame.

usage: python scripts/convert_dk1_urdf.py [--urdf ~/trlc-dk1/urdf/follower/TRLC-DK1-Follower.urdf]
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parents[1] / "robotum_sim/assets/dk1"

# DM4340 (joints 1-3) and DM4310 (joints 4-6) as position servos. kp/kv are first guesses,
# tuned later against the real step response.
GAINS = {1: (400, 20), 2: (500, 25), 3: (400, 20), 4: (120, 3), 5: (80, 2), 6: (50, 1.2)}
ARMATURE = {1: 0.05, 2: 0.05, 3: 0.05, 4: 0.01, 5: 0.01, 6: 0.01}
FINGER_TRAVEL = 0.041  # m per finger at gripper.pos = 1 (4.7 rad x 8.75 mm spur gear)
TCP_X = 0.14  # midpoint of the fingertip pads along link6-7 x


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def split_glb(glb: Path, stem: str):
    """Return [(obj_name, rgba)] after writing one OBJ per base colour."""
    scene = trimesh.load(glb)
    groups = defaultdict(list)
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        g = scene.geometry[gname].copy()
        g.apply_transform(T)
        col = tuple(int(c) for c in g.visual.material.baseColorFactor)
        groups[col].append(trimesh.Trimesh(g.vertices, g.faces, process=False))
    out = []
    for i, (col, parts) in enumerate(sorted(groups.items(), key=lambda kv: -sum(len(p.faces) for p in kv[1]))):
        m = trimesh.util.concatenate(parts)
        name = f"{stem}_v{i}"
        m.export(OUT / "meshes" / f"{name}.obj")
        out.append((name, np.array(col) / 255.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default=str(Path.home() / "trlc-dk1/urdf/follower/TRLC-DK1-Follower.urdf"))
    args = ap.parse_args()
    urdf = Path(args.urdf).expanduser()
    root = ET.parse(urdf).getroot()
    (OUT / "meshes").mkdir(parents=True, exist_ok=True)

    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")
    children = defaultdict(list)
    for j in joints:
        children[j.find("parent").get("link")].append(j)

    assets, materials = [], {}

    def mat_for(rgba):
        key = tuple(np.round(rgba, 3))
        if key not in materials:
            materials[key] = f"dk1_mat{len(materials)}"
        return materials[key]

    def link_geoms(lname, ind):
        link = links[lname]
        xml = []
        inert = link.find("inertial")
        if inert is not None:
            o = inert.find("origin").get("xyz")
            i = inert.find("inertia").attrib
            full = [float(i[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
            full[:3] = [max(x, 1e-6) for x in full[:3]]
            xml.append(f'{ind}<inertial pos="{o}" mass="{inert.find("mass").get("value")}" fullinertia="{fmt(full)}"/>')
        vis = link.find("visual/geometry/mesh")
        if vis is not None:
            for name, rgba in split_glb(urdf.parent / vis.get("filename"), lname.replace("-", "_")):
                assets.append(f'<mesh name="{name}" file="{name}.obj"/>')
                xml.append(f'{ind}<geom class="dk1_visual" mesh="{name}" material="{mat_for(rgba)}"/>')
        col = link.find("collision/geometry/mesh")
        if col is not None:
            src = urdf.parent / col.get("filename")
            name = f"{lname.replace('-', '_')}_col"
            shutil.copy(src, OUT / "meshes" / f"{name}.stl")
            assets.append(f'<mesh name="{name}" file="{name}.stl"/>')
            if lname.startswith("finger"):
                return xml  # fingers collide through the pad boxes only
            xml.append(f'{ind}<geom class="dk1_collision" mesh="{name}"/>')
        return xml

    def body(lname, depth):
        ind = "  " * depth
        xml = link_geoms(lname, ind + "  ")
        for j in children[lname]:
            child = j.find("child").get("link")
            o = j.find("origin")
            pos, rpy = o.get("xyz", "0 0 0"), o.get("rpy", "0 0 0")
            jt, jn = j.get("type"), j.get("name")
            if jt == "fixed":
                if child == "tool0":
                    xml.append(f'{ind}  <site name="tool0" pos="{pos}" euler="{rpy}" size="0.004" class="dk1_site"/>')
                elif child == "camera":
                    # URDF camera frame: x forward. MuJoCo camera looks along -z with y up.
                    xml.append(f'{ind}  <body name="wrist_cam_mount" pos="{pos}" euler="{rpy}">')
                    xml.append(f'{ind}    <camera name="wrist" mode="fixed" xyaxes="0 -1 0 0 0 1" fovy="90"/>')
                    xml.append(f'{ind}  </body>')
                continue
            xml.append(f'{ind}  <body name="{child}" pos="{pos}" euler="{rpy}">')
            lim = j.find("limit")
            rng = f'{lim.get("lower")} {lim.get("upper")}'
            axis = j.find("axis").get("xyz")
            if jt == "revolute":
                k = int(jn[-1])
                xml.append(f'{ind}    <joint name="joint_{k}" class="dk1_arm" axis="{axis}" range="{rng}" armature="{ARMATURE[k]}"/>')
            else:
                xml.append(f'{ind}    <joint name="{jn}" class="dk1_finger" axis="{axis}" range="{rng}"/>')
            xml += body(child, depth + 2)
            if child == "link6-7":
                xml.append(f'{ind}    <site name="tcp" pos="{TCP_X} 0 0" size="0.006" rgba="1 0 0 0.5" class="dk1_site"/>')
            if child.startswith("finger"):
                s = 1 if child == "finger_left" else -1
                # 2 cm long pad on the inner face of each fingertip (inner faces at |y| ~ 0.0405 when open)
                xml.append(f'{ind}    <geom name="{child}_pad" class="dk1_pad" pos="0.142 {s * 0.0435:.4f} 0" size="0.018 0.003 0.009"/>')
            xml.append(f"{ind}  </body>")
        return xml

    base = body("base_link", 1)
    mats = "\n    ".join(f'<material name="{n}" rgba="{fmt(k)}" specular="0.3" shininess="0.4"/>' for k, n in materials.items())
    limits = {j.get("name"): j.find("limit") for j in joints if j.get("type") == "revolute"}
    acts = []
    for k, (kp, kv) in GAINS.items():
        lim = limits[f"joint{k}"]
        frc = 27 if k <= 3 else 7  # DM4340 / DM4310 peak torque [Nm]
        acts.append(f'<position name="act_joint_{k}" joint="joint_{k}" kp="{kp}" kv="{kv}" '
                    f'ctrlrange="{lim.get("lower")} {lim.get("upper")}" forcerange="-{frc} {frc}"/>')
    kp_act = "\n    ".join(acts)
    xml = f"""<mujoco model="dk1">
  <!-- generated by scripts/convert_dk1_urdf.py from {urdf.name}; do not edit by hand -->
  <compiler angle="radian" meshdir="meshes" autolimits="true" inertiafromgeom="false"/>
  <default>
    <mesh inertia="shell"/>
    <default class="dk1">
      <default class="dk1_arm"><joint damping="0.5" frictionloss="0.05"/></default>
      <default class="dk1_finger"><joint type="slide" damping="2" armature="0.01" frictionloss="0.1"/></default>
      <default class="dk1_visual"><geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/></default>
      <default class="dk1_collision"><geom type="mesh" group="3" density="0" contype="1" conaffinity="1"/></default>
      <default class="dk1_pad"><geom type="box" group="3" density="0" friction="1.5 0.02 0.002" condim="4" solref="0.004 1" priority="1" contype="1" conaffinity="1"/></default>
      <default class="dk1_site"><site group="4"/></default>
    </default>
  </default>
  <asset>
    {mats}
    {chr(10).join('    ' + a for a in assets).strip()}
  </asset>
  <worldbody>
    <body name="base_link" childclass="dk1">
{chr(10).join(base)}
    </body>
  </worldbody>
  <equality>
    <joint joint1="gripper_left" joint2="gripper_right" polycoef="0 1 0 0 0" solref="0.005 1"/>
  </equality>
  <tendon>
    <fixed name="grip"><joint joint="gripper_left" coef="-0.5"/><joint joint="gripper_right" coef="-0.5"/></fixed>
  </tendon>
  <actuator>
    {kp_act}
    <!-- gripper: ctrl = finger closing distance [m]; real gripper.pos = ctrl / {FINGER_TRAVEL} -->
    <position name="act_gripper" tendon="grip" kp="400" kv="20" ctrlrange="0 {FINGER_TRAVEL + 0.004}" forcerange="-60 60"/>
  </actuator>
</mujoco>
"""
    (OUT / "dk1.xml").write_text(xml)
    print("wrote", OUT / "dk1.xml", f"({len(assets)} meshes, {len(materials)} materials)")


if __name__ == "__main__":
    main()
