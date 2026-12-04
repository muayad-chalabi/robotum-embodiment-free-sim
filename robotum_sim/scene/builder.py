"""Assemble a bimanual scene (table, two arms, cameras, lights, task objects) with MjSpec.

Geom groups: 0/1 = scene (table, walls, objects), 2 = robot visuals, 3/4 = collision only.
Hiding group 2 gives the robot-free render.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

from robotum_sim.cameras.fisheye import CV2MJ, KBCamera
from robotum_sim.robots import ROBOTS, RobotModel

RIGS = Path(__file__).resolve().parents[1] / "robots/rigs"
CALIB = Path(__file__).resolve().parents[1] / "assets/calib"
SIDES = ("left", "right")
CLASSES = ["background", "table", "object", "left_arm", "left_gripper", "right_arm", "right_gripper"]
ROBOT_GROUP = 2


def load_rig(name_or_path) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = RIGS / f"{name_or_path}.yaml"
    return yaml.safe_load(p.read_text())


def lookat_R(pos, target, up=(0, 0, 1)) -> np.ndarray:
    """Camera rotation (OpenCV convention, columns = cam axes in world) looking from pos to target."""
    z = np.asarray(target, float) - np.asarray(pos, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


@dataclass
class ArmHandle:
    side: str
    qadr: np.ndarray        # qpos addresses of arm joints
    dadr: np.ndarray        # dof addresses of arm joints
    gqadr: np.ndarray       # qpos addresses of gripper joints
    act: np.ndarray         # arm actuator ids
    gact: int               # gripper actuator id
    tcp: int                # canonical TCP site id
    wrist_cam: int          # MuJoCo camera id
    base_body: int


@dataclass
class CamHandle:
    name: str
    cam_id: int
    kb: KBCamera
    arm: str | None = None  # wrist cams: which arm carries them


@dataclass
class Scene:
    rig: dict
    robot: RobotModel
    spec: mujoco.MjSpec
    model: mujoco.MjModel
    data: mujoco.MjData
    arms: dict = field(default_factory=dict)
    cams: dict = field(default_factory=dict)
    geom_class: np.ndarray = None  # geom id -> CLASSES index
    objects: dict = field(default_factory=dict)  # name -> body id
    # nominal values, so per-episode randomisation (scene/randomize.py) never drifts
    base_mat_rgba: np.ndarray = None
    base_light_pos: np.ndarray = None
    base_cam_pos: np.ndarray = None
    base_cam_quat: np.ndarray = None

    # --- state in native LeRobot order: per arm [joints..., gripper g] ---------------------------
    def state_names(self):
        return [f"{s}_{n}.pos" for s in SIDES for n in self.robot.state_names]

    def get_state(self) -> np.ndarray:
        out = []
        for s in SIDES:
            a = self.arms[s]
            out += list(self.data.qpos[a.qadr]) + [self.robot.gripper_from_qpos(self.data.qpos[a.gqadr])]
        return np.array(out)

    def set_state(self, x: np.ndarray, forward=True):
        """Kinematically set arm joints + grippers from a native state vector (also sets ctrl)."""
        n = len(self.robot.arm_joints)
        for i, s in enumerate(SIDES):
            a, v = self.arms[s], x[i * (n + 1):(i + 1) * (n + 1)]
            self.data.qpos[a.qadr] = v[:n]
            self.data.qpos[a.gqadr] = self.robot.gripper_qpos(v[n])
            self.data.qvel[a.dadr] = 0
            self.data.ctrl[a.act] = v[:n]
            self.data.ctrl[a.gact] = self.robot.gripper_ctrl(v[n])
        if forward:
            mujoco.mj_forward(self.model, self.data)

    def apply_action(self, x: np.ndarray):
        """Native joint-position action -> actuator targets."""
        n = len(self.robot.arm_joints)
        for i, s in enumerate(SIDES):
            a, v = self.arms[s], x[i * (n + 1):(i + 1) * (n + 1)]
            self.data.ctrl[a.act] = v[:n]
            self.data.ctrl[a.gact] = self.robot.gripper_ctrl(v[n])

    def tcp_pose(self, side):
        sid = self.arms[side].tcp
        return self.data.site_xmat[sid].reshape(3, 3).copy(), self.data.site_xpos[sid].copy()

    def cam_pose(self, name):
        """(R_world_cv, t_world) of a camera in OpenCV convention."""
        c = self.cams[name]
        return self.data.cam_xmat[c.cam_id].reshape(3, 3) @ CV2MJ, self.data.cam_xpos[c.cam_id].copy()


def _add_environment(spec: mujoco.MjSpec, rig: dict):
    w = spec.worldbody
    t = rig["table"]
    sx, sy = t["size"]
    cx, cy = t["center"]
    h = t["height"]
    spec.add_material(name="mat_table", rgba=[0.85, 0.85, 0.78, 1], specular=0.1, shininess=0.1)
    spec.add_material(name="mat_floor", rgba=[0.35, 0.33, 0.32, 1])
    spec.add_material(name="mat_wall", rgba=[0.55, 0.57, 0.6, 1])
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -h], size=[4, 4, 0.05], material="mat_floor",
               group=1)
    tb = w.add_body(name="table", pos=[cx, cy, -0.02])
    tb.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, 0.02], material="mat_table",
                group=0, friction=[0.8, 0.005, 0.0001])
    for i, (lx, ly) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        tb.add_geom(name=f"table_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, (h - 0.04) / 2],
                    pos=[lx * (sx / 2 - 0.05), ly * (sy / 2 - 0.05), -(h - 0.04) / 2 - 0.02], material="mat_floor",
                    group=1)
    # back and side walls so the head cam doesn't see the void
    for name, pos, size in [("wall_back", [0, cy + 1.6, 0.6], [3, 0.02, 1.4]),
                            ("wall_left", [-2.2, 0, 0.6], [0.02, 3, 1.4]),
                            ("wall_right", [2.2, 0, 0.6], [0.02, 3, 1.4])]:
        w.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, material="mat_wall", group=1,
                   contype=0, conaffinity=0)
    w.add_light(name="key", pos=[0.6, -0.8, 2.0], dir=[-0.3, 0.4, -1], diffuse=[0.7, 0.7, 0.7], castshadow=True)
    w.add_light(name="fill", pos=[-1.0, 0.5, 2.2], dir=[0.4, -0.2, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.2, 0.2, 0.2]
    spec.visual.quality.shadowsize = 4096


def build_scene(rig, add_objects=None, seed: int | None = None) -> Scene:
    """rig: name/path/dict. add_objects(spec, rig, rng) -> {name: body_name} adds task objects."""
    rig = load_rig(rig) if not isinstance(rig, dict) else rig
    robot = ROBOTS[rig["robot"]]
    spec = mujoco.MjSpec()
    spec.modelname = rig["name"]
    spec.compiler.degree = False  # all angles in radians (MjSpec defaults to degrees)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    _add_environment(spec, rig)

    for s in SIDES:
        a = rig["arms"][s]
        if "quat" in a:  # full base orientation (from a calibration file)
            frame = spec.worldbody.add_frame(pos=a["pos"], quat=a["quat"])
        else:
            frame = spec.worldbody.add_frame(pos=a["pos"], euler=[0, 0, np.radians(a.get("yaw_deg", 0))])
        arm = robot.load_spec()
        arm.option.timestep, arm.option.iterations, arm.option.ls_iterations = (
            spec.option.timestep, spec.option.iterations, spec.option.ls_iterations)  # avoid attach-conflict warnings
        for b in arm.bodies:  # real servos hold position stiffly; cancel gravity instead of fighting sag
            b.gravcomp = 1.0
        for g in arm.geoms:  # every non-colliding robot geom is a visual -> group 2
            if g.contype == 0 and g.conaffinity == 0 and g.group in (0, 1, 2):
                g.group = ROBOT_GROUP
        base_children = [b.name for b in arm.body(robot.base_body).bodies]
        spec.attach(arm, frame=frame, prefix=f"{s}/")
        # the base is welded to the world, so MuJoCo's parent filter doesn't apply: exclude explicitly
        for c in base_children:
            spec.add_exclude(bodyname1=f"{s}/{robot.base_body}", bodyname2=f"{s}/{c}")

    head = rig["cameras"]["head"]
    R = np.array(head["R_world_cv"]) if "R_world_cv" in head else lookat_R(head["pos"], head["lookat"])
    pos = head.get("t_world", head.get("pos"))
    spec.worldbody.add_camera(name="head", pos=pos, quat=_quat(R @ CV2MJ), fovy=60)

    rng = np.random.default_rng(seed)
    obj_names = add_objects(spec, rig, rng) if add_objects else {}

    model = spec.compile()
    # znear is relative to the scene extent (metres here); wrist cams see the fingers 2-7 cm away
    model.vis.map.znear = 0.005 / model.stat.extent
    data = mujoco.MjData(model)
    sc = Scene(rig=rig, robot=robot, spec=spec, model=model, data=data)

    def jid(n):
        return model.joint(n).id

    for s in SIDES:
        sc.arms[s] = ArmHandle(
            side=s,
            qadr=np.array([model.jnt_qposadr[jid(f"{s}/{j}")] for j in robot.arm_joints]),
            dadr=np.array([model.jnt_dofadr[jid(f"{s}/{j}")] for j in robot.arm_joints]),
            gqadr=np.array([model.jnt_qposadr[jid(f"{s}/{j}")] for j in robot.gripper_joints]),
            act=np.array([model.actuator(f"{s}/{a}").id for a in robot.arm_actuators]),
            gact=model.actuator(f"{s}/{robot.gripper_actuator}").id,
            tcp=model.site(f"{s}/tcp_canon").id,
            wrist_cam=model.camera(f"{s}/{robot.wrist_camera}").id,
            base_body=model.body(f"{s}/{robot.base_body}").id,
        )
    for name, c in rig["cameras"].items():
        ki = c["intrinsics"]
        kb = KBCamera(**{k: ki[k] for k in ("width", "height", "fx", "fy", "cx", "cy")}, k=tuple(ki["k"])) \
            if isinstance(ki, dict) else KBCamera.from_json(CALIB / ki)
        cid = model.camera("head").id if c.get("arm") is None else sc.arms[c["arm"]].wrist_cam
        sc.cams[name] = CamHandle(name, cid, kb, c.get("arm"))
    sc.objects = {k: model.body(v).id for k, v in obj_names.items()}
    sc.geom_class = _geom_classes(model, robot, sc)
    sc.base_mat_rgba, sc.base_light_pos = model.mat_rgba.copy(), model.light_pos.copy()
    sc.base_cam_pos, sc.base_cam_quat = model.cam_pos.copy(), model.cam_quat.copy()
    mujoco.mj_forward(model, data)
    return sc


def _geom_classes(model, robot, sc) -> np.ndarray:
    cls = np.zeros(model.ngeom, np.int32)
    body_cls = np.zeros(model.nbody, np.int32)
    for s in SIDES:
        root = model.body(f"{s}/{robot.base_body}").id
        grip = model.body(f"{s}/{robot.gripper_bodies[0]}").id
        for b in range(model.nbody):
            # walk up to see whether b hangs below this arm's base / gripper root
            p, in_arm, in_grip = b, False, False
            while p > 0:
                in_grip |= p == grip
                if p == root:
                    in_arm = True
                    break
                p = model.body_parentid[p]
            if in_arm:
                body_cls[b] = CLASSES.index(f"{s}_gripper" if in_grip else f"{s}_arm")
    obj_bodies = set(sc.objects.values())
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        if body_cls[b]:
            cls[g] = body_cls[b]
        elif model.geom(g).name.startswith("table"):
            cls[g] = CLASSES.index("table")
        elif b in obj_bodies or model.body_rootid[b] in obj_bodies:
            cls[g] = CLASSES.index("object")
    return cls


def seg_to_class(scene: Scene, seg: np.ndarray) -> np.ndarray:
    """Fisheye seg render (H,W,2: objid, objtype) -> class map (H,W) uint8."""
    gid, typ = seg[..., 0], seg[..., 1]
    is_geom = (gid >= 0) & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))
    out = np.zeros(gid.shape, np.uint8)
    out[is_geom] = scene.geom_class[gid[is_geom]]
    return out
