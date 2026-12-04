"""Rig calibration for embomask (same yaml as robotum_sim.cameras.calib writes for sim episodes).

Provides camera poses at runtime: the head pose is fixed; wrist poses follow the FK of the carrying body.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from robotum_sim.cameras.fisheye import KBCamera


def kb_from_dict(d) -> KBCamera:
    return KBCamera(d["width"], d["height"], d["fx"], d["fy"], d["cx"], d["cy"], tuple(d["k"]))


@dataclass
class CamCalib:
    name: str
    kb: KBCamera
    R: np.ndarray            # head: R_world_cv; wrist: R_body_cv
    t: np.ndarray
    arm: str | None = None
    body: str | None = None  # wrist cams: robot body (without the left/ prefix) the camera is fixed to


@dataclass
class RigCalibration:
    robot: str
    arms: dict               # side -> {pos, quat}
    cams: dict               # name -> CamCalib

    @classmethod
    def load(cls, path_or_dict) -> "RigCalibration":
        d = path_or_dict if isinstance(path_or_dict, dict) else yaml.safe_load(Path(path_or_dict).read_text())
        cams = {}
        for n, c in d["cameras"].items():
            if c.get("arm") is None:
                cams[n] = CamCalib(n, kb_from_dict(c["intrinsics"]), np.array(c["R_world_cv"]), np.array(c["t_world"]))
            else:
                cams[n] = CamCalib(n, kb_from_dict(c["intrinsics"]), np.array(c["R_body_cv"]), np.array(c["t_body"]),
                                   c["arm"], c["body"])
        return cls(d["robot"], d["arms"], cams)

    def rig_dict(self) -> dict:
        """Minimal robotum_sim rig (arms at the calibrated base poses) for building a robot-only scene."""
        head = next(c for c in self.cams.values() if c.arm is None)
        cams = {n: dict(intrinsics=c.kb.to_dict(), arm=c.arm) for n, c in self.cams.items()}
        cams[head.name].update(R_world_cv=head.R.tolist(), t_world=head.t.tolist())
        return dict(name="embomask", robot=self.robot, table=dict(size=[1.4, 1.0], center=[0, 0], height=0.75),
                    arms={s: dict(pos=a["pos"], quat=a["quat"]) for s, a in self.arms.items()}, cameras=cams,
                    workspace=dict(x=[-0.2, 0.2], y=[-0.1, 0.1]))
