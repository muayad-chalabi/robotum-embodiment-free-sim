"""Kannala-Brandt fisheye cameras rendered with MuJoCo.

MuJoCo only renders pinhole images. A fisheye image is produced by rendering either one pinhole
canvas that covers every fisheye ray (moderate FOV, e.g. the 92° head cam) or the faces of a
cubemap (wide FOV, e.g. the ~115° wrist cams), then remapping into the KB image.

Conventions: camera frame is OpenCV (x right, y down, z forward). MuJoCo cameras look along -z
with y up, so R_mj = R_cv @ diag(1, -1, -1).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np

CV2MJ = np.diag([1.0, -1.0, -1.0])


@dataclass
class KBCamera:
    """OpenCV fisheye (Kannala-Brandt): r = f * (t + k1 t^3 + k2 t^5 + k3 t^7 + k4 t^9)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple = (0.0, 0.0, 0.0, 0.0)
    _rays: np.ndarray | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_json(cls, path) -> "KBCamera":
        c = json.loads(Path(path).expanduser().read_text())
        return cls(c["width"], c["height"], c["fx"], c["fy"], c["cx"], c["cy"], tuple(c["k"]))

    def to_dict(self) -> dict:
        return dict(model="kannala_brandt", width=self.width, height=self.height, fx=self.fx, fy=self.fy,
                    cx=self.cx, cy=self.cy, k=list(self.k))

    def scaled(self, s: float) -> "KBCamera":
        """Same lens at a different resolution (s=0.5 -> half width/height)."""
        return KBCamera(round(self.width * s), round(self.height * s), self.fx * s, self.fy * s,
                        (self.cx + 0.5) * s - 0.5, (self.cy + 0.5) * s - 0.5, self.k)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def _distort(self, th):
        k1, k2, k3, k4 = self.k
        t2 = th * th
        return th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def theta_max(self) -> float:
        """Largest angle where the distortion polynomial is still monotonic."""
        th = np.linspace(0, np.pi * 0.95, 2000)
        r = self._distort(th)
        bad = np.nonzero(np.diff(r) <= 0)[0]
        return float(th[bad[0]]) if len(bad) else float(th[-1])

    def project(self, p_cam: np.ndarray) -> np.ndarray:
        """(..., 3) points in the OpenCV camera frame -> (..., 2) pixels."""
        x, y, z = p_cam[..., 0], p_cam[..., 1], p_cam[..., 2]
        rxy = np.hypot(x, y)
        th = np.arctan2(rxy, z)
        rd = self._distort(th)
        s = np.where(rxy > 1e-12, rd / np.maximum(rxy, 1e-12), 0.0)
        return np.stack([self.fx * x * s + self.cx, self.fy * y * s + self.cy], -1)

    def unproject(self, uv: np.ndarray, iters: int = 20):
        """(..., 2) pixels -> unit rays (..., 3) in the OpenCV camera frame, plus a validity mask."""
        mx = (uv[..., 0] - self.cx) / self.fx
        my = (uv[..., 1] - self.cy) / self.fy
        rd = np.hypot(mx, my)
        th = rd.copy()
        k1, k2, k3, k4 = self.k
        for _ in range(iters):  # Newton on r(th) = rd
            t2 = th * th
            f = self._distort(th) - rd
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            th = th - f / df
        valid = (th >= 0) & (th < self.theta_max()) & (np.abs(self._distort(th) - rd) < 1e-6)
        s = np.where(rd > 1e-12, np.sin(th) / np.maximum(rd, 1e-12), 1.0)
        rays = np.stack([mx * s, my * s, np.cos(th)], -1)
        return rays, valid

    def rays(self):
        """Per-pixel unit rays (H, W, 3) and validity (H, W), cached."""
        if self._rays is None:
            v, u = np.mgrid[0:self.height, 0:self.width].astype(np.float64)
            self._rays = self.unproject(np.stack([u, v], -1))
        return self._rays


# Cubemap faces as rotations R_cam_face (columns = face axes in the camera frame, OpenCV).
_FACES = {
    "front": np.eye(3),
    "right": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),   # face z = +x
    "left": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),    # face z = -x
    "down": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),    # face z = +y
    "up": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),      # face z = -y
}


class FisheyeRig:
    """Renders one MuJoCo camera as a KB fisheye image (rgb, depth, segmentation).

    mode="pinhole": one pinhole canvas that covers all rays (needs theta < ~70°).
    mode="cubemap": 90° cube faces; only the faces that some pixel needs are rendered.
    """

    def __init__(self, model: mujoco.MjModel, cam: KBCamera, mode: str | None = None,
                 face_px: int | None = None, oversample: float = 1.25):
        self.model, self.cam = model, cam
        rays, valid = cam.rays()
        self.valid = valid
        th = np.arccos(np.clip(rays[..., 2], -1, 1))
        mode = mode or ("pinhole" if th[valid].max() < np.radians(70) else "cubemap")
        self.mode = mode
        H, W = cam.height, cam.width
        if mode == "pinhole":
            f = cam.fx * oversample
            xy = rays[..., :2] / np.maximum(rays[..., 2:3], 1e-6)
            half = np.abs(xy[valid]).max(0) * f + 2
            cw, ch = int(np.ceil(half[0])) * 2, int(np.ceil(half[1])) * 2
            self.views = [dict(name="front", R=np.eye(3), size=(cw, ch), f=f)]
            self.map_x = (xy[..., 0] * f + cw / 2 - 0.5).astype(np.float32)
            self.map_y = (xy[..., 1] * f + ch / 2 - 0.5).astype(np.float32)
            self.atlas_size = (cw, ch)
            self._ray_norm = [np.sqrt(1 + ((np.mgrid[0:ch, 0:cw][1] + 0.5 - cw / 2) / f) ** 2
                                      + ((np.mgrid[0:ch, 0:cw][0] + 0.5 - ch / 2) / f) ** 2)]
        else:
            n = face_px or int(np.ceil(cam.fx * oversample * 2))  # ~fx px per 45°
            f = n / 2
            names = list(_FACES)
            # assign each ray to the face where it is most aligned with the face axis
            dots = np.stack([rays @ _FACES[k][:, 2] for k in names], -1)
            which = np.argmax(dots, -1)
            used = [k for i, k in enumerate(names) if np.any((which == i) & valid)]
            self.views = [dict(name=k, R=_FACES[k], size=(n, n), f=f) for k in used]
            self.map_x = np.zeros((H, W), np.float32)
            self.map_y = np.zeros((H, W), np.float32)
            for slot, k in enumerate(used):
                sel = which == names.index(k)
                p = rays[sel] @ _FACES[k]  # ray in face coords
                self.map_x[sel] = p[:, 0] / p[:, 2] * f + n / 2 - 0.5 + slot * n
                self.map_y[sel] = p[:, 1] / p[:, 2] * f + n / 2 - 0.5
            self.atlas_size = (n * len(used), n)
            g = (np.mgrid[0:n, 0:n] + 0.5 - n / 2) / f
            self._ray_norm = [np.sqrt(1 + g[0] ** 2 + g[1] ** 2)] * len(used)
        self.map_x[~valid] = -1
        self.map_y[~valid] = -1
        self._renderers = {}

    def _renderer(self, size):
        if size not in self._renderers:
            g = self.model.vis.global_
            g.offwidth, g.offheight = max(g.offwidth, size[0]), max(g.offheight, size[1])
            self._renderers[size] = mujoco.Renderer(self.model, size[1], size[0])
        return self._renderers[size]

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}

    def _seg_lut(self, r):
        """segid+1 -> (objid, objtype); cached per scene geom count (MuJoCo adds geoms in model order)."""
        n = r.scene.ngeom
        key = (id(r), n)
        if getattr(self, "_lut_key", None) != key:
            lut = np.full((n + 2, 2), -1, np.int32)
            for g in r.scene.geoms[:n]:
                if g.segid != -1:
                    lut[g.segid + 1] = (g.objid, g.objtype)
            self._lut, self._lut_key = lut, key
        return self._lut

    def render(self, data: mujoco.MjData, cam_id: int | None = None, pose=None, depth=False, seg=False,
               scene_option: mujoco.MjvOption | None = None, rgb=True):
        """Render the fisheye image.

        Either give `cam_id` (a MuJoCo camera; its pose is taken from `data`) or `pose=(R_world_cv, t_world)`.
        Returns dict with 'rgb' (H,W,3 uint8) and optionally 'depth' (ray distance, m) and 'seg' (H,W,2 int32:
        object id, object type; -1 = nothing).
        """
        if pose is None:
            R_mj = data.cam_xmat[cam_id].reshape(3, 3)
            R_cv, t = R_mj @ CV2MJ, data.cam_xpos[cam_id].copy()
        else:
            R_cv, t = pose
        cid = 0 if cam_id is None else cam_id
        out = {}
        passes = ([("rgb", False, False)] if rgb else []) + ([("depth", True, False)] if depth else []) \
            + ([("seg", False, True)] if seg else [])
        saved = (data.cam_xpos[cid].copy(), data.cam_xmat[cid].copy(), float(self.model.cam_fovy[cid]))
        F = mujoco.mjtRndFlag
        try:
            for key, dep, sg in passes:
                tiles, luts = [], []
                for i, v in enumerate(self.views):
                    r = self._renderer(v["size"])
                    r.disable_depth_rendering()
                    r.disable_segmentation_rendering()
                    if dep:
                        r.enable_depth_rendering()
                    data.cam_xpos[cid] = t
                    data.cam_xmat[cid] = (R_cv @ v["R"] @ CV2MJ).ravel()
                    self.model.cam_fovy[cid] = np.degrees(2 * np.arctan(v["size"][1] / 2 / v["f"]))
                    r.update_scene(data, cid, scene_option=scene_option)
                    flags = r.scene.flags.copy()
                    r.scene.flags[F.mjRND_SHADOW] = key == "rgb"  # shadows only matter for rgb
                    if sg:  # id colours through the plain rgb path; decoded after the (nearest) remap
                        r.scene.flags[F.mjRND_SEGMENT] = 1
                        r.scene.flags[F.mjRND_IDCOLOR] = 1
                    img = r.render()
                    r.scene.flags[:] = flags
                    if dep:
                        img = img * self._ray_norm[i]  # z-depth -> distance along the ray
                    if sg:
                        luts.append(self._seg_lut(r))
                    tiles.append(img)
                atlas = np.concatenate(tiles, 1)
                if key == "seg":
                    o = cv2.remap(atlas, self.map_x, self.map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=0).astype(np.int32)
                    sid = o[..., 0] + (o[..., 1] << 8) + (o[..., 2] << 16)
                    lut = luts[0]  # same scene geoms in every face
                    out[key] = lut[np.clip(sid, 0, len(lut) - 1)]
                else:
                    interp = cv2.INTER_LINEAR if key == "rgb" else cv2.INTER_NEAREST
                    out[key] = cv2.remap(atlas.astype(np.float32) if key == "depth" else atlas, self.map_x,
                                         self.map_y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        finally:
            data.cam_xpos[cid], data.cam_xmat[cid] = saved[0], saved[1]
            self.model.cam_fovy[cid] = saved[2]
        return out
