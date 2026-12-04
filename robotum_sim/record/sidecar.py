"""Ground truth next to a LeRobot dataset: <root>/sim/episode_XXXXXX/{seg.npz, calib.yaml, meta.json,
robot_free_<cam>.mp4, depth.npz}. Frame t of every array matches frame t of the episode's videos.

Robot-free frames are streamed into encoders in a temp dir (an episode can be ~1 GB of raw frames) and
moved into place only if the episode is kept.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import av
import numpy as np

from robotum_sim.cameras.calib import save_calibration


class VideoStream:
    def __init__(self, path, fps=30, crf=12):
        self.path, self.fps, self.crf = Path(path), fps, crf
        self.f = self.st = None

    def write(self, im):
        if self.f is None:
            self.f = av.open(str(self.path), "w")
            self.st = self.f.add_stream("libx264", rate=self.fps, options={"crf": str(self.crf), "preset": "fast"})
            self.st.width, self.st.height, self.st.pix_fmt = im.shape[1], im.shape[0], "yuv420p"
        self.f.mux(self.st.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))

    def close(self):
        if self.f is not None:
            self.f.mux(self.st.encode())
            self.f.close()
            self.f = None


class Sidecar:
    def __init__(self, root, ep: int, cams, gt: bool, depth: bool = False):
        self.dir = Path(root) / "sim" / f"episode_{ep:06d}"
        self.tmp = Path(root) / "sim" / f"_tmp_{os.getpid()}"
        self.cams, self.gt, self.with_depth = list(cams), gt, gt and depth
        self.seg = {c: [] for c in self.cams}
        self.depth = {c: [] for c in self.cams}
        self.free = {}
        if gt:
            self.tmp.mkdir(parents=True, exist_ok=True)
            self.free = {c: VideoStream(self.tmp / f"robot_free_{c}.mp4") for c in self.cams}

    def add(self, rendered: dict, free_imgs: dict | None = None):
        for c in self.cams:
            self.seg[c].append(rendered[c]["seg"])
            if self.gt:
                self.free[c].write(free_imgs[c])
            if self.with_depth:
                self.depth[c].append(rendered[c]["depth"].astype(np.float16))

    def save(self, calib: dict, meta: dict):
        self.dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.dir / "seg.npz", **{c: np.stack(v) for c, v in self.seg.items()})
        save_calibration(calib, self.dir / "calib.yaml")
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))
        if self.with_depth:
            np.savez_compressed(self.dir / "depth.npz", **{c: np.stack(v) for c, v in self.depth.items()})
        for c, v in self.free.items():
            v.close()
            shutil.move(str(v.path), str(self.dir / v.path.name))
        self._cleanup()

    def discard(self):
        for v in self.free.values():
            v.close()
        self._cleanup()

    def _cleanup(self):
        if self.tmp.exists():
            shutil.rmtree(self.tmp, ignore_errors=True)


def write_video(path, frames, fps=30, crf=12):
    s = VideoStream(path, fps, crf)
    for im in frames:
        s.write(im)
    s.close()
