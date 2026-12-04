"""LeRobot v3 dataset writer for sim episodes (native + EE state/action, 3 fisheye cameras)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

EE_NAMES = [f"{s}_{k}" for s in ("left", "right") for k in
            ["x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21", "closure"]]


EMBFREE = "_embfree"  # suffix of the embodiment-free camera streams (embomask output)


def features(cams, state_names, height=480, width=640, embfree=True, embfree_scale=0.5):
    """Raw cameras at full resolution; embodiment-free streams at the embomask working resolution."""
    hw = {c: (height, width) for c in cams}
    if embfree:
        hw.update({c + EMBFREE: (round(height * embfree_scale), round(width * embfree_scale)) for c in cams})
    f = {f"observation.images.{c}": dict(dtype="video", shape=(*v, 3), names=["height", "width", "channels"])
         for c, v in hw.items()}
    n = len(state_names)
    f["observation.state"] = dict(dtype="float32", shape=(n,), names=state_names)
    f["action"] = dict(dtype="float32", shape=(n,), names=state_names)
    f["observation.ee_state"] = dict(dtype="float32", shape=(20,), names=EE_NAMES)
    f["action_ee"] = dict(dtype="float32", shape=(20,), names=EE_NAMES)
    return f


class EpisodeWriter:
    def __init__(self, root, repo_id, cams, state_names, robot_type, fps=30, embfree=True):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.root = Path(root)
        self.cams = list(cams) + ([c + EMBFREE for c in cams] if embfree else [])
        self.ds = LeRobotDataset.create(repo_id=repo_id, fps=fps, features=features(cams, state_names, embfree=embfree),
                                        root=self.root,
                                        robot_type=robot_type, use_videos=True, image_writer_threads=4,
                                        vcodec="h264")  # SVT-AV1 x6 parallel streams needs >3.5 GB per job

    @property
    def num_episodes(self):
        return self.ds.meta.total_episodes

    def add(self, images: dict, obs: dict, act: dict, task: str):
        frame = {f"observation.images.{c}": images[c] for c in self.cams}
        frame.update({"observation.state": obs["state"].astype(np.float32), "action": act["action"].astype(np.float32),
                      "observation.ee_state": obs["ee_state"].astype(np.float32),
                      "action_ee": act["action_ee"].astype(np.float32), "task": task})
        self.ds.add_frame(frame)

    def save(self):
        self.ds.save_episode(parallel_encoding=False)

    def discard(self):
        self.ds.clear_episode_buffer()

    def finalize(self):
        self.ds.finalize()
