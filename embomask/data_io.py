"""Read LeRobot v3 datasets (frames + low-dim columns) with PyAV. Works for real and sim datasets."""
from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pandas as pd


class LeRobotReader:
    def __init__(self, root):
        self.root = Path(root).expanduser()
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.df = pd.concat([pd.read_parquet(f) for f in sorted(self.root.glob("data/*/*.parquet"))],
                            ignore_index=True).sort_values("index").reset_index(drop=True)
        self.fps = self.info["fps"]

    @property
    def tasks_df(self):
        return pd.read_parquet(self.root / "meta/tasks.parquet")

    @property
    def cams(self):
        return [k.split(".")[-1] for k, v in self.info["features"].items() if v["dtype"] == "video"]

    def names(self, key="observation.state"):
        return self.info["features"][key]["names"]

    def column(self, key="observation.state") -> np.ndarray:
        return np.stack(self.df[key].values).astype(np.float64)

    def episode_bounds(self, ep: int):
        idx = np.nonzero(self.df["episode_index"].values == ep)[0]
        return int(idx[0]), int(idx[-1]) + 1

    def video_files(self, cam: str) -> list[Path]:
        """All video files of a camera in global frame order (LeRobot v3 rolls over to new files)."""
        return sorted((self.root / f"videos/observation.images.{cam}").glob("chunk-*/file-*.mp4"))

    def video_path(self, cam: str) -> str:
        return str(self.video_files(cam)[0])

    def iter_frames(self, cam: str):
        """Yield every frame of a camera as RGB uint8, in global frame-index order, streaming."""
        for p in self.video_files(cam):
            with av.open(str(p)) as c:
                s = c.streams.video[0]
                s.thread_type = "AUTO"
                for f in c.decode(s):
                    yield f.to_ndarray(format="rgb24")

    def frames(self, cam: str, indices) -> dict[int, np.ndarray]:
        """Decode the given global frame indices as RGB uint8."""
        want = set(int(i) for i in indices)
        out, last = {}, max(want)
        for i, f in enumerate(self.iter_frames(cam)):
            if i in want:
                out[i] = f
            if i >= last:
                break
        return out
