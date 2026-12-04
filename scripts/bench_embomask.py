"""Benchmark embomask per-stage latency on a LeRobot dataset episode.

usage: python scripts/bench_embomask.py --data out/dev_dk1_stack --calib out/dev_dk1_stack/sim/episode_000000/calib.yaml
"""
import argparse

import numpy as np

from embomask.data_io import LeRobotReader
from embomask.pipeline import EmbodimentMasker

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="out/dev_dk1_stack")
ap.add_argument("--calib", default="out/dev_dk1_stack/sim/episode_000000/calib.yaml")
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--no-overlay", action="store_true")
ap.add_argument("--work-scale", type=float, default=1.0)
args = ap.parse_args()
R = LeRobotReader(args.data)
S = R.column()
idx = list(range(args.n))
fr = {c: R.frames(c, idx) for c in R.cams}
em = EmbodimentMasker(args.calib, overlay=not args.no_overlay, work_scale=args.work_scale)
tim = [em.step({c: fr[c][i] for c in R.cams}, S[i])["timings"] for i in idx]
for k in tim[0]:
    v = np.array([t[k] for t in tim[10:]]) * 1000
    print(f"{k:12s} p50 {np.percentile(v, 50):6.1f} ms  p95 {np.percentile(v, 95):6.1f} ms")
tot = np.array([t["total"] for t in tim[10:]])
print(f"=> {1 / np.percentile(tot, 95):.1f} Hz at p95, {1 / np.median(tot):.1f} Hz median ({len(R.cams)} cams)")
