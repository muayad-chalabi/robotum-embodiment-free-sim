"""Write a rig's nominal calibration (calib.yaml format) — e.g. for real data from the fitted dk1_matched rig.

usage: python scripts/export_rig_calib.py --rig dk1_matched --out work/calib_real_dk1.yaml
"""
import argparse

from robotum_sim.cameras.calib import save_calibration, scene_calibration
from robotum_sim.scene.builder import build_scene

ap = argparse.ArgumentParser()
ap.add_argument("--rig", default="dk1_matched")
ap.add_argument("--out", required=True)
args = ap.parse_args()
save_calibration(scene_calibration(build_scene(args.rig)), args.out)
print("wrote", args.out)
