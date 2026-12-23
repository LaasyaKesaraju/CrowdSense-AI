"""
Turn the evaluation datasets' image sequences into looping videos for the
dashboard, so they can be watched live like any other source.

    python tools/make_dataset_videos.py --mall mall_dataset --ucsd UCSD_Anomaly_Dataset/UCSD_Anomaly_Dataset.v1p2/UCSDped2/Test

writes
    videos/mall_dataset.mp4   all Mall frames in order, 2 fps (the dataset's
                              capture rate is below 2 fps)
    videos/ucsd_ped2.mp4      the UCSD Ped2 test clips one after another,
                              10 fps (the dataset's rate), each clip's frames
                              in order

The frames are copied unchanged (no labels drawn), so the dashboard analyses
exactly the dataset images. These videos are for demonstration only; the
reported results come from src/evaluate.py, which reads the frames directly.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def natural_images(folder):
    files = [p for p in glob.glob(os.path.join(folder, "*"))
             if p.lower().endswith(IMG_EXT) and not os.path.basename(p).startswith(".")]
    return sorted(files, key=lambda p: [int(t) if t.isdigit() else t
                                        for t in re.split(r"(\d+)", os.path.basename(p))])


def write_video(frames, out_path, fps):
    if not frames:
        raise SystemExit(f"ERROR: no frames found for {out_path}")
    first = cv2.imread(frames[0], cv2.IMREAD_COLOR)
    if first is None:
        raise SystemExit(f"ERROR: cannot read {frames[0]}")
    h, w = first.shape[:2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise SystemExit(f"ERROR: cannot write {out_path}")
    n = 0
    for p in frames:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        vw.write(img)
        n += 1
    vw.release()
    print(f"wrote {out_path}: {n} frames, {w}x{h}, {fps} fps ({n / fps:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mall", help="Mall dataset folder (contains frames/)")
    ap.add_argument("--ucsd", help="UCSD PedN Test folder (contains Test001, Test002, ...)")
    ap.add_argument("--mall-fps", type=float, default=2.0)
    ap.add_argument("--ucsd-fps", type=float, default=10.0)
    ap.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "videos"))
    a = ap.parse_args()
    if not a.mall and not a.ucsd:
        ap.error("give --mall and/or --ucsd")
    if a.mall:
        folder = os.path.join(a.mall, "frames") if os.path.isdir(os.path.join(a.mall, "frames")) else a.mall
        write_video(natural_images(folder), os.path.join(a.out_dir, "mall_dataset.mp4"), a.mall_fps)
    if a.ucsd:
        clips = sorted(d for d in glob.glob(os.path.join(a.ucsd, "Test[0-9][0-9][0-9]")) if os.path.isdir(d))
        frames = [f for c in clips for f in natural_images(c)]
        print(f"UCSD: {len(clips)} clips")
        write_video(frames, os.path.join(a.out_dir, "ucsd_ped2.mp4"), a.ucsd_fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
