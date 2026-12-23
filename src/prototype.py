#!/usr/bin/env python3
"""CrowdSense AI -- Review-1 starting-stage prototype.

Scope (deliberately minimal, matches the O1/O2 Review-1 focus):

    video -> YOLOv8 detection -> ByteTrack -> per-track speed/direction
           -> optional raw person-count density readout

No CRI, no risk levels, no alerts -- those live in pipeline.py for a
later stage and are kept out of this script on purpose.

Usage:
    python3 src/prototype.py --input videos/PPS-D.mp4
    python3 src/prototype.py --input videos/PPS-D.mp4 --max-frames 200
    python3 src/prototype.py --input 0                       # webcam
    python3 src/prototype.py --input videos/PPS-D.mp4 --no-video
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Tuple

import cv2
import numpy as np

# Make `from tracking...` / `from detection...` resolve without a `src.`
# prefix, whether this script is run as `python3 src/prototype.py` from the
# project root or invoked some other way.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detection.detector import PersonDetector, Detection  # noqa: E402
from tracking.tracker import PersonTracker, TrackedPerson  # noqa: E402


# ---------------------------------------------------------------------------
# Raw person-count density heuristic (explicitly NOT the CRI, and NOT the
# spatial grid estimator in density/density.py -- kept minimal for this
# stage, per the project's staged scope).
# ---------------------------------------------------------------------------
def density_label(person_count: int) -> str:
    if person_count <= 3:
        return "Low"
    if person_count <= 10:
        return "Moderate"
    return "High"


# ---------------------------------------------------------------------------
# Per-track speed & direction (8-way compass), from consecutive centroids.
# ---------------------------------------------------------------------------
_COMPASS_ORDER = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def compass_direction(dx: float, dy: float) -> str:
    """8-way compass direction of motion in image coordinates (y grows down).

    (dx > 0, dy = 0) -> East; (dx = 0, dy < 0) -> North (moving toward the
    top of the frame), etc.
    """
    if dx == 0 and dy == 0:
        return "Stationary"
    angle_deg = math.degrees(math.atan2(-dy, dx)) % 360.0
    idx = int((angle_deg + 22.5) // 45) % 8
    return _COMPASS_ORDER[idx]


class TrackHistory:
    """Keeps the last centroid per track ID so we can compute per-frame
    displacement -> speed (px/s) and direction without any external state
    management from the caller."""

    def __init__(self) -> None:
        self._last_centroid: Dict[int, Tuple[float, float]] = {}

    def update(
        self, track_id: int, centroid: Tuple[float, float], fps: float
    ) -> Tuple[float, str]:
        """Returns (speed_px_per_sec, compass_direction) for this track,
        given its new centroid this frame. Speed is 0.0 / direction is
        'Stationary' the first time a track ID is seen (no prior point)."""
        prev = self._last_centroid.get(track_id)
        self._last_centroid[track_id] = centroid
        if prev is None:
            return 0.0, "Stationary"
        dx = centroid[0] - prev[0]
        dy = centroid[1] - prev[1]
        distance_px = math.hypot(dx, dy)
        speed_px_per_sec = distance_px * fps
        direction = compass_direction(dx, dy)
        return speed_px_per_sec, direction

    def prune(self, seen_track_ids: set) -> None:
        """Drop history for tracks that didn't appear this frame, so a
        track ID that gets reused later doesn't inherit a stale position."""
        stale = [tid for tid in self._last_centroid if tid not in seen_track_ids]
        for tid in stale:
            del self._last_centroid[tid]


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_person(frame: np.ndarray, person: TrackedPerson, speed: float, direction: str) -> None:
    x1, y1, x2, y2 = person.as_int_box()
    cv2.rectangle(frame, (x1, y1), (x2, y2), (46, 204, 113), 2)
    label = f"ID {person.track_id}  {direction} {speed:0.0f}px/s"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (46, 204, 113), -1)
    cv2.putText(frame, label, (x1 + 3, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 16, 16), 1, cv2.LINE_AA)


def draw_frame_banner(frame: np.ndarray, frame_idx: int, people_count: int, density: str) -> None:
    banner = f"frame {frame_idx}  people={people_count}  density={density}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (26, 29, 41), -1)
    cv2.putText(frame, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="Video file path, or '0' (etc.) for a webcam index.")
    parser.add_argument("--weights", default="models/yolov8n.pt",
                         help="Path to a YOLOv8 checkpoint (default: models/yolov8n.pt).")
    parser.add_argument("--conf", type=float, default=0.35,
                         help="Minimum detection confidence (default: 0.35).")
    parser.add_argument("--max-frames", type=int, default=None,
                         help="Stop after this many frames (default: process the whole video).")
    parser.add_argument("--no-video", action="store_true",
                         help="Skip writing outputs/annotated.mp4; console output only.")
    parser.add_argument("--output", default="outputs/annotated.mp4",
                         help="Path for the annotated output video (default: outputs/annotated.mp4).")
    return parser.parse_args()


def resolve_input_source(raw: str):
    """'0', '1', ... -> webcam index (int). Anything else -> file path (str)."""
    if raw.isdigit():
        return int(raw)
    return raw


def main() -> int:
    args = parse_args()
    source = resolve_input_source(args.input)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: could not open video source '{args.input}'.", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Opened '{args.input}': {width}x{height} @ {fps:.1f} fps"
          + (f", {total_frames} frames" if total_frames > 0 else " (live source)"))

    try:
        tracker = PersonTracker(weights=args.weights, conf=args.conf)
    except (FileNotFoundError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        cap.release()
        return 1

    writer = None
    if not args.no_video:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    history = TrackHistory()
    frame_idx = 0
    frame_times_ms = []
    t_run_start = time.time()

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break

            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.time()
            people = tracker.track_frame(frame)
            seen_ids = {p.track_id for p in people}
            history.prune(seen_ids)

            for person in people:
                speed, direction = history.update(person.track_id, person.centroid, fps)
                if writer is not None:
                    draw_person(frame, person, speed, direction)

            elapsed_ms = (time.time() - t0) * 1000.0
            frame_times_ms.append(elapsed_ms)

            count = len(people)
            density = density_label(count)
            track_ids = sorted(p.track_id for p in people)
            print(f"[frame {frame_idx}] people={count} density={density} "
                  f"track_ids={track_ids} ({elapsed_ms:.0f} ms)")

            if writer is not None:
                draw_frame_banner(frame, frame_idx, count, density)
                writer.write(frame)

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    total_elapsed_s = time.time() - t_run_start
    avg_ms = sum(frame_times_ms) / len(frame_times_ms) if frame_times_ms else 0.0
    measured_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    print("-" * 60)
    print(f"Processed {frame_idx} frames in {total_elapsed_s:.1f}s")
    print(f"Avg inference+tracking time: {avg_ms:.0f} ms/frame  (~{measured_fps:.2f} FPS)")
    if writer is not None:
        print(f"Annotated video written to: {args.output}")
    print("Note: these timing numbers are specific to the machine they were "
          "run on -- re-measure before citing them anywhere.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())