"""
CrowdSense AI - end-to-end pipeline (Review-2 integration).

    video frame
      -> YOLOv8 detection + ByteTrack association (one Ultralytics call,
         via tracking.tracker.PersonTracker.track_frame)
      -> 3x3 grid zone counts (density.density.GridDensityEstimator)
      -> Farneback dense optical flow (tracking.flow.FlowCoherenceEstimator)
      -> per-zone speed / flow-conflict / density-gradient features
      -> per-zone CRI (risk.cri.CRIEngine)
      -> worst zone -> interpretable rule-based alert (risk.alerts)
      -> console log + optional annotated video

What this is NOT (kept honest on purpose):
  * Speed is IMAGE-SPACE pixels/second (pixel displacement x video FPS).
    There is no camera calibration, so it is not m/s and it is affected by
    perspective and resolution.
  * "Flow conflict" = 1 - coherence of the Farneback vectors inside a zone.
    It measures motion incoherence, not explicit opposing-flow detection.
  * Density is a count-per-zone / fixed capacity heuristic. The CSRNet
    density-map fallback is NOT implemented; the pipeline only *warns* when
    the person count is high enough that box-counting is unreliable.
  * CRI weights are prototype (engineering) weights, not calibrated.
  * CRI is a current-state risk indicator, not a stampede predictor.

Usage (from the project root):
    python src/pipeline.py --input videos/mall_counting.mp4
    python src/pipeline.py --input videos/mall_counting.mp4 --max-frames 150
    python src/pipeline.py --input videos/mall_counting.mp4 --no-video
    python src/pipeline.py --input videos/PPS-D.mp4 --start-frame 500 --max-frames 150
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Allow both `python src/pipeline.py` and `python -m src.pipeline`: sibling
# packages (tracking/, density/, risk/) are imported without a `src.` prefix.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tracking.tracker import PersonTracker          # noqa: E402
from tracking.flow import FlowCoherenceEstimator    # noqa: E402
from density.density import GridDensityEstimator    # noqa: E402
from risk.cri import CRIEngine, RiskState           # noqa: E402
from risk.alerts import AlertEngine                 # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Mean Farneback magnitude (pixels/frame) below which a zone is treated as
# static. Without this, sensor/compression noise in an empty or still zone
# has near-random direction, so coherence ~ 0 and "flow conflict" would be
# spuriously high. Heuristic value; tune per camera.
MIN_FLOW_MAG_PX = 0.25

# Counter-flow indicator (heuristic, NOT part of the CRI): a zone is flagged
# when at least MIN_COUNTERFLOW_PEOPLE tracked people move each way along the
# same image axis, and the smaller group is >= MIN_COUNTERFLOW_FRACTION of the
# movers. "Moving" = per-frame centroid shift > COUNTERFLOW_MOVE_FRAC * frame width.
MIN_COUNTERFLOW_PEOPLE = 2
MIN_COUNTERFLOW_FRACTION = 0.25
COUNTERFLOW_MOVE_FRAC = 0.002

# Zone state -> BGR colour for the overlay (same status colours as the
# web dashboard: good #0ca30c, warning #fab219, serious #ec835a, critical #d03b3b).
_STATE_COLOR = {
    RiskState.NORMAL: (12, 163, 12),
    RiskState.MODERATE: (25, 178, 250),
    RiskState.DENSE: (90, 131, 236),
    RiskState.RISKY: (59, 59, 208),
}

# Height (px) of the status banner drawn across the top of annotated frames.
BANNER_H = 30


def zone_label_y(zone_top: int) -> int:
    """Baseline y for a zone's "n=.. CRI=.." label: 20 px below the zone's top
    edge, or below the banner for top-row zones (which the banner would cover)."""
    return max(zone_top, BANNER_H) + 20


def _default_weights() -> str:
    """Project-root models/yolov8n.pt (independent of the current directory).
    PersonTracker requires the file to exist and raises a clear error if not."""
    return str(PROJECT_ROOT / "models" / "yolov8n.pt")


class CrowdSensePipeline:
    def __init__(self, video_source=0, grid_rows=3, grid_cols=3,
                 zone_capacity=8, weights=None, conf=0.35, device=None,
                 imgsz=640, flow_max_width=480, tracker_cfg=None):
        # tracker_cfg None = configs/crowdsense_bytetrack.yaml (see tracking.tracker.resolve_tracker_cfg)
        self.tracker = PersonTracker(weights=weights or _default_weights(),
                                     conf=conf, device=device, imgsz=imgsz,
                                     tracker_cfg=tracker_cfg)
        # Flow on a downscaled frame: the full-res Farneback was ~half the
        # per-frame cost. None = full resolution.
        self.flow_estimator = FlowCoherenceEstimator(max_width=flow_max_width)
        self.cri_engine = CRIEngine()
        self.alert_engine = AlertEngine()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.zone_capacity = zone_capacity  # people per zone treated as "full"
        self.video_source = video_source

        self._prev_centers = {}          # track_id -> (x, y) in previous frame
        self.density_estimator = None    # built once the frame size is known
        self.occlusion_fallback_flag = False  # set per frame (see process_frame)
        self.counterflow_zones = set()        # zone_ids flagged this frame
        self.stage_time = {"track": 0.0, "flow": 0.0}  # cumulative seconds
        # Diagnostics set per frame by process_frame() (None = not measurable):
        self.detection_count = None   # person detections from YOLO (after conf/NMS)
        self.untracked_count = None   # of those, dropped for having no confirmed track ID

    def reset(self, reset_tracker: bool = True):
        """Clear per-video state, e.g. when switching sources or looping a
        file. reset_tracker=False keeps the (slow to reload) YOLO model and
        lets old ByteTrack tracks simply expire."""
        self._prev_centers = {}
        self.flow_estimator.reset()
        self.density_estimator = None
        self.counterflow_zones = set()
        self.occlusion_fallback_flag = False
        if reset_tracker:
            self.tracker.reset()

    # ------------------------------------------------------------------
    def _zone_of(self, cx, cy, cell_w, cell_h):
        col = min(max(int(cx // cell_w), 0), self.grid_cols - 1)
        row = min(max(int(cy // cell_h), 0), self.grid_rows - 1)
        return row, col

    def _counterflow_zones(self, tracked, frame_w, cell_w, cell_h):
        """Zones where tracked people move in opposite directions along the
        same image axis (heuristic indicator; see constants above)."""
        thr = COUNTERFLOW_MOVE_FRAC * frame_w
        groups = {}  # zone -> [right, left, down, up]
        for t in tracked:
            prev = self._prev_centers.get(t.track_id)
            if prev is None:
                continue
            cx, cy = t.centroid
            dx, dy = cx - prev[0], cy - prev[1]
            g = groups.setdefault(self._zone_of(cx, cy, cell_w, cell_h), [0, 0, 0, 0])
            if dx > thr: g[0] += 1
            elif dx < -thr: g[1] += 1
            if dy > thr: g[2] += 1
            elif dy < -thr: g[3] += 1
        flagged = set()
        for zone, (r, l, d, u) in groups.items():
            for a, b in ((r, l), (d, u)):
                if min(a, b) >= MIN_COUNTERFLOW_PEOPLE and min(a, b) / (a + b) >= MIN_COUNTERFLOW_FRACTION:
                    flagged.add(zone)
        return flagged

    def _speed_norm_for_zone(self, tracked, zone_row, zone_col, cell_w, cell_h, dt):
        """Mean IMAGE-SPACE speed (px/s) of tracked people in a zone, divided
        by a heuristic reference of 'one cell width per second', capped at 1.

        dt is the video frame interval (1 / video FPS), NOT wall-clock
        processing time. Only tracks present in the previous frame
        contribute (no stale positions)."""
        if dt <= 0:
            return 0.0
        speeds = []
        for t in tracked:
            cx, cy = t.centroid
            if self._zone_of(cx, cy, cell_w, cell_h) != (zone_row, zone_col):
                continue
            prev = self._prev_centers.get(t.track_id)
            if prev is not None:
                speeds.append(math.hypot(cx - prev[0], cy - prev[1]) / dt)
        if not speeds:
            return 0.0
        return min(float(np.mean(speeds)) / cell_w, 1.0)

    def _flow_conflict_for_zone(self, flow, x1, y1, x2, y2):
        """Motion-incoherence signal in [0, 1]; 0.0 if flow is unavailable
        (first frame), the zone is empty, or the zone is effectively static."""
        if flow is None:
            return 0.0
        region = flow[y1:y2, x1:x2]
        if region.size == 0:
            return 0.0
        mean_mag = float(np.sqrt(region[..., 0] ** 2 + region[..., 1] ** 2).mean())
        if mean_mag < MIN_FLOW_MAG_PX:
            return 0.0
        coherence = self.flow_estimator.zone_coherence(flow, x1, y1, x2, y2)
        return self.flow_estimator.flow_conflict_score(coherence)

    # ------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray, dt: float):
        """dt = video frame interval in seconds (1 / video FPS).
        Returns (tracked_people, [(ZoneDensity, CRIBreakdown), ...])."""
        h, w = frame.shape[:2]
        if self.density_estimator is None:
            self.density_estimator = GridDensityEstimator(w, h, self.grid_rows, self.grid_cols)

        # One YOLOv8 inference + ByteTrack association. People without a
        # track ID yet are dropped by track_frame(), so counts can lag by a
        # frame or two for newly appearing people.
        t_a = time.perf_counter()
        tracked = self.tracker.track_frame(frame)
        self.stage_time["track"] += time.perf_counter() - t_a
        self.detection_count = self.tracker.last_detection_count
        self.untracked_count = self.tracker.last_untracked_count
        centers = [t.centroid for t in tracked]
        self.occlusion_fallback_flag = self.density_estimator.should_use_density_map_fallback(centers)

        zones = self.density_estimator.estimate(centers)
        t_a = time.perf_counter()
        flow = self.flow_estimator.compute_flow(frame)  # None on first frame
        self.stage_time["flow"] += time.perf_counter() - t_a

        cell_w = self.density_estimator.cell_w
        cell_h = self.density_estimator.cell_h
        counts = {z.zone_id: z.count for z in zones}
        self.counterflow_zones = self._counterflow_zones(tracked, w, cell_w, cell_h)

        results = []
        for zone in zones:
            row, col = zone.zone_id
            density_norm = min(zone.count / max(self.zone_capacity, 1), 1.0)

            x1, y1 = int(col * cell_w), int(row * cell_h)
            x2 = w if col == self.grid_cols - 1 else int((col + 1) * cell_w)
            y2 = h if row == self.grid_rows - 1 else int((row + 1) * cell_h)
            flow_conflict_norm = self._flow_conflict_for_zone(flow, x1, y1, x2, y2)

            speed_norm = self._speed_norm_for_zone(tracked, row, col, cell_w, cell_h, dt)

            # Density gradient: |count - mean neighbour count| / capacity
            # (8-neighbourhood, so corner zones have 3 neighbours).
            neighbor_counts = [
                counts[(r, c)]
                for r in range(max(row - 1, 0), min(row + 2, self.grid_rows))
                for c in range(max(col - 1, 0), min(col + 2, self.grid_cols))
                if (r, c) != (row, col)
            ]
            gradient_norm = 0.0
            if neighbor_counts:
                gradient_norm = min(abs(zone.count - float(np.mean(neighbor_counts)))
                                    / max(self.zone_capacity, 1), 1.0)

            cri = self.cri_engine.compute(density_norm, flow_conflict_norm,
                                          speed_norm, gradient_norm)
            results.append((zone, cri))

        self._prev_centers = {t.track_id: t.centroid for t in tracked}
        return tracked, results

    # ------------------------------------------------------------------
    def annotate(self, frame, tracked, results, worst_alert, frame_idx):
        h, w = frame.shape[:2]
        cw, ch = w / self.grid_cols, h / self.grid_rows

        overlay = frame.copy()
        for zone, cri in results:
            r, c = zone.zone_id
            p1, p2 = (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch))
            cv2.rectangle(overlay, p1, p2, _STATE_COLOR[cri.state], -1)
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)

        for zone, cri in results:
            r, c = zone.zone_id
            p1, p2 = (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch))
            cv2.rectangle(frame, p1, p2, _STATE_COLOR[cri.state], 2)
            cv2.putText(frame, f"n={zone.count} CRI={cri.score * 100:.0f}" + (" CF" if zone.zone_id in self.counterflow_zones else ""),
                        (p1[0] + 6, zone_label_y(p1[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA)

        for t in tracked:
            x1, y1, x2, y2 = t.as_int_box()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (46, 204, 113), 1)
            cv2.putText(frame, str(t.track_id), (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (46, 204, 113), 1, cv2.LINE_AA)

        banner = f"frame {frame_idx}  people={len(tracked)}  {worst_alert.level}"
        if worst_alert.zone_id is not None:
            banner += f" zone={worst_alert.zone_id} CRI={worst_alert.score * 100:.0f}"
        if worst_alert.reason:
            banner += f"  [{worst_alert.reason}]"
        cv2.rectangle(frame, (0, 0), (w, BANNER_H), (26, 29, 41), -1)
        cv2.putText(frame, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if self.occlusion_fallback_flag:
            cv2.putText(frame, "DENSE CROWD: box counts may undercount (CSRNet not implemented)",
                        (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def run(self, max_frames: int = None, output_path: str = None, log_every: int = 10,
            start_frame: int = 0):
        source = int(self.video_source) if str(self.video_source).isdigit() else self.video_source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.video_source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not math.isfinite(fps) or fps < 1.0 or fps > 240.0:
            print(f"WARNING: video reports FPS={fps!r}; assuming 30 fps for the frame interval.")
            fps = 30.0
        dt = 1.0 / fps
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        print(f"Opened '{self.video_source}': {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {fps:.1f} fps (video)"
              + (f", {total_frames} frames" if total_frames > 0 else ", live/unknown length"))
        print(f"Tracker config ({self.tracker.tracker_cfg_source}): {self.tracker.tracker_cfg}  "
              f"| detector conf={self.tracker.conf} imgsz={self.tracker.imgsz}")

        if start_frame > 0:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                print(f"WARNING: could not seek to frame {start_frame}; starting at frame 0.")
                start_frame = 0
            else:
                print(f"Starting at video frame {start_frame}.")

        writer = None
        state_counts = Counter()
        peak = {"cri": -1.0, "frame": None, "zone": None, "people": 0}
        fallback_frames = 0
        counterflow_frames = 0
        self.stage_time = {"track": 0.0, "flow": 0.0}
        proc_time = 0.0
        frame_idx = 0
        t_start = time.perf_counter()

        try:
            while max_frames is None or frame_idx < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if total_frames > 0 and start_frame + frame_idx < total_frames and max_frames is None:
                        print(f"WARNING: stream ended at frame {start_frame + frame_idx} of {total_frames} reported.")
                    break

                video_frame = start_frame + frame_idx  # index in the source video
                t0 = time.perf_counter()
                tracked, results = self.process_frame(frame, dt)
                proc_time += time.perf_counter() - t0

                zone, cri = max(results, key=lambda r: r[1].score)  # ties -> first zone
                alert = self.alert_engine.build(cri, zone_id=zone.zone_id)
                state_counts[alert.level] += 1
                if self.counterflow_zones:
                    counterflow_frames += 1
                if self.occlusion_fallback_flag:
                    fallback_frames += 1
                    if fallback_frames == 1:
                        print(f"WARNING [frame {video_frame}]: >= 40 people; grid box-counting may "
                              "undercount. CSRNet fallback is NOT implemented.")
                if cri.score > peak["cri"]:
                    peak = {"cri": cri.score, "frame": video_frame, "zone": zone.zone_id,
                            "people": len(tracked)}

                if frame_idx % max(log_every, 1) == 0:
                    print(f"[frame {video_frame}] people={len(tracked)} worst_zone={zone.zone_id} "
                          f"-> {alert.level} ({cri.score * 100:.0f}%)")
                    if alert.reason:
                        print(f"    ALERT [{alert.level}] {alert.reason}")
                    if alert.action:
                        print(f"    ADVISORY: {alert.action}")
                    if self.counterflow_zones:
                        print(f"    counter-flow indicator in zones: {sorted(self.counterflow_zones)}")

                if output_path:
                    if writer is None:
                        try:
                            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                            h, w = frame.shape[:2]
                            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                                     fps, (w, h))
                            if not writer.isOpened():
                                raise RuntimeError("cv2.VideoWriter failed to open")
                        except Exception as exc:
                            print(f"WARNING: cannot write output video ({exc}); continuing "
                                  "with console output only.")
                            writer, output_path = None, None
                    if writer is not None:
                        self.annotate(frame, tracked, results, alert, video_frame)
                        writer.write(frame)

                frame_idx += 1
        except KeyboardInterrupt:
            print("Interrupted by user; summarising frames processed so far.")
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        elapsed = time.perf_counter() - t_start
        summary = {
            "frames": frame_idx, "elapsed_s": elapsed,
            "avg_ms_per_frame": (proc_time / frame_idx * 1000.0) if frame_idx else 0.0,
            "processing_fps": (frame_idx / elapsed) if elapsed > 0 else 0.0,
            "video_fps": fps, "state_counts": dict(state_counts), "peak": peak,
            "fallback_frames": fallback_frames, "output": output_path,
            "counterflow_frames": counterflow_frames,
            "track_ms": (self.stage_time["track"] / frame_idx * 1000.0) if frame_idx else 0.0,
            "flow_ms": (self.stage_time["flow"] / frame_idx * 1000.0) if frame_idx else 0.0,
        }
        self._print_summary(summary)
        return summary

    @staticmethod
    def _print_summary(s):
        print("-" * 60)
        print(f"Processed frames        : {s['frames']}")
        print(f"Elapsed (wall, incl I/O): {s['elapsed_s']:.1f} s")
        print(f"Avg pipeline time       : {s['avg_ms_per_frame']:.0f} ms/frame (excl. video read/write)")
        print(f"  of which YOLO+ByteTrack : {s['track_ms']:.0f} ms/frame")
        print(f"  of which Farneback flow : {s['flow_ms']:.0f} ms/frame")
        print(f"Processing throughput   : {s['processing_fps']:.2f} frames/s "
              f"(input video is {s['video_fps']:.1f} fps -- these are different numbers)")
        if s["frames"]:
            print("Worst-zone level per frame: "
                  + ", ".join(f"{k}={v}" for k, v in sorted(s["state_counts"].items())))
            p = s["peak"]
            print(f"Peak CRI: {p['cri'] * 100:.0f}% at frame {p['frame']}, zone {p['zone']}, "
                  f"people={p['people']}")
        if s["frames"]:
            print(f"Frames with counter-flow indicator (heuristic, not in CRI): {s['counterflow_frames']}")
        if s["fallback_frames"]:
            print(f"Frames with dense-crowd warning: {s['fallback_frames']} (counts may undercount)")
        if s["output"]:
            print(f"Annotated video written to: {s['output']}")
        print("Note: timings are machine-specific; speeds are image-space (px/s), CRI weights are "
              "uncalibrated prototype values.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="Video file path, or '0' for a webcam.")
    p.add_argument("--weights", default=None, help="YOLOv8 checkpoint (default: <project>/models/yolov8n.pt).")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size (smaller = faster). Default 640.")
    p.add_argument("--flow-width", type=int, default=480,
                   help="Compute optical flow at this width (0 = full resolution). Default 480.")
    p.add_argument("--device", default=None, help="'cpu', 'cuda', 'cuda:0' (default: auto).")
    p.add_argument("--tracker-cfg", default=None,
                   help="ByteTrack yaml: a path, or a stock ultralytics name such as 'bytetrack.yaml'. "
                        "Default: configs/crowdsense_bytetrack.yaml.")
    p.add_argument("--zone-capacity", type=int, default=8,
                   help="People per zone treated as 'full' (density_norm = 1). Default 8.")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--start-frame", type=int, default=0,
                   help="Seek to this video frame before processing (e.g. 500 for PPS-D).")
    p.add_argument("--log-every", type=int, default=10, help="Print a status line every N frames.")
    p.add_argument("--output", default="outputs/pipeline_annotated.mp4")
    p.add_argument("--no-video", action="store_true", help="Do not write an annotated video.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        pipe = CrowdSensePipeline(video_source=args.input, zone_capacity=args.zone_capacity,
                                  weights=args.weights, conf=args.conf, device=args.device,
                                  imgsz=args.imgsz, flow_max_width=args.flow_width or None,
                                  tracker_cfg=args.tracker_cfg)
        pipe.run(max_frames=args.max_frames,
                 output_path=None if args.no_video else args.output,
                 log_every=args.log_every, start_frame=args.start_frame)
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())