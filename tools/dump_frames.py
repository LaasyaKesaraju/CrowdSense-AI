"""
Dump per-frame analysis results to CSV (regression reference).

Runs the same per-frame steps as the live dashboard
(web.live.LiveProcessor._process):

    resize to process_width -> CrowdSensePipeline.process_frame()
      -> RiskSmoother.update() -> AlertEngine.build() -> pipeline.annotate()

with the dashboard's default settings, but DETERMINISTICALLY:

  * Every frame is analysed, in order, with dt = 1 / video FPS. The live
    dashboard instead analyses whichever frame is newest when it is free, so
    it skips a varying number of frames and its dt varies with CPU load.
    Its results can't be reproduced exactly; this script's can.
  * No SQLite writes, no JPEG encoding, no threads.

Differences from the CLI (src/pipeline.py), which uses full-resolution frames,
optical flow at 480 px, no smoothing, and per-frame (unsmoothed) alert levels:
  * frames wider than process_width (960) are downscaled before analysis
  * optical flow is computed at flow_width (320) px
  * CRI is smoothed + hysteresis-stabilised (risk.smoothing.RiskSmoother)

Usage (from the project root):
    python tools/dump_frames.py --input videos/mall_counting.mp4 --max-frames 150 \
        --output outputs/baseline_frames.csv --save-frame 59 --save-frame-path outputs/x.png
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import CrowdSensePipeline  # noqa: E402
from risk.alerts import AlertEngine  # noqa: E402
from risk.smoothing import RiskSmoother  # noqa: E402


def zone_str(zone_id):
    return f"{zone_id[0]}-{zone_id[1]}"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True, help="CSV path to write.")
    p.add_argument("--max-frames", type=int, default=150)
    # Defaults = dashboard defaults (src/dashboard.py / web.live.LiveProcessor).
    p.add_argument("--weights", default=None)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--zone-capacity", type=int, default=8)
    p.add_argument("--process-width", type=int, default=960)
    p.add_argument("--flow-width", type=int, default=320)
    p.add_argument("--tracker-cfg", default=None,
                   help="ByteTrack yaml path or stock name; default configs/crowdsense_bytetrack.yaml "
                        "(as the dashboard).")
    p.add_argument("--save-frame", type=int, default=None, help="Frame index to save as an annotated PNG.")
    p.add_argument("--save-frame-path", default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"ERROR: could not open {args.input}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 1.0 <= fps <= 240.0 else 30.0  # same rule as web.live.FrameSource
    dt = 1.0 / fps

    pipe = CrowdSensePipeline(video_source=args.input, zone_capacity=args.zone_capacity,
                              weights=args.weights, conf=args.conf, device=args.device,
                              imgsz=args.imgsz, flow_max_width=args.flow_width or None,
                              tracker_cfg=args.tracker_cfg)
    smoother = RiskSmoother()
    alert_engine = AlertEngine()

    print(f"tracker_cfg ({pipe.tracker.tracker_cfg_source}) = {pipe.tracker.tracker_cfg}")
    print(f"input={args.input} fps={fps} dt={dt:.6f} max_frames={args.max_frames} "
          f"conf={args.conf} imgsz={args.imgsz} device={args.device} zone_capacity={args.zone_capacity} "
          f"process_width={args.process_width} flow_width={args.flow_width} "
          f"smoother(tau_s={smoother.tau_s}, up_s={smoother.up_s}, down_s={smoother.down_s})")

    rows = []
    for idx in range(args.max_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"Video ended after {idx} frames.")
            break
        h, w = frame.shape[:2]
        if args.process_width and w > args.process_width:
            scale = args.process_width / w
            frame = cv2.resize(frame, (args.process_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        track0, flow0 = pipe.stage_time["track"], pipe.stage_time["flow"]
        tracked, results = pipe.process_frame(frame, dt)
        smoothed, zone, worst = smoother.update(results, dt)
        alert = alert_engine.build(worst, zone_id=zone.zone_id)
        process_ms = (time.perf_counter() - t0) * 1000.0

        pipe.annotate(frame, tracked, smoothed, alert, idx + 1)  # as the dashboard does
        if args.save_frame is not None and idx == args.save_frame and args.save_frame_path:
            Path(args.save_frame_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.save_frame_path, frame)
            print(f"Saved annotated frame {idx} to {args.save_frame_path}")

        raw_zone, raw = max(results, key=lambda r: r[1].score)  # same tie rule as the smoother
        row = {
            "frame_index": idx,
            "video_time_s": repr(idx / fps),
            "dt_s": repr(dt),
            "frame_w": frame.shape[1], "frame_h": frame.shape[0],
            "people": len(tracked),
            "raw_worst_zone": zone_str(raw_zone.zone_id),
            "raw_worst_cri": repr(raw.score),
            "raw_worst_state": raw.state.value,
            "raw_density": repr(raw.density_contrib), "raw_flow": repr(raw.flow_conflict_contrib),
            "raw_speed": repr(raw.speed_contrib), "raw_gradient": repr(raw.gradient_contrib),
            "smoothed_worst_zone": zone_str(zone.zone_id),
            "smoothed_worst_cri": repr(worst.score),
            "smoothed_worst_band": pipe.cri_engine.classify(worst.score).value,
            "sm_density": repr(worst.density_contrib), "sm_flow": repr(worst.flow_conflict_contrib),
            "sm_speed": repr(worst.speed_contrib), "sm_gradient": repr(worst.gradient_contrib),
            "alert_level": alert.level,
            "alert_reason": alert.reason,
            "counterflow_zones": len(pipe.counterflow_zones),
            "dense_warning": int(pipe.occlusion_fallback_flag),
        }
        for z, c in results:
            row[f"raw_cri_z{z.zone_id[0]}{z.zone_id[1]}"] = repr(c.score)
        # Tracking diagnostics (empty = not measurable).
        row["detections"] = "" if pipe.detection_count is None else pipe.detection_count
        row["untracked"] = "" if pipe.untracked_count is None else pipe.untracked_count
        row["track_ids"] = " ".join(str(t.track_id) for t in sorted(tracked, key=lambda t: t.track_id))
        row["process_ms"] = f"{process_ms:.1f}"
        row["track_ms"] = f"{(pipe.stage_time['track'] - track0) * 1000.0:.1f}"
        row["flow_ms"] = f"{(pipe.stage_time['flow'] - flow0) * 1000.0:.1f}"
        rows.append(row)
    cap.release()

    if not rows:
        print("ERROR: no frames processed", file=sys.stderr)
        return 1
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    print(f"Wrote {n} rows to {args.output}")
    print(f"mean process_ms={sum(float(r['process_ms']) for r in rows) / n:.1f} "
          f"track_ms={sum(float(r['track_ms']) for r in rows) / n:.1f} "
          f"flow_ms={sum(float(r['flow_ms']) for r in rows) / n:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
