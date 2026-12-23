"""
CrowdSense AI - real-time dashboard server.

    video file / webcam / IP camera
      -> live pipeline (YOLOv8 + ByteTrack, grid density, optical flow, CRI)
      -> smoothed per-zone risk + rule-based alerts (logged to SQLite)
      -> browser dashboard at http://127.0.0.1:8000

Usage (from the project root, with the project venv active):
    python src/dashboard.py                                   # loops videos/mall_counting.mp4
    python src/dashboard.py --source videos/PPS-D.mp4
    python src/dashboard.py --source 0                        # webcam
    python src/dashboard.py --source rtsp://user:pass@ip/stream
    python src/dashboard.py --imgsz 480                       # faster on a slow CPU
    python src/dashboard.py --host 0.0.0.0                    # open to other devices on your network

The source can also be switched from the dashboard itself.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn  # noqa: E402

from web.app import PROJECT_ROOT, create_app  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="videos/mall_counting.mp4",
                   help="Video file, webcam index ('0') or stream URL. Default: videos/mall_counting.mp4")
    p.add_argument("--host", default="127.0.0.1", help="Default 127.0.0.1 (this computer only).")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--weights", default=None, help="YOLOv8 checkpoint (default: models/yolov8n.pt).")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size; 480 or 416 is faster on CPU.")
    p.add_argument("--device", default=None, help="'cpu', 'cuda', 'cuda:0' (default: auto).")
    p.add_argument("--zone-capacity", type=int, default=8)
    p.add_argument("--process-width", type=int, default=960,
                   help="Frames wider than this are downscaled before analysis. Default 960.")
    p.add_argument("--flow-width", type=int, default=320, help="Optical-flow resolution. Default 320.")
    p.add_argument("--db", default=str(PROJECT_ROOT / "outputs" / "crowdsense.db"),
                   help="SQLite file for alerts and metrics.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        app = create_app(args.source, args.db, weights=args.weights, conf=args.conf,
                         imgsz=args.imgsz, device=args.device, zone_capacity=args.zone_capacity,
                         process_width=args.process_width, flow_width=args.flow_width)
    except Exception as exc:  # bad source path, missing weights, missing ultralytics...
        detail = getattr(exc, "detail", None) or exc
        print(f"ERROR: {detail}", file=sys.stderr)
        return 1
    print(f"CrowdSense AI dashboard: http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                timeout_graceful_shutdown=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
