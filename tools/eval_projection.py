"""
Offline evaluation of the short-horizon projected density baseline
(src/prediction/forecast.py) on a video.

Runs CrowdSensePipeline.process_frame() with the dashboard's default settings
(same as tools/dump_frames.py: frames downscaled to 960 px, flow at 320 px,
conf 0.35, imgsz 640, zone capacity 8, project tracker config), feeds every
zone's person count at its VIDEO time into DensityProjector, and writes:

  <csv>      one row per (frame, zone): observed count, status, both
             projections, and (once known) the scoring outcome and errors
  <summary>  settings, clip length, counts of scored / unscored / pending /
             insufficient_history projections, MAE per method overall and per zone

Projections are of person count / projected density only - NOT of CRI or risk.

Usage (from the project root):
    python tools/eval_projection.py --input videos/mall_counting.mp4 \
        --csv outputs/step5_projection_mall.csv --summary outputs/step5_summary_mall.txt
    python tools/eval_projection.py --input videos/PPS-D.mp4 --start-frame 500 --max-frames 151 \
        --label "PPS-D frames 500-650 (synthetic footage)" \
        --csv outputs/step5_projection_ppsd.csv --summary outputs/step5_summary_ppsd.txt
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
from prediction.forecast import METHODS, STATUS_OK, DensityProjector, ProjectionConfig  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--label", default=None, help="Free-text label written at the top of the summary.")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None,
                   help="Number of video frames to cover (before stride). Default: to the end.")
    p.add_argument("--stride", type=int, default=1, help="Analyse every Nth frame. Default 1 (all).")
    # Dashboard defaults, as in tools/dump_frames.py.
    p.add_argument("--weights", default=None)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--zone-capacity", type=int, default=8)
    p.add_argument("--process-width", type=int, default=960)
    p.add_argument("--flow-width", type=int, default=320)
    p.add_argument("--tracker-cfg", default=None)
    # Projection settings (forecast.py defaults).
    p.add_argument("--horizon", type=float, default=2.0)
    p.add_argument("--window", type=float, default=4.0)
    p.add_argument("--min-points", type=int, default=5)
    p.add_argument("--max-gap", type=float, default=1.0)
    p.add_argument("--tolerance", type=float, default=0.5)
    return p.parse_args()


def fmt(v, nd=4):
    return "" if v is None else f"{v:.{nd}f}"


def main() -> int:
    args = parse_args()
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"ERROR: could not open {args.input}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 1.0 <= fps <= 240.0 else 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if args.start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
        actual = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if actual != args.start_frame:
            print(f"ERROR: seek to frame {args.start_frame} landed on {actual}", file=sys.stderr)
            return 1
    stride = max(1, args.stride)
    dt = stride / fps

    pipe = CrowdSensePipeline(video_source=args.input, zone_capacity=args.zone_capacity,
                              weights=args.weights, conf=args.conf, device=args.device,
                              imgsz=args.imgsz, flow_max_width=args.flow_width or None,
                              tracker_cfg=args.tracker_cfg)
    pcfg = ProjectionConfig(horizon_s=args.horizon, window_s=args.window, min_points=args.min_points,
                            max_gap_s=args.max_gap, score_tolerance_s=args.tolerance,
                            zone_capacity=args.zone_capacity)
    projector = DensityProjector(pcfg)

    settings = (f"conf={args.conf} imgsz={args.imgsz} device={args.device} zone_capacity={args.zone_capacity} "
                f"process_width={args.process_width} flow_width={args.flow_width} "
                f"tracker_cfg=({pipe.tracker.tracker_cfg_source}) {pipe.tracker.tracker_cfg}")
    print(settings)

    frame_of = {}       # created_t -> video frame index
    n_frames = 0
    video_idx = args.start_frame
    end_idx = args.start_frame + args.max_frames if args.max_frames else None
    t0 = time.perf_counter()
    while end_idx is None or video_idx < end_idx:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        if args.process_width and w > args.process_width:
            scale = args.process_width / w
            frame = cv2.resize(frame, (args.process_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        _, results = pipe.process_frame(frame, dt)
        t_video = video_idx / fps
        frame_of[t_video] = video_idx
        projector.observe_frame(t_video, {z.zone_id: z.count for z, _ in results})
        n_frames += 1
        if n_frames % 50 == 0:
            print(f"  analysed {n_frames} frames (video frame {video_idx}, t={t_video:.2f} s)")
        # Skip stride-1 frames.
        skipped = 0
        for _ in range(stride - 1):
            if not cap.grab():
                break
            skipped += 1
        video_idx += 1 + skipped
    cap.release()
    elapsed = time.perf_counter() - t0
    if n_frames == 0:
        print("ERROR: no frames analysed", file=sys.stderr)
        return 1

    # ------------------------------------------------------------- CSV
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame_index", "video_time_s", "zone", "observed_count", "status", "n_points",
                     "slope_per_s", "persistence_projection", "trend_projection",
                     "persistence_projected_density", "trend_projected_density", "target_time_s",
                     "outcome", "observed_at_target", "observed_at_time_s",
                     "abs_err_persistence", "abs_err_trend"])
        for p in projector.projections:
            ok = p.status == STATUS_OK
            wr.writerow([frame_of[p.created_t], f"{p.created_t:.4f}", f"{p.zone[0]}-{p.zone[1]}",
                         int(p.last_count), p.status, p.n_points, fmt(p.slope_per_s),
                         fmt(p.persistence), fmt(p.trend),
                         fmt(p.projected_density("persistence")), fmt(p.projected_density("trend")),
                         f"{p.target_t:.4f}" if ok else "", p.outcome or "",
                         "" if p.observed is None else int(p.observed), fmt(p.observed_t),
                         fmt(p.abs_err.get("persistence")), fmt(p.abs_err.get("trend"))])

    # ------------------------------------------------------------- summary
    st = projector.stats()
    first_t, last_t = min(frame_of), max(frame_of)
    lines = []
    if args.label:
        lines.append(args.label)
    lines += [
        "Short-horizon PROJECTED DENSITY baseline (person count per zone; NOT a CRI/risk prediction)",
        f"input: {args.input}",
        f"video: {total} frames reported @ {fps:g} fps = {total / fps:.2f} s full length",
        f"analysed: {n_frames} frames, video frames {args.start_frame}..{max(frame_of.values())}, "
        f"t = {first_t:.2f}..{last_t:.2f} s ({last_t - first_t:.2f} s), stride {stride}",
        f"pipeline: {settings}",
        f"projection: horizon H={pcfg.horizon_s} s, window W={pcfg.window_s} s, min_points={pcfg.min_points}, "
        f"max_gap_s={pcfg.max_gap_s}, score_tolerance_s={pcfg.score_tolerance_s}",
        f"wall time: {elapsed:.1f} s ({elapsed / n_frames * 1000:.0f} ms/analysed frame, machine-specific)",
        "",
        "Both methods are scored on exactly the same projections (paired).",
        "MAE unit: persons per zone at t + H.",
        "",
    ]
    hdr = f"{'zone':8s} {'proj':>5s} {'insuff':>6s} {'scored':>6s} {'unscor':>6s} {'pend':>5s} " \
          f"{'MAE persist':>11s} {'MAE trend':>10s} {'mean obs':>8s}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    mean_obs = {}
    for p in projector.projections:
        mean_obs.setdefault(p.zone, []).append(p.last_count)

    def row(name, s, mo):
        return (f"{name:8s} {s['projections']:5d} {s['insufficient_history']:6d} {s['scored']:6d} "
                f"{s['unscored']:6d} {s['pending']:5d} {fmt(s['mae_persistence'], 3):>11s} "
                f"{fmt(s['mae_trend'], 3):>10s} {mo:8.2f}")
    for z, s in st["per_zone"].items():
        lines.append(row(f"{z[0]}-{z[1]}", s, sum(mean_obs[z]) / len(mean_obs[z])))
    allobs = [c for v in mean_obs.values() for c in v]
    lines.append(row("overall", st["overall"], sum(allobs) / len(allobs)))

    scored = [p for p in projector.projections if p.outcome == "scored"]
    if scored:
        better = sum(p.abs_err["trend"] < p.abs_err["persistence"] for p in scored)
        worse = sum(p.abs_err["trend"] > p.abs_err["persistence"] for p in scored)
        lines += ["", f"paired per-projection: trend better {better}, persistence better {worse}, "
                      f"tie {len(scored) - better - worse} (of {len(scored)} scored)"]
        o = st["overall"]
        winner = ("trend" if o["mae_trend"] < o["mae_persistence"] else
                  "persistence" if o["mae_persistence"] < o["mae_trend"] else "neither (equal)")
        lines.append(f"lower overall MAE: {winner}")
    else:
        lines += ["", "No scored projections: no comparison possible."]

    text = "\n".join(lines) + "\n"
    Path(args.summary).write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {args.csv} ({len(projector.projections)} rows) and {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
