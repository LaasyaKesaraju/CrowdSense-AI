"""
CrowdSense AI -- benchmark evaluation on public labelled datasets.

Runs the SAME per-frame analysis as `pipeline.py` / the FastAPI dashboard
(YOLOv8n + ByteTrack + 3x3 grid density + Farneback flow + 4-term CRI),
with the dashboard's defaults (conf 0.35, imgsz 640, flow width 320, capacity 8).
Scores are the RAW per-frame CRI (no EMA smoothing / hysteresis), over labelled data and
compares its output with the dataset's ground truth. Nothing is trained or
tuned on these datasets: the CRI is evaluated zero-shot.

Three experiments (run from the project root):

1) COUNTING -- Mall dataset (2000 frames, per-frame people counts)
     python src/evaluate.py mall --root data/mall_dataset
   Metrics: MAE, RMSE, MAPE, Pearson r between tracked-person count and
   ground-truth count. Expects <root>/frames/seq_000001.jpg ... and
   <root>/mall_gt.mat (needs scipy, which ultralytics already installs).

2) ABNORMAL MOTION -- UCSD Anomaly Ped2 (or Ped1) test set
     python src/evaluate.py ucsd --root data/UCSD_Anomaly_Dataset.v1p2/UCSDped2/Test
   Metrics: frame-level ROC-AUC and EER of the worst-zone CRI and of each
   CRI term (density / flow conflict / speed / gradient), per clip and pooled.
   Expects Test001/ ... folders of .tif frames and the UCSDped2.m (or
   UCSDped1.m) ground-truth file in <root>.

3) LABELLED EVENTS (panic / escape etc.) -- any video + abnormal intervals,
   e.g. a UMN clip:
     python src/evaluate.py events --video data/umn/scene1_clip1.mp4 --abnormal 485-620
     python src/evaluate.py events --video data/umn/scene1_clip1.mp4 --labels data/umn/clip1.csv
   (--labels CSV has rows "start,end" of abnormal frames, 0-based, inclusive.)
   Metrics: ROC-AUC / EER of the CRI, detection delay (seconds from event
   onset to the first frame at or above --threshold, default 0.30 = Moderate)
   and the false-alarm rate on normal frames at that threshold.

   Helper to find event frames by eye (writes a numbered contact sheet):
     python src/evaluate.py thumbs --video data/umn/scene1_clip1.mp4 --every 15

Every run writes to outputs/eval/<name>/: per_frame.csv, summary.json and
PNG plots. Report only numbers produced by this script.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TERMS = ("density", "flow", "speed", "gradient")


# ============================================================ metrics (pure)
def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Rank-based ROC-AUC (Mann-Whitney U), ties counted as 0.5.
    Returns nan if only one class is present."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):                       # average ranks over ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def roc_curve(scores, labels):
    """(fpr, tpr, thresholds), thresholds descending; first point is (0, 0)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    thr = np.unique(s)[::-1]
    n_pos, n_neg = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    fpr, tpr = [0.0], [0.0]
    for t in thr:
        pred = s >= t
        tpr.append(float((pred & (y == 1)).sum() / n_pos))
        fpr.append(float((pred & (y == 0)).sum() / n_neg))
    return np.array(fpr), np.array(tpr), np.concatenate([[np.inf], thr])


def eer(scores, labels) -> float:
    """Equal error rate: point where false-positive rate = miss rate."""
    y = np.asarray(labels, dtype=int)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    fpr, tpr, _ = roc_curve(scores, labels)
    fnr = 1.0 - tpr
    k = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[k] + fnr[k]) / 2.0)


def count_metrics(pred, gt) -> Dict[str, float]:
    p = np.asarray(pred, dtype=float)
    g = np.asarray(gt, dtype=float)
    err = p - g
    nz = g > 0
    r = float(np.corrcoef(p, g)[0, 1]) if len(p) > 1 and p.std() > 0 and g.std() > 0 else float("nan")
    return {
        "frames": int(len(p)),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(math.sqrt((err ** 2).mean())),
        "MAPE_percent": float((np.abs(err[nz]) / g[nz]).mean() * 100.0) if nz.any() else float("nan"),
        "mean_bias": float(err.mean()),          # negative = undercount
        "pearson_r": r,
        "mean_gt": float(g.mean()),
        "mean_pred": float(p.mean()),
    }


def detection_delays(scores, labels, fps: float, threshold: float) -> List[Dict]:
    """For each contiguous abnormal interval: seconds from onset to the first
    frame (inside the interval) whose score >= threshold; None if never."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    out, i = [], 0
    while i < len(y):
        if y[i] == 1:
            j = i
            while j + 1 < len(y) and y[j + 1] == 1:
                j += 1
            hit = np.nonzero(s[i:j + 1] >= threshold)[0]
            out.append({"onset_frame": i, "end_frame": j,
                        "detected": bool(len(hit)),
                        "delay_s": (float(hit[0]) / fps) if len(hit) else None})
            i = j + 1
        else:
            i += 1
    return out


# ============================================================ label parsing
def parse_intervals(text: str) -> List[Tuple[int, int]]:
    """'485-620, 900-1000' -> [(485, 620), (900, 1000)] (inclusive)."""
    out = []
    for part in re.split(r"[,\s;]+", text.strip()):
        if not part:
            continue
        a, _, b = part.partition("-")
        out.append((int(a), int(b or a)))
    return out


def read_interval_csv(path) -> List[Tuple[int, int]]:
    out = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            row = [c.strip() for c in row if c.strip()]
            if len(row) >= 2 and row[0].lstrip("-").isdigit():
                out.append((int(row[0]), int(row[1])))
    return out


def intervals_to_labels(intervals, n_frames: int) -> np.ndarray:
    y = np.zeros(n_frames, dtype=int)
    for a, b in intervals:
        y[max(a, 0):min(b, n_frames - 1) + 1] = 1
    return y


def parse_ucsd_gt(m_text: str) -> List[List[Tuple[int, int]]]:
    """Parse UCSDped1.m / UCSDped2.m. Each 'TestVideoFile{end+1}.gt_frame = [..]'
    line gives the abnormal frames of the next test clip, 1-based, as one or
    more 'a:b' ranges. Returned 0-based inclusive."""
    clips = []
    for body in re.findall(r"gt_frame\s*=\s*\[([^\]]*)\]", m_text):
        ranges = []
        for a, b in re.findall(r"(\d+)\s*:\s*(\d+)", body):
            ranges.append((int(a) - 1, int(b) - 1))
        clips.append(ranges)
    return clips


def load_mall_gt(path) -> np.ndarray:
    path = str(path)
    if path.lower().endswith(".csv"):
        return np.loadtxt(path, delimiter=",", dtype=float).reshape(-1)
    from scipy.io import loadmat  # installed with ultralytics
    m = loadmat(path)
    if "count" not in m:
        raise KeyError(f"'count' not found in {path}; keys: {[k for k in m if not k.startswith('__')]}")
    return np.asarray(m["count"], dtype=float).reshape(-1)


# ============================================================ frame sources
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def list_images(folder) -> List[str]:
    files = [p for p in glob.glob(os.path.join(str(folder), "*")) if p.lower().endswith(IMG_EXT)]
    return sorted(files, key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))])


def iter_images(files: Iterable[str]):
    for p in files:
        img = cv2.imread(p, cv2.IMREAD_COLOR)   # UCSD .tif are greyscale -> 3 channels
        if img is None:
            raise RuntimeError(f"Could not read image {p}")
        yield img


def iter_video(path, max_frames=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {path}")
    n = 0
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
            n += 1
    finally:
        cap.release()


def video_fps(path, default=30.0) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    return float(fps) if fps and math.isfinite(fps) and 1 <= fps <= 240 else default


# ============================================================ running the pipeline
def make_pipeline(args):
    """Fresh pipeline per clip, so ByteTrack IDs and flow state never leak
    across clips. Imported lazily so the metric code is testable without torch."""
    from pipeline import CrowdSensePipeline
    return CrowdSensePipeline(video_source="eval", zone_capacity=args.zone_capacity,
                              weights=args.weights, conf=args.conf, imgsz=args.imgsz,
                              flow_max_width=args.flow_width)


def run_frames(pipe, frames, fps: float, progress_label: str = "") -> List[Dict]:
    """Process frames in order and return one record per frame with the
    tracked-person count, worst-zone CRI and, per term, the maximum
    contribution over all 9 zones (so each term is scored on its own)."""
    dt = 1.0 / fps
    rows, t0 = [], time.perf_counter()
    for i, frame in enumerate(frames):
        t = time.perf_counter()
        tracked, results = pipe.process_frame(frame, dt)
        ms = (time.perf_counter() - t) * 1000.0
        zone, worst = max(results, key=lambda r: r[1].score)
        rows.append({
            "frame": i,
            "people": len(tracked),
            # raw YOLO person detections this frame (None if the pipeline does not expose it)
            "detections": getattr(pipe, "detection_count", None),
            "cri": worst.score,
            "level": worst.state.name,
            "worst_zone": f"{zone.zone_id[0]}-{zone.zone_id[1]}",
            "density": max(c.density_contrib for _, c in results),
            "flow": max(c.flow_conflict_contrib for _, c in results),
            "speed": max(c.speed_contrib for _, c in results),
            "gradient": max(c.gradient_contrib for _, c in results),
            "ms": ms,
        })
        if (i + 1) % 100 == 0:
            el = time.perf_counter() - t0
            print(f"  {progress_label} {i + 1} frames  ({(i + 1) / el:.1f} frames/s)", flush=True)
    return rows


# ============================================================ outputs
def out_dir(name: str) -> Path:
    d = PROJECT_ROOT / "outputs" / "eval" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_csv(path, rows: List[Dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def write_json(path, obj):
    def clean(o):
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating,)):
            return clean(float(o))
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    with open(path, "w") as f:
        json.dump(clean(obj), f, indent=2)


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("  (matplotlib not installed -- skipping plots)")
        return None


def plot_counts(path, pred, gt, title):
    plt = _plt()
    if plt is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(gt))
    ax[0].plot(x, gt, color="#444444", lw=1.2, label="ground truth")
    ax[0].plot(x, pred, color="#2a78d6", lw=1.2, label="CrowdSense (tracked people)")
    ax[0].set_xlabel("frame"); ax[0].set_ylabel("people"); ax[0].set_title(title)
    ax[0].legend(frameon=False); ax[0].grid(alpha=0.3)
    lim = max(max(gt), max(pred)) * 1.05 + 1
    ax[1].scatter(gt, pred, s=6, alpha=0.4, color="#2a78d6")
    ax[1].plot([0, lim], [0, lim], color="#999999", lw=1, ls="--")
    ax[1].set_xlim(0, lim); ax[1].set_ylim(0, lim)
    ax[1].set_xlabel("ground-truth count"); ax[1].set_ylabel("predicted count")
    ax[1].set_title("predicted vs. ground truth"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_timeline(path, cri, labels, title, threshold=None, fps=None):
    plt = _plt()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(12, 3.6))
    x = np.arange(len(cri)) / fps if fps else np.arange(len(cri))
    y = np.asarray(labels)
    i = 0
    first = True
    while i < len(y):                         # shade ground-truth abnormal spans
        if y[i]:
            j = i
            while j + 1 < len(y) and y[j + 1]:
                j += 1
            ax.axvspan(x[i], x[j], color="#d03b3b", alpha=0.15, lw=0,
                       label="ground-truth abnormal" if first else None)
            first = False
            i = j + 1
        else:
            i += 1
    ax.plot(x, np.asarray(cri) * 100, color="#2a78d6", lw=1.3, label="worst-zone CRI")
    if threshold is not None:
        ax.axhline(threshold * 100, color="#52514e", lw=1, ls=":", label=f"threshold {threshold * 100:.0f}")
    ax.set_ylim(0, 100); ax.set_ylabel("CRI"); ax.set_xlabel("time (s)" if fps else "frame")
    ax.set_title(title); ax.grid(alpha=0.3); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_roc(path, scores_by_name: Dict[str, np.ndarray], labels, title):
    plt = _plt()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for name, s in scores_by_name.items():
        fpr, tpr, _ = roc_curve(s, labels)
        ax.plot(fpr, tpr, lw=1.5, label=f"{name} (AUC {roc_auc(s, labels):.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
    ax.set_title(title); ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def score_table(rows, labels) -> Dict[str, Dict[str, float]]:
    out = {}
    for name in ("cri",) + TERMS:
        s = np.array([r[name] for r in rows])
        out[name] = {"AUC": roc_auc(s, labels), "EER": eer(s, labels)}
    return out


def print_score_table(table):
    print(f"  {'signal':<10}{'ROC-AUC':>9}{'EER':>9}")
    for k, v in table.items():
        print(f"  {k:<10}{v['AUC']:>9.3f}{v['EER']:>9.3f}")


def timing(rows) -> Dict[str, float]:
    ms = np.array([r["ms"] for r in rows]) if rows else np.array([0.0])
    return {"avg_ms_per_frame": float(ms.mean()), "processing_fps": float(1000.0 / ms.mean()) if ms.mean() else 0.0}


def settings(args) -> Dict:
    return {"conf": args.conf, "zone_capacity": args.zone_capacity, "imgsz": args.imgsz,
            "flow_width": args.flow_width, "weights": args.weights or "models/yolov8n.pt",
            "tracker_cfg": "configs/crowdsense_bytetrack.yaml (project default)",
            "note": "zero-shot: no training or tuning on this dataset"}


# ============================================================ experiments
def cmd_mall(args):
    root = Path(args.root)
    frames_dir = root / "frames" if (root / "frames").is_dir() else root
    files = list_images(frames_dir)
    gt_path = args.gt or next((str(p) for p in (root / "mall_gt.mat", root / "mall_gt.csv") if p.exists()), None)
    if not files:
        raise FileNotFoundError(f"No images in {frames_dir}")
    if gt_path is None:
        raise FileNotFoundError(f"mall_gt.mat not found in {root}; pass --gt")
    gt = load_mall_gt(gt_path)
    n = min(len(files), len(gt))
    if args.start or args.max_frames:
        end = n if not args.max_frames else min(n, args.start + args.max_frames)
        files, gt = files[args.start:end], gt[args.start:end]
    else:
        files, gt = files[:n], gt[:n]
    print(f"Mall: {len(files)} frames, GT mean {gt.mean():.1f} people/frame, fps assumed {args.fps}")

    pipe = make_pipeline(args)
    rows = run_frames(pipe, iter_images(files), args.fps, "mall")
    for r, g in zip(rows, gt):
        r["gt_count"] = float(g)
    pred = [r["people"] for r in rows]
    m = count_metrics(pred, gt[:len(rows)])
    m_det = None
    if rows and all(r.get("detections") is not None for r in rows):
        m_det = count_metrics([r["detections"] for r in rows], gt[:len(rows)])

    d = out_dir(args.name or "mall")
    write_csv(d / "per_frame.csv", rows)
    summary = {"experiment": "Mall counting", "counting": m,
               "counting_raw_detections": m_det, "timing": timing(rows),
               "settings": settings(args), "frames_from": args.start}
    write_json(d / "summary.json", summary)
    plot_counts(d / "counts.png", pred, gt[:len(rows)], "Mall dataset: people count per frame")

    print("-" * 60)
    print("  tracked people (what the CRI uses):")
    for k, v in m.items():
        print(f"  {k:<14}{v:.3f}" if isinstance(v, float) else f"  {k:<14}{v}")
    if m_det:
        print("  raw YOLO detections (before tracking):")
        for k, v in m_det.items():
            print(f"  {k:<14}{v:.3f}" if isinstance(v, float) else f"  {k:<14}{v}")
    print(f"  timing        {timing(rows)['avg_ms_per_frame']:.0f} ms/frame")
    print(f"Written to {d}")


def cmd_ucsd(args):
    root = Path(args.root)
    m_files = sorted(root.glob("UCSDped*.m"))
    if not m_files:
        raise FileNotFoundError(f"No UCSDped1.m / UCSDped2.m in {root}")
    gt_clips = parse_ucsd_gt(m_files[0].read_text(errors="ignore"))
    clip_dirs = sorted(p for p in root.iterdir()
                       if p.is_dir() and re.fullmatch(r"Test\d+", p.name))
    # Pair each TestNNN folder with GT entry NNN (1-based) by number, not by
    # position, so a missing clip folder cannot shift the labels of later clips.
    pairs = []
    for c in clip_dirs:
        n = int(c.name[4:])
        if 1 <= n <= len(gt_clips):
            pairs.append((c, gt_clips[n - 1]))
        else:
            print(f"WARNING: no GT entry for {c.name}; skipped.")
    missing = sorted(set(range(1, len(gt_clips) + 1)) - {int(c.name[4:]) for c, _ in pairs})
    if missing:
        print(f"NOTE: GT lists {len(gt_clips)} clips; clip folders missing for {missing}.")
    if args.clips:
        keep = {int(c) for c in args.clips.split(",")}
        pairs = [(c, g) for c, g in pairs if int(c.name[4:]) in keep]
    print(f"UCSD ({m_files[0].stem}): {len(pairs)} test clips, fps {args.fps}")

    d = out_dir(args.name or m_files[0].stem.lower())
    all_rows, all_y, per_clip = [], [], []
    for clip_dir, ranges in pairs:
        files = list_images(clip_dir)
        # label each frame by its own number (001.tif = frame 0), so a
        # subsampled or incomplete folder is still labelled correctly
        idx = [int(Path(f).stem) - 1 for f in files]
        if args.stride > 1:
            keep = [k for k, i in enumerate(idx) if i % args.stride == 0]
            files, idx = [files[k] for k in keep], [idx[k] for k in keep]
        y = np.array([int(any(a <= i <= b for a, b in ranges)) for i in idx])
        pipe = make_pipeline(args)
        rows = run_frames(pipe, iter_images(files), args.fps, clip_dir.name)
        for r, lab in zip(rows, y):
            r["clip"] = clip_dir.name
            r["gt_abnormal"] = int(lab)
        tab = score_table(rows, y)
        per_clip.append({"clip": clip_dir.name, "frames": len(rows),
                         "abnormal_frames": int(y.sum()), "AUC_cri": tab["cri"]["AUC"]})
        print(f"  {clip_dir.name}: {len(rows)} frames, {int(y.sum())} abnormal, CRI AUC {tab['cri']['AUC']:.3f}")
        all_rows += rows
        all_y += list(y)

    y = np.array(all_y)
    pooled = score_table(all_rows, y)
    clip_aucs = [c["AUC_cri"] for c in per_clip if math.isfinite(c["AUC_cri"])]
    write_csv(d / "per_frame.csv", all_rows)
    summary = {"experiment": f"{m_files[0].stem} frame-level anomaly", "pooled": pooled,
               "mean_per_clip_AUC_cri": float(np.mean(clip_aucs)) if clip_aucs else None,
               "per_clip": per_clip, "frames": len(all_rows), "abnormal_frames": int(y.sum()),
               "timing": timing(all_rows), "settings": settings(args)}
    write_json(d / "summary.json", summary)
    plot_roc(d / "roc.png", {k: np.array([r[k] for r in all_rows]) for k in ("cri",) + TERMS}, y,
             f"{m_files[0].stem}: frame-level ROC (pooled)")
    # one timeline per clip would be a lot of files; plot the pooled sequence
    plot_timeline(d / "timeline.png", [r["cri"] for r in all_rows], y,
                  f"{m_files[0].stem}: worst-zone CRI over all test clips (concatenated)")
    print("-" * 60)
    print(f"Pooled over {len(all_rows)} frames ({int(y.sum())} abnormal):")
    print_score_table(pooled)
    if clip_aucs:
        print(f"  mean per-clip CRI AUC: {np.mean(clip_aucs):.3f}")
    print(f"Written to {d}")


def cmd_events(args):
    video = Path(args.video)
    fps = args.fps or video_fps(video)
    if args.labels:
        intervals = read_interval_csv(args.labels)
    elif args.abnormal:
        intervals = parse_intervals(args.abnormal)
    else:
        raise SystemExit("Give the abnormal frames with --abnormal 485-620 or --labels file.csv")
    print(f"Events: {video.name} @ {fps:.1f} fps, abnormal intervals {intervals}")

    pipe = make_pipeline(args)
    rows = run_frames(pipe, iter_video(video, args.max_frames), fps, video.stem)
    y = intervals_to_labels(intervals, len(rows))
    for r, lab in zip(rows, y):
        r["gt_abnormal"] = int(lab)
    tab = score_table(rows, y)
    cri = np.array([r["cri"] for r in rows])
    delays = detection_delays(cri, y, fps, args.threshold)
    normal = y == 0
    far = float((cri[normal] >= args.threshold).mean()) if normal.any() else float("nan")

    d = out_dir(args.name or video.stem)
    write_csv(d / "per_frame.csv", rows)
    summary = {"experiment": "labelled event detection", "video": str(video), "fps": fps,
               "intervals": intervals, "scores": tab, "threshold": args.threshold,
               "detection": delays, "false_alarm_rate_on_normal_frames": far,
               "mean_cri_normal": float(cri[normal].mean()) if normal.any() else None,
               "mean_cri_abnormal": float(cri[~normal].mean()) if (~normal).any() else None,
               "timing": timing(rows), "settings": settings(args)}
    write_json(d / "summary.json", summary)
    plot_timeline(d / "timeline.png", cri, y, f"{video.stem}: CRI vs. labelled event",
                  threshold=args.threshold, fps=fps)
    plot_roc(d / "roc.png", {k: np.array([r[k] for r in rows]) for k in ("cri",) + TERMS}, y,
             f"{video.stem}: frame-level ROC")
    print("-" * 60)
    print_score_table(tab)
    print(f"  mean CRI normal {summary['mean_cri_normal']}, abnormal {summary['mean_cri_abnormal']}")
    for ev in delays:
        status = f"detected after {ev['delay_s']:.2f} s" if ev["detected"] else "NOT detected"
        print(f"  event frames {ev['onset_frame']}-{ev['end_frame']}: {status} (threshold {args.threshold})")
    print(f"  false-alarm rate on normal frames: {far:.3f}")
    print(f"Written to {d}")


def cmd_thumbs(args):
    """Contact sheet of every Nth frame with its index, to read event onsets."""
    frames = []
    for i, f in enumerate(iter_video(args.video, args.max_frames)):
        if i % args.every == 0:
            t = cv2.resize(f, (240, int(240 * f.shape[0] / f.shape[1])))
            cv2.rectangle(t, (0, 0), (90, 20), (0, 0, 0), -1)
            cv2.putText(t, str(i), (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            frames.append(t)
    if not frames:
        raise SystemExit("No frames read")
    cols = 8
    h, w = frames[0].shape[:2]
    blank = np.zeros_like(frames[0])
    rows = [np.hstack((frames[r:r + cols] + [blank] * cols)[:cols]) for r in range(0, len(frames), cols)]
    d = out_dir("thumbs")
    p = d / f"{Path(args.video).stem}_every{args.every}.jpg"
    cv2.imwrite(str(p), np.vstack(rows))
    print(f"Contact sheet written to {p}")


# ============================================================ CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, fps_default):
        sp.add_argument("--weights", default=None, help="YOLOv8 weights (default models/yolov8n.pt)")
        sp.add_argument("--conf", type=float, default=0.35)
        sp.add_argument("--zone-capacity", type=int, default=8)
        sp.add_argument("--imgsz", type=int, default=640, help="YOLO input size (dashboard default 640)")
        sp.add_argument("--flow-width", type=int, default=320,
                        help="Max width for Farneback flow (dashboard default 320)")
        sp.add_argument("--fps", type=float, default=fps_default,
                        help="Dataset frame rate (sets dt for the speed term).")
        sp.add_argument("--name", default=None, help="Output folder name under outputs/eval/")

    m = sub.add_parser("mall", help="Counting accuracy on the Mall dataset")
    m.add_argument("--root", required=True)
    m.add_argument("--gt", default=None, help="mall_gt.mat (default <root>/mall_gt.mat)")
    m.add_argument("--start", type=int, default=0)
    m.add_argument("--max-frames", type=int, default=None)
    common(m, 2.0)   # Mall frames are sampled at < 2 Hz

    u = sub.add_parser("ucsd", help="Frame-level anomaly AUC on UCSD Ped1/Ped2 test set")
    u.add_argument("--root", required=True, help=".../UCSDped2/Test")
    u.add_argument("--clips", default=None, help="Only these clip numbers, e.g. 1,2,3")
    u.add_argument("--stride", type=int, default=1,
                   help="Use every Nth frame (set --fps to dataset fps / N)")
    common(u, 10.0)  # UCSD is 10 fps

    e = sub.add_parser("events", help="Any video + labelled abnormal intervals (e.g. UMN panic)")
    e.add_argument("--video", required=True)
    e.add_argument("--abnormal", default=None, help="e.g. '485-620' or '485-620,900-1000' (0-based frames)")
    e.add_argument("--labels", default=None, help="CSV of start,end rows")
    e.add_argument("--threshold", type=float, default=0.30, help="CRI alarm threshold (0.30 = Moderate)")
    e.add_argument("--max-frames", type=int, default=None)
    common(e, None)

    t = sub.add_parser("thumbs", help="Numbered contact sheet to read event frames by eye")
    t.add_argument("--video", required=True)
    t.add_argument("--every", type=int, default=15)
    t.add_argument("--max-frames", type=int, default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        {"mall": cmd_mall, "ucsd": cmd_ucsd, "events": cmd_events, "thumbs": cmd_thumbs}[args.cmd](args)
    except (FileNotFoundError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
