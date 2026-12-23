# CrowdSense AI — poster content

Y23-HTE-PROJECT-03 · Kesaraju Lasya · Kotha Sriya

All results below were measured in Phase 1; the source file is given for each number.
Items not yet implemented or verified are marked **(planned)**.

---

## Abstract

CrowdSense AI is a real-time decision-support system that analyses crowd conditions
from a single camera or video. It detects and tracks people (YOLOv8n + ByteTrack),
divides the scene into a 3×3 grid, and computes per-zone density, motion incoherence
(optical flow), speed and density change. These four terms are combined into an
interpretable Crowd Risk Index (CRI) that drives rule-based alerts with a
plain-language reason, shown live in a web dashboard. A short-horizon baseline also
projects each zone's person count 2 seconds ahead. The system indicates current
conditions for a human operator; it does not predict stampedes, and its risk weights
are not yet calibrated.

## Problem statement

Crowd operators watch many camera feeds and must notice dangerous build-ups early.
Raw person counts alone miss risk factors such as conflicting movement or sudden
density differences between neighbouring areas, while black-box scores are hard to
trust. A transparent, explainable indicator is needed that runs on ordinary hardware.

## Objectives

1. Detect and track people in video in real time on a CPU.
2. Measure per-zone density, flow conflict, speed and density gradient.
3. Combine them into an interpretable CRI with clear risk bands and reasons.
4. Present live video, risk map, alerts and history in a web dashboard.
5. Establish an honest baseline for short-horizon density projection.

## Methodology and architecture (pipeline stages, in order)

1. **Input** — video file (looped) or camera; a reader thread keeps only the newest frame.
2. **Detection + tracking** — YOLOv8n person detection, ByteTrack association
   (pinned configuration `configs/crowdsense_bytetrack.yaml`).
3. **Zone density** — person centres counted in a 3×3 grid.
4. **Motion** — Farneback dense optical flow (computed at reduced resolution);
   per-zone coherence of the flow vectors.
5. **Per-zone features** — density, flow conflict, speed (image space), density gradient.
6. **CRI** — weighted sum of the four normalised terms, per zone.
7. **Smoothing and alerts** — time-based averaging and hysteresis, then a rule-based
   alert naming the dominant terms, plus an advisory.
8. **Projection (experimental)** — per-zone person count 2 s ahead (persistence vs
   linear trend), scored online.
9. **Output** — FastAPI dashboard (live video, risk map, charts, alert log), SQLite log.

## Crowd Risk Index

```
CRI = 0.35·Density + 0.25·FlowConflict + 0.20·Speed + 0.20·DensityGradient   (each term in [0, 1])
```

| CRI | Level |
|---|---|
| ≤ 0.30 | Normal |
| 0.30 – 0.60 | Moderate |
| 0.60 – 0.80 | High risk |
| > 0.80 | Critical |

Weights are prototype values, not calibrated. Calibration is **(planned)**.

## Verified results

| Result | Value | Source |
|---|---|---|
| CPU processing time, 150 frames, CLI (i5-12450H) | 331 ms/frame (2.97 frames/s) | `outputs/baseline_pipeline.txt` |
| Same settings, repeated runs (dashboard settings) | 82–292 ms/frame (varies with machine load) | `outputs/*frames_log.txt` |
| People per frame (mall clip, 150 frames) | mean 30.53, max 38 | `outputs/step2_frames.csv` |
| Detections dropped for lacking a confirmed track | 0.33 per frame (≈1 %) | `outputs/step2_frames.csv` |
| Detection counter vs independent YOLO run | 40 / 40 frames identical | Step 2 cross-check |
| Projection MAE, 2 s ahead, full mall clip (2,169 scored) | persistence **1.240** vs trend 1.658 persons/zone | `outputs/step5_summary_mall.txt` |
| Regression after each change (150 frames, all analysis columns) | identical to baseline (Steps 1, 2, 6, final) | `outputs/final_frames.csv` |
| Automated tests | 33 passed, 0 failed | `outputs/final_test_*.txt` |

Notes: projection errors are measured against the system's own tracked counts, not
ground truth, on one 13.64 s clip with heavily overlapping projections. PPS-D results
are synthetic footage and too thin for conclusions.

## Limitations

- CRI weights uncalibrated: 121 of 150 frames rated High risk on a calm mall clip.
- Speed in image pixels per second (no camera calibration); zone capacity is a heuristic.
- No ground-truth evaluation of counting or tracking yet.
- Box counting undercounts dense crowds (density-map fallback not implemented).
- Projection is short-horizon and count-only; the simple persistence baseline currently wins.
- Tracker state is not reset when a demo video loops, causing brief count dips.
- Processing speed varies strongly between runs; no FPS benchmark claimed.

## Future scope

- Ground-truth benchmarks: Mall / UCSD (counting, projection), MOT17 / MOT20 (tracking) **(planned)**.
- CSRNet density-map fallback for dense crowds **(planned)**.
- Calibrated CRI weights and zone capacity **(planned)**.
- Smoothed or learned forecasters on longer footage **(planned)**.
- Repeated-run performance benchmark; loop-handling fixes **(planned)**.

## References

1. G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8*, 2023. https://github.com/ultralytics/ultralytics
2. Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, X. Wang.
   "ByteTrack: Multi-Object Tracking by Associating Every Detection Box." ECCV 2022.
3. G. Farnebäck. "Two-Frame Motion Estimation Based on Polynomial Expansion."
   Scandinavian Conference on Image Analysis (SCIA), 2003.
4. Y. Li, X. Zhang, D. Chen. "CSRNet: Dilated Convolutional Neural Networks for
   Understanding the Highly Congested Scenes." CVPR 2018. *(planned component)*
