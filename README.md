# CrowdSense AI

Y23-HTE-PROJECT-03 · Kesaraju Lasya · Kotha Sriya

Decision-support crowd analysis from a single camera or video file. CrowdSense AI
detects and tracks people, measures per-zone density, motion incoherence and speed,
combines them into an interpretable **Crowd Risk Index (CRI)**, raises rule-based
alerts with a plain-language reason, and shows everything live in a web dashboard.

It is a **current-state risk indicator** for a human operator. It is **not** a
stampede predictor, and its risk weights are not yet calibrated (see
[Known limitations](#8-known-limitations)).

Status of this README: end of Phase 1 (Steps 0–6b). Every status and number below
comes from runs recorded in this phase; the full log is in
[PHASE1_REPORT.md](PHASE1_REPORT.md).

---

## 1. Overview and architecture

```
video file / webcam / IP stream
  │
  ├─ src/web/live.py ── FrameSource thread: reads frames, keeps only the NEWEST
  │                     (files are paced at native FPS and looped)
  │                  └─ LiveProcessor thread: analyses the newest frame when free
  │                     (frames that arrive while busy are skipped)
  ▼
src/pipeline.py  CrowdSensePipeline.process_frame(frame, dt)
  1. YOLOv8n person detection + ByteTrack      src/tracking/tracker.py
       (config: configs/crowdsense_bytetrack.yaml)
  2. 3×3 grid person counts                     src/density/density.py
  3. Farneback optical flow (at 320–480 px)     src/tracking/flow.py
  4. per-zone terms: density, flow conflict, speed, density gradient
  5. per-zone CRI (4-term weighted sum)         src/risk/cri.py
  ▼
src/risk/smoothing.py   time-based EMA per zone + hysteresis on the alert level
src/risk/alerts.py      level + reason (dominant CRI terms) + advisory text
src/web/projection.py   live wrapper for the density projection
  └─ src/prediction/forecast.py   short-horizon projected person count per zone
  ▼
src/web/storage.py      SQLite: alert-level changes + 1 Hz metrics
src/web/app.py          FastAPI: MJPEG video, Server-Sent Events, JSON API
src/web/static/index.html   the dashboard page (no external libraries)
```

Other entry points: `src/pipeline.py` (command-line run over a video),
`src/prototype.py` (early detection+tracking prototype), `src/detection/detector.py`
(stand-alone detector wrapper; not used by the pipeline).

**CRI** (per zone, each term normalised to [0, 1]):

```
CRI = 0.35·density + 0.25·flow_conflict + 0.20·speed + 0.20·density_gradient
  density          = zone count / zone capacity (default 8), capped at 1
  flow_conflict    = 1 − coherence of the optical-flow vectors in the zone (0 if the zone is static)
  speed            = mean tracked speed (image px/s) / one cell width per second, capped at 1
  density_gradient = |count − mean of neighbouring zones| / zone capacity, capped at 1
Bands: ≤ 0.30 Normal · ≤ 0.60 Moderate · ≤ 0.80 High risk ("Dense") · > 0.80 Critical ("Risky")
```

Live smoothing (`src/risk/smoothing.py`): EMA time constant 1 s; a level must hold
0.5 s to escalate and 5 s to de-escalate. The CLI reports unsmoothed per-frame levels.

**Zone naming:** the video banner and CLI use 0-based `(row, col)` ids; the
dashboard uses 1-based labels: `R1·C2` = `(0, 1)`. CSV files use `0-1`.

**Banner "frame N":** in the dashboard it is the number of frames *analysed* since
the source was opened (it keeps counting across file loops); it is **not** the
video frame index. In the CLI it is the video frame index.

---

## 2. Setup

```powershell
cd "CrowdSenseAI-2"
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

- Model: place the YOLOv8n checkpoint at `models/yolov8n.pt` (paths resolve from
  the project root, so commands work from any folder).
- Tested with Python 3.12.0 on Windows 11, CPU only (torch 2.14.0+cpu).
- **OpenCV:** `requirements.txt` lists `opencv-python-headless`, and `ultralytics`
  itself installs `opencv-python`; both are present in the venv and provide the same
  `cv2` module. Only one is needed. Having both is a known source of conflicts; this
  phase did not change the installed packages.
- Optional: Node.js, only for the dashboard display-logic test (skipped if absent).

---

## 3. Commands

All commands from the project root with the venv active (`.\venv\Scripts\python.exe`
can replace `python`).

**Tests** (no video needed; the last suite needs Node.js):
```powershell
python tests/test_basic.py           # CRI, density, alerts, smoothing, flow, labels, tracker config (12)
python tests/test_forecast.py        # density projection maths (11)
python tests/test_web_projection.py  # projection payload, live-loop resets, /api/projection (6)
python tests/test_ui_logic.py        # dashboard display logic via Node.js, /api/info (4)
```

**Dashboard** (open http://127.0.0.1:8000):
```powershell
python src/dashboard.py                                   # loops videos/mall_counting.mp4, logs to outputs/crowdsense.db
python src/dashboard.py --db outputs/test_run.db          # keep test runs out of the main database
python src/dashboard.py --source videos/PPS-D.mp4
python src/dashboard.py --source 0                        # webcam (not tested in Phase 1)
python src/dashboard.py --imgsz 480 --host 0.0.0.0        # faster model input; reachable from the LAN
```
API: `/video`, `/api/stream` (SSE), `/api/status`, `/api/projection`, `/api/info`,
`/api/history`, `/api/events`, `/api/sources`, `POST /api/source`,
`POST /api/settings`; interactive docs at `/docs`.

**CLI**:
```powershell
python src/pipeline.py --input videos/mall_counting.mp4 --max-frames 150 --no-video
python src/pipeline.py --input videos/PPS-D.mp4 --start-frame 500 --max-frames 150
python src/pipeline.py --input videos/mall_counting.mp4 --tracker-cfg bytetrack.yaml   # stock tracker config
```

**Tools**:
```powershell
# Per-frame regression CSV with the dashboard's settings (deterministic: every frame, dt = 1/fps)
python tools/dump_frames.py --input videos/mall_counting.mp4 --max-frames 150 --output outputs/run.csv
# Validate a CSV and compare it with a reference (timing columns ignored, exact match)
python tools/compare_frames.py outputs/baseline_frames.csv outputs/run.csv
# Offline evaluation of the density projection
python tools/eval_projection.py --input videos/mall_counting.mp4 --csv outputs/proj.csv --summary outputs/proj.txt
```

---

## 4. Features and status

VERIFIED = executed in Phase 1 with recorded output · CODE-ONLY = present but not
executed/tested in Phase 1 · PLANNED = not implemented.

| Feature | Status | Evidence / note |
|---|---|---|
| Video-file input, looping playback | VERIFIED | all dashboard and CLI runs |
| Webcam / RTSP input | CODE-ONLY | code path exists; not tested |
| YOLOv8n person detection | VERIFIED | runs; detection count cross-checked against an independent `predict()` on 40/40 frames. Accuracy vs ground truth **not** measured |
| ByteTrack tracking (pinned project config) | VERIFIED | identical to stock config on 150 frames; tracking quality **not** measured |
| Untracked-detection diagnostic | VERIFIED | matches independent `predict()` on 40/40 frames |
| 3×3 grid density | VERIFIED | unit tests; regression CSVs |
| Optical-flow coherence (downscaled) | VERIFIED | unit test (4 px shift recovered); regression CSVs |
| 4-term CRI and bands | VERIFIED (as implemented) | unit tests; weights uncalibrated |
| Smoothing + hysteresis | VERIFIED | unit tests; live-path A/B test (400 frames) |
| Rule-based alerts with reason + advisory | VERIFIED | unit tests; alert logs |
| Counter-flow indicator (not part of CRI) | VERIFIED (runs) | not validated against ground truth |
| Dense-crowd warning (≥ 40 people) | VERIFIED (unit test) | never triggered on the test clips |
| Short-horizon density projection | VERIFIED | 11 unit tests; offline evaluation (Section 5) |
| FastAPI dashboard: video, SSE, zone map, charts, alert log, controls | VERIFIED | HTTP smoke tests (Steps 3, 6); visual check by the team (Step 6) |
| Dashboard projection display + panel | VERIFIED | Step 6 smoke test and visual check; Step 6b display logic by Node tests |
| SQLite logging (alert changes, 1 Hz metrics) | VERIFIED | smoke tests with separate `--db` files |
| `GET /api/info` (DB path in the alert-log header) | VERIFIED | TestClient test; not yet checked visually |
| CLI (`src/pipeline.py`) | VERIFIED | baseline and tracker-flag runs |
| `src/prototype.py` | CODE-ONLY | not run in Phase 1; its default weights path only works from the project root |
| `src/detection/detector.py` | CODE-ONLY | not used by the pipeline |
| CSRNet density-map fallback | PLANNED | only the ≥ 40-person warning exists |
| Ground-truth benchmark evaluation | PLANNED | |
| GPU inference | not tested | CPU-only machine |

---

## 5. Evaluation results (density projection)

Projection = **person count per zone 2 s ahead** (persistence = last value; trend =
last value + least-squares slope over 4 s × 2 s). It is not a risk prediction. MAE is
measured against the system's **own tracked counts, not ground truth**.

**`videos/mall_counting.mp4`, full clip** (341 frames, 25 fps, 13.64 s; every frame;
H = 2 s, W = 4 s; `outputs/step5_summary_mall.txt`):

| | Scored projections | MAE persistence | MAE trend |
|---|---|---|---|
| Overall (9 zones) | 2,169 | **1.240** | 1.658 |

Persistence has the lower MAE overall and in 8 of 9 zones (zone 2-2 ties: 0.954 vs
0.952). Projection-by-projection: persistence closer 1,425×, trend 587×, tie 157×.
Caveat: one short clip, and neighbouring projections overlap heavily, so far fewer
than 2,169 are independent. This supports "persistence wins on this clip", not a
general claim. H and W were not tuned.

**`videos/PPS-D.mp4` frames 500–650 — synthetic footage, reported separately**
(5.0 s; `outputs/step5_summary_ppsd.txt`): 279 scored, MAE persistence 0.423 vs trend
0.586; mean 0.65 people per zone and 4 zones almost always empty — **too thin for
conclusions**. Never combine with the mall results.

Live dashboard (Step 6 smoke test, one pass of the mall clip): MAE persistence 1.178
vs trend 1.807 on 180 scored projections — consistent with the offline result.

---

## 6. Regression evidence

`tools/dump_frames.py` (dashboard settings, 150 frames of `mall_counting.mp4`) is
deterministic: a repeat run matched exactly. Each change was checked with
`tools/compare_frames.py`, which compares every analysis column exactly (people,
worst zones, raw and smoothed CRI, all four contributions, all 9 zone CRIs, states,
alert level and reason, counter-flow, dense warning):

| Step | Change | Output | vs `baseline_frames.csv` |
|---|---|---|---|
| 1 | zone labels no longer hidden under the banner | `postfix_frames.csv` | IDENTICAL |
| 2 | pinned tracker config + untracked diagnostic | `step2_frames.csv` | IDENTICAL |
| 6 | projection in the dashboard | `step6_frames.csv` | IDENTICAL |
| 6b/8 | UI fixes + documentation (final) | `final_frames.csv` | IDENTICAL |

Step 6 also compared the live loop (`src/web/live.py`) before and after on 400
synthetic frames: 0 differences outside the new projection field.

---

## 7. Measured timings (machine-specific, not a benchmark)

Machine: Intel Core i5-12450H, 15.7 GB RAM, Windows 11, CPU only.

| Run | Settings | ms per frame |
|---|---|---|
| CLI, 150 frames (Step 0) | full-res 1280×720, flow 480 px | 331 (2.97 frames/s) |
| `dump_frames.py`, 150 frames, same settings each time | 960 px, flow 320 px | 291, 295, 292, 86, 131, 217, 82 |
| Live dashboard | 960 px | 2–12 analysed frames/s observed |

The same settings gave 82–295 ms/frame depending on machine load, so **no FPS claim
is made** until a repeated benchmark is run.

---

## 8. Known limitations

- **CRI weights are uncalibrated** engineering defaults. On a calm mall clip 121 of
  150 frames are HIGH RISK, and the alert alternates between Moderate and High risk
  every few seconds in one zone (R1·C2). This is a calibration limitation, not
  evidence of real danger.
- **Speed is image-space** (pixels/s); no camera calibration, affected by perspective.
- **Zone capacity (8) is a heuristic**, not derived from the venue's area.
- The zone grid is a 3×3 tint, **not a continuous density heatmap**.
- **CSRNet is not implemented**: box counting undercounts dense crowds; only a
  warning is shown at ≥ 40 people.
- **No ground-truth evaluation yet**: counts, tracking and projection errors are all
  relative to the detector's own output.
- **Density projection** is short-horizon (2 s), count/density-only, and persistence
  currently beats the trend. On a looping demo clip the MAE restarts on every loop,
  and the "more accurate" verdict is shown only from 50 scored projections.
- **ByteTrack state is not reset when a file loops**, so the first frame of each loop
  confirms only a few tracks (reproduced: 5 of 28 detected people), producing the
  sharp dips in the people chart. Fixing this changes analysis output — future work,
  together with the FrameSource bug below.
- **FrameSource loop-boundary bug** (`src/web/live.py`): the loop counter is not
  stored with each frame, so at a loop boundary the processor can receive the old
  pass's last frame labelled as the new pass (seen as a double projection reset;
  probably one frame per loop with a negative time step). Not fixed.
- **Video and numbers are separate streams**: the video image and the tiles can be
  one analysed frame apart (e.g. banner people=6 vs tile 4 at ~2 frames/s).
- **Projection timing**: "frames analysed" counts analysed frames, not video frames;
  at 2–3 analysed frames/s the 8th analysed frame is already ~3 s into the video, so
  projections can legitimately be available then.
- **People-chart flat segments** are gaps (e.g. a server restart): the chart draws a
  straight line between the last point before and the first point after the gap.
- **Unresolved**: two 4.2 s gaps in one session's metrics (19:33:07, 19:33:59) with
  no source change and no logged error. *Hypothesis (unverified):* a processing
  stall, after which people moved too far for the tracker to re-match them (counts
  ramped 5 → 7 → 14 → 23 after the first gap).
- **Webcam/stream "video time"** is the frame's capture time (no video clock exists).
- **Timing varies** strongly between runs (Section 7).
- The dashboard binds to 127.0.0.1; `--host 0.0.0.0` exposes it to the network
  without authentication.

---

## 9. Future work

- Benchmark evaluation with ground truth: Mall / UCSD for counting and projection,
  MOT17 / MOT20 for tracking (MOTA, IDF1).
- CSRNet (density-map) fallback for dense crowds.
- Smoothed or learned forecasters, evaluated on longer footage.
- CRI weight and zone-capacity calibration.
- Repeated-run performance benchmark on fixed hardware.
- Fix the FrameSource loop-boundary bug and reset or re-seed ByteTrack on file loops
  (both change analysis output and need a new regression baseline).
