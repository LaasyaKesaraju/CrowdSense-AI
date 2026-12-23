# CrowdSense AI — Phase 1 report (Steps 0–6b)

Record of the Phase 1 stabilisation work, for the research paper. Every number was
measured in this phase; the command and the output file are given. Scope: stabilise
and finish the existing FastAPI system without changing its architecture or adding
large models.

Machine: Intel Core i5-12450H, 15.7 GB RAM, Windows 11, CPU only; Python 3.12.0,
ultralytics 8.4.138, torch 2.14.0+cpu, OpenCV 5.0.0, FastAPI 0.162.0.
Fixed test input: `videos/mall_counting.mp4` (1280×720, 25 fps, 341 frames, 13.64 s).

Evidence labels: **VERIFIED** (executed, output recorded) · **CODE-ONLY** · **HYPOTHESIS**.

---

## Step 0 — Baseline (no code changes)

- Found that the repository is the FastAPI version (8 tests), not a Streamlit version
  as an earlier description assumed.
- Backup: `backup_phase1/` (src, tests, README, requirements).
- Tests: 8/8 passed (`outputs/baseline_tests.txt`).
- CLI baseline (`python src/pipeline.py --input videos/mall_counting.mp4 --max-frames 150 --no-video`,
  `outputs/baseline_pipeline.txt`): 331 ms/frame (YOLO+ByteTrack 226, flow 81),
  2.97 frames/s, peak CRI 74 %, HIGH RISK 121 / MODERATE 29 frames.
- New tools: `tools/dump_frames.py` (per-frame CSV with the dashboard's settings,
  deterministic) and `tools/compare_frames.py` (validation + exact comparison).
- Regression reference `outputs/baseline_frames.csv` (150 frames): passed all validity
  checks; a repeat run was identical in every analysis column (deterministic).

## Step 1 — Zone labels hidden under the banner

- Bug (VERIFIED): top-row zone labels were drawn at y = 20 and then covered by the
  30 px banner.
- Fix: `BANNER_H = 30` and `zone_label_y()` in `src/pipeline.py` (top-row labels drawn
  below the banner). Backup `backup_step1/`.
- Test added: `test_zone_label_below_banner` (9/9 passed).
- Visual evidence: `outputs/check_labels_before.png` vs `outputs/check_labels.png`
  (1,979 pixels changed, all in the label strip y = 38–50).
- Regression: `outputs/postfix_frames.csv` IDENTICAL to baseline.

## Step 2 — Tracking configuration

- Findings (VERIFIED): stock ByteTrack thresholds (high 0.25, low 0.1, new 0.25,
  buffer 30, match 0.8) are all below the detector confidence 0.35, so every
  detection is "high score" and ByteTrack's low-score stage receives nothing;
  ultralytics returns only confirmed tracks (new tracks are confirmed on the next
  frame).
- Changes: `configs/crowdsense_bytetrack.yaml` (pinned, values **identical** to stock),
  config-path resolution with warning + fallback, `--tracker-cfg` flag (CLI and
  `dump_frames.py`; dashboard uses the project config by default), untracked-detection
  diagnostic via a pre-tracking callback (no second inference). Backup `backup_step2/`.
- Tests: 12/12 passed.
- Comparison on 150 frames (stock vs project config; `outputs/step2_frames_original.csv`,
  `outputs/step2_frames.csv`): IDENTICAL. People/frame mean 30.53, max 38; 57 unique
  track IDs; 0 zero-people frames; detections mean 30.87; untracked mean 0.33/frame
  (50 total, 39 frames). An experiment with thresholds raised to 0.35 was also
  identical. No tracking-quality claim (no ground truth).
- Diagnostic cross-check: detection count = independent `predict()` on 40/40 frames.

## Step 3 — FastAPI smoke test (no code changes)

- All 9 endpoints returned 200 (plus `/docs`, `/openapi.json`, `/redoc`); invalid source
  correctly rejected with 400. Test database `outputs/step3_smoke.db`; main database
  unchanged (row counts and SHA-256).

## Step 5 — Short-horizon density projection (new module)

- `src/prediction/forecast.py`: per-zone person count H = 2 s ahead (persistence and
  least-squares trend over W = 4 s, clamped ≥ 0); insufficient-history rules
  (min 5 points, span ≥ W/2, max gap 1 s); online scoring exactly once at the first
  observation at/after the target (tolerance 0.5 s); no look-ahead. Not a risk predictor.
- Tests: `tests/test_forecast.py` 11/11 passed.
- Evaluation (`tools/eval_projection.py`; outputs `step5_projection_mall.csv`,
  `step5_summary_mall.txt`): full mall clip, 2,169 scored projections,
  **MAE persistence 1.240 vs trend 1.658** (persistence lower in 8 of 9 zones).
  Independently recomputed from the CSV: 0 discrepancies.
- PPS-D frames 500–650 (synthetic, separate; `step5_summary_ppsd.txt`): 279 scored,
  MAE 0.423 vs 0.586 — too thin for conclusions.
- Caveat: one 13.64 s clip; heavily overlapping projections; errors measured against
  the system's own tracked counts, not ground truth.

## Step 6 — Projection in the dashboard

- `src/web/projection.py` (new): live wrapper (reset on source change / video loop
  only, never because frames are skipped; running MAE; bounded memory).
  `src/web/live.py`, `src/web/app.py` (`GET /api/projection`), `src/web/static/index.html`
  (zone-cell line "trend proj. (2 s, exp.)", projection panel). No database or CLI
  changes. Backup `backup_step6/`.
- Tests: `tests/test_web_projection.py` 6/6 passed; all earlier suites passed.
- Regression: `outputs/step6_frames.csv` IDENTICAL to baseline and to Step 2; live loop
  before/after on 400 synthetic frames: 0 differences outside the projection field.
- Smoke test (`outputs/step6_smoke.db`): new fields valid in all SSE events; source
  switch cleared the projection with no stale values; live MAE persistence 1.178 vs
  trend 1.807 (180 scored). Visual check by the team.
- Found, not fixed: FrameSource loop-boundary race (double reset at a loop).

## Step 6b — Investigations and small UI fixes

Findings (from `outputs/step6_smoke.db` and controlled runs):
- Numeric projections at "frames analysed 8": correct behaviour — that session analysed
  2.0–2.6 frames/s, so 8 analysed frames span ~3 s of video. Controlled run at ~12 frames/s:
  insufficient history until analysed frame 26 (video 2.035 s). No display bug.
- People tile vs banner mismatch: separate streams (video vs data), one analysed frame apart.
- People-chart dips: ByteTrack not reset on file loop — reproduced offline: frame 0 after
  a loop has 28 detections but 5 confirmed tracks; recovers next frame. Dip intervals sit
  near multiples of the 13.64 s loop (mean residual 1.13 s vs ~3.4 s expected at random).
- Flat chart segment: a 161 s gap between two server runs drawn as a straight line.
- Two 4.2 s gaps: no source change in the metrics, no logged error — unresolved
  (stall: HYPOTHESIS).

Changes (backup `backup_step6b/`): `GET /api/info` (read-only, returns only the DB path);
alert-log header shows the real DB path; "more accurate" verdict only from 50 scored
projections ("Not enough scored projections yet (N/50)"); display functions tested with
Node.js (`tests/test_ui_logic.py`, 4/4 passed).

## Step 8 — Documentation

`README.md` rewritten, `requirements.txt` updated from actual imports (installed
versions as minimums), this report, and `POSTER_CONTENT.md`. Backup `backup_step8/`.

## Final verification

- Tests: 12 + 11 + 6 + 4 = **33 passed, 0 failed, 0 skipped**.
- `outputs/final_frames.csv` vs `outputs/baseline_frames.csv`: **IDENTICAL** in all 33
  analysis columns; vs `step2_frames.csv` also identical in track IDs and untracked counts.
- `outputs/crowdsense.db` unchanged throughout Phase 1: SHA-256
  `481c0734acc46138dfa5f875362339b5a3721dc6c977d4b7833fdeb5a6f979f6`;
  events 517, metrics 3,169, sqlite_sequence 1.

## Known limitations carried forward

Uncalibrated CRI weights (121/150 frames HIGH RISK on a calm clip); image-space speed;
heuristic zone capacity; no CSRNet; no ground-truth evaluation; timing varies
82–295 ms/frame with identical settings; ByteTrack not reset on file loops; FrameSource
loop-boundary bug; webcam time = capture time. Details: README Section 8.
