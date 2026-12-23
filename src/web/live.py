"""
Real-time processing engine behind the dashboard.

Two threads:

  FrameSource  - reads the input continuously and keeps only the NEWEST
                 frame. Webcams / IP streams are read as fast as they deliver;
                 video files are paced at their native FPS (and looped), so a
                 file behaves like a live camera.
  LiveProcessor - whenever it is free, grabs the newest frame and runs the
                 full pipeline (YOLOv8 + ByteTrack -> grid density -> flow ->
                 CRI -> smoothing -> alert). Frames that arrive while it is
                 busy are skipped, so the dashboard always shows the present
                 instead of falling further and further behind on a slow CPU.

Speed features use the real time between the two analysed frames (video
time for files, wall-clock for cameras), so skipped frames don't distort them.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2

from pipeline import CrowdSensePipeline
from risk.alerts import AlertEngine
from risk.smoothing import RiskSmoother
from web.projection import LiveProjection

STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")


def parse_source(raw):
    """'0' -> webcam index, URL -> network stream, anything else -> file path."""
    raw = str(raw).strip()
    if raw.isdigit():
        return int(raw), "webcam"
    if raw.lower().startswith(STREAM_PREFIXES):
        return raw, "stream"
    return raw, "file"


class FrameSource:
    def __init__(self, raw_source, loop_files=True):
        self.raw = str(raw_source)
        self.src, self.kind = parse_source(raw_source)
        self.loop_files = loop_files
        self.cap = self._open()
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1.0 <= fps <= 240.0 else 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.ended = False
        self.error = None
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._gen = 0       # bumped each time a file loops back to the start
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="frame-source", daemon=True)
        self._thread.start()

    def _open(self):
        cap = None
        if self.kind == "webcam" and sys.platform == "win32":
            cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)  # opens much faster than MSMF
            if not cap.isOpened():
                cap.release()
                cap = None
        if cap is None:
            cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video source: {self.raw}")
        if self.kind != "file":
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue stale camera frames
        return cap

    def _run(self):
        period = 1.0 / self.fps
        next_t = time.perf_counter()
        frame_no = 0
        failed_reads = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                failed_reads += 1
                if self.kind == "file" and self.loop_files and failed_reads < 3:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_no = 0
                    with self._cond:
                        self._gen += 1
                    continue
                if self.kind != "file" and failed_reads < 50:
                    time.sleep(0.1)  # transient camera / network hiccup
                    continue
                self.ended = True
                self.error = "Video source ended or stopped delivering frames."
                with self._cond:
                    self._cond.notify_all()
                return
            failed_reads = 0

            if self.kind == "file":
                ts = frame_no / self.fps
                frame_no += 1
                next_t += period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -1.0:
                    next_t = time.perf_counter()  # decoding fell behind; resync
            else:
                ts = time.perf_counter()

            with self._cond:
                self._frame, self._ts = frame, ts
                self._seq += 1
                self._cond.notify_all()

    def wait_newer(self, after_seq, timeout=1.0):
        """Newest (seq, gen, ts, frame) with seq > after_seq, or None on timeout/end."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > after_seq or self.ended, timeout=timeout)
            if self._seq <= after_seq:
                return None
            return self._seq, self._gen, self._ts, self._frame

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.cap.release()


class LiveProcessor:
    def __init__(self, source, store, weights=None, conf=0.35, imgsz=640, device=None,
                 zone_capacity=8, process_width=960, flow_width=320, jpeg_quality=80):
        self.store = store
        self.process_width = process_width
        self.jpeg_quality = jpeg_quality
        self.pipeline = CrowdSensePipeline(video_source=source, zone_capacity=zone_capacity,
                                           weights=weights, conf=conf, device=device,
                                           imgsz=imgsz, flow_max_width=flow_width)
        self.smoother = RiskSmoother()
        self.alert_engine = AlertEngine()
        # Short-horizon projected person count per zone (display only; does not
        # feed the CRI, smoothing or alerts). Reset only on source change / video restart.
        self.projection = LiveProjection()

        self._lock = threading.Lock()
        self._pending_source = str(source)
        self._source = None
        self._jpeg = None
        self._jpeg_seq = 0
        self._state = {"running": False, "source": str(source), "error": None, "seq": 0,
                       "projection": self._projection_payload()}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="live-processor", daemon=True)

    # ---------------------------------------------------------------- public
    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5.0)
        if self._source is not None:
            self._source.close()

    def switch_source(self, source):
        with self._lock:
            self._pending_source = str(source)

    def update_settings(self, zone_capacity=None, conf=None):
        if zone_capacity is not None:
            self.pipeline.zone_capacity = max(1, int(zone_capacity))
        if conf is not None:
            self.pipeline.tracker.conf = min(max(float(conf), 0.05), 0.95)

    def settings(self):
        return {"zone_capacity": self.pipeline.zone_capacity,
                "conf": round(self.pipeline.tracker.conf, 2),
                "imgsz": self.pipeline.tracker.imgsz,
                "process_width": self.process_width}

    def snapshot(self):
        return self._state

    def latest_jpeg(self):
        return self._jpeg_seq, self._jpeg

    # -------------------------------------------------------------- internal
    def _projection_payload(self):
        return self.projection.payload(self.pipeline.zone_capacity)

    def _set_state(self, **fields):
        state = dict(self._state)
        state.update(fields)
        state["seq"] = state.get("seq", 0) + 1
        self._state = state  # atomic reference swap; readers never see a half-built dict

    def _open_pending(self):
        with self._lock:
            raw, self._pending_source = self._pending_source, None
        if raw is None:
            return
        # Real source change: no projection or score may carry over from the old video.
        self.projection.reset(reason="source change")
        if self._source is not None:
            self._source.close()
            self._source = None
        try:
            self._source = FrameSource(raw)
        except RuntimeError as exc:
            self._set_state(running=False, source=raw, error=str(exc),
                            projection=self._projection_payload())
            return
        # The model was just loaded for the first source; reload only on later switches.
        self.pipeline.reset(reset_tracker=bool(self._state.get("started")))
        self.smoother.reset()
        self._reset_counters()
        self._set_state(running=True, started=True, source=raw, source_kind=self._source.kind,
                        source_fps=self._source.fps, error=None,
                        projection=self._projection_payload())

    def _reset_counters(self):
        self._last_seq = 0
        self._last_gen = None
        self._last_ts = None
        self._last_level = "NORMAL"
        self._level_since = time.time()
        self._frames = 0
        self._fps_ema = None
        self._last_proc_t = None
        self._last_metric_t = 0.0
        self._peak = {"score": 0.0, "zone": None, "people": 0, "ts": None}

    def _run(self):
        self._reset_counters()
        while not self._stop.is_set():
            if self._pending_source is not None:
                self._open_pending()
            src = self._source
            if src is None:
                time.sleep(0.2)
                continue
            item = src.wait_newer(self._last_seq, timeout=1.0)
            if item is None:
                if src.ended:
                    self._set_state(running=False, error=src.error)
                    time.sleep(0.5)
                continue
            try:
                self._process(src, *item)
            except Exception as exc:  # keep the server alive; show the error on the dashboard
                self._set_state(error=f"Processing error: {exc!r}")
                time.sleep(0.5)

    def _process(self, src, seq, gen, ts, frame):
        self._last_seq = seq
        if gen != self._last_gen:
            if self._last_gen is not None:
                # File looped: drop motion history (positions jump), but keep the
                # model and the alert state so a loop isn't logged as a new incident.
                self.pipeline.reset(reset_tracker=False)
                # Video restarted: video time jumps back to 0, so start the projection afresh.
                self.projection.reset(reason="video restarted (loop)")
            self._last_gen, self._last_ts = gen, None
        dt = (ts - self._last_ts) if self._last_ts is not None else 1.0 / src.fps
        self._last_ts = ts

        h, w = frame.shape[:2]
        if self.process_width and w > self.process_width:
            scale = self.process_width / w
            frame = cv2.resize(frame, (self.process_width, int(round(h * scale))),
                               interpolation=cv2.INTER_AREA)
        else:
            frame = frame.copy()  # FrameSource may still hand this array to others

        t0 = time.perf_counter()
        track_before = self.pipeline.stage_time["track"]
        tracked, results = self.pipeline.process_frame(frame, dt)
        track_ms = (self.pipeline.stage_time["track"] - track_before) * 1000.0
        smoothed, zone, worst = self.smoother.update(results, dt)
        alert = self.alert_engine.build(worst, zone_id=zone.zone_id)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Projection: per-zone counts at this frame's VIDEO time (capture time for
        # cameras). Frames skipped under load are simply absent; never a reset.
        # Isolated so a projection problem can never stop CRI/alert updates.
        try:
            self.projection.observe(ts, {z.zone_id: z.count for z, _ in results})
        except Exception as exc:  # pragma: no cover - defensive
            self.projection.reset(reason=f"projection error: {exc!r}")

        self._frames += 1
        self.pipeline.annotate(frame, tracked, smoothed, alert, self._frames)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if ok:
            self._jpeg = buf.tobytes()
            self._jpeg_seq += 1

        now = time.perf_counter()
        if self._last_proc_t is not None:
            inst = 1.0 / max(now - self._last_proc_t, 1e-6)
            self._fps_ema = inst if self._fps_ema is None else 0.8 * self._fps_ema + 0.2 * inst
        self._last_proc_t = now

        wall = time.time()
        people = len(tracked)
        if worst.score > self._peak["score"]:
            self._peak = {"score": worst.score, "zone": list(zone.zone_id), "people": people, "ts": wall}

        if alert.level != self._last_level:
            self.store.add_event(src.raw, alert.level, self._last_level, zone.zone_id,
                                 worst.score, alert.reason, alert.action, people, ts=wall)
            self._last_level = alert.level
            self._level_since = wall
        if now - self._last_metric_t >= 1.0:
            self._last_metric_t = now
            self.store.add_metric(src.raw, people, worst.score, alert.level, self._fps_ema or 0.0, ts=wall)

        self._set_state(
            running=True, error=None, ts=wall, frames=self._frames,
            frame_size=[frame.shape[1], frame.shape[0]],
            grid=[self.pipeline.grid_rows, self.pipeline.grid_cols],
            people=people,
            processing_fps=round(self._fps_ema or 0.0, 2),
            latency_ms=round(latency_ms, 1), track_ms=round(track_ms, 1),
            level=alert.level, level_since=self._level_since,
            alert={"level": alert.level, "message": alert.message, "reason": alert.reason,
                   "action": alert.action, "zone": list(zone.zone_id), "score": round(worst.score, 4)},
            zones=[{"id": list(z.zone_id), "count": z.count, "score": round(c.score, 4),
                    "state": c.state.value,
                    "density": round(c.density_contrib, 4), "flow": round(c.flow_conflict_contrib, 4),
                    "speed": round(c.speed_contrib, 4), "gradient": round(c.gradient_contrib, 4)}
                   for z, c in smoothed],
            counterflow_zones=[list(z) for z in sorted(self.pipeline.counterflow_zones)],
            dense_crowd_warning=self.pipeline.occlusion_fallback_flag,
            peak=self._peak,
            settings=self.settings(),
            projection=self._projection_payload(),
        )
