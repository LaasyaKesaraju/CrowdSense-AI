"""
FastAPI app for the real-time CrowdSense AI dashboard.

  GET  /                 dashboard page (static/index.html)
  GET  /video            annotated live video (MJPEG)
  GET  /api/stream       live status, pushed as Server-Sent Events
  GET  /api/status       latest status (JSON)
  GET  /api/history      per-second metrics from SQLite (for the charts)
  GET  /api/events       recent alert-level changes from SQLite
  GET  /api/sources      video files available in videos/
  GET  /api/projection   short-horizon projected person count per zone + running MAE
                         (read-only; same data as the "projection" field of /api/status)
  GET  /api/info         read-only server info: the SQLite file this server writes to (--db)
  POST /api/source       switch input: {"source": "videos/x.mp4" | "0" | "rtsp://..."}
  POST /api/settings     live-tune {"zone_capacity": int, "conf": float}

Start it with `python src/dashboard.py` (see that file for options).
"""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from web.live import LiveProcessor, parse_source
from web.projection import empty_payload
from web.storage import Store

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class SourceRequest(BaseModel):
    source: str


class SettingsRequest(BaseModel):
    zone_capacity: Optional[int] = None
    conf: Optional[float] = None


def resolve_source(raw: str) -> str:
    """Validate a source string; file paths may be relative to the project root."""
    raw = raw.strip()
    _, kind = parse_source(raw)
    if kind != "file":
        return raw
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"Video file not found: {raw}")
    return str(path)


def display_source(raw: str) -> str:
    try:
        return str(Path(raw).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except (ValueError, OSError):
        return raw


def create_app(source: str, db_path: str, **processor_kwargs) -> FastAPI:
    store = Store(db_path)
    processor = LiveProcessor(resolve_source(source), store, **processor_kwargs)

    @asynccontextmanager
    async def lifespan(_app):
        processor.start()
        yield
        processor.stop()
        store.close()

    app = FastAPI(title="CrowdSense AI", lifespan=lifespan)

    def public_state():
        state = dict(processor.snapshot())
        if state.get("source"):
            state["source"] = display_source(state["source"])
        return state

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/video")
    async def video():
        async def frames():
            last = -1
            while True:
                seq, jpg = processor.latest_jpeg()
                if jpg is not None and seq != last:
                    last = seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                else:
                    await asyncio.sleep(0.02)
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/stream")
    async def stream():
        async def events():
            last, last_sent = -1, 0.0
            while True:
                state = processor.snapshot()
                if state.get("seq") != last:
                    last, last_sent = state.get("seq"), time.monotonic()
                    yield f"data: {json.dumps(public_state())}\n\n"
                elif time.monotonic() - last_sent > 15:
                    last_sent = time.monotonic()
                    yield ": keep-alive\n\n"
                await asyncio.sleep(0.1)
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/status")
    def status():
        return public_state()

    @app.get("/api/projection")
    def projection():
        """Projected person count only; not a risk or stampede prediction."""
        return processor.snapshot().get("projection") or empty_payload()

    @app.get("/api/info")
    def info():
        """Read-only: where this server stores alerts/metrics (the --db path)."""
        return {"db_path": display_source(store.path)}

    @app.get("/api/history")
    def history(seconds: int = 300):
        seconds = min(max(seconds, 10), 24 * 3600)
        return store.metrics_since(time.time() - seconds)

    @app.get("/api/events")
    def events(limit: int = 50):
        rows = store.recent_events(min(max(limit, 1), 500))
        for r in rows:
            r["source"] = display_source(r["source"] or "")
        return rows

    @app.get("/api/sources")
    def sources():
        vids = sorted(display_source(str(p)) for p in (PROJECT_ROOT / "videos").glob("*")
                      if p.suffix.lower() in VIDEO_EXTS)
        return {"files": vids, "current": public_state().get("source")}

    @app.post("/api/source")
    def set_source(req: SourceRequest):
        resolved = resolve_source(req.source)
        processor.switch_source(resolved)
        return {"ok": True, "source": display_source(resolved)}

    @app.post("/api/settings")
    def set_settings(req: SettingsRequest):
        processor.update_settings(zone_capacity=req.zone_capacity, conf=req.conf)
        return processor.settings()

    return app
