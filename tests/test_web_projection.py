"""
Tests for the dashboard's density-projection integration (Step 6).
No YOLO model or video needed: the live loop is driven with a fake pipeline,
and the endpoint test swaps in a fake processor.

    python tests/test_web_projection.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from density.density import ZoneDensity
from prediction.forecast import DensityProjector, ProjectionConfig
from risk.cri import CRIEngine
from web.projection import MAE_BASIS, NOTE, LiveProjection, empty_payload

FPS = 25.0
ZONES = [(r, c) for r in range(3) for c in range(3)]


def _assert_empty(p):
    assert p["zones"] == [] and p["scored"] == 0 and p["unscored"] == 0
    assert p["mae_trend"] is None and p["mae_persistence"] is None and p["more_accurate"] is None
    assert p["note"] == NOTE and p["mae_basis"] == MAE_BASIS


# ------------------------------------------------------------------ payload helper
def test_payload_empty_before_data_and_after_reset():
    lp = LiveProjection()
    _assert_empty(lp.payload(8))
    for i in range(int(6 * FPS)):
        lp.observe(i / FPS, {(0, 0): 4})
    p = lp.payload(8)
    assert p["scored"] > 0 and p["mae_trend"] is not None
    epoch = p["epoch"]
    lp.reset(reason="source change")
    p = lp.payload(8)
    _assert_empty(p)                      # no stale values after a reset
    assert p["epoch"] == epoch + 1
    print("test_payload_empty_before_data_and_after_reset: PASS")


def test_running_mae_matches_forecaster_stats():
    rng = np.random.default_rng(3)
    times = list(np.cumsum(rng.uniform(0.04, 0.4, size=300)))  # irregular, like skipped frames
    data = [{z: int(rng.integers(0, 10)) for z in ZONES} for _ in times]
    lp = LiveProjection()
    ref = DensityProjector(ProjectionConfig())
    for t, counts in zip(times, data):
        lp.observe(t, counts)
        ref.observe_frame(t, counts)
    st = ref.stats()["overall"]
    p = lp.payload(8)
    assert p["scored"] == st["scored"] > 0 and p["unscored"] == st["unscored"]
    assert abs(p["mae_trend"] - st["mae_trend"]) < 1e-3
    assert abs(p["mae_persistence"] - st["mae_persistence"]) < 1e-3
    expected = ("persistence" if st["mae_persistence"] < st["mae_trend"] else
                "trend" if st["mae_trend"] < st["mae_persistence"] else "tie")
    assert p["more_accurate"] == expected
    assert len(lp._projector.projections) == 0  # memory stays bounded in long sessions
    print("test_running_mae_matches_forecaster_stats: PASS")


def test_more_accurate_and_zone_fields():
    lp = LiveProjection()
    for i in range(int(8 * FPS)):
        t = i / FPS
        lp.observe(t, {(0, 0): 2.0 + 1.0 * t, (0, 1): 50})  # rising zone; zone above capacity
    p = lp.payload(8)
    assert p["more_accurate"] == "trend"   # exact line: trend error 0 < persistence error 2
    z = {tuple(q["id"]): q for q in p["zones"]}
    assert z[(0, 0)]["status"] == "ok"
    assert abs(z[(0, 0)]["projected_count_trend"] - (z[(0, 0)]["projected_count_persistence"] + 2.0)) < 1e-3
    assert z[(0, 1)]["projected_density_trend"] == 1.0      # capped at 1
    assert abs(lp.payload(100)["zones"][1]["projected_density_trend"] - 0.5) < 1e-9  # uses current capacity
    assert set(z[(0, 0)]) == {"id", "status", "projected_count_trend", "projected_count_persistence",
                              "projected_density_trend"}
    print("test_more_accurate_and_zone_fields: PASS")


def test_reset_rules_skips_gaps_and_restart():
    lp = LiveProjection()
    epoch0 = lp.epoch
    rng = np.random.default_rng(4)
    t = 0.0
    for _ in range(60):                    # frames skipped under load: irregular steps < max_gap
        t += float(rng.uniform(0.04, 0.6))
        lp.observe(t, {(0, 0): 3})
    assert lp.epoch == epoch0, "skipped frames must never reset the projection"
    scored_before = lp.scored
    assert scored_before > 0
    lp.observe(t + 2.5, {(0, 0): 3})       # long stall (> max_gap_s): gap rule, not a reset
    p = lp.payload(8)
    assert lp.epoch == epoch0 and p["zones"][0]["status"] == "insufficient_history"
    assert p["zones"][0]["projected_count_trend"] is None and p["scored"] >= scored_before
    lp.observe(1.0, {(0, 0): 3})           # time went backwards: video restarted
    assert lp.epoch == epoch0 + 1 and lp.scored == 0 and lp.payload(8)["mae_trend"] is None
    print("test_reset_rules_skips_gaps_and_restart: PASS")


# ------------------------------------------------------------------ live.py wiring
class _FakePipeline:
    """Stands in for CrowdSensePipeline: fixed per-zone counts, no model."""
    def __init__(self):
        self.zone_capacity, self.grid_rows, self.grid_cols = 8, 3, 3
        self.counterflow_zones, self.occlusion_fallback_flag = set(), False
        self.stage_time = {"track": 0.0, "flow": 0.0}
        self.tracker = SimpleNamespace(conf=0.35, imgsz=640)
        self.resets = []
        self.count = 3

    def reset(self, reset_tracker=True):
        self.resets.append(reset_tracker)

    def process_frame(self, frame, dt):
        cri = CRIEngine().compute(0.2, 0.0, 0.0, 0.0)
        return [], [(ZoneDensity(z, self.count, 1.0), cri) for z in ZONES]

    def annotate(self, *args, **kwargs):
        pass


def _fake_processor():
    from risk.alerts import AlertEngine
    from risk.smoothing import RiskSmoother
    from web.live import LiveProcessor
    import threading
    lp = LiveProcessor.__new__(LiveProcessor)   # skip __init__ (it would load YOLO)
    lp.pipeline = _FakePipeline()
    lp.smoother, lp.alert_engine = RiskSmoother(), AlertEngine()
    lp.projection = LiveProjection()
    lp.store = SimpleNamespace(add_event=lambda *a, **k: None, add_metric=lambda *a, **k: None)
    lp.process_width, lp.jpeg_quality = 960, 80
    lp._lock, lp._pending_source, lp._source = threading.Lock(), None, None
    lp._jpeg, lp._jpeg_seq = None, 0
    lp._state = {"running": False, "source": "fake", "error": None, "seq": 0}
    lp._reset_counters()
    return lp


def test_live_loop_resets_only_on_restart_and_source_change():
    lp = _fake_processor()
    src = SimpleNamespace(fps=FPS, raw="fake.mp4")
    frame = np.zeros((54, 96, 3), dtype=np.uint8)
    epoch0 = lp.projection.epoch
    seq = 0
    for i in range(0, 200, 3):             # every 3rd frame: frames skipped under load
        seq += 3
        lp._process(src, seq, 0, i / FPS, frame)
    st = lp.snapshot()
    assert lp.projection.epoch == epoch0, "frame skipping must not reset the projection"
    assert st["projection"]["scored"] > 0 and st["projection"]["mae_trend"] is not None
    assert all(z["status"] == "ok" for z in st["projection"]["zones"]) and len(st["projection"]["zones"]) == 9
    # Unchanged existing fields still present.
    for key in ("zones", "alert", "level", "people", "settings", "peak"):
        assert key in st
    # File loop / restart: gen changes, video time restarts at 0.
    lp._process(src, seq + 1, 1, 0.0, frame)
    p = lp.snapshot()["projection"]
    assert lp.projection.epoch == epoch0 + 1
    assert p["scored"] == 0 and p["mae_trend"] is None and p["more_accurate"] is None
    assert all(z["status"] == "insufficient_history" for z in p["zones"])
    assert False in lp.pipeline.resets      # loop kept the model (motion-only reset), as before
    # Real source change (here to a file that can't be opened): projection cleared immediately.
    lp._pending_source = str(Path(tempfile.gettempdir()) / "no_such_video_crowdsense.mp4")
    lp._open_pending()
    p = lp.snapshot()["projection"]
    assert lp.projection.epoch == epoch0 + 2
    assert p["zones"] == [] and p["scored"] == 0 and p["mae_trend"] is None
    print("test_live_loop_resets_only_on_restart_and_source_change: PASS")


# ------------------------------------------------------------------ endpoint
def test_api_projection_endpoint():
    try:
        from fastapi.testclient import TestClient
    except ImportError as exc:
        print(f"test_api_projection_endpoint: SKIP ({exc})")
        return
    import web.app as webapp

    sample = LiveProjection()
    for i in range(int(6 * FPS)):
        sample.observe(i / FPS, {(0, 0): 4, (1, 1): 1})
    payload = sample.payload(8)

    class FakeProcessor:
        snap = {"running": True, "source": "fake", "seq": 1, "projection": payload}

        def __init__(self, *a, **k): pass
        def start(self): pass
        def stop(self): pass
        def snapshot(self): return FakeProcessor.snap
        def latest_jpeg(self): return 0, None
        def settings(self): return {}

    real = webapp.LiveProcessor
    webapp.LiveProcessor = FakeProcessor
    try:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "x.mp4"
            video.write_bytes(b"")            # resolve_source only checks the file exists
            app = webapp.create_app(str(video), str(Path(tmp) / "t.db"))
            with TestClient(app) as client:
                r = client.get("/api/projection")
                assert r.status_code == 200 and r.json() == payload
                assert r.json()["more_accurate"] in ("persistence", "trend", "tie")
                assert client.get("/api/status").json()["projection"] == payload
                FakeProcessor.snap = {"running": False, "seq": 2}   # no projection yet
                r = client.get("/api/projection")
                assert r.status_code == 200 and r.json() == empty_payload()
                assert client.post("/api/projection").status_code == 405  # read-only
    finally:
        webapp.LiveProcessor = real
    print("test_api_projection_endpoint: PASS")


if __name__ == "__main__":
    test_payload_empty_before_data_and_after_reset()
    test_running_mae_matches_forecaster_stats()
    test_more_accurate_and_zone_fields()
    test_reset_rules_skips_gaps_and_restart()
    test_live_loop_resets_only_on_restart_and_source_change()
    test_api_projection_endpoint()
    print("\nAll web projection tests passed.")
