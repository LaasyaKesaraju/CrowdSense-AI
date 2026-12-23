"""
Step 6b tests: dashboard display logic and the /api/info endpoint.

The pure display functions in src/web/static/index.html (between the
"ui-logic:begin" / "ui-logic:end" markers) are run with Node.js; the test is
skipped cleanly if `node` is not installed.

    python tests/test_ui_logic.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

INDEX = ROOT / "src" / "web" / "static" / "index.html"

JS_CASES = r"""
const ok = (zones, scored, more) => ({horizon_s: 2, scored, more_accurate: more, zones});
const out = {
  zone_insufficient: zoneProjectionLine(ok([{id: [0, 1], status: "insufficient_history",
                                            projected_count_trend: 3.0}], 0, null), [0, 1]),
  zone_ok: zoneProjectionLine(ok([{id: [0, 1], status: "ok", projected_count_trend: 3.04}], 0, null), [0, 1]),
  zone_missing: zoneProjectionLine(ok([], 0, null), [2, 2]),
  zone_no_payload: zoneProjectionLine(undefined, [0, 0]),
  verdict_none: verdictText(ok([], 0, null)),
  verdict_49: verdictText(ok([], 49, "persistence")),
  verdict_50: verdictText(ok([], 50, "persistence")),
  verdict_trend: verdictText(ok([], 300, "trend")),
  verdict_tie: verdictText(ok([], 300, "tie")),
  verdict_no_payload: verdictText(undefined),
  label_path: alertLogLabel("outputs/final_smoke.db"),
  label_none: alertLogLabel(undefined),
};
console.log(JSON.stringify(out));
"""


def _run_ui_logic():
    node = shutil.which("node")
    if node is None:
        return None
    html = INDEX.read_text(encoding="utf-8")
    begin, end = "// ---- ui-logic:begin", "// ---- ui-logic:end"
    assert html.count(begin) == 1 and html.count(end) == 1, "ui-logic markers missing or duplicated"
    after_begin = html.split(begin, 1)[1]
    block = after_begin.split("\n", 1)[1].split(end, 1)[0]  # skip the rest of the marker's comment line
    with tempfile.TemporaryDirectory() as tmp:
        js = Path(tmp) / "ui_logic_test.js"
        js.write_text(block + "\n" + JS_CASES, encoding="utf-8")
        # Node writes UTF-8; don't let Windows decode it with the locale codepage (cp1252).
        res = subprocess.run([node, str(js)], capture_output=True, encoding="utf-8", timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_zone_projection_display():
    r = _run_ui_logic()
    if r is None:
        print("test_zone_projection_display: SKIP (node not installed)")
        return
    # status != ok never shows a number, even if a value were present in the payload
    assert r["zone_insufficient"] == "insufficient history", r["zone_insufficient"]
    assert r["zone_ok"] == "trend proj. (2 s, exp.): 3.0", r["zone_ok"]
    assert r["zone_missing"] == "trend proj. (2 s, exp.): —"      # after a reset: no stale value
    assert r["zone_no_payload"] == "trend proj. (2 s, exp.): —"
    print("test_zone_projection_display: PASS")


def test_verdict_needs_50_scored():
    r = _run_ui_logic()
    if r is None:
        print("test_verdict_needs_50_scored: SKIP (node not installed)")
        return
    assert r["verdict_none"] == "Not enough scored projections yet (0/50)"
    assert r["verdict_49"] == "Not enough scored projections yet (49/50)"
    assert r["verdict_50"] == "Baseline (no change) is currently more accurate"
    assert r["verdict_trend"] == "Linear trend is currently more accurate"
    assert r["verdict_tie"] == "Both methods are equally accurate so far"
    assert r["verdict_no_payload"] == "Not enough scored projections yet (0/50)"
    print("test_verdict_needs_50_scored: PASS")


def test_alert_log_label():
    r = _run_ui_logic()
    if r is None:
        print("test_alert_log_label: SKIP (node not installed)")
        return
    assert r["label_path"] == "every change of alert level, saved in outputs/final_smoke.db"
    assert "crowdsense.db" not in r["label_none"]  # no hard-coded path any more
    html = INDEX.read_text(encoding="utf-8")
    assert "saved in outputs/crowdsense.db" not in html
    print("test_alert_log_label: PASS")


def test_api_info_reports_db_path():
    try:
        from fastapi.testclient import TestClient
    except ImportError as exc:
        print(f"test_api_info_reports_db_path: SKIP ({exc})")
        return
    import web.app as webapp

    class FakeProcessor:
        def __init__(self, *a, **k): pass
        def start(self): pass
        def stop(self): pass
        def snapshot(self): return {"running": False, "seq": 0}
        def latest_jpeg(self): return 0, None
        def settings(self): return {}

    real = webapp.LiveProcessor
    webapp.LiveProcessor = FakeProcessor
    try:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "x.mp4"
            video.write_bytes(b"")
            db = Path(tmp) / "custom_test.db"
            with TestClient(webapp.create_app(str(video), str(db))) as client:
                r = client.get("/api/info")
                assert r.status_code == 200
                assert Path(r.json()["db_path"]).resolve() == db.resolve()  # outside the project: full path
                assert client.post("/api/info").status_code == 405           # read-only
        # Inside the project the path is shown relative to the project root.
        assert webapp.display_source(str(ROOT / "outputs" / "final_smoke.db")) == "outputs/final_smoke.db"
    finally:
        webapp.LiveProcessor = real
    print("test_api_info_reports_db_path: PASS")


if __name__ == "__main__":
    test_zone_projection_display()
    test_verdict_needs_50_scored()
    test_alert_log_label()
    test_api_info_reports_db_path()
    print("\nAll UI logic tests passed.")
