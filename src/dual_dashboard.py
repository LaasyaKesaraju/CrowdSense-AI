"""
CrowdSense AI - two live dashboards at once (one per dataset), side by side.

    python src/dual_dashboard.py
    -> open http://127.0.0.1:8080   (both dashboards side by side)
       http://127.0.0.1:8000        (left source on its own)
       http://127.0.0.1:8001        (right source on its own)

Defaults: left = videos/mall_dataset.mp4, right = videos/ucsd_ped2.mp4
(make them once with tools/make_dataset_videos.py). Any two sources work:
    python src/dual_dashboard.py --left videos/mall_counting.mp4 --right 0

Each side is a complete, independent dashboard: its own pipeline, tracker,
smoothing, alerts, projection and SQLite file (outputs/crowdsense_left.db,
outputs/crowdsense_right.db). Both share one CPU, so each analyses fewer
frames per second than a single dashboard would; frames that arrive while a
side is busy are skipped, as in the single dashboard.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402

from web.app import PROJECT_ROOT, create_app  # noqa: E402

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>CrowdSense AI - two sources</title>
<style>
 html,body{{margin:0;height:100%;background:#0f1726;font-family:Segoe UI,Arial,sans-serif;color:#e6edf7}}
 header{{display:flex;gap:24px;align-items:center;padding:8px 16px;font-size:15px}}
 header b{{font-size:17px}} header a{{color:#8fb8e8}}
 main{{display:flex;gap:8px;padding:0 8px 8px;height:calc(100% - 48px)}}
 section{{flex:1;display:flex;flex-direction:column;min-width:0}}
 h2{{margin:4px 4px 6px;font-size:15px;font-weight:600;color:#8fb8e8}}
 iframe{{flex:1;width:100%;border:1px solid #2a3a5c;border-radius:6px;background:#fff}}
</style></head><body>
<header><b>CrowdSense AI - two live sources</b>
<span>Each panel is a full, independent dashboard.</span>
<a href="http://{host}:{lport}" target="_blank">open left alone</a>
<a href="http://{host}:{rport}" target="_blank">open right alone</a></header>
<main>
<section><h2>Left: {lname}</h2><iframe src="http://{host}:{lport}/"></iframe></section>
<section><h2>Right: {rname}</h2><iframe src="http://{host}:{rport}/"></iframe></section>
</main></body></html>"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--left", default="videos/mall_dataset.mp4")
    p.add_argument("--right", default="videos/ucsd_ped2.mp4")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--left-port", type=int, default=8000)
    p.add_argument("--right-port", type=int, default=8001)
    p.add_argument("--page-port", type=int, default=8080)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640, help="480 is faster on a slow CPU")
    p.add_argument("--zone-capacity", type=int, default=8)
    return p.parse_args()


async def serve_all(servers):
    await asyncio.gather(*(s.serve() for s in servers))


def main() -> int:
    a = parse_args()
    out = PROJECT_ROOT / "outputs"
    out.mkdir(exist_ok=True)
    common = dict(conf=a.conf, imgsz=a.imgsz, zone_capacity=a.zone_capacity)
    try:
        left = create_app(a.left, str(out / "crowdsense_left.db"), **common)
        right = create_app(a.right, str(out / "crowdsense_right.db"), **common)
    except Exception as exc:
        detail = getattr(exc, "detail", None) or exc
        print(f"ERROR: {detail}", file=sys.stderr)
        if "not found" in str(detail):
            print("Make the dataset videos first:  python tools/make_dataset_videos.py --mall mall_dataset "
                  "--ucsd UCSD_Anomaly_Dataset/UCSD_Anomaly_Dataset.v1p2/UCSDped2/Test", file=sys.stderr)
        return 1

    host_shown = "127.0.0.1" if a.host == "0.0.0.0" else a.host
    page = FastAPI(title="CrowdSense AI - two sources")
    html = PAGE.format(host=host_shown, lport=a.left_port, rport=a.right_port,
                       lname=os.path.basename(a.left), rname=os.path.basename(a.right))

    @page.get("/", response_class=HTMLResponse)
    def index():
        return html

    servers = [uvicorn.Server(uvicorn.Config(app, host=a.host, port=port, log_level="warning",
                                             timeout_graceful_shutdown=2))
               for app, port in ((left, a.left_port), (right, a.right_port), (page, a.page_port))]
    print(f"Both dashboards:  http://{host_shown}:{a.page_port}")
    print(f"  left  ({a.left}):  http://{host_shown}:{a.left_port}")
    print(f"  right ({a.right}): http://{host_shown}:{a.right_port}")
    print("Press Ctrl+C to stop.")
    try:
        asyncio.run(serve_all(servers))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
