"""Multi-person tracking via ByteTrack.

Uses Ultralytics' built-in `.track()` (YOLOv8 detection + ByteTrack
association in one call) rather than a separate hand-rolled ByteTrack
implementation -- this matches the technology-stack decision recorded in
the project docs. This module is a thin, typed wrapper so the rest of the
codebase (prototype.py, pipeline.py) never has to touch ultralytics
objects directly.

Requires `ultralytics` + `torch`. Import is lazy so this file can be
imported / inspected in environments without them installed.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


PERSON_CLASS_ID = 0  # COCO "person"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Project-local ByteTrack config (same values as the ultralytics 8.4.138 stock file).
DEFAULT_TRACKER_CFG = PROJECT_ROOT / "configs" / "crowdsense_bytetrack.yaml"
STOCK_TRACKER_CFG = "bytetrack.yaml"  # resolved by ultralytics from its own package


def _is_stock_tracker_name(name: str) -> bool:
    """True for a bare file name shipped in ultralytics/cfg/trackers/."""
    if Path(name).name != name or not name.endswith((".yaml", ".yml")):
        return False
    try:
        import ultralytics
    except ImportError:  # can't check; trust well-known names
        return name in {"bytetrack.yaml", "botsort.yaml"}
    return (Path(ultralytics.__file__).parent / "cfg" / "trackers" / name).is_file()


def resolve_tracker_cfg(cfg: Optional[str] = None) -> Tuple[str, str]:
    """Resolve the tracker config to pass to ultralytics' ``track(tracker=...)``.

    Returns ``(cfg_for_ultralytics, source)`` where source is one of
    ``"project"`` (configs/crowdsense_bytetrack.yaml), ``"stock"`` (a bare
    name shipped with ultralytics, e.g. "bytetrack.yaml"), ``"custom"`` (an
    existing file path) or ``"fallback"`` (requested file missing -> stock
    bytetrack.yaml, with a warning on stderr).

    None -> the project config. Relative paths are tried against the
    current directory, then the project root.
    """
    if cfg is None:
        if DEFAULT_TRACKER_CFG.is_file():
            return str(DEFAULT_TRACKER_CFG), "project"
        print(f"WARNING: project tracker config not found at {DEFAULT_TRACKER_CFG}; "
              f"falling back to stock ultralytics '{STOCK_TRACKER_CFG}'.", file=sys.stderr)
        return STOCK_TRACKER_CFG, "fallback"

    path = Path(cfg)
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, PROJECT_ROOT / path]
    candidates = list(dict.fromkeys(c.resolve() for c in candidates))  # drop duplicates (cwd == root)
    for c in candidates:
        if c.is_file():
            resolved = c.resolve()
            return str(resolved), "project" if resolved == DEFAULT_TRACKER_CFG.resolve() else "custom"
    if _is_stock_tracker_name(cfg):
        return cfg, "stock"
    print(f"WARNING: tracker config '{cfg}' not found (tried: {', '.join(str(c) for c in candidates)}); "
          f"falling back to stock ultralytics '{STOCK_TRACKER_CFG}'.", file=sys.stderr)
    return STOCK_TRACKER_CFG, "fallback"


@dataclass
class TrackedPerson:
    """One tracked person in one frame."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_int_box(self) -> tuple[int, int, int, int]:
        return (int(round(self.x1)), int(round(self.y1)),
                int(round(self.x2)), int(round(self.y2)))


class PersonTracker:
    """Wraps `YOLO(...).track(..., tracker=<ByteTrack yaml>, persist=True)`.

    Call `track_frame()` once per frame, in video order. Ultralytics keeps
    ByteTrack's internal state (track history, Kalman filters, etc.)
    attached to the predictor between calls as long as `persist=True`, so
    track IDs stay stable across frames without you managing any state
    here.

    Settings (all explicit):
      conf        detector confidence; YOLO drops boxes below it BEFORE tracking
      tracker_cfg ByteTrack yaml; None = configs/crowdsense_bytetrack.yaml
                  (see resolve_tracker_cfg)
      imgsz       YOLO input size

    Diagnostics, updated by every track_frame() call:
      last_detection_count  person detections YOLO produced (after conf/NMS)
      last_untracked_count  of those, how many were returned without a track
                            ID and therefore dropped; None if it could not
                            be measured
    """

    def __init__(
        self,
        weights: str = "models/yolov8n.pt",
        conf: float = 0.35,
        tracker_cfg: Optional[str] = None,
        device: Optional[str] = None,
        imgsz: int = 640,
    ) -> None:
        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"YOLOv8 checkpoint not found at '{weights}'. "
                "Place your checkpoint at models/yolov8n.pt or pass "
                "--weights to point at another one."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "PersonTracker requires the 'ultralytics' package "
                "(and torch). Install with: pip install -r requirements.txt"
            ) from exc

        self.conf = conf
        self.tracker_cfg, self.tracker_cfg_source = resolve_tracker_cfg(tracker_cfg)
        self.device = device
        self.imgsz = imgsz  # YOLO input size; smaller (e.g. 480) = faster, less accurate
        self._weights_path = str(weights_path)
        self.last_detection_count: Optional[int] = None
        self.last_untracked_count: Optional[int] = None
        self._load_model(YOLO)

    def _load_model(self, yolo_cls) -> None:
        self.model = yolo_cls(self._weights_path)
        self._raw_det_count: Optional[int] = None
        self._counter_order_ok: Optional[bool] = None  # checked on the first track() call
        # Count YOLO's person detections BEFORE ByteTrack filters them. In
        # ultralytics 8.4.138 the tracking hook (registered on the first
        # .track() call) replaces each result with only the tracked boxes, so
        # this callback must run before it; it is appended now, i.e. first.
        # No extra inference: it only reads the boxes YOLO already produced.
        self.model.add_callback("on_predict_postprocess_end", self._count_raw_detections)

    def _count_raw_detections(self, predictor) -> None:
        self._raw_det_count = sum(0 if r.boxes is None else len(r.boxes) for r in predictor.results)

    def _check_counter_order(self) -> bool:
        """The counter is only valid if it runs before ultralytics' tracking hook
        (identified by its module: ultralytics' default no-op callback has the same name)."""
        ours = theirs = None
        for i, cb in enumerate(self.model.callbacks.get("on_predict_postprocess_end", [])):
            if cb == self._count_raw_detections:
                ours = i
            elif getattr(getattr(cb, "func", cb), "__module__", "") == "ultralytics.trackers.track":
                theirs = i
        return ours is not None and theirs is not None and ours < theirs

    def track_frame(self, frame: np.ndarray) -> List[TrackedPerson]:
        """Run detection + ByteTrack association on a single BGR frame.

        Detections without a confirmed track ID are dropped from the result
        -- callers only see people with a stable ID. In ultralytics 8.4.138 a
        new track is confirmed only when it is matched again on the next
        frame (except on frame 1), so a person seen for a single frame is
        never returned. How many were dropped this frame is in
        ``last_untracked_count``.
        """
        self._raw_det_count = None
        results = self.model.track(
            source=frame,
            conf=self.conf,
            classes=[PERSON_CLASS_ID],
            tracker=self.tracker_cfg,
            persist=True,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False,
        )
        if self._counter_order_ok is None:
            self._counter_order_ok = self._check_counter_order()
            if not self._counter_order_ok:
                print("WARNING: could not hook the raw-detection counter before ultralytics' "
                      "tracking step; untracked-detection counts will be unavailable (None).",
                      file=sys.stderr)

        people = self._to_people(results)
        if self._counter_order_ok and self._raw_det_count is not None:
            self.last_detection_count = self._raw_det_count
            self.last_untracked_count = self._raw_det_count - len(people)
        else:
            self.last_detection_count = self.last_untracked_count = None
        return people

    @staticmethod
    def _to_people(results) -> List[TrackedPerson]:
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return []

        track_ids = boxes.id.tolist()
        people: List[TrackedPerson] = []
        for box, tid in zip(boxes, track_ids):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            people.append(TrackedPerson(int(tid), x1, y1, x2, y2, conf))
        return people

    def reset(self) -> None:
        """Clear ByteTrack's internal state.

        Call this between separate video sources (e.g. switching from one
        clip to another in the same process) so old track IDs from the
        previous video don't leak into the new one. Re-instantiating the
        model is the simplest reliable way to do this with ultralytics.
        """
        # Keep the dependency lazy here as well as in ``__init__``.  Using
        # dynamic import avoids requiring ultralytics merely to inspect or
        # import this module.
        from importlib import import_module

        yolo = getattr(import_module("ultralytics"), "YOLO")
        self._load_model(yolo)  # re-installs the detection counter on the new model