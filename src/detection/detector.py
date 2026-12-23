"""YOLOv8 person detection.

Thin wrapper around an Ultralytics YOLOv8 checkpoint, restricted to the
COCO "person" class. Deliberately does nothing else -- tracking, density,
and risk logic live in their own modules (see tracking/, density/, risk/).

Requires `ultralytics` + `torch` (see requirements.txt). The import is
lazy (inside __init__) so this file can still be imported / unit-tested
in environments that don't have torch installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np


# COCO class id for "person" -- the only class this project cares about.
PERSON_CLASS_ID = 0


@dataclass
class Detection:
    """One detected person in one frame, in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def as_int_box(self) -> tuple[int, int, int, int]:
        """Box coordinates rounded to int, e.g. for cv2.rectangle()."""
        return (int(round(self.x1)), int(round(self.y1)),
                int(round(self.x2)), int(round(self.y2)))


class PersonDetector:
    """Runs YOLOv8 inference on a single frame and returns person boxes."""

    def __init__(
        self,
        weights: str = "models/yolov8n.pt",
        conf: float = 0.35,
        device: Optional[str] = None,
    ) -> None:
        """
        Args:
            weights: path to a YOLOv8 .pt checkpoint.
            conf: minimum confidence to keep a detection.
            device: 'cpu', 'cuda', 'cuda:0', or None to let ultralytics pick.
        """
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
                "PersonDetector requires the 'ultralytics' package "
                "(and torch). Install with: pip install -r requirements.txt"
            ) from exc

        self.model = YOLO(str(weights_path))
        self.conf = conf
        self.device = device

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect people in a single BGR frame (as read by cv2.VideoCapture).

        Returns an empty list if nothing is found -- never raises for a
        frame with zero people.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections: List[Detection] = []
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append(Detection(x1, y1, x2, y2, conf))
        return detections