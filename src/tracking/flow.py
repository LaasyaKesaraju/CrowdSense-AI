"""
Lightweight optical-flow coherence signal (Farneback) for CrowdSense AI.

Used to derive the flow-conflict term for the CRI: high coherence means
the crowd is moving in a consistent direction; low coherence / opposing
vectors within a zone signal congestion or counter-flow risk.
"""
import cv2
import numpy as np


class FlowCoherenceEstimator:
    def __init__(self, max_width: int = None):
        """max_width: if set, flow is computed on a frame downscaled to this
        width (much faster) and the field is resized back to full frame size,
        with vectors rescaled to full-resolution pixels. None = full res."""
        self.max_width = max_width
        self._prev_gray = None

    def reset(self):
        self._prev_gray = None

    def compute_flow(self, frame: np.ndarray) -> np.ndarray:
        """Returns a dense flow field (H, W, 2) or None on the first frame."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = 1.0
        if self.max_width and w > self.max_width:
            scale = self.max_width / w
            gray = cv2.resize(gray, (self.max_width, max(1, int(round(h * scale)))),
                              interpolation=cv2.INTER_AREA)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return None
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        self._prev_gray = gray
        if scale != 1.0:
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / scale
        return flow

    @staticmethod
    def zone_coherence(flow: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
        """Circular-mean-based coherence in [0, 1] for a zone's flow vectors.
        1.0 = all vectors point the same way; 0.0 = fully incoherent."""
        region = flow[y1:y2, x1:x2]
        if region.size == 0:
            return 1.0
        vx, vy = region[..., 0], region[..., 1]
        mag = np.sqrt(vx ** 2 + vy ** 2)
        if mag.sum() < 1e-6:
            return 1.0  # no motion -> treat as coherent/stationary
        mean_vx = np.sum(vx) / (vx.size)
        mean_vy = np.sum(vy) / (vy.size)
        mean_mag = np.hypot(mean_vx, mean_vy)
        avg_individual_mag = mag.mean()
        return float(mean_mag / avg_individual_mag) if avg_individual_mag > 1e-6 else 1.0

    @staticmethod
    def flow_conflict_score(coherence: float) -> float:
        """Inverse of coherence, normalized to [0, 1] for use as a CRI term."""
        return float(min(max(1.0 - coherence, 0.0), 1.0))
