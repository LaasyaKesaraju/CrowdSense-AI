"""
Density estimation for CrowdSense AI.

Two-regime design (per architecture doc v2):
  - Sparse crowds: count YOLO/tracker detections per zone (this module).
  - Heavy occlusion: fall back to a density-map CNN (CSRNet-style), which
    estimates a continuous density surface instead of counting boxes.
    See csrnet_stub.py for the interface this would plug into.
"""
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class ZoneDensity:
    zone_id: Tuple[int, int]  # (row, col) grid cell
    count: int
    area_px: float

    @property
    def density(self) -> float:
        return self.count / self.area_px if self.area_px > 0 else 0.0


class GridDensityEstimator:
    """Divides the frame into a grid and counts person-centers per cell."""

    def __init__(self, frame_width: int, frame_height: int, rows: int = 3, cols: int = 3):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.rows = rows
        self.cols = cols
        self.cell_w = frame_width / cols
        self.cell_h = frame_height / rows

    def estimate(self, centers: List[Tuple[float, float]]) -> List[ZoneDensity]:
        grid_counts = np.zeros((self.rows, self.cols), dtype=int)
        for (cx, cy) in centers:
            col = min(int(cx // self.cell_w), self.cols - 1)
            row = min(int(cy // self.cell_h), self.rows - 1)
            if 0 <= row < self.rows and 0 <= col < self.cols:
                grid_counts[row, col] += 1

        zone_area = self.cell_w * self.cell_h
        zones = []
        for r in range(self.rows):
            for c in range(self.cols):
                zones.append(ZoneDensity((r, c), int(grid_counts[r, c]), zone_area))
        return zones

    def should_use_density_map_fallback(self, centers: List[Tuple[float, float]],
                                          occlusion_count_threshold: int = 40) -> bool:
        """Heuristic trigger for switching to the CSRNet-style regime when
        detection-based counting becomes unreliable (very dense crowds)."""
        return len(centers) >= occlusion_count_threshold
