"""
Short-horizon projected density per zone (baseline).

WHAT THIS IS
  A projection of each grid zone's PERSON COUNT, and of its projected density
  (density_norm = count / zone_capacity, capped at 1), H seconds ahead in
  video time.

WHAT THIS IS NOT
  It does not project the CRI, flow, speed or any risk level. It is not a
  stampede or risk predictor. It extrapolates recent person counts.

Two methods, always evaluated on the SAME projections (paired comparison):
  persistence  projection = last observed count
  trend        least-squares slope of count vs time over the last W seconds;
               projection = last observed count + slope * H, clamped to >= 0

A projection is only made when there is enough recent history
(status "ok"); otherwise status is "insufficient_history" and NO value is
produced for either method:
  - fewer than min_points observations inside the window, or
  - the observations span less than W / 2, or
  - the largest gap between consecutive observations exceeds max_gap_s.

No look-ahead: a projection created at time t uses only observations with
time <= t, and observations must arrive in non-decreasing time order.

Scoring (online, no look-ahead): each "ok" projection is stored with its
target time t + H. It is scored exactly once, by the first observation of the
same zone at or after the target time:
  - if that observation is within score_tolerance_s of the target, the
    absolute error of each method vs the observed count is recorded ("scored");
  - if the first observation at/after the target is later than that
    (e.g. a gap in the data), it is marked "unscored".
Projections whose target lies after the last observation stay "pending".

Default parameters (all configurable):
  horizon_s = 2.0      short horizon: zone counts in a 3x3 grid change over a
                       few seconds, and the test clip (mall_counting.mp4) is only
                       ~13.6 s long, so longer horizons leave few scorable
                       projections.
  window_s = 4.0       2 x H, so the slope is fitted over more time than it is
                       extrapolated.
  min_points = 5       smallest sample for a slope that isn't dominated by a
                       single noisy frame.
  max_gap_s = 1.0      half of H; a longer gap means the recent history is
                       stale (e.g. the live dashboard stalled).
  score_tolerance_s = 0.5
                       a quarter of H; covers frame stride and irregular
                       processing without scoring against a much later value.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Hashable, List, Optional, Tuple

import numpy as np

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient_history"

OUTCOME_PENDING = "pending"
OUTCOME_SCORED = "scored"
OUTCOME_UNSCORED = "unscored"

METHODS = ("persistence", "trend")

# Times are floats derived from frame_index / fps; allow tiny rounding error
# when testing "at or after the target time".
_TIME_EPS = 1e-9


@dataclass
class ProjectionConfig:
    horizon_s: float = 2.0
    window_s: float = 4.0
    min_points: int = 5
    max_gap_s: float = 1.0
    score_tolerance_s: float = 0.5
    zone_capacity: int = 8  # only used to express counts as projected density

    def __post_init__(self):
        if self.horizon_s <= 0 or self.window_s <= 0 or self.max_gap_s <= 0:
            raise ValueError("horizon_s, window_s and max_gap_s must be > 0")
        if self.min_points < 2:
            raise ValueError("min_points must be >= 2 to fit a slope")
        if self.score_tolerance_s < 0 or self.zone_capacity < 1:
            raise ValueError("score_tolerance_s must be >= 0 and zone_capacity >= 1")


@dataclass
class Projection:
    """One projection for one zone, created at created_t for target_t."""
    zone: Hashable
    created_t: float
    target_t: float
    status: str                      # STATUS_OK or STATUS_INSUFFICIENT
    last_count: float
    n_points: int
    persistence: Optional[float] = None   # projected count (None unless status ok)
    trend: Optional[float] = None
    slope_per_s: Optional[float] = None
    zone_capacity: int = 8
    # Filled in by scoring:
    outcome: Optional[str] = None    # None for insufficient_history; else pending/scored/unscored
    observed: Optional[float] = None
    observed_t: Optional[float] = None
    abs_err: Dict[str, float] = field(default_factory=dict)

    def projected_density(self, method: str) -> Optional[float]:
        """Projected density_norm = projected count / zone_capacity, capped at 1."""
        v = getattr(self, method)
        return None if v is None else min(v / self.zone_capacity, 1.0)


def fit_trend(times: List[float], counts: List[float]) -> float:
    """Least-squares slope (counts per second). Requires >= 2 distinct times."""
    t = np.asarray(times, dtype=float)
    c = np.asarray(counts, dtype=float)
    tm = t - t.mean()
    denom = float(np.dot(tm, tm))
    if denom <= 0:
        raise ValueError("need at least two distinct observation times")
    return float(np.dot(tm, c - c.mean()) / denom)


class DensityProjector:
    """Per-zone short-horizon projection with online scoring.

    Feed observations in video-time order with observe() / observe_frame().
    """

    def __init__(self, config: Optional[ProjectionConfig] = None):
        self.cfg = config or ProjectionConfig()
        self._history: Dict[Hashable, Deque[Tuple[float, float]]] = defaultdict(deque)
        self._pending: Dict[Hashable, Deque[Projection]] = defaultdict(deque)
        self._last_t: Dict[Hashable, float] = {}
        self.projections: List[Projection] = []   # every projection made, in order

    # ------------------------------------------------------------ observing
    def observe(self, zone: Hashable, t: float, count: float) -> Projection:
        """Record zone's count at video time t; returns the projection made at t."""
        if not math.isfinite(t) or count is None or count < 0:
            raise ValueError(f"invalid observation t={t!r} count={count!r}")
        last = self._last_t.get(zone)
        if last is not None and t < last:
            raise ValueError(f"observations must be in time order (zone {zone}: {t} < {last})")
        self._last_t[zone] = t

        # 1) Score this zone's projections whose target time has now been reached.
        #    Done before this observation is used for anything else.
        self._score_pending(zone, t, float(count))

        # 2) Update the history window (observations with time <= t only).
        hist = self._history[zone]
        hist.append((t, float(count)))
        while hist and hist[0][0] < t - self.cfg.window_s - _TIME_EPS:
            hist.popleft()

        # 3) Project from that window.
        proj = self._project(zone, t, float(count), list(hist))
        self.projections.append(proj)
        if proj.status == STATUS_OK:
            proj.outcome = OUTCOME_PENDING
            self._pending[zone].append(proj)
        return proj

    def observe_frame(self, t: float, counts: Dict[Hashable, float]) -> Dict[Hashable, Projection]:
        """Observe several zones at the same video time."""
        return {zone: self.observe(zone, t, c) for zone, c in counts.items()}

    # ------------------------------------------------------------ internals
    def _project(self, zone, t, count, hist) -> Projection:
        cfg = self.cfg
        base = dict(zone=zone, created_t=t, target_t=t + cfg.horizon_s, last_count=count,
                    n_points=len(hist), zone_capacity=cfg.zone_capacity)
        times = [h[0] for h in hist]
        span = times[-1] - times[0] if times else 0.0
        max_gap = max((b - a for a, b in zip(times, times[1:])), default=0.0)
        if (len(hist) < cfg.min_points or span < cfg.window_s / 2 - _TIME_EPS
                or max_gap > cfg.max_gap_s + _TIME_EPS):
            return Projection(status=STATUS_INSUFFICIENT, **base)
        slope = fit_trend(times, [h[1] for h in hist])
        return Projection(status=STATUS_OK, persistence=count,
                          trend=max(count + slope * cfg.horizon_s, 0.0),
                          slope_per_s=slope, **base)

    def _score_pending(self, zone, t, count):
        pend = self._pending[zone]
        # Same horizon for every projection -> targets are in creation order.
        while pend and t >= pend[0].target_t - _TIME_EPS:
            p = pend.popleft()
            if t - p.target_t <= self.cfg.score_tolerance_s + _TIME_EPS:
                p.outcome, p.observed, p.observed_t = OUTCOME_SCORED, count, t
                p.abs_err = {m: abs(getattr(p, m) - count) for m in METHODS}
            else:
                p.outcome = OUTCOME_UNSCORED

    # ------------------------------------------------------------ results
    def stats(self) -> dict:
        """Counts of each status/outcome and MAE per method, overall and per zone.
        MAE is over SCORED projections only (same set for both methods)."""
        def summarise(projs):
            scored = [p for p in projs if p.outcome == OUTCOME_SCORED]
            out = {
                "projections": len(projs),
                "insufficient_history": sum(p.status == STATUS_INSUFFICIENT for p in projs),
                "scored": len(scored),
                "unscored": sum(p.outcome == OUTCOME_UNSCORED for p in projs),
                "pending": sum(p.outcome == OUTCOME_PENDING for p in projs),
            }
            for m in METHODS:
                out[f"mae_{m}"] = (sum(p.abs_err[m] for p in scored) / len(scored)) if scored else None
            return out

        by_zone = defaultdict(list)
        for p in self.projections:
            by_zone[p.zone].append(p)
        return {"overall": summarise(self.projections),
                "per_zone": {z: summarise(ps) for z, ps in sorted(by_zone.items(), key=lambda kv: str(kv[0]))}}
