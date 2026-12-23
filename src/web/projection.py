"""
Live wrapper around prediction.forecast.DensityProjector for the dashboard.

Projected person count only; not a risk or stampede prediction. The
forecaster's maths and defaults (H = 2 s, W = 4 s, min_points = 5,
max_gap_s = 1 s, score tolerance 0.5 s) are used unchanged.

What this wrapper adds:
  * reset() for a real source change or video restart/loop. It is NEVER
    called because frames were skipped: skipped frames just leave gaps in the
    observation times, and the forecaster's gap rule reports
    "insufficient_history" when a gap exceeds max_gap_s.
  * Running MAE kept as incremental sums over resolved projections, so the
    cost per frame stays constant in a long live session. The forecaster's
    own `projections` history list is cleared after each frame to bound
    memory; scoring is unaffected because the forecaster scores from its
    separate per-zone pending queues.
  * payload(): the JSON-ready dict the dashboard shows. Before anything has
    been projected or scored (e.g. right after a reset) values are None,
    never 0 or values from a previous video.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, Hashable, Optional

from prediction.forecast import (METHODS, OUTCOME_PENDING, OUTCOME_SCORED, OUTCOME_UNSCORED, STATUS_OK,
                                 DensityProjector, ProjectionConfig)

NOTE = "Projected person count only; not a risk or stampede prediction."
MAE_BASIS = "measured against this video's tracked counts, not ground truth"


def _round(v: Optional[float], nd: int = 3) -> Optional[float]:
    return None if v is None else round(float(v), nd)


def empty_payload(config: Optional[ProjectionConfig] = None, epoch: int = 0) -> dict:
    """Payload with no projections and no scores (before the first frame / after a reset)."""
    cfg = config or ProjectionConfig()
    return {"horizon_s": cfg.horizon_s, "window_s": cfg.window_s, "epoch": epoch,
            "zones": [], "scored": 0, "unscored": 0,
            "mae_trend": None, "mae_persistence": None, "more_accurate": None,
            "mae_basis": MAE_BASIS, "note": NOTE}


class LiveProjection:
    def __init__(self, config: Optional[ProjectionConfig] = None):
        self.cfg = config or ProjectionConfig()
        self.epoch = 0
        self.last_reset_reason: Optional[str] = None
        self.reset(reason="start")

    def reset(self, reason: str = "reset") -> None:
        """Forget all history, pending projections and scores (new source / video restart)."""
        self._projector = DensityProjector(self.cfg)
        self._awaiting: Dict[Hashable, deque] = defaultdict(deque)  # zone -> unresolved "ok" projections
        self._latest: Dict[Hashable, object] = {}
        self._err_sum = {m: 0.0 for m in METHODS}
        self.scored = 0
        self.unscored = 0
        self._last_t: Optional[float] = None
        self.epoch += 1
        self.last_reset_reason = reason

    def observe(self, t: float, counts: Dict[Hashable, float]) -> None:
        """Feed one analysed frame: per-zone counts at video time t."""
        if self._last_t is not None and t < self._last_t:
            # Time went backwards: the video restarted. (Normally the caller
            # resets first on a loop; this is a safety net.)
            self.reset(reason="video time went backwards (restart)")
        self._last_t = t
        self._latest = self._projector.observe_frame(t, counts)
        for zone, p in self._latest.items():
            if p.status == STATUS_OK:
                self._awaiting[zone].append(p)
            # Harvest this zone's projections that have now been resolved.
            q = self._awaiting[zone]
            while q and q[0].outcome != OUTCOME_PENDING:
                done = q.popleft()
                if done.outcome == OUTCOME_SCORED:
                    self.scored += 1
                    for m in METHODS:
                        self._err_sum[m] += done.abs_err[m]
                elif done.outcome == OUTCOME_UNSCORED:
                    self.unscored += 1
        self._projector.projections.clear()  # bound memory; see module docstring

    def mae(self, method: str) -> Optional[float]:
        return self._err_sum[method] / self.scored if self.scored else None

    def payload(self, zone_capacity: int) -> dict:
        """zone_capacity: the CURRENT live zone capacity, so projected density
        matches the observed density shown next to it."""
        cap = max(1, int(zone_capacity))
        out = empty_payload(self.cfg, self.epoch)
        zones = []
        for zone in sorted(self._latest):
            p = self._latest[zone]
            ok = p.status == STATUS_OK
            zones.append({
                "id": list(zone),
                "status": p.status,
                "projected_count_trend": _round(p.trend) if ok else None,
                "projected_count_persistence": _round(p.persistence) if ok else None,
                "projected_density_trend": _round(min(p.trend / cap, 1.0)) if ok else None,
            })
        out["zones"] = zones
        out["scored"], out["unscored"] = self.scored, self.unscored
        mt, mp = self.mae("trend"), self.mae("persistence")
        out["mae_trend"], out["mae_persistence"] = _round(mt), _round(mp)
        if self.scored:
            out["more_accurate"] = "persistence" if mp < mt else "trend" if mt < mp else "tie"
        return out
