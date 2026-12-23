"""
Temporal smoothing + hysteresis for live CRI output.

Per-frame CRI is noisy (a detection blinking in or out, one jittery flow
frame), so a raw per-frame alert level flickers. For live use this module:

  1. Smooths each zone's four CRI contributions with a time-based EMA
     (time constant `tau_s`).
  2. Applies hysteresis to the frame-level alert state: escalating needs the
     higher state to persist for `up_s` seconds, de-escalating needs the
     lower state for `down_s` seconds (fast to warn, slow to stand down).

Both are measured in seconds, not frames, so behaviour is the same on a fast
GPU and a slow CPU. Still rule-based and explainable: the smoothed
contributions sum to the smoothed score exactly as in risk.cri.
"""
import math
from dataclasses import replace
from typing import Dict, List, Tuple

from .cri import CRIBreakdown, CRIEngine, RiskState

_ORDER = [RiskState.NORMAL, RiskState.MODERATE, RiskState.DENSE, RiskState.RISKY]


class RiskSmoother:
    def __init__(self, tau_s: float = 1.0, up_s: float = 0.5, down_s: float = 5.0):
        self.tau_s = tau_s
        self.up_s = up_s
        self.down_s = down_s
        self.reset()

    def reset(self):
        self._ema: Dict[tuple, Tuple[float, float, float, float]] = {}
        self.stable_state = RiskState.NORMAL
        self._candidate = None
        self._candidate_s = 0.0

    def update(self, results: List[tuple], dt: float):
        """results: [(ZoneDensity, CRIBreakdown), ...] from
        CrowdSensePipeline.process_frame; dt: seconds since the last update.

        Returns (smoothed_results, worst_zone, worst_breakdown) where
        worst_breakdown.state is the hysteresis-stabilised frame-level state.
        """
        dt = max(dt, 0.0)
        alpha = 1.0 if dt == 0 else 1.0 - math.exp(-dt / self.tau_s)
        smoothed = []
        for zone, cri in results:
            raw = (cri.density_contrib, cri.flow_conflict_contrib,
                   cri.speed_contrib, cri.gradient_contrib)
            prev = self._ema.get(zone.zone_id)
            vals = raw if prev is None else tuple(p + alpha * (r - p) for p, r in zip(prev, raw))
            self._ema[zone.zone_id] = vals
            score = sum(vals)
            smoothed.append((zone, CRIBreakdown(score, CRIEngine.classify(score), *vals)))

        worst_zone, worst = max(smoothed, key=lambda r: r[1].score)  # ties -> first zone
        self._step_hysteresis(worst.state, dt)
        return smoothed, worst_zone, replace(worst, state=self.stable_state)

    def _step_hysteresis(self, state: RiskState, dt: float):
        if state == self.stable_state:
            self._candidate, self._candidate_s = None, 0.0
            return
        if state != self._candidate:
            # A new candidate starts counting from this update.
            self._candidate, self._candidate_s = state, 0.0
        else:
            self._candidate_s += dt
        going_up = _ORDER.index(state) > _ORDER.index(self.stable_state)
        if self._candidate_s >= (self.up_s if going_up else self.down_s):
            self.stable_state = state
            self._candidate, self._candidate_s = None, 0.0
