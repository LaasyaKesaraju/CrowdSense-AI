"""
Crowd Risk Index (CRI) engine for CrowdSense AI.

Implements the research-grounded 4-term formula from architecture doc v2:
  CRI = w_d * density_term + w_f * flow_conflict_term
      + w_s * speed_term    + w_g * density_gradient_term

Each term is normalized to [0, 1] before weighting. Weights are tunable
and should be calibrated against the evaluation datasets (UCSD,
ShanghaiTech, UCF_CC_50) rather than left at these defaults.

Output is mapped to the 4-state taxonomy: Normal / Moderate / Dense / Risky.
"""
from dataclasses import dataclass
from enum import Enum


class RiskState(Enum):
    NORMAL = "Normal"
    MODERATE = "Moderate"
    DENSE = "Dense"
    RISKY = "Risky"


@dataclass
class CRIWeights:
    density: float = 0.35
    flow_conflict: float = 0.25
    speed: float = 0.20
    density_gradient: float = 0.20

    def normalized(self) -> "CRIWeights":
        total = self.density + self.flow_conflict + self.speed + self.density_gradient
        if total == 0:
            return self
        return CRIWeights(
            self.density / total,
            self.flow_conflict / total,
            self.speed / total,
            self.density_gradient / total,
        )


@dataclass
class CRIBreakdown:
    score: float
    state: RiskState
    density_contrib: float
    flow_conflict_contrib: float
    speed_contrib: float
    gradient_contrib: float

    def explain(self) -> str:
        return (
            f"Risk Score: {self.score * 100:.0f}%  ({self.state.value})\n"
            f"  Density          : {self.density_contrib * 100:.0f}%\n"
            f"  Flow Conflict    : {self.flow_conflict_contrib * 100:.0f}%\n"
            f"  Speed            : {self.speed_contrib * 100:.0f}%\n"
            f"  Density Gradient : {self.gradient_contrib * 100:.0f}%"
        )


class CRIEngine:
    def __init__(self, weights: CRIWeights = None):
        self.weights = (weights or CRIWeights()).normalized()

    def compute(self, density_norm: float, flow_conflict_norm: float,
                speed_norm: float, gradient_norm: float) -> CRIBreakdown:
        """All *_norm inputs expected in [0, 1] after upstream normalization
        (e.g. density_norm = zone_count / zone_capacity, capped at 1)."""
        density_norm = min(max(density_norm, 0.0), 1.0)
        flow_conflict_norm = min(max(flow_conflict_norm, 0.0), 1.0)
        speed_norm = min(max(speed_norm, 0.0), 1.0)
        gradient_norm = min(max(gradient_norm, 0.0), 1.0)

        d_c = self.weights.density * density_norm
        f_c = self.weights.flow_conflict * flow_conflict_norm
        s_c = self.weights.speed * speed_norm
        g_c = self.weights.density_gradient * gradient_norm

        score = d_c + f_c + s_c + g_c
        state = self.classify(score)

        return CRIBreakdown(score, state, d_c, f_c, s_c, g_c)

    @staticmethod
    def classify(score: float) -> RiskState:
        if score <= 0.30:
            return RiskState.NORMAL
        elif score <= 0.60:
            return RiskState.MODERATE
        elif score <= 0.80:
            return RiskState.DENSE
        else:
            return RiskState.RISKY
