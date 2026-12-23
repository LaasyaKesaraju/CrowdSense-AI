"""
Rule-based alert engine for CrowdSense AI.

Takes a CRIBreakdown (from risk.cri) and produces an operator-facing
message: risk level + a short, interpretable reason built from whichever
CRI term(s) actually dominated the score. This is intentionally simple
(no ML, no black box) so it can be explained and defended in review.
"""
from dataclasses import dataclass
from typing import List

from .cri import CRIBreakdown, RiskState

_LEVEL_HEADLINE = {
    RiskState.NORMAL: "NORMAL",
    RiskState.MODERATE: "MODERATE",
    RiskState.DENSE: "HIGH RISK",
    RiskState.RISKY: "CRITICAL",
}

_LEVEL_MESSAGE = {
    RiskState.NORMAL: "Crowd conditions currently appear stable.",
    RiskState.MODERATE: "Moderate crowd concentration detected. Continue monitoring.",
    RiskState.DENSE: "High crowd concentration with abnormal movement detected. Operator attention required.",
    RiskState.RISKY: "Critical combination of crowd concentration and movement indicators detected. Immediate operator attention required.",
}

_TERM_LABELS = {
    "density_contrib": "high density",
    "flow_conflict_contrib": "conflicting movement",
    "speed_contrib": "abnormal speed",
    "gradient_contrib": "sharp density change between zones",
}


# Advisory (rule-based) suggestions per level. They are generic prompts for a
# human operator, derived only from the risk level -- not an optimised or
# validated crowd-management policy.
_LEVEL_ACTION = {
    RiskState.NORMAL: "",
    RiskState.MODERATE: "Operator should consider keeping this zone under observation.",
    RiskState.DENSE: "Operator should consider reducing inflow toward this zone or guiding people to a less crowded area.",
    RiskState.RISKY: "Operator should consider an immediate on-site check and controlling entry to this zone.",
}


@dataclass
class Alert:
    level: str          # "NORMAL" / "MODERATE" / "HIGH RISK" / "CRITICAL"
    message: str
    reason: str          # e.g. "High density + conflicting movement"
    score: float
    zone_id: tuple = None
    action: str = ""     # advisory suggestion; empty for NORMAL

    def format(self) -> str:
        header = f"{self.level}"
        if self.zone_id is not None:
            header += f" (zone {self.zone_id})"
        lines = [header, self.message]
        if self.reason:
            lines.append(f"Reason: {self.reason}")
        return "\n".join(lines)


class AlertEngine:
    """Converts a CRIBreakdown into an interpretable Alert.

    The "reason" lists whichever term(s) contributed the most to the
    score (top 2 by contribution, above a minimum threshold), so an
    operator sees *why* the level is what it is rather than a bare
    number. This is only triggered with an explanation for MODERATE
    and above; NORMAL doesn't need one.
    """

    def __init__(self, min_contrib_to_mention: float = 0.08, top_n: int = 2):
        self.min_contrib_to_mention = min_contrib_to_mention
        self.top_n = top_n

    def build(self, breakdown: CRIBreakdown, zone_id: tuple = None) -> Alert:
        level = _LEVEL_HEADLINE[breakdown.state]
        message = _LEVEL_MESSAGE[breakdown.state]

        reason = ""
        if breakdown.state != RiskState.NORMAL:
            reason = self._build_reason(breakdown)

        return Alert(level=level, message=message, reason=reason,
                     score=breakdown.score, zone_id=zone_id,
                     action=_LEVEL_ACTION[breakdown.state])

    def _build_reason(self, breakdown: CRIBreakdown) -> str:
        contribs = {
            "density_contrib": breakdown.density_contrib,
            "flow_conflict_contrib": breakdown.flow_conflict_contrib,
            "speed_contrib": breakdown.speed_contrib,
            "gradient_contrib": breakdown.gradient_contrib,
        }
        ranked = sorted(contribs.items(), key=lambda kv: kv[1], reverse=True)
        top = [label for key, val in ranked[: self.top_n]
               if val >= self.min_contrib_to_mention
               for label in [_TERM_LABELS[key]]]
        if not top:
            top = [_TERM_LABELS[ranked[0][0]]]
        # Capitalize first word only, per the spec's example style.
        text = " + ".join(top)
        return text[0].upper() + text[1:] if text else text