"""Aggregate risk scoring for screening responses.

This layer is intentionally additive. It does not change the underlying
PEP or adverse-media decisions; it summarizes them into a single reviewer-
friendly risk score, band, and explanation list.
"""

from __future__ import annotations

from typing import Any


def build_aggregate_risk(
    pep_profile: dict[str, Any],
    adverse_profile: dict[str, Any],
    confidence: dict[str, Any],
) -> dict[str, Any]:
    """Build an aggregate risk view from normalized PEP/adverse outputs.

    The model is deliberately simple and explainable:
        - direct PEP status contributes a strong base score
        - PEP association contributes a smaller base score
        - higher PEP levels add more weight
        - adverse status and weighted score add a second major component
        - low confidence slightly tempers the final result
    """
    score = 0.0
    explanation: list[str] = []

    if pep_profile.get("is_pep"):
        score += 42
        explanation.append("Direct PEP match")
    elif pep_profile.get("pep_association"):
        score += 24
        explanation.append("PEP association match")

    pep_level = str(pep_profile.get("pep_level") or "")
    pep_level_bonus = {
        "High Risk (Level 1)": 22,
        "High Risk (Level 2)": 16,
        "Medium Risk (Level 3)": 10,
    }.get(pep_level, 0)
    if pep_level_bonus:
        score += pep_level_bonus
        explanation.append(f"PEP level: {pep_level}")

    adverse_status = str(adverse_profile.get("status") or "")
    weighted_score = float(adverse_profile.get("weighted_score") or 0)
    adverse_total = int(adverse_profile.get("total", 0) or 0)

    if adverse_status == "Potential High Risk":
        score += 28
        explanation.append("High-risk adverse media present")
    elif adverse_status == "Potential Medium Risk":
        score += 18
        explanation.append("Medium-risk adverse media present")
    elif adverse_status == "Potential Low Risk":
        score += 10
        explanation.append("Low-risk adverse media present")

    if weighted_score > 0:
        score += min(weighted_score / 10, 10)
    if adverse_total > 0:
        explanation.append(f"Adverse items: {adverse_total}")

    confidence_band = str(confidence.get("overall_confidence") or "")
    if confidence_band == "High":
        score += 4
    elif confidence_band == "Low":
        score -= 6
        explanation.append("Overall confidence is low")

    score = max(0, min(round(score), 100))
    risk_band = _risk_band(score)

    return {
        "risk_score": score,
        "risk_band": risk_band,
        "risk_explanation": explanation,
    }


def _risk_band(score: int) -> str:
    """Map numeric risk score to a simple aggregate band."""
    if score >= 75:
        return "High"
    if score >= 45:
        return "Medium"
    return "Low"
