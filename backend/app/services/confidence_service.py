"""Deterministic confidence and diagnostics helpers for screening responses.

This module is intentionally conservative: it does not change PEP/adverse
decisions, it only summarizes how strong the evidence looks. The goal is to
help reviewers distinguish between:

    - strong direct matches backed by multiple trusted sources
    - thin-footprint names with weak or ambiguous identity support
    - adverse-only or association-only outcomes that need more human review
"""

from __future__ import annotations

import re
from typing import Any

from backend.app.services.normalization_service import _trusted_source


def build_confidence_summary(
    query: str,
    pep_profile: dict[str, Any],
    adverse_profile: dict[str, Any],
    ranked_pep_results: list[Any],
    ranked_adverse_results: list[dict[str, Any]],
    pep_search_payload: dict[str, Any],
    adverse_search_payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize identity/evidence confidence plus lightweight diagnostics.

    The scoring is evidence-facing rather than model-facing. We only look at
    ranked results, normalized profiles, trusted-source counts, and thin
    footprint flags that the retrieval layer already computed.
    """
    pep_identity_count = sum(1 for item in ranked_pep_results[:8] if _result_supports_identity(query, item))
    adverse_identity_count = sum(1 for item in ranked_adverse_results[:6] if _dict_result_supports_identity(query, item))

    pep_trusted_count = sum(1 for item in ranked_pep_results[:8] if _trusted_source(getattr(item, "url", "") or ""))
    adverse_trusted_count = sum(1 for item in ranked_adverse_results[:6] if _trusted_source(str(item.get("url", "") or "")))
    trusted_source_count = pep_trusted_count + adverse_trusted_count

    thin_footprint = bool(
        pep_search_payload.get("thin_footprint", False)
        or adverse_search_payload.get("thin_footprint", False)
    )
    identity_ambiguous = (
        not pep_profile.get("is_pep")
        and not pep_profile.get("pep_association")
        and pep_identity_count <= 1
        and trusted_source_count == 0
        and thin_footprint
    )

    identity_score = _identity_score(
        pep_identity_count=pep_identity_count,
        adverse_identity_count=adverse_identity_count,
        thin_footprint=thin_footprint,
    )
    evidence_score = _evidence_strength_score(
        pep_profile=pep_profile,
        adverse_profile=adverse_profile,
        pep_identity_count=pep_identity_count,
        adverse_identity_count=adverse_identity_count,
        trusted_source_count=trusted_source_count,
    )
    source_score = _source_quality_score(
        trusted_source_count=trusted_source_count,
        pep_result_count=len(ranked_pep_results),
        adverse_result_count=len(ranked_adverse_results),
    )
    overall_score = round(identity_score * 0.4 + evidence_score * 0.35 + source_score * 0.25)

    diagnostics = {
        "thin_footprint": thin_footprint,
        "identity_ambiguous": identity_ambiguous,
        "identity_supported_pep_result_count": pep_identity_count,
        "identity_supported_adverse_result_count": adverse_identity_count,
        "trusted_pep_source_count": pep_trusted_count,
        "trusted_adverse_source_count": adverse_trusted_count,
        "trusted_source_count": trusted_source_count,
        "direct_office_evidence_count": len(pep_profile.get("current_positions", []) or []),
        "historical_office_evidence_count": len(pep_profile.get("previous_positions", []) or []),
        "adverse_media_item_count": int(adverse_profile.get("total", 0) or 0),
    }

    confidence = {
        "identity_confidence": _confidence_band(identity_score),
        "evidence_strength": _confidence_band(evidence_score),
        "source_quality": _confidence_band(source_score),
        "overall_confidence": _confidence_band(overall_score),
        "score": overall_score,
    }
    return confidence, diagnostics


def _identity_score(pep_identity_count: int, adverse_identity_count: int, thin_footprint: bool) -> int:
    """Score how strongly the retrieval set appears to be about the same subject."""
    total_identity_support = pep_identity_count + adverse_identity_count
    if pep_identity_count >= 2 or total_identity_support >= 3:
        return 90
    if total_identity_support >= 2:
        return 72
    if total_identity_support == 1:
        return 55 if not thin_footprint else 42
    return 28 if thin_footprint else 40


def _evidence_strength_score(
    pep_profile: dict[str, Any],
    adverse_profile: dict[str, Any],
    pep_identity_count: int,
    adverse_identity_count: int,
    trusted_source_count: int,
) -> int:
    """Score how substantively the evidence supports the final outcome."""
    if pep_profile.get("is_pep"):
        office_count = len(pep_profile.get("current_positions", []) or []) + len(pep_profile.get("previous_positions", []) or [])
        if office_count >= 2 and trusted_source_count >= 1:
            return 88
        if office_count >= 1:
            return 76
        return 60

    if pep_profile.get("pep_association"):
        if pep_profile.get("basis_for_pep_association") and pep_identity_count >= 1:
            return 74
        return 58

    adverse_total = int(adverse_profile.get("total", 0) or 0)
    if adverse_total >= 1:
        return 68 if adverse_identity_count >= 1 else 52

    return 35 if trusted_source_count == 0 else 45


def _source_quality_score(trusted_source_count: int, pep_result_count: int, adverse_result_count: int) -> int:
    """Score source quality from trusted-domain support and general result depth."""
    total = pep_result_count + adverse_result_count
    if trusted_source_count >= 3:
        return 92
    if trusted_source_count == 2:
        return 80
    if trusted_source_count == 1:
        return 68
    return 32 if total <= 2 else 44


def _confidence_band(score: int) -> str:
    """Convert a numeric score into a reviewer-friendly confidence band."""
    if score >= 80:
        return "High"
    if score >= 55:
        return "Medium"
    return "Low"


def _dict_result_supports_identity(query: str, item: dict[str, Any]) -> bool:
    """Run the same identity gate on dict-shaped ranked adverse results."""
    return _identity_match(
        query,
        " ".join(
            str(part or "")
            for part in (
                item.get("headline") or item.get("title"),
                item.get("excerpt") or item.get("text"),
                " ".join(item.get("highlights", []) or []),
                item.get("url", ""),
            )
        ),
    )


def _result_supports_identity(query: str, item: Any) -> bool:
    """Return ``True`` when a ranked SDK result still looks like the screened subject."""
    return _identity_match(
        query,
        " ".join(
            str(part or "")
            for part in (
                getattr(item, "title", ""),
                getattr(item, "text", ""),
                " ".join(getattr(item, "highlights", []) or []),
                getattr(item, "url", ""),
            )
        ),
    )


def _identity_match(query: str, text: str) -> bool:
    """Check ordered, reversed, or strong token-overlap identity support."""
    query_tokens = _name_tokens(query)
    text_tokens = _name_tokens(text)
    if len(query_tokens) < 2 or len(text_tokens) < 2:
        return False

    if _ordered_tokens_in_text(query_tokens, text_tokens):
        return True
    if len(query_tokens) == 2 and _ordered_tokens_in_text(list(reversed(query_tokens)), text_tokens):
        return True

    overlap = sum(1 for token in query_tokens if token in text_tokens)
    return overlap >= max(1, min(2, len(query_tokens)))


def _ordered_tokens_in_text(query_tokens: list[str], text_tokens: list[str]) -> bool:
    """Return ``True`` when query tokens appear in order, with one optional middle token."""
    if len(text_tokens) < len(query_tokens):
        return False
    if len(query_tokens) == 2:
        first, last = query_tokens
        for index in range(len(text_tokens) - 1):
            if text_tokens[index] == first:
                if text_tokens[index + 1] == last:
                    return True
                if index + 2 < len(text_tokens) and text_tokens[index + 2] == last:
                    return True
        return False

    for start in range(len(text_tokens) - len(query_tokens) + 1):
        if text_tokens[start:start + len(query_tokens)] == query_tokens:
            return True
    return False


def _name_tokens(value: str) -> list[str]:
    """Tokenize text into lowercase name-like words for lightweight identity checks."""
    return [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(value or "")) if len(token) > 1]
