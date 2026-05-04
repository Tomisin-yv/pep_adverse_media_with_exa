"""Lightweight identity-aware reranking for ranked screening evidence.

This service improves evidence quality without taking over classification.
It only answers a narrow question:

    "Which ranked results still look like they are about the screened subject?"

Design goals
------------
- conservative: do not drop results when identity evidence is thin
- additive: help the LLM and normalizer consume cleaner evidence
- deterministic: no new model calls or prompt cost
"""

from __future__ import annotations

import re
from typing import Any

from backend.app.services.normalization_service import (
    _profile_like_result_extends_query_to_different_name,
    _trusted_source,
)


def rerank_pep_identity_matches(
    query: str,
    ranked_results: list[Any],
    country: str = "",
) -> tuple[list[Any], dict[str, Any]]:
    """Reorder and optionally filter ranked PEP results by identity support."""
    scored = [
        (item, _pep_identity_score(query, item, country))
        for item in ranked_results
    ]
    return _finalize_rerank(scored)


def rerank_adverse_identity_matches(
    query: str,
    ranked_results: list[dict[str, Any]],
    country: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reorder and optionally filter ranked adverse results by identity support."""
    scored = [
        (item, _adverse_identity_score(query, item, country))
        for item in ranked_results
    ]
    return _finalize_rerank(scored)


def _finalize_rerank(scored: list[tuple[Any, int]]) -> tuple[list[Any], dict[str, Any]]:
    """Apply conservative keep/drop rules after scoring identity support."""
    if not scored:
        return [], {
            "mode": "empty",
            "input_count": 0,
            "kept_count": 0,
            "filtered_out_count": 0,
            "strong_match_count": 0,
            "moderate_match_count": 0,
        }

    ordered = sorted(enumerate(scored), key=lambda pair: (pair[1][1], -pair[0]), reverse=True)
    strong = [item for _, (item, score) in ordered if score >= 40]
    moderate = [item for _, (item, score) in ordered if score >= 24]
    keepable = [item for _, (item, score) in ordered if score >= 18]

    # Only filter when we already have strong identity evidence. Otherwise keep
    # the original evidence pool to avoid false negatives on sparse names.
    if strong:
        kept = keepable or strong
        mode = "filtered"
    else:
        kept = [item for item, _ in scored]
        mode = "passthrough"

    metadata = {
        "mode": mode,
        "input_count": len(scored),
        "kept_count": len(kept),
        "filtered_out_count": max(0, len(scored) - len(kept)),
        "strong_match_count": len(strong),
        "moderate_match_count": len(moderate),
    }
    return kept, metadata


def _pep_identity_score(query: str, item: Any, country: str) -> int:
    """Score how likely a ranked PEP result is to be about the screened subject."""
    text = _sdk_result_text(item)
    lowered = text.lower()
    score = 0

    if _ordered_name_match(query, text):
        score += 40
    elif _full_name_token_match(query, text):
        score += 30
    elif _name_overlap(query, text):
        score += 18

    if _reversed_two_token_name_match(query, text):
        score += 12
    if country and _country_query_text(country) and _country_query_text(country).lower() in lowered:
        score += 6
    if any(term in lowered for term in ("president", "governor", "senator", "minister", "commissioner", "chairman")):
        score += 8
    if _trusted_source(getattr(item, "url", "") or ""):
        score += 8
    if "linkedin.com" in (getattr(item, "url", "") or "").lower():
        score -= 12
    if _profile_like_result_extends_query_to_different_name(query, item):
        score -= 28
    if _surname_collision(query, text):
        score -= 18
    return score


def _adverse_identity_score(query: str, item: dict[str, Any], country: str) -> int:
    """Score how likely a ranked adverse result is to be about the screened subject."""
    text = _dict_result_text(item)
    lowered = text.lower()
    score = 0

    if _ordered_name_match(query, text):
        score += 42
    elif _full_name_token_match(query, text):
        score += 30
    elif _name_overlap(query, text):
        score += 18

    if _reversed_two_token_name_match(query, text):
        score += 14
    if _trusted_source(str(item.get("url", "") or "")):
        score += 8
    if country and _country_query_text(country).lower() in lowered:
        score += 5
    if any(term in lowered for term in ("fraud", "corruption", "probe", "investigation", "killed", "money laundering")):
        score += 6
    if _surname_collision(query, text):
        score -= 18
    return score


def _sdk_result_text(item: Any) -> str:
    return " ".join(
        str(part or "")
        for part in (
            getattr(item, "title", ""),
            getattr(item, "text", ""),
            " ".join(getattr(item, "highlights", []) or []),
            getattr(item, "url", ""),
        )
    )


def _dict_result_text(item: dict[str, Any]) -> str:
    return " ".join(
        str(part or "")
        for part in (
            item.get("headline") or item.get("title"),
            item.get("excerpt") or item.get("text"),
            " ".join(item.get("highlights", []) or []),
            item.get("url", ""),
        )
    )


def _country_query_text(value: str) -> str:
    code = str(value or "").strip().upper()
    aliases = {
        "NG": "Nigeria",
        "US": "United States",
        "GB": "United Kingdom",
        "ZM": "Zambia",
    }
    return aliases.get(code, str(value or "").strip())


def _name_tokens(value: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(value or "")) if len(token) > 1]


def _name_overlap(query: str, text: str) -> bool:
    query_tokens = _name_tokens(query)
    text_tokens = _name_tokens(text)
    if len(query_tokens) < 2 or len(text_tokens) < 2:
        return False
    overlap = sum(1 for token in query_tokens if token in text_tokens)
    return overlap >= max(1, min(2, len(query_tokens)))


def _full_name_token_match(query: str, text: str) -> bool:
    query_tokens = _name_tokens(query)
    text_tokens = _name_tokens(text)
    return len(query_tokens) >= 2 and all(token in text_tokens for token in query_tokens)


def _ordered_name_match(query: str, text: str) -> bool:
    query_tokens = _name_tokens(query)
    text_tokens = _name_tokens(text)
    if len(query_tokens) < 2 or len(text_tokens) < len(query_tokens):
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


def _reversed_two_token_name_match(query: str, text: str) -> bool:
    query_tokens = _name_tokens(query)
    if len(query_tokens) != 2:
        return False
    return _ordered_name_match(" ".join(reversed(query_tokens)), text)


def _surname_collision(query: str, text: str) -> bool:
    query_tokens = _name_tokens(query)
    text_tokens = _name_tokens(text)
    if len(query_tokens) != 2 or len(text_tokens) < 2:
        return False
    first, last = query_tokens[0], query_tokens[-1]
    return last in text_tokens and first not in text_tokens
