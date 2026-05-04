"""Top-level orchestration for live PEP and adverse-media screenings.
 
This module is the single entry-point for a complete subject screening.  It
coordinates retrieval, LLM analysis, and deterministic normalisation in a
well-defined pipeline and emits an audit event on every run.
 
Public API
----------
    run_full_screening()   – The only function callers need to invoke directly.
 
Internal pipeline (inside run_full_screening)
---------------------------------------------
    1. Parallel retrieval
       - search_pep()            – Fan-out PEP-oriented Exa searches.
       - search_adverse_media()  – Fan-out adverse-media Exa searches.
 
    2. Conditional variant expansion (only when base pass is thin)
       - _should_expand_variants()           – Gate: is base retrieval thin?
       - _expand_variant_searches()          – Retry with name variants.
       - _should_expand_adverse_from_identity() – Gate: is adverse still thin?
       - _expand_adverse_from_pep_identity() – Use PEP-confirmed identity to
                                               pull in missed adverse hits.
 
    3. Ranking
       - rank_pep_results()      – Score and trim PEP evidence to top-N.
       - rank_adverse_results()  – Filter and score adverse evidence.
 
    4. Parallel LLM analysis (fast-path skips empty sides)
       - analyse_pep()           – Extract facts → classify deterministically.
       - analyse_adverse_media() – Single LLM call for adverse media contract.
 
    5. Deterministic normalisation (runs even when LLM step errors)
       - normalize_pep_profile()     – Clean, validate, finalise PEP profile.
       - normalize_adverse_profile() – Clean and rescore adverse profile.
 
    6. Audit logging
       - log_screening_event()   – Persist audit record.
 
Error handling philosophy
--------------------------
Search failures (step 1) are hard errors — they indicate infrastructure issues.
LLM failures (step 4) fall back to empty baseline profiles so the deterministic
normaliser (step 5) can still salvage whatever it can from ranked evidence,
avoiding a hard 500 response to the caller.
"""
 
import asyncio
import re
import uuid
from datetime import datetime
from typing import Any
 
from backend.app.config import settings
from backend.app.services.audit_service import log_screening_event
from backend.app.services.confidence_service import build_confidence_summary
from backend.app.services.exa_service import (
    build_name_variants,
    search_adverse_hard_case,
    search_adverse_media,
    search_pep,
    search_pep_hard_case,
)
from backend.app.services.identity_rerank_service import (
    rerank_adverse_identity_matches,
    rerank_pep_identity_matches,
)
from backend.app.services.llm_service import analyse_adverse_media, analyse_pep
from backend.app.services.normalization_service import (
    normalize_adverse_profile,
    normalize_pep_profile,
    rank_adverse_results,
    rank_pep_results,
)
from backend.app.services.risk_engine import build_aggregate_risk
 
 
# ---------------------------------------------------------------------------
# Internal response cleanup helpers
# ---------------------------------------------------------------------------

def _strip_internal_fields(value: Any) -> Any:
    """Recursively remove internal helper keys from outward-facing payloads."""
    if isinstance(value, dict):
        return {
            key: _strip_internal_fields(inner)
            for key, inner in value.items()
            if key not in {"_classified", "_classifier_category"}
        }
    if isinstance(value, list):
        return [_strip_internal_fields(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Main orchestration entry-point
# ---------------------------------------------------------------------------
 
async def run_full_screening(
    query: str,
    country: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    requested_by: str = "system",
) -> dict[str, Any]:
    """Execute retrieval, structured analysis, and deterministic normalisation for one subject.
 
    This is the single top-level function callers invoke to screen a person.
    It orchestrates the full pipeline from search to normalised output and
    writes an audit record on every run, regardless of the outcome.
 
    Pipeline summary
    ----------------
    1. Validate runtime configuration (fail fast if API keys are missing).
    2. Run PEP and adverse-media searches in parallel.
    3. Conditionally expand retrieval with name variants when the base pass is thin.
    4. Rank evidence and derive the best analysis query for the LLM.
    5. Run PEP and adverse-media LLM analysis in parallel.
       - If a side returned no evidence, skip the LLM call for that side.
       - If the LLM call errors, fall back to an empty baseline profile.
    6. Run deterministic normalisation on both profiles.
    7. Emit an audit log event.
    8. Return the combined API result dict.
 
    Args:
        query:        The entity name to screen (person's full name as a string).
        country:      Optional country context (ISO-2 code or full name) used to
                      sharpen retrieval queries and normalisation.
        start_date:   Optional ISO 8601 date string; filters evidence to pages
                      published on or after this date.
        end_date:     Optional ISO 8601 date string; upper-bound publication filter.
        requested_by: Identifier of the caller (user ID, service name, etc.) for
                      audit logging purposes.
 
    Returns:
        Dict with two keys:
            ``"pep"``          – Normalised PEP profile dict.
            ``"adverse_media"``– Normalised adverse media profile dict.
 
    Raises:
        RuntimeError: If the PEP or adverse-media search step fails entirely.
        RuntimeError: If required API keys are not configured.
    """
    _validate_runtime_configuration()
    screening_id = str(uuid.uuid4())
    started_at = datetime.utcnow()
 
    # ------------------------------------------------------------------
    # Step 1: Parallel base retrieval
    # PEP and adverse-media searches run concurrently to minimise latency.
    # ------------------------------------------------------------------
    pep_task = search_pep(
        entity_name=query,
        country=country,
        start_date=start_date,
        end_date=end_date,
    )
    adverse_task = search_adverse_media(
        entity_name=query,
        country=country,
        start_date=start_date,
        end_date=end_date,
    )
 
    pep_result, adverse_result = await asyncio.gather(
        pep_task, adverse_task, return_exceptions=True
    )
 
    # Search failures are hard errors — they indicate infrastructure problems
    # (e.g. Exa API key invalid, network timeout) that the caller must handle.
    if isinstance(pep_result, Exception):
        raise RuntimeError(f"PEP search failed: {pep_result}") from pep_result
    if isinstance(adverse_result, Exception):
        raise RuntimeError(f"Adverse media search failed: {adverse_result}") from adverse_result
 
    # ------------------------------------------------------------------
    # Step 2: Conditional variant expansion
    # Only paid for when the base pass returned thin evidence, to avoid
    # unnecessary search credit spend on well-documented subjects.
    # ------------------------------------------------------------------
    if _should_expand_variants(pep_result, adverse_result):
        pep_result, adverse_result = await _expand_variant_searches(
            query=query,
            country=country,
            start_date=start_date,
            end_date=end_date,
            pep_result=pep_result,
            adverse_result=adverse_result,
        )
 
    # Second expansion gate: if adverse is still thin after the variant pass,
    # use PEP-confirmed identity evidence to pull in missed adverse hits.
    if _should_expand_adverse_from_identity(adverse_result):
        adverse_result = await _expand_adverse_from_pep_identity(
            query=query,
            country=country,
            start_date=start_date,
            end_date=end_date,
            pep_result=pep_result,
            adverse_result=adverse_result,
        )
 
    # ------------------------------------------------------------------
    # Step 3: Ranking
    # Use a wider window (12) for deterministic checks inside the normaliser,
    # but only pass the top 6 to the LLM to keep prompt tokens bounded.
    # ------------------------------------------------------------------
    ranked_pep_results = rank_pep_results(query, pep_result["results"], country, limit=12)
    ranked_adverse_results = rank_adverse_results(query, adverse_result["results"], country)
    ranked_pep_results, pep_rerank_metadata = rerank_pep_identity_matches(query, ranked_pep_results, country)
    ranked_adverse_results, adverse_rerank_metadata = rerank_adverse_identity_matches(query, ranked_adverse_results, country)
    retrieval_fallback = _empty_retrieval_fallback_metadata()

    # If the raw search looked "full" only because it was noisy, the reranker may
    # strip it down to a much thinner effective evidence set. In that case we pay
    # for one small identity-guided fallback pass, then rerank again.
    if _should_run_ambiguity_fallback(
        pep_result,
        adverse_result,
        pep_rerank_metadata,
        adverse_rerank_metadata,
    ):
        pep_result, adverse_result, retrieval_fallback = await _expand_ambiguity_fallback(
            query=query,
            country=country,
            start_date=start_date,
            end_date=end_date,
            pep_result=pep_result,
            adverse_result=adverse_result,
            ranked_pep_results=ranked_pep_results,
            pep_rerank_metadata=pep_rerank_metadata,
            adverse_rerank_metadata=adverse_rerank_metadata,
        )
        if retrieval_fallback["triggered"]:
            ranked_pep_results = rank_pep_results(query, pep_result["results"], country, limit=12)
            ranked_adverse_results = rank_adverse_results(query, adverse_result["results"], country)
            ranked_pep_results, pep_rerank_metadata = rerank_pep_identity_matches(query, ranked_pep_results, country)
            ranked_adverse_results, adverse_rerank_metadata = rerank_adverse_identity_matches(query, ranked_adverse_results, country)
    hard_case_fallback = _empty_retrieval_fallback_metadata()
    if _should_run_hard_case_fallback(
        pep_result,
        adverse_result,
        pep_rerank_metadata,
        adverse_rerank_metadata,
    ):
        pep_result, adverse_result, hard_case_fallback = await _expand_hard_case_fallback(
            query=query,
            country=country,
            start_date=start_date,
            end_date=end_date,
            pep_result=pep_result,
            adverse_result=adverse_result,
            pep_rerank_metadata=pep_rerank_metadata,
            adverse_rerank_metadata=adverse_rerank_metadata,
        )
        if hard_case_fallback["triggered"]:
            ranked_pep_results = rank_pep_results(query, pep_result["results"], country, limit=12)
            ranked_adverse_results = rank_adverse_results(query, adverse_result["results"], country)
            ranked_pep_results, pep_rerank_metadata = rerank_pep_identity_matches(query, ranked_pep_results, country)
            ranked_adverse_results, adverse_rerank_metadata = rerank_adverse_identity_matches(query, ranked_adverse_results, country)

    pep_adverse_recovery = _empty_pep_adverse_recovery_metadata()
    if not ranked_adverse_results and ranked_pep_results:
        recovered_adverse = _recover_adverse_from_pep_evidence(query, ranked_pep_results, country)
        if recovered_adverse:
            ranked_adverse_results = rank_adverse_results(query, recovered_adverse, country)
            ranked_adverse_results, adverse_rerank_metadata = rerank_adverse_identity_matches(query, ranked_adverse_results, country)
            pep_adverse_recovery = {
                "triggered": True,
                "candidate_count": len(recovered_adverse),
                "kept_count": len(ranked_adverse_results),
            }

    # Prefer a fuller canonical name for LLM analysis when a short query (e.g.
    # "Bola Tinubu") can be resolved to a formal full name from evidence.
    pep_analysis_query = _analysis_query_for_pep(query, ranked_pep_results)
 
    # ------------------------------------------------------------------
    # Step 4: Parallel LLM analysis
    # Fast path: skip the LLM call entirely when one side has no evidence.
    # This saves latency and cost without changing behaviour — there is nothing
    # for the model to add over an empty baseline when results are empty.
    # ------------------------------------------------------------------
    pep_analysis_job = (
        asyncio.to_thread(
            analyse_pep,
            query=pep_analysis_query,
            country=country,
            search_results=ranked_pep_results[:6],
            thin_footprint=pep_result.get("thin_footprint", False),
        )
        if ranked_pep_results
        else _resolved_async(_empty_pep_profile(query))
    )
    adverse_analysis_job = (
        asyncio.to_thread(
            analyse_adverse_media,
            query=query,
            country=country,
            search_results=ranked_adverse_results,
            thin_footprint=adverse_result.get("thin_footprint", False),
        )
        if ranked_adverse_results
        else _resolved_async(_empty_adverse_profile(query))
    )
 
    pep_profile, adverse_profile = await asyncio.gather(
        pep_analysis_job,
        adverse_analysis_job,
        return_exceptions=True,
    )
 
    # ------------------------------------------------------------------
    # Step 5: Deterministic normalisation
    # LLM errors (rate limits, timeouts, malformed JSON) are caught here and
    # replaced with empty baseline profiles. The normaliser will still attempt
    # to recover facts from ranked evidence even on an empty baseline, avoiding
    # a hard 500 for the caller.
    # ------------------------------------------------------------------
    pep_analysis_error = str(pep_profile) if isinstance(pep_profile, Exception) else ""
    adverse_analysis_error = str(adverse_profile) if isinstance(adverse_profile, Exception) else ""
 
    pep_profile = normalize_pep_profile(
        pep_profile if isinstance(pep_profile, dict) else _empty_pep_profile(query),
        query,
        ranked_pep_results,
        country,
    )
    adverse_profile = normalize_adverse_profile(
        adverse_profile if isinstance(adverse_profile, dict) else _empty_adverse_profile(query),
        query,
        ranked_adverse_results,
        country,
    )
    confidence, diagnostics = build_confidence_summary(
        query=query,
        pep_profile=pep_profile,
        adverse_profile=adverse_profile,
        ranked_pep_results=ranked_pep_results,
        ranked_adverse_results=ranked_adverse_results,
        pep_search_payload=pep_result,
        adverse_search_payload=adverse_result,
    )
    diagnostics["pep_identity_rerank"] = pep_rerank_metadata
    diagnostics["adverse_identity_rerank"] = adverse_rerank_metadata
    diagnostics["retrieval_fallback"] = retrieval_fallback
    diagnostics["hard_case_retrieval"] = hard_case_fallback
    diagnostics["adverse_recovered_from_pep"] = pep_adverse_recovery
    diagnostics["audit_log_error"] = ""
    aggregate_risk = build_aggregate_risk(
        pep_profile=pep_profile,
        adverse_profile=adverse_profile,
        confidence=confidence,
    )
 
    api_result = {
        "pep": pep_profile,
        "adverse_media": adverse_profile,
        "confidence": confidence,
        "aggregate_risk": aggregate_risk,
        "diagnostics": diagnostics,
    }
    api_result = _strip_internal_fields(api_result)
 
    # ------------------------------------------------------------------
    # Step 6: Audit logging
    # Always runs — even on LLM errors — so every screening attempt is on record.
    # Includes search metadata, error strings, and the full normalised result.
    # ------------------------------------------------------------------
    audit_result = {
        "screening_id": screening_id,
        "query": query,
        "country": country,
        "screened_at": started_at.isoformat(),
        "requested_by": requested_by,
        "llm_model_used": settings.llm_primary_model,
        "api_result": api_result,
        "search_metadata": {
            "pep_results_count": len(pep_result.get("results", [])),
            "adverse_media_results_count": len(adverse_result.get("results", [])),
            "pep_thin_footprint": pep_result.get("thin_footprint", False),
            "adverse_media_thin_footprint": adverse_result.get("thin_footprint", False),
            "pep_query_variants_used": pep_result.get("query_variants_used", []),
            "adverse_query_variants_used": adverse_result.get("query_variants_used", []),
            "pep_errors": pep_result.get("errors", []),
            "adverse_errors": adverse_result.get("errors", []),
            # LLM-side error strings captured for debugging (empty when no error occurred).
            "pep_analysis_error": pep_analysis_error,
            "adverse_analysis_error": adverse_analysis_error,
        },
        "disclaimer": (
            "This system is an intelligence enrichment tool, not a licensed AML/KYC database. "
            "Results must not be used as the sole basis for compliance decisions."
        ),
    }
 
    try:
        await log_screening_event(
            {
                "screening_id": screening_id,
                "entity_name": query,
                "entity_type": "person",
                "aggregate_risk": aggregate_risk.get("risk_band", "UNKNOWN"),
                "requested_by": requested_by,
                "payload": audit_result,
            }
        )
    except Exception as exc:
        diagnostics["audit_log_error"] = str(exc)
        api_result["diagnostics"]["audit_log_error"] = str(exc)
    return api_result
 
 
# ---------------------------------------------------------------------------
# Variant expansion helpers
# ---------------------------------------------------------------------------
 
async def _expand_variant_searches(
    query: str,
    country: str,
    start_date: str | None,
    end_date: str | None,
    pep_result: dict[str, Any],
    adverse_result: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Blend common-name and formal-name retrieval without exploding search fan-out.
 
    Derives up to two extra name variants from the base PEP results (e.g. a
    shorter "First Last" variant or a formal canonical name found in evidence),
    then fires separate PEP and adverse searches for any variant that was not
    already covered by the base query set.  Results are merged into the
    existing payloads via :func:`_merge_search_payloads`.
 
    Args:
        query:          The original entity name.
        country:        Country context for additional searches.
        start_date:     Publication date lower bound (passed through).
        end_date:       Publication date upper bound (passed through).
        pep_result:     Base PEP search payload to expand.
        adverse_result: Base adverse search payload to expand.
 
    Returns:
        Updated ``(pep_result, adverse_result)`` tuple with variant results merged in.
    """
    variants = build_name_variants(query, pep_result.get("results", []))
    pep_used_queries = pep_result.get("query_variants_used", [])
    adverse_used_queries = adverse_result.get("query_variants_used", [])
 
    # Only search variants that differ from the original query and that were not
    # already covered by the base query set (checked as ordered phrase containment).
    pep_extra_variants = [
        variant
        for variant in variants[1:3]
        if variant.lower() != query.lower()
        and _variant_needs_separate_search(variant, pep_used_queries)
    ]
    adverse_extra_variants = [
        variant
        for variant in variants[1:3]
        if variant.lower() != query.lower()
        and _variant_needs_separate_search(variant, adverse_used_queries)
    ]
 
    # Deduplicate across both sides before checking whether to continue.
    extra_variants = _dedupe_strings([*pep_extra_variants, *adverse_extra_variants])
    if not extra_variants:
        return pep_result, adverse_result
 
    # Run PEP and adverse variant searches concurrently; use a smaller
    # num_results (6) to keep expansion costs proportional.
    pep_tasks = [
        search_pep(
            entity_name=variant,
            country=country,
            start_date=start_date,
            end_date=end_date,
            num_results=6,
        )
        for variant in pep_extra_variants
    ]
    adverse_tasks = [
        search_adverse_media(
            entity_name=variant,
            country=country,
            start_date=start_date,
            end_date=end_date,
            num_results=6,
        )
        for variant in adverse_extra_variants
    ]
 
    pep_expansions = await asyncio.gather(*pep_tasks, return_exceptions=True) if pep_tasks else []
    adverse_expansions = await asyncio.gather(*adverse_tasks, return_exceptions=True) if adverse_tasks else []
 
    return (
        _merge_search_payloads(pep_result, pep_expansions),
        _merge_search_payloads(adverse_result, adverse_expansions),
    )
 
 
async def _expand_adverse_from_pep_identity(
    query: str,
    country: str,
    start_date: str | None,
    end_date: str | None,
    pep_result: dict[str, Any],
    adverse_result: dict[str, Any],
) -> dict[str, Any]:
    """Use PEP-confirmed identity variants to pull in missed adverse hits for the same person.
 
    When the adverse pass is still thin after the general variant expansion, this
    second-pass uses the name variants mined from PEP evidence (which may include
    a fuller formal name not in the original query) to issue additional adverse
    searches.  This helps catch adverse results that only appear under a formal
    name (e.g. "Olubola Ahmed Tinubu" when the query was "Bola Tinubu").
 
    Args:
        query:          The original entity name.
        country:        Country context for additional searches.
        start_date:     Publication date lower bound (passed through).
        end_date:       Publication date upper bound (passed through).
        pep_result:     The (possibly expanded) PEP search payload used for
                        name-variant mining.
        adverse_result: The current adverse search payload to expand.
 
    Returns:
        Updated adverse search payload with additional variant results merged in.
    """
    variants = build_name_variants(query, pep_result.get("results", []))
    extra_variants = [
        variant
        for variant in variants
        if variant.lower() != query.lower()
        and _variant_needs_separate_search(variant, adverse_result.get("query_variants_used", []))
    ]
    if not extra_variants:
        return adverse_result
 
    additions = await asyncio.gather(
        *(
            search_adverse_media(
                entity_name=variant,
                country=country,
                start_date=start_date,
                end_date=end_date,
                num_results=6,
            )
            for variant in extra_variants
        ),
        return_exceptions=True,
    )
    return _merge_search_payloads(adverse_result, additions)


async def _expand_ambiguity_fallback(
    query: str,
    country: str,
    start_date: str | None,
    end_date: str | None,
    pep_result: dict[str, Any],
    adverse_result: dict[str, Any],
    ranked_pep_results: list[Any],
    pep_rerank_metadata: dict[str, Any],
    adverse_rerank_metadata: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run a tiny identity-guided fallback pass when reranking leaves too little signal.

    The earlier expansion gates look at raw retrieval counts. This helper covers the
    narrower case where the search volume exists, but the reranker had to discard most
    of it as wrong-person noise. We only search extra variants that were not already
    covered by issued queries, and we keep the fan-out deliberately small.
    """
    pep_needed = _pep_effectively_thin_after_rerank(pep_result, pep_rerank_metadata)
    adverse_needed = _adverse_effectively_thin_after_rerank(adverse_result, adverse_rerank_metadata)
    if not pep_needed and not adverse_needed:
        return pep_result, adverse_result, _empty_retrieval_fallback_metadata()

    variants = build_name_variants(query, ranked_pep_results or pep_result.get("results", []))
    pep_extra_variants = [
        variant
        for variant in variants[1:3]
        if variant.lower() != query.lower()
        and _variant_needs_separate_search(variant, pep_result.get("query_variants_used", []))
    ] if pep_needed else []
    adverse_extra_variants = [
        variant
        for variant in variants[1:3]
        if variant.lower() != query.lower()
        and _variant_needs_separate_search(variant, adverse_result.get("query_variants_used", []))
    ] if adverse_needed else []

    if not pep_extra_variants and not adverse_extra_variants:
        metadata = _empty_retrieval_fallback_metadata()
        metadata["reason"] = _dedupe_strings([
            *(_fallback_reasons_for_pep(pep_result, pep_rerank_metadata) if pep_needed else []),
            *(_fallback_reasons_for_adverse(adverse_result, adverse_rerank_metadata) if adverse_needed else []),
        ])
        metadata["variant_candidates"] = variants[1:3]
        return pep_result, adverse_result, metadata

    pep_before = len(pep_result.get("results", []))
    adverse_before = len(adverse_result.get("results", []))
    pep_tasks = [
        search_pep(
            entity_name=variant,
            country=country,
            start_date=start_date,
            end_date=end_date,
            num_results=4,
        )
        for variant in pep_extra_variants
    ]
    adverse_tasks = [
        search_adverse_media(
            entity_name=variant,
            country=country,
            start_date=start_date,
            end_date=end_date,
            num_results=4,
        )
        for variant in adverse_extra_variants
    ]
    pep_expansions = await asyncio.gather(*pep_tasks, return_exceptions=True) if pep_tasks else []
    adverse_expansions = await asyncio.gather(*adverse_tasks, return_exceptions=True) if adverse_tasks else []

    pep_result = _merge_search_payloads(pep_result, pep_expansions)
    adverse_result = _merge_search_payloads(adverse_result, adverse_expansions)
    metadata = {
        "triggered": True,
        "reason": _dedupe_strings([
            *(_fallback_reasons_for_pep(pep_result, pep_rerank_metadata) if pep_needed else []),
            *(_fallback_reasons_for_adverse(adverse_result, adverse_rerank_metadata) if adverse_needed else []),
        ]),
        "variant_candidates": _dedupe_strings([*pep_extra_variants, *adverse_extra_variants]),
        "pep_requested": len(pep_extra_variants),
        "adverse_requested": len(adverse_extra_variants),
        "pep_added_results": max(0, len(pep_result.get("results", [])) - pep_before),
        "adverse_added_results": max(0, len(adverse_result.get("results", [])) - adverse_before),
    }
    return pep_result, adverse_result, metadata


async def _expand_hard_case_fallback(
    query: str,
    country: str,
    start_date: str | None,
    end_date: str | None,
    pep_result: dict[str, Any],
    adverse_result: dict[str, Any],
    pep_rerank_metadata: dict[str, Any],
    adverse_rerank_metadata: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run a tiny semantic-style Exa fallback for genuinely hard cases only."""
    pep_needed = _pep_should_run_hard_case(pep_result, pep_rerank_metadata)
    adverse_needed = _adverse_should_run_hard_case(adverse_result, adverse_rerank_metadata)
    if not pep_needed and not adverse_needed:
        return pep_result, adverse_result, _empty_retrieval_fallback_metadata()

    pep_before = len(pep_result.get("results", []))
    adverse_before = len(adverse_result.get("results", []))
    pep_addition, adverse_addition = await asyncio.gather(
        search_pep_hard_case(
            entity_name=query,
            country=country,
            start_date=start_date,
            end_date=end_date,
        ) if pep_needed else _resolved_async(None),
        search_adverse_hard_case(
            entity_name=query,
            country=country,
            start_date=start_date,
            end_date=end_date,
        ) if adverse_needed else _resolved_async(None),
    )

    pep_result = _merge_search_payloads(pep_result, [pep_addition] if pep_addition else [])
    adverse_result = _merge_search_payloads(adverse_result, [adverse_addition] if adverse_addition else [])
    metadata = {
        "triggered": bool(pep_addition or adverse_addition),
        "reason": _dedupe_strings([
            *(_hard_case_reasons_for_pep(pep_result, pep_rerank_metadata) if pep_needed else []),
            *(_hard_case_reasons_for_adverse(adverse_result, adverse_rerank_metadata) if adverse_needed else []),
        ]),
        "variant_candidates": [],
        "pep_requested": len((pep_addition or {}).get("query_variants_used", [])) if isinstance(pep_addition, dict) else 0,
        "adverse_requested": len((adverse_addition or {}).get("query_variants_used", [])) if isinstance(adverse_addition, dict) else 0,
        "pep_added_results": max(0, len(pep_result.get("results", [])) - pep_before),
        "adverse_added_results": max(0, len(adverse_result.get("results", [])) - adverse_before),
    }
    return pep_result, adverse_result, metadata
 
 
# ---------------------------------------------------------------------------
# Search payload merge helper
# ---------------------------------------------------------------------------
 
def _merge_search_payloads(
    primary: dict[str, Any],
    additions: list[Any],
) -> dict[str, Any]:
    """Merge distinct URLs, query variants, and soft errors from extra retrieval passes.
 
    Deduplicates results by URL so that the same evidence page is not counted
    multiple times even if it appeared in both the base and variant passes.
    Exceptions from individual variant searches are tolerated and appended to
    the ``errors`` list rather than causing the whole expansion to fail.
 
    Args:
        primary:   The base search payload dict (from the original query).
        additions: List of additional search payloads (or Exceptions) from
                   variant searches, as returned by ``asyncio.gather``.
 
    Returns:
        Merged search payload dict with deduplicated results, combined query
        variants, accumulated errors, and an updated ``result_count`` and
        ``thin_footprint`` flag.
    """
    merged_results: list[Any] = []
    seen_urls: set[str] = set()
 
    # Start with all primary results.
    for item in primary.get("results", []):
        url = _result_url(item)
        if url in seen_urls:
            continue
        seen_urls.add(url)
        merged_results.append(item)
 
    errors = [*primary.get("errors", [])]
    query_variants = [*primary.get("query_variants_used", [])]
 
    for addition in additions:
        if isinstance(addition, Exception):
            # Individual variant failure is non-fatal — record and continue.
            errors.append(str(addition))
            continue
        query_variants.extend(addition.get("query_variants_used", []))
        errors.extend(addition.get("errors", []))
        for item in addition.get("results", []):
            url = _result_url(item)
            if url in seen_urls:
                continue
            seen_urls.add(url)
            merged_results.append(item)
 
    return {
        "query_variants_used": _dedupe_strings(query_variants),
        "results": merged_results,
        "result_count": len(merged_results),
        # Recompute thin_footprint after merging so downstream gates see updated counts.
        "thin_footprint": len(merged_results) < 3,
        "errors": _dedupe_strings(errors),
    }
 
 
# ---------------------------------------------------------------------------
# Expansion gate helpers
# ---------------------------------------------------------------------------
 
def _should_expand_variants(
    pep_result: dict[str, Any],
    adverse_result: dict[str, Any],
) -> bool:
    """Return ``True`` when the base retrieval pass looks too thin to trust.
 
    Triggers variant expansion when either side has fewer than the minimum
    useful result count or the search layer itself flagged a thin footprint.
    Kept intentionally conservative — well-documented subjects should not
    incur extra search costs.
 
    Args:
        pep_result:     Base PEP search payload dict.
        adverse_result: Base adverse search payload dict.
 
    Returns:
        ``True`` if variant expansion should run.
    """
    pep_count = len(pep_result.get("results", []))
    adverse_count = len(adverse_result.get("results", []))
    return bool(
        pep_result.get("thin_footprint")
        or adverse_result.get("thin_footprint")
        or pep_count < 4
        or adverse_count < 2
    )
 
 
def _should_expand_adverse_from_identity(adverse_result: dict[str, Any]) -> bool:
    """Return ``True`` when adverse recall is still weak after the general variant pass.
 
    Uses a tighter threshold than :func:`_should_expand_variants` to limit the
    second-pass cost to subjects where adverse coverage is genuinely sparse.
 
    Args:
        adverse_result: The (possibly already expanded) adverse search payload dict.
 
    Returns:
        ``True`` if the PEP-identity-driven adverse expansion should run.
    """
    adverse_count = len(adverse_result.get("results", []))
    return bool(adverse_result.get("thin_footprint") or adverse_count < 2)


def _should_run_ambiguity_fallback(
    pep_result: dict[str, Any],
    adverse_result: dict[str, Any],
    pep_rerank_metadata: dict[str, Any],
    adverse_rerank_metadata: dict[str, Any],
) -> bool:
    """Return ``True`` when post-rerank evidence is effectively thin or heavily filtered.

    This gate exists to catch a specific failure mode: the base search returns a
    reasonable number of pages, but reranking shows that most of them were weak or
    wrong-person matches. We only do extra retrieval when the kept evidence is still
    sparse after that filtering.
    """
    return bool(
        _pep_effectively_thin_after_rerank(pep_result, pep_rerank_metadata)
        or _adverse_effectively_thin_after_rerank(adverse_result, adverse_rerank_metadata)
    )


def _should_run_hard_case_fallback(
    pep_result: dict[str, Any],
    adverse_result: dict[str, Any],
    pep_rerank_metadata: dict[str, Any],
    adverse_rerank_metadata: dict[str, Any],
) -> bool:
    """Return ``True`` when hard-case semantic retrieval is justified after cheaper fallbacks."""
    return bool(
        _pep_should_run_hard_case(pep_result, pep_rerank_metadata)
        or _adverse_should_run_hard_case(adverse_result, adverse_rerank_metadata)
    )


def _pep_effectively_thin_after_rerank(
    pep_result: dict[str, Any],
    rerank_metadata: dict[str, Any],
) -> bool:
    """Return ``True`` when the surviving PEP evidence is too thin after reranking."""
    kept_count = int(rerank_metadata.get("kept_count", len(pep_result.get("results", []))) or 0)
    filtered_count = int(rerank_metadata.get("filtered_out_count", 0) or 0)
    strong_count = int(rerank_metadata.get("strong_match_count", 0) or 0)
    return bool(
        pep_result.get("thin_footprint")
        or kept_count < 2
        or (filtered_count >= 3 and strong_count <= 1 and kept_count <= 2)
    )


def _adverse_effectively_thin_after_rerank(
    adverse_result: dict[str, Any],
    rerank_metadata: dict[str, Any],
) -> bool:
    """Return ``True`` when the surviving adverse evidence is still too sparse after reranking."""
    kept_count = int(rerank_metadata.get("kept_count", len(adverse_result.get("results", []))) or 0)
    filtered_count = int(rerank_metadata.get("filtered_out_count", 0) or 0)
    strong_count = int(rerank_metadata.get("strong_match_count", 0) or 0)
    return bool(
        adverse_result.get("thin_footprint")
        or kept_count < 1
        or (filtered_count >= 2 and strong_count == 0 and kept_count <= 1)
    )


def _pep_should_run_hard_case(
    pep_result: dict[str, Any],
    rerank_metadata: dict[str, Any],
) -> bool:
    """Escalate to semantic-style PEP retrieval only when cheaper paths still left major ambiguity."""
    result_count = len(pep_result.get("results", []))
    kept_count = int(rerank_metadata.get("kept_count", len(pep_result.get("results", []))) or 0)
    strong_count = int(rerank_metadata.get("strong_match_count", 0) or 0)
    filtered_count = int(rerank_metadata.get("filtered_out_count", 0) or 0)
    return bool(
        result_count > 0
        and (kept_count > 0 or filtered_count > 0)
        and strong_count == 0
        and _pep_effectively_thin_after_rerank(pep_result, rerank_metadata)
        and filtered_count >= 3
    )


def _adverse_should_run_hard_case(
    adverse_result: dict[str, Any],
    rerank_metadata: dict[str, Any],
) -> bool:
    """Escalate to semantic-style adverse retrieval only when cheaper paths still left major ambiguity."""
    result_count = len(adverse_result.get("results", []))
    kept_count = int(rerank_metadata.get("kept_count", len(adverse_result.get("results", []))) or 0)
    strong_count = int(rerank_metadata.get("strong_match_count", 0) or 0)
    filtered_count = int(rerank_metadata.get("filtered_out_count", 0) or 0)
    return bool(
        result_count > 0
        and (kept_count > 0 or filtered_count > 0)
        and _adverse_effectively_thin_after_rerank(adverse_result, rerank_metadata)
        and strong_count == 0
        and filtered_count >= 2
    )


def _fallback_reasons_for_pep(pep_result: dict[str, Any], rerank_metadata: dict[str, Any]) -> list[str]:
    """Summarize why the ambiguity fallback was needed on the PEP side."""
    reasons: list[str] = []
    if pep_result.get("thin_footprint"):
        reasons.append("pep_thin_footprint")
    if _pep_effectively_thin_after_rerank(pep_result, rerank_metadata):
        reasons.append("pep_effectively_thin_after_rerank")
    return reasons


def _fallback_reasons_for_adverse(adverse_result: dict[str, Any], rerank_metadata: dict[str, Any]) -> list[str]:
    """Summarize why the ambiguity fallback was needed on the adverse side."""
    reasons: list[str] = []
    if adverse_result.get("thin_footprint"):
        reasons.append("adverse_thin_footprint")
    if _adverse_effectively_thin_after_rerank(adverse_result, rerank_metadata):
        reasons.append("adverse_effectively_thin_after_rerank")
    return reasons


def _hard_case_reasons_for_pep(pep_result: dict[str, Any], rerank_metadata: dict[str, Any]) -> list[str]:
    """Summarize why the semantic-style fallback was needed on the PEP side."""
    reasons = []
    if _pep_should_run_hard_case(pep_result, rerank_metadata):
        reasons.append("pep_hard_case_ambiguity")
    return reasons


def _hard_case_reasons_for_adverse(adverse_result: dict[str, Any], rerank_metadata: dict[str, Any]) -> list[str]:
    """Summarize why the semantic-style fallback was needed on the adverse side."""
    reasons = []
    if _adverse_should_run_hard_case(adverse_result, rerank_metadata):
        reasons.append("adverse_hard_case_ambiguity")
    return reasons


def _empty_retrieval_fallback_metadata() -> dict[str, Any]:
    """Return a stable diagnostics block for the ambiguity-driven retrieval fallback."""
    return {
        "triggered": False,
        "reason": [],
        "variant_candidates": [],
        "pep_requested": 0,
        "adverse_requested": 0,
        "pep_added_results": 0,
        "adverse_added_results": 0,
    }


def _empty_pep_adverse_recovery_metadata() -> dict[str, Any]:
    """Return diagnostics for the PEP-side adverse recovery path."""
    return {
        "triggered": False,
        "candidate_count": 0,
        "kept_count": 0,
    }


def _recover_adverse_from_pep_evidence(
    query: str,
    ranked_pep_results: list[Any],
    country: str,
) -> list[dict[str, Any]]:
    """Promote clearly adverse PEP-side evidence when dedicated adverse retrieval is empty.

    This is deliberately narrow: we only synthesize adverse candidates from PEP
    evidence after the dedicated adverse path has come back empty. That lets us
    recover obvious misconduct stories already present in the evidence pool
    without changing the happy-path retrieval design.
    """
    recovered: list[dict[str, Any]] = []
    for item in ranked_pep_results[:6]:
        recovered.append(
            {
                "title": getattr(item, "title", "") or "",
                "url": getattr(item, "url", "") or "",
                "published_date": str(getattr(item, "published_date", "") or ""),
                "highlights": list(getattr(item, "highlights", []) or []),
                "text": getattr(item, "text", "") or "",
                "score": float(getattr(item, "score", 0) or 0),
                "country": country,
            }
        )
    return recovered
 
 
def _variant_needs_separate_search(variant: str, used_queries: list[str]) -> bool:
    """Return ``True`` when none of the already-issued queries covered this name variant.
 
    ``query_variants_used`` stores full query strings (e.g. "Bola Tinubu fraud
    corruption investigation arrested") rather than bare names.  A simple equality
    check would always return ``True``, triggering unnecessary duplicate searches.
 
    This helper keeps expansion conservative by returning ``False`` — skip the
    extra search — when the variant appears as an ordered phrase inside any
    already-issued query string.
 
    Args:
        variant:      The candidate name variant to check (e.g. "Bola Tinubu").
        used_queries: List of query strings already issued in the base pass.
 
    Returns:
        ``True`` if no existing query string contains the variant as an ordered
        phrase, meaning a separate search would add new coverage.
 
    Example:
        >>> _variant_needs_separate_search(
        ...     "Bola Tinubu",
        ...     ["Bola Tinubu fraud corruption investigation arrested"],
        ... )
        False  # Already covered — no separate search needed.
    """
    lowered_variant = " ".join(str(variant or "").lower().split())
    if not lowered_variant:
        return False
    # Word-boundary pattern prevents partial matches (e.g. "Tinubu" inside "Tinubuonline").
    pattern = rf"(?<![a-z0-9]){re.escape(lowered_variant)}(?![a-z0-9])"
    for query_text in used_queries or []:
        lowered_query = " ".join(str(query_text or "").lower().split())
        if re.search(pattern, lowered_query):
            return False  # Variant is already covered by this query string.
    return True
 
 
# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
 
def _result_url(item: Any) -> str:
    """Extract a URL deduplication key from either a raw Exa SDK object or a result dict.
 
    Exa PEP results are SDK objects; adverse results are serialised dicts.
    Both cases are handled so :func:`_merge_search_payloads` can deduplicate
    across mixed payloads without type-checking at every call site.
 
    Args:
        item: An Exa SDK result object or a plain result dict.
 
    Returns:
        URL string, or empty string if no URL is found.
    """
    if isinstance(item, dict):
        return str(item.get("url", "") or item.get("source", ""))
    return str(getattr(item, "url", "") or "")
 
 
def _dedupe_strings(values: list[str]) -> list[str]:
    """Preserve insertion order while removing empty or repeated strings.
 
    Args:
        values: List of strings (None-safe; each value is coerced to str).
 
    Returns:
        Ordered list of unique non-empty strings.
    """
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        cleaned = str(value or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
    return deduped
 
 
# ---------------------------------------------------------------------------
# Baseline profile factories
# ---------------------------------------------------------------------------
 
def _empty_pep_profile(query: str) -> dict[str, Any]:
    """Return a conservative empty PEP profile dict suitable as an LLM-failure fallback.
 
    The deterministic normaliser can still recover positions, associations, and
    biographic facts from ranked evidence starting from this empty shell, so the
    caller receives a best-effort result rather than an error response.
 
    Args:
        query: The entity name being screened (used to populate the ``name`` field).
 
    Returns:
        Minimal PEP profile dict with all fields set to safe empty defaults.
    """
    return {
        "name": query,
        "gender": {"value": "Unknown", "confidence": "Low"},
        "middle_name": "",
        "aliases": [],
        "other_names": [],
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "",
        "current_positions": [],
        "previous_positions": [],
        "date_of_birth": "",
        "age": {"value": "", "confidence": "Low"},
        "education": [],
        "relatives": [],
        "associates": [],
        "state": "",
        "country": "",
        "reason": [],
        "alive_or_deceased": {"status": "Unknown", "date_of_death": ""},
        "pep_association": False,
        "basis_for_pep_association": "",
        "links": [],
        "information_recency": "",
        "image": [],
        "additional_information": {
            "linkedin_profile": {},
            "instagram_profile": {},
            "facebook_profile": {},
            "twitter_profile": {},
            "notable_achievements": [],
        },
        "titles": [],
    }
 
 
def _empty_adverse_profile(query: str) -> dict[str, Any]:
    """Return a conservative empty adverse media profile dict for LLM-failure fallback.
 
    The adverse normaliser can still synthesise media rows from ranked search
    evidence even when the model step errors or is rate-limited.
 
    Args:
        query: The entity name being screened (used to populate the ``query`` field).
 
    Returns:
        Minimal adverse media profile dict with all fields set to safe empty defaults.
    """
    return {
        "query": query,
        "total": 0,
        "media": [],
        "weighted_score": 0,
        "reason": "",
        "status": "No Significant Adverse Media",
    }
 
 
async def _resolved_async(value: Any) -> Any:
    """Wrap a precomputed value in an awaitable so it can be used in ``asyncio.gather``.
 
    Used as a zero-cost coroutine stand-in for LLM analysis jobs when there is
    no evidence to pass to the model (fast-path skip).
 
    Args:
        value: Any precomputed value to return as-is.
 
    Returns:
        The original value, returned from an awaitable coroutine.
    """
    return value
 
 
# ---------------------------------------------------------------------------
# LLM analysis query helper
# ---------------------------------------------------------------------------
 
def _analysis_query_for_pep(query: str, ranked_pep_results: list[Any]) -> str:
    """Prefer a fuller canonical name for LLM analysis when the original query is short.
 
    For short two-token queries (e.g. "Bola Tinubu"), evidence pages may contain
    a longer formal name (e.g. "Bola Ahmed Tinubu") that helps the LLM correctly
    identify the subject.  This function resolves that fuller name from evidence
    and uses it for the LLM call only — the original query remains the anchor
    for deterministic normalisation and the final API response.
 
    Args:
        query:              The original entity name from the caller.
        ranked_pep_results: Ranked Exa result objects used for name-variant mining.
 
    Returns:
        A fuller name variant string if one can be resolved, otherwise the
        original ``query`` string unchanged.
    """
    query_tokens = [token for token in str(query or "").split() if token]
    if len(query_tokens) > 2:
        # Three-or-more-token names are already specific enough — no expansion needed.
        return query
    variants = build_name_variants(query, ranked_pep_results)
    # Keep only variants that are strictly longer than the original query.
    longer_variants = [
        variant
        for variant in variants
        if len([token for token in variant.split() if token]) > len(query_tokens)
    ]
    # Use the longest available variant (last in the list); fall back to original.
    return longer_variants[-1] if longer_variants else query
 
 
# ---------------------------------------------------------------------------
# Configuration guard
# ---------------------------------------------------------------------------
 
def _validate_runtime_configuration() -> None:
    """Fail fast when required live-screening secrets are missing or still placeholder values.
 
    Called at the very start of :func:`run_full_screening` before any network
    or LLM calls are made, so misconfiguration errors surface immediately with a
    clear message rather than as a confusing downstream API error.
 
    Raises:
        RuntimeError: If ``EXA_API_KEY`` is a placeholder value.
        RuntimeError: If the primary LLM model is a Groq model and
                      ``GROQ_API_KEY`` is a placeholder value.
    """
    if settings.is_placeholder_secret(settings.exa_api_key):
        raise RuntimeError(
            "EXA_API_KEY is not configured. Set a real key in .env before running live screenings."
        )
    if settings.llm_primary_model.startswith("groq/") and settings.is_placeholder_secret(settings.groq_api_key):
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Set a real key in .env before running live screenings."
        )
