"""Normalization and deterministic post-processing for screening results.
 
This module provides two public entry-points for cleaning and reconciling the raw
outputs produced by the LLM extraction layer:
 
    - normalize_pep_profile()      – Cleans, validates, and finalises a PEP profile dict.
    - normalize_adverse_profile()  – Cleans and rescores an adverse media profile dict.
 
Supporting layers (all internal)
---------------------------------
Ranking / filtering
    rank_pep_results, rank_adverse_results, _pep_result_score, _adverse_result_score,
    _is_truly_adverse
 
Position / office logic
    _normalize_positions, _dedupe_position_labels, _reconcile_position_timeline,
    _filter_positions_by_identity, _position_supported_by_evidence,
    _extract_positions_from_text, _extract_previous_positions_from_text,
    _extract_direct_local_government_position, _is_local_government_position,
    _infer_pep_level, _is_speculative_position, _normalize_organisation_or_party,
    _infer_organisation, _extract_positions_from_reasons, _normalize_reasons,
    _finalize_pep_reasons, _extract_positions_from_text, _extract_pep_evidence
 
Name / identity matching
    _canonical_name_from_evidence, _collapse_repeated_name, _strip_name_prefixes,
    _ordered_name_match, _ordered_name_or_variant_match, _reversed_two_token_name_match,
    _full_name_match, _name_overlap, _surname_collision_detected, _names_equivalent,
    _name_token_match, _name_tokens_match
 
Relationship / biographic helpers
    _extract_biographic_facts, _extract_named_relationships,
    _extract_named_relationships_from_sentence, _extract_relationships_from_reasons,
    _explicit_relationship_basis_from_results, _validate_relationship_entities,
    _filter_pep_association_entities, _has_explicit_relationship_to_query,
    _is_evidence_backed_pep_candidate, _infer_association_basis,
    _filter_pep_association_entities
 
Media / adverse helpers
    _normalize_media_item, _result_to_media_item, _find_ranked_media_match,
    _fallback_media_score, _normalize_media_tags, _infer_tags, _weighted_score,
    _status_from_score, _adverse_reason_from_media, _is_truly_adverse,
    _infer_subject_persons, _normalize_person_entities
 
Utility / text
    _combine_text, _unique_strings, _trim, _clean_dict_list, _iter_sentences,
    _result_snippets, _trusted_source, _source_name_from_url, _freshness_bonus,
    _archive_noise_penalty, _has_current_office_cue, _looks_like_noise,
    _fallback_public_body, _title_case_preserve, _clean_placeholder_text,
    _normalize_country, _resolve_country, _normalize_links, _infer_country_from_context,
    _normalize_confidence_object, _merge_confidence_object, _normalize_alive_status,
    _backfill_age_from_birth_year, _normalize_date_text, _compute_age_from_dob,
    _latest_date_from_results, _dedupe_education, _extract_year,
    _normalize_degree_label, _normalize_tag_weight, _clean_position_label,
    _has_former_service_marker, _looks_like_person_name, _starts_with_office_prefix,
    _looks_like_local_government_area, _clean_person_name, _extract_public_office_hint,
    _resolve_source_url, _merge_additional_information, _extract_additional_information,
    _extract_organisation_from_text, _extract_education_from_text
"""
 
import re
from ast import literal_eval
from datetime import datetime
from typing import Any
from urllib.parse import urlparse
 
# ---------------------------------------------------------------------------
# Classification taxonomy and risk-scoring tables
# ---------------------------------------------------------------------------
 
# PEP risk levels mapped to role keyword tuples.
# Used by _infer_pep_level() to assign a risk tier from position labels.
# Ordered from highest to lowest risk so the first match wins.
PEP_RISK_TAXONOMY = {
    "High Risk (Level 1)": (
        "president",
        "prime minister",
        "vice president",
        "governor",
        "deputy governor",
        "chief justice",
        "justice of the supreme court",
        "supreme court justice",
        "justice of the court of appeal",
        "court of appeal justice",
        "central bank governor",
        "military chief",
        "chief of defence staff",
        "chief of army staff",
        "chief of naval staff",
        "chief of air staff",
        "inspector general of police",
        "police commander",
        "army chief",
        "governor-general",
        "speaker of parliament",
        "president of the national assembly",
    ),
    "High Risk (Level 2)": (
        "minister",
        "member of parliament",
        "mp",
        "national assembly",
        "house of representatives",
        "state house of assembly",
        "state assembly member",
        "state legislator",
        "senator",
        "commissioner",
        "special adviser",
        "special advisor",
        "deputy minister",
        "ambassador",
        "cabinet",
        "provincial minister",
        "state minister",
        "party secretary general",
        "director general",
        "director-general",
        "managing director",
        "executive director",
        "chief executive officer",
        "government-owned corporation",
        "state-owned corporation",
        "public corporation",
        "party national chairman",
        "party chairman",
        "national secretary",
        "deputy national chairman",
        "local government service commission",
        "first lady",
    ),
    "Medium Risk (Level 3)": (
        "mayor",
        "councilor",
        "councillor",
        "local government councilor",
        "local government councillor",
        "local government council member",
        "local government chairman",
        "local government area chairman",
        "lga chairman",
        "council chairman",
        "local government vice chairman",
        "traditional council",
        "chief",
        "board chair",
        "state-owned enterprise",
        "portfolio committee chair",
    ),
    "Low Risk (Level 4)": (
        "local party official",
        "district secretary",
        "deputy mayor",
    ),
}
 
# Adverse-media keyword → risk weight mapping.
# Weights are used by _weighted_score() to compute a numeric risk score for each media item.
# Higher weights represent more serious risk categories.
ADVERSE_TAG_WEIGHTS = {
    "sanctions": 95,
    "money laundering": 92,
    "money launderer": 92,
    "terror financing": 92,
    "convicted": 90,
    "murder": 90,
    "extrajudicial killing": 92,
    "police brutality": 86,
    "killing": 76,
    "bribery": 86,
    "embezzlement": 86,
    "fraud": 84,
    "corruption": 82,
    "toxic waste": 80,
    "lawsuit": 68,
    "investigation": 64,
    "probe": 60,
    "sacked": 55,
    "scandal": 58,
    "arrested": 78,
    "charged": 80,
    "asset forfeiture": 82,
    "proceeds of crime": 84,
    "drug trafficking": 88,
    "narcotics": 86,
    "heroin": 88,
    "drug network": 84,
    "under scrutiny": 62,
    "linked to fraud": 78,
}
 
# Flat tuple of all adverse keywords, derived from the weight table above.
# Used as the primary signal in _is_truly_adverse() and scoring functions.
NEGATIVE_KEYWORDS = tuple(ADVERSE_TAG_WEIGHTS.keys())
 
# ---------------------------------------------------------------------------
# Suppression and context constants
# ---------------------------------------------------------------------------
 
# Regex patterns for articles that superficially contain a risk keyword but
# whose context makes the article clearly non-adverse (e.g. a police commander
# being appointed and being told to "avoid corruption").
NEUTRAL_CONTEXT_PATTERNS = (
    "tells .* avoid",
    "urges .* avoid",
    "warns .* against",
    "calls on .* avoid",
    "appoint(?:ed|s) .* commander",
    "vcru commander",
    "charges unit on professionalism",
    "emphasise professionalism",
    "urges professionalism",
)
 
# Sub-strings used to spot organisation names from context (e.g. "Ministry of Finance").
TRUSTED_ORG_HINTS = (
    "parliament",
    "assembly",
    "cabinet",
    "government",
    "ministry",
    "party",
    "presidency",
)
 
# Family relationship terms used to identify Relatives and Close Associates (RCA).
KINSHIP_TERMS = (
    "wife",
    "husband",
    "son",
    "daughter",
    "mother",
    "father",
    "brother",
    "sister",
    "grandson",
    "granddaughter",
    "spouse",
    "widow",
)
 
# Non-family associate terms used alongside KINSHIP_TERMS for RCA detection.
ASSOCIATE_TERMS = (
    "ally",
    "associate",
    "advisor",
    "aide",
    "business partner",
    "chief of staff",
    "confidant",
    "close associate",
)
 
# Social media domain → field-name mapping used by _extract_additional_information().
SOCIAL_DOMAINS = {
    "linkedin.com": "linkedin_profile",
    "instagram.com": "instagram_profile",
    "facebook.com": "facebook_profile",
    "twitter.com": "twitter_profile",
    "x.com": "twitter_profile",
}
 
# Words that disqualify a title-cased token sequence from being treated as a
# personal name (e.g. "Assembly" or "Parliament" can appear title-cased in text
# but are not person names).
PERSON_NAME_BLOCKLIST = {
    "assembly",
    "ambulance",
    "council",
    "citizens",
    "compass",
    "donation",
    "editorial",
    "event",
    "foundation",
    "government",
    "governorate",
    "house",
    "initiative",
    "ministry",
    "minister",
    "office",
    "parliament",
    "party",
    "president",
    "representatives",
    "support",
    "speaker",
    "state",
    "tasks",
}
 
# Sub-strings that indicate an office mention is aspirational rather than confirmed.
# Used by _is_speculative_position() to suppress false current-office claims.
SPECULATIVE_POSITION_PATTERNS = (
    "appoint",
    "appointment",
    "potential",
    "possible",
    "rumored",
    "rumoured",
    "considered for",
    "calls for",
    "urged to",
    "should be",
    "may be",
    "could be",
    "could become",
    "if elected",
    "president-elect",
    "president elect",
    "presidential candidate",
    "presidential aspirant",
    "running mate",
)
 
# Title-case prefix tokens that are commonly prepended to office-holder names
# (e.g. "President Bola Tinubu"). Used to strip these tokens before comparing names.
PEP_NAME_PREFIXES = (
    "president",
    "vice president",
    "prime minister",
    "governor",
    "deputy governor",
    "minister",
    "senator",
    "member of parliament",
    "mp",
    "speaker",
    "chairman",
    "chief justice",
    "justice",
    "commissioner",
    "ambassador",
    "hon",
    "honourable",
    "general",
)
 
 
# ---------------------------------------------------------------------------
# Public ranking helpers
# ---------------------------------------------------------------------------
 
def rank_pep_results(query: str, results: list[Any], country: str = "", limit: int = 6) -> list[Any]:
    """Sort PEP search results by relevance score and return the top ``limit`` items.
 
    Called before passing results to the LLM extraction layer so that the model
    only sees the strongest evidence pages, not the full raw fan-out.
 
    Args:
        query:   The entity name being screened.
        results: Raw Exa result objects from :func:`search_pep`.
        country: Optional country context used to boost geo-matching results.
        limit:   Maximum number of results to return (default 6).
 
    Returns:
        Sorted list of up to ``limit`` Exa result objects, highest-scoring first.
    """
    scored = sorted(results, key=lambda item: _pep_result_score(query, item, country), reverse=True)
    return scored[:limit]
 
 
def rank_adverse_results(query: str, results: list[dict[str, Any]], country: str = "", limit: int = 6) -> list[dict[str, Any]]:
    """Filter and rank adverse-media results, keeping only genuinely adverse items.
 
    First drops any result that does not pass the :func:`_is_truly_adverse` gate,
    then sorts survivors by relevance score, and finally trims to ``limit``.
 
    Args:
        query:   The entity name being screened.
        results: Raw result dicts from :func:`search_adverse_media`.
        country: Optional country context used to boost geo-matching results.
        limit:   Maximum number of results to return (default 6).
 
    Returns:
        Filtered, sorted list of up to ``limit`` adverse result dicts.
    """
    filtered = [item for item in results if _is_truly_adverse(query, item)]
    scored = sorted(filtered, key=lambda item: _adverse_result_score(query, item, country), reverse=True)
    return scored[:limit]
 
 
# ---------------------------------------------------------------------------
# Public normalisation entry-points
# ---------------------------------------------------------------------------
 
def normalize_pep_profile(
    profile: dict[str, Any],
    query: str,
    ranked_results: list[Any],
    country: str = "",
) -> dict[str, Any]:
    """Clean, validate, and finalise a raw LLM-extracted PEP profile dict.
 
    This is the central post-processing function for PEP screening. It runs the
    same field-cleanup steps unconditionally, then branches into two classification
    paths depending on whether a dedicated classifier has already run (Path A) or
    whether we are using the legacy single-pass approach (Path B).
 
    Classification Path A (``_classified=True`` in profile)
    --------------------------------------------------------
    The classifier's decisions are preserved and reconciled against deterministic
    evidence. The normalizer can *rescue* missed direct offices, *upgrade* a
    non-match to a PEP association when clear family nexus is found, and *downgrade*
    an incorrect PEP match when identity support is weak.
 
    Classification Path B (legacy, no ``_classified`` flag)
    --------------------------------------------------------
    The normalizer performs all classification itself using the same deterministic
    helpers. This path is kept for backward compatibility.
 
    Args:
        profile:        Raw dict output from the LLM extractor or classifier.
        query:          The entity name as submitted by the caller.
        ranked_results: Ranked Exa result objects from :func:`rank_pep_results`.
        country:        Optional country context for geo resolution.
 
    Returns:
        Fully normalised and internally consistent PEP profile dict.
    """
    normalized = dict(profile)
    already_classified = normalized.pop("_classified", False)
 
    # Snapshot classifier decisions before field cleanup can overwrite them.
    # These are only used in Path A; Path B reads from ``normalized`` directly.
    classifier_is_pep = normalized.get("is_pep", False) if already_classified else None
    classifier_pep_level = normalized.get("pep_level", "") if already_classified else None
    classifier_pep_association = normalized.get("pep_association", False) if already_classified else None
    classifier_basis = normalized.get("basis_for_pep_association", "") if already_classified else None
    classifier_category = normalized.get("_classifier_category", "") if already_classified else ""
    classifier_current_positions = list(normalized.get("current_positions") or []) if already_classified else None
    classifier_previous_positions = list(normalized.get("previous_positions") or []) if already_classified else None
    classifier_organisation = normalized.get("organisation_or_party", "") if already_classified else None
    classifier_reason = list(normalized.get("reason") or []) if already_classified else None
 
    # -------------------------------------------------------------------------
    # Field cleanup — runs unconditionally for ALL profiles (Path A and Path B).
    # -------------------------------------------------------------------------
 
    # Resolve the best canonical name from evidence before using it downstream.
    canonical_query = _collapse_repeated_name(
        _canonical_name_from_evidence(normalized.get("name") or query, ranked_results)
    )
    evidence_pack = _extract_pep_evidence(canonical_query, ranked_results)
    bio_facts = _extract_biographic_facts(canonical_query, ranked_results)
    inferred_country = _infer_country_from_context(
        ranked_results, normalized.get("links", []), normalized.get("reason", [])
    )
 
    normalized["name"] = canonical_query
    subject_name = normalized["name"]
 
    normalized["middle_name"] = _clean_placeholder_text(
        normalized.get("middle_name"),
        _middle_name_from_full_name(normalized["name"], query) or bio_facts.get("middle_name", ""),
    )
    normalized["country"] = _resolve_country(
        normalized.get("country") or country,
        inferred_country,
        preserve_explicit=bool(country),
    )
    normalized["titles"] = _normalize_positions(normalized.get("titles", []) or [])
    normalized["links"] = _normalize_links(subject_name, normalized.get("links", []), ranked_results)
    normalized["aliases"] = _unique_strings(normalized.get("aliases", []))
    normalized["middle_name"] = _validate_middle_name(subject_name, normalized.get("middle_name", ""))
    normalized["other_names"] = _filter_other_names(subject_name, normalized.get("other_names", []))
 
    # Merge LLM-supplied relatives with any relatives found deterministically in evidence.
    normalized["relatives"] = _validate_relationship_entities(
        [*(normalized.get("relatives", []) or []), *evidence_pack["relatives"]],
        subject_name,
        ranked_results,
        KINSHIP_TERMS,
        allow_reason_fallback=False,
    )
    normalized["associates"] = _validate_relationship_entities(
        [*(normalized.get("associates", []) or []), *evidence_pack["associates"]],
        subject_name,
        ranked_results,
        ASSOCIATE_TERMS,
        allow_reason_fallback=False,
    )
    normalized["education"] = _clean_dict_list(
        _dedupe_education(
            [*(normalized.get("education", []) or []), *evidence_pack["education"]]
        )
    )
    normalized["education"] = [
        entry for entry in normalized["education"]
        if _education_entry_supported_by_results(subject_name, entry, ranked_results)
    ]
    normalized["image"] = _clean_dict_list(normalized.get("image", []))
 
    # Ensure additional_information has the expected shape before merging.
    normalized["additional_information"] = normalized.get("additional_information") or {
        "linkedin_profile": {},
        "instagram_profile": {},
        "facebook_profile": {},
        "twitter_profile": {},
        "notable_achievements": [],
    }
    normalized["additional_information"] = _merge_additional_information(
        normalized["additional_information"],
        _extract_additional_information(subject_name, ranked_results),
    )
 
    normalized["gender"] = _merge_confidence_object(
        normalized.get("gender"), bio_facts.get("gender"), default_value="Unknown"
    )
    normalized["age"] = _merge_confidence_object(
        normalized.get("age"), bio_facts.get("age"), default_value=""
    )
    normalized["alive_or_deceased"] = _normalize_alive_status(
        normalized.get("alive_or_deceased")
    )
    normalized["alive_or_deceased"] = _merge_alive_status(
        normalized["alive_or_deceased"],
        _extract_alive_status_from_results(subject_name, ranked_results),
    )
    normalized["information_recency"] = normalized.get(
        "information_recency"
    ) or _latest_date_from_results(ranked_results)
    normalized["date_of_birth"] = (
        _normalize_date_text(_clean_placeholder_text(normalized.get("date_of_birth"), ""))
        or bio_facts.get("date_of_birth", "")
    )
    normalized["age"] = _backfill_age_from_birth_year(
        normalized["age"], normalized["date_of_birth"], normalized["information_recency"]
    )
 
    # Identify relatives / associates who themselves appear to be PEPs — used
    # to derive PEP-association basis strings later in both paths.
    pep_linked_relatives = _filter_pep_association_entities(
        normalized["relatives"], ranked_results
    )
    pep_linked_associates = _filter_pep_association_entities(
        normalized["associates"], ranked_results
    )
 
    # =========================================================================
    # CLASSIFICATION PATH A — classifier already ran.
    # Restore all classifier decisions; apply targeted corrections where
    # deterministic evidence contradicts the classifier.
    # =========================================================================
    if already_classified:
        normalized["is_pep"] = classifier_is_pep
        normalized["pep_level"] = classifier_pep_level
        normalized["pep_association"] = classifier_pep_association
        normalized["basis_for_pep_association"] = classifier_basis
 
        # Reconcile positions from both classifier output and evidence pack.
        normalized["current_positions"], normalized["previous_positions"] = _reconcile_position_timeline(
            subject_name,
            classifier_current_positions or [],
            classifier_previous_positions or [],
            normalized.get("reason", []),
            ranked_results,
            evidence_pack,
        )
        normalized["organisation_or_party"] = _normalize_organisation_or_party(
            classifier_organisation or evidence_pack["organisation_or_party"] or _infer_organisation(ranked_results),
            normalized["current_positions"],
            ranked_results,
            normalized["country"],
        )
        normalized["reason"] = classifier_reason
 
        # Backfill: some classifier responses describe a direct office in the reason text
        # but still leave current_positions empty. Recover those positions here so the
        # final output stays internally consistent (is_pep=True requires positions).
        if normalized["is_pep"] and not normalized["pep_association"] and not normalized["current_positions"]:
            direct_reason_positions = _extract_positions_from_reasons(normalized.get("reason", []) or [])
            explicit_direct_reason = any(
                _ordered_name_or_variant_match(subject_name, reason)
                and any(marker in str(reason or "").lower() for marker in ("personally holds", "holds the office of", "current ", "serves as"))
                for reason in (normalized.get("reason", []) or [])
            )
            if direct_reason_positions["current"] and explicit_direct_reason:
                normalized["current_positions"] = _normalize_positions(
                    direct_reason_positions["current"],
                    normalized.get("reason", []),
                    ranked_results,
                )
            elif classifier_current_positions and classifier_category == "direct":
                normalized["current_positions"] = _normalize_positions(
                    classifier_current_positions,
                    normalized.get("reason", []),
                    ranked_results,
                ) or _normalize_positions(classifier_current_positions)
 
        # Backfill: fill association basis if classifier left it empty but we can infer it
        # from PEP-linked relatives or associates found during field cleanup.
        if normalized["pep_association"] and not normalized["basis_for_pep_association"]:
            relation_basis = _infer_association_basis(
                pep_linked_relatives, pep_linked_associates
            )
            if relation_basis:
                normalized["basis_for_pep_association"] = relation_basis
 
        # Override: if evidence contains an explicit family relationship sentence
        # (e.g. "John is the son of Governor Jane"), force PEP association regardless
        # of what the classifier decided. This catches cases where the extractor
        # LLM identified the relative but the classifier missed the nexus.
        explicit_basis = _explicit_relationship_basis_from_results(subject_name, ranked_results)
        if explicit_basis:
            normalized["pep_association"] = True
            normalized["basis_for_pep_association"] = explicit_basis
            normalized["is_pep"] = False
            normalized["current_positions"] = []
            normalized["previous_positions"] = []
            normalized["pep_level"] = "High Risk (Level 2)"
            normalized["reason"] = [
                f"{subject_name} is the {explicit_basis}."
            ]
 
        # Recovery: if neither direct PEP nor association was found, try to rescue
        # a direct office-holder match using stronger deterministic evidence before
        # falling back to association logic.
        if not normalized["is_pep"] and not normalized["pep_association"]:
            reason_positions = _extract_positions_from_reasons(normalized.get("reason", []) or [])
            rescued_current = _filter_positions_by_identity(
                subject_name,
                _normalize_positions(
                    [
                        *(classifier_current_positions or []),
                        *evidence_pack["current_positions"],
                        *reason_positions["current"],
                    ],
                    normalized.get("reason", []),
                    ranked_results,
                ),
                ranked_results,
            )
            rescued_previous = _filter_positions_by_identity(
                subject_name,
                _normalize_positions(
                    [
                        *(classifier_previous_positions or []),
                        *evidence_pack["previous_positions"],
                        *reason_positions["previous"],
                    ],
                    normalized.get("reason", []),
                    ranked_results,
                ),
                ranked_results,
                allow_former_markers=True,
            )
 
            # Upgrade to direct PEP if rescued positions are backed by strong identity support
            # or by the special police-alias identity check (reversed name order).
            if rescued_current and _has_direct_identity_support(
                subject_name,
                ranked_results,
                normalized.get("reason", []),
                rescued_current,
            ) or _has_supported_police_alias_identity(subject_name, ranked_results, rescued_current):
                normalized["is_pep"] = True
                normalized["pep_association"] = False
                normalized["basis_for_pep_association"] = ""
                normalized["current_positions"] = rescued_current
                normalized["previous_positions"] = rescued_previous
                normalized["organisation_or_party"] = _normalize_organisation_or_party(
                    classifier_organisation or evidence_pack["organisation_or_party"] or _infer_organisation(ranked_results),
                    normalized["current_positions"],
                    ranked_results,
                    normalized["country"],
                )
                normalized["pep_level"] = _infer_pep_level([
                    *normalized["current_positions"],
                    *normalized["previous_positions"],
                    *(normalized.get("titles") or []),
                ])
                normalized["reason"] = _normalize_reasons(
                    normalized.get("reason", []), normalized["current_positions"]
                )
            else:
                # If classifier found no relative nexus but evidence clearly shows one,
                # upgrade to association — this catches the case where the extractor LLM
                # missed the relative but the normalizer's regex found them.
                relation_basis = _infer_association_basis(
                    pep_linked_relatives, pep_linked_associates
                )
                if relation_basis:
                    normalized["pep_association"] = True
                    normalized["basis_for_pep_association"] = relation_basis
                    normalized["pep_level"] = "High Risk (Level 2)" if pep_linked_relatives else "Medium Risk (Level 3)"
                    normalized["reason"] = [
                        f"{query} has no personal public office. {relation_basis}."
                    ]
 
        # Final authoritative override: if current_positions are now populated,
        # the subject is a direct PEP regardless of prior classifier state.
        family_office_leak = (
            classifier_category in {"family_rca", "associate_rca"}
            and not (classifier_current_positions or [])
            and normalized["current_positions"]
            and all(
                any(marker in str(position or "").lower() for marker in ("president", "vice president", "governor", "prime minister"))
                for position in normalized["current_positions"]
            )
        )
        if family_office_leak:
            normalized["current_positions"] = []
            normalized["previous_positions"] = []
            normalized["titles"] = []
            normalized["organisation_or_party"] = ""
        if normalized["current_positions"] and not family_office_leak:
            normalized["is_pep"] = True
            normalized["pep_association"] = False
            normalized["basis_for_pep_association"] = ""
            normalized["pep_level"] = _infer_pep_level([
                *normalized["current_positions"],
                *normalized["previous_positions"],
                *(normalized.get("titles") or []),
            ])
            normalized["organisation_or_party"] = _normalize_organisation_or_party(
                normalized.get("organisation_or_party", ""),
                normalized["current_positions"],
                ranked_results,
                normalized["country"],
            )
            normalized["titles"] = _filter_supported_titles(
                normalized.get("titles", []),
                normalized["current_positions"],
                normalized["previous_positions"],
            )
            relation_hint = (
                explicit_basis
                or _infer_association_basis(pep_linked_relatives, pep_linked_associates)
                or _relationship_basis_from_reason_text(normalized.get("reason", []))
            )
            if relation_hint and not _positions_supported_in_ranked_evidence(
                subject_name,
                normalized["current_positions"],
                ranked_results,
            ):
                normalized["is_pep"] = False
                normalized["pep_association"] = True
                normalized["basis_for_pep_association"] = relation_hint
                normalized["pep_level"] = "High Risk (Level 2)" if any(
                    term in relation_hint.lower() for term in KINSHIP_TERMS
                ) else "Medium Risk (Level 3)"
                normalized["current_positions"] = []
                normalized["previous_positions"] = []
                normalized["organisation_or_party"] = ""
                normalized["titles"] = []
                normalized["reason"] = [f"{subject_name} is the {relation_hint}."]
        elif normalized["pep_association"] and not (
            explicit_basis
            or _infer_association_basis(pep_linked_relatives, pep_linked_associates)
            or (
                classifier_category in {"family_rca", "associate_rca"}
                and (normalized.get("basis_for_pep_association") or classifier_basis)
            )
        ):
            # Clear a stale association flag if no supporting basis can be found.
            normalized["pep_association"] = False
            normalized["basis_for_pep_association"] = ""
 
        # Clear all PEP fields if the final decision is neither direct PEP nor association.
        if not normalized["is_pep"] and not normalized["pep_association"]:
            normalized["current_positions"] = []
            normalized["previous_positions"] = []
            normalized["titles"] = []
            normalized["education"] = []
            normalized["organisation_or_party"] = ""
            normalized["pep_level"] = "Not Applicable"
            normalized["date_of_birth"] = ""
            normalized["age"] = {"value": "", "confidence": "Low"}
            normalized["reason"] = ["No clear evidence of a PEP match found in the search results"]
 
        # Last-pass position backfill from reason text:
        # if is_pep=True but current_positions is still empty, try to extract them
        # from the reason strings as a final fallback.
        final_reason_positions = _extract_positions_from_reasons(normalized.get("reason", []) or [])
        if normalized["is_pep"] and not normalized["current_positions"] and final_reason_positions["current"]:
            normalized["current_positions"] = _normalize_positions(
                final_reason_positions["current"],
                normalized.get("reason", []),
                ranked_results,
            )
            normalized["previous_positions"] = _unique_strings([
                *(normalized.get("previous_positions") or []),
                *_normalize_positions(final_reason_positions["previous"], normalized.get("reason", []), ranked_results),
            ])
            normalized["organisation_or_party"] = _normalize_organisation_or_party(
                normalized.get("organisation_or_party", ""),
                normalized["current_positions"],
                ranked_results,
                normalized["country"],
            )
            normalized["pep_level"] = _infer_pep_level([
                *normalized["current_positions"],
                *normalized["previous_positions"],
                *(normalized.get("titles") or []),
            ])
            normalized["titles"] = _filter_supported_titles(
                normalized.get("titles", []),
                normalized["current_positions"],
                normalized["previous_positions"],
            )
 
        # Guard: is_pep=True with no positions at all is an invalid state — demote.
        if normalized["is_pep"] and not normalized["current_positions"] and not normalized["previous_positions"]:
            normalized["is_pep"] = False
            normalized["pep_level"] = "Not Applicable"
            normalized["organisation_or_party"] = ""
            normalized["reason"] = ["No clear evidence of a PEP match found in the search results"]

        if classifier_category in {"family_rca", "associate_rca"}:
            normalized["is_pep"] = False
            normalized["current_positions"] = []
            normalized["previous_positions"] = []
            normalized["organisation_or_party"] = ""
            normalized["titles"] = []
            if normalized.get("basis_for_pep_association") or classifier_basis:
                normalized["pep_association"] = True
                normalized["basis_for_pep_association"] = normalized.get("basis_for_pep_association") or classifier_basis
                normalized["pep_level"] = "High Risk (Level 2)" if classifier_category == "family_rca" else "Medium Risk (Level 3)"
                normalized["reason"] = [f"{subject_name} is the {normalized['basis_for_pep_association']}."]

        # Final Path-A identity guard: a classifier's own reason text should not be
        # enough to keep a direct PEP match alive when ranked evidence does not
        # actually identify the queried subject as the office-holder.
        if normalized["is_pep"] and not (
            _has_direct_identity_support(
                subject_name,
                ranked_results,
                normalized.get("reason", []),
                normalized.get("current_positions", []),
            )
            or _has_supported_police_alias_identity(
                subject_name,
                ranked_results,
                normalized.get("current_positions", []),
            )
        ):
            relation_hint = (
                normalized.get("basis_for_pep_association")
                or classifier_basis
                or explicit_basis
                or _infer_association_basis(pep_linked_relatives, pep_linked_associates)
                or _relationship_basis_from_reason_text(normalized.get("reason", []))
            )
            if relation_hint:
                normalized["is_pep"] = False
                normalized["pep_association"] = True
                normalized["basis_for_pep_association"] = relation_hint
                normalized["pep_level"] = "High Risk (Level 2)" if any(
                    term in relation_hint.lower() for term in KINSHIP_TERMS
                ) else "Medium Risk (Level 3)"
                normalized["current_positions"] = []
                normalized["previous_positions"] = []
                normalized["organisation_or_party"] = ""
                normalized["titles"] = []
                normalized["reason"] = [f"{subject_name} is the {relation_hint}."]
            else:
                normalized["is_pep"] = False
                normalized["pep_level"] = "Not Applicable"
                normalized["current_positions"] = []
                normalized["previous_positions"] = []
                normalized["organisation_or_party"] = ""
                normalized["titles"] = []
                normalized["reason"] = ["No clear evidence of a PEP match found in the search results"]

        if (
            normalized["is_pep"]
            and ranked_results
            and normalized.get("current_positions")
            and not _positions_supported_in_ranked_evidence(
                subject_name,
                normalized["current_positions"],
                ranked_results,
            )
            and not _has_supported_police_alias_identity(
                subject_name,
                ranked_results,
                normalized["current_positions"],
            )
        ):
            relation_hint = (
                normalized.get("basis_for_pep_association")
                or classifier_basis
                or explicit_basis
                or _infer_association_basis(pep_linked_relatives, pep_linked_associates)
                or _relationship_basis_from_reason_text(normalized.get("reason", []))
            )
            normalized["is_pep"] = False
            normalized["current_positions"] = []
            normalized["previous_positions"] = []
            normalized["organisation_or_party"] = ""
            normalized["titles"] = []
            if relation_hint:
                normalized["pep_association"] = True
                normalized["basis_for_pep_association"] = relation_hint
                normalized["pep_level"] = "High Risk (Level 2)" if any(
                    term in relation_hint.lower() for term in KINSHIP_TERMS
                ) else "Medium Risk (Level 3)"
                normalized["reason"] = [f"{subject_name} is the {relation_hint}."]
            else:
                normalized["pep_association"] = False
                normalized["basis_for_pep_association"] = ""
                normalized["pep_level"] = "Not Applicable"
                normalized["reason"] = ["No clear evidence of a PEP match found in the search results"]

        # Deceased swap: move current positions to previous if the subject has died,
        # since a deceased person can no longer hold a current office.
        if (
            normalized["alive_or_deceased"].get("status") == "Deceased"
            and normalized["current_positions"]
            and not normalized["previous_positions"]
        ):
            normalized["previous_positions"] = normalized["current_positions"]
            normalized["current_positions"] = []
 
        normalized["reason"] = _finalize_pep_reasons(
            normalized.get("reason", []),
            normalized["current_positions"],
            normalized["previous_positions"],
            normalized["pep_association"],
        )
        if normalized["pep_association"] and not normalized["is_pep"] and not normalized["current_positions"]:
            normalized["organisation_or_party"] = ""
        normalized.pop("_classifier_category", None)
        return normalized
 
    # =========================================================================
    # CLASSIFICATION PATH B — legacy path, classifier has not run.
    # All classification is done deterministically here.
    # =========================================================================
    reason_positions = _extract_positions_from_reasons(normalized.get("reason", []) or [])
    normalized["current_positions"], normalized["previous_positions"] = _reconcile_position_timeline(
        subject_name,
        normalized.get("current_positions", []) or [],
        normalized.get("previous_positions", []) or [],
        normalized.get("reason", []),
        ranked_results,
        evidence_pack,
    )
    normalized["organisation_or_party"] = (
        normalized.get("organisation_or_party")
        or evidence_pack["organisation_or_party"]
        or _infer_organisation(ranked_results)
    )
    normalized["organisation_or_party"] = _normalize_organisation_or_party(
        normalized["organisation_or_party"],
        normalized["current_positions"],
        ranked_results,
        normalized["country"],
    )
    normalized["titles"] = _filter_supported_titles(
        normalized.get("titles", []),
        normalized["current_positions"],
        normalized["previous_positions"],
    )
    normalized["reason"] = _normalize_reasons(
        _unique_strings(normalized.get("reason", [])), normalized.get("current_positions", [])
    )
 
    # Merge relationship entities extracted from reason text with those from evidence.
    reason_relatives, reason_associates = _extract_relationships_from_reasons(normalized["reason"])
    normalized["relatives"] = _validate_relationship_entities(
        [*(normalized["relatives"]), *reason_relatives],
        subject_name,
        ranked_results,
        KINSHIP_TERMS,
        allow_reason_fallback=True,
    )
    normalized["associates"] = _validate_relationship_entities(
        [*(normalized["associates"]), *reason_associates],
        subject_name,
        ranked_results,
        ASSOCIATE_TERMS,
        allow_reason_fallback=False,
    )
 
    normalized["pep_association"] = bool(normalized.get("pep_association", False))
    normalized["basis_for_pep_association"] = str(
        normalized.get("basis_for_pep_association") or ""
    ).strip()
 
    # Infer PEP level from combined position evidence (current + previous + titles).
    combined_positions = [
        *normalized["current_positions"],
        *normalized["previous_positions"],
        *normalized["titles"],
    ]
    inferred_level = _infer_pep_level(combined_positions)
    if normalized.get("is_pep") or inferred_level != "Not Applicable":
        normalized["is_pep"] = True
        if inferred_level != "Not Applicable":
            normalized["pep_level"] = inferred_level
        elif not normalized.get("pep_level") or normalized.get("pep_level") == "Not Applicable":
            normalized["pep_level"] = "Medium Risk (Level 3)"
    else:
        normalized["pep_level"] = "Not Applicable"
 
    relation_basis = _infer_association_basis(pep_linked_relatives, pep_linked_associates)
    explicit_basis = _explicit_relationship_basis_from_results(subject_name, ranked_results)
 
    # Downgrade: strip direct PEP if ranked evidence cannot place the queried name
    # alongside the inferred office in an ordered-name sentence.
    if normalized["is_pep"] and not _has_direct_identity_support(
        subject_name, ranked_results, normalized["reason"], normalized["current_positions"]
    ):
        fallback_reason_current = _normalize_positions(
            reason_positions["current"],
            normalized.get("reason", []),
            ranked_results,
        )
        if not (
            fallback_reason_current
            and _positions_supported_in_ranked_evidence(
                subject_name,
                fallback_reason_current,
                ranked_results,
            )
        ):
            normalized["is_pep"] = False
            normalized["pep_level"] = "Not Applicable"
 
    # Downgrade: if is_pep was inferred purely from position keywords but the only
    # evidence linking the subject is through a relative, treat it as association.
    if normalized["is_pep"] and not normalized["current_positions"] and relation_basis:
        normalized["is_pep"] = False
        normalized["pep_level"] = "Not Applicable"
 
    # Clear fields when no PEP nexus is found.
    if not normalized["is_pep"] and not relation_basis:
        normalized["current_positions"] = []
        normalized["previous_positions"] = []
        normalized["titles"] = []
        normalized["education"] = []
        normalized["organisation_or_party"] = ""
        normalized["date_of_birth"] = ""
        normalized["age"] = {"value": "", "confidence": "Low"}
        normalized["gender"] = _normalize_confidence_object(normalized.get("gender"), "Unknown")
        normalized["reason"] = ["No clear evidence of a PEP match found in the search results"]
 
    # Set association / direct-PEP flags consistently.
    if normalized["is_pep"]:
        normalized["pep_association"] = False
        normalized["basis_for_pep_association"] = ""
    elif explicit_basis or relation_basis:
        normalized["pep_association"] = True
        normalized["basis_for_pep_association"] = explicit_basis or relation_basis
        normalized["pep_level"] = "Medium Risk (Level 3)"
        if (
            not normalized.get("reason")
            or any(
                marker in str(reason or "").lower()
                for reason in (normalized.get("reason", []) or [])
                for marker in ("no clear evidence of a pep match", "no pep nexus identified", "insufficient information")
            )
        ):
            normalized["reason"] = [f"{subject_name} is the {normalized['basis_for_pep_association']}."]
    else:
        normalized["pep_association"] = False
        normalized["basis_for_pep_association"] = ""

    if normalized["is_pep"] and normalized["current_positions"]:
        relation_hint = explicit_basis or relation_basis or _relationship_basis_from_reason_text(normalized.get("reason", []))
        if relation_hint and not _positions_supported_in_ranked_evidence(
            subject_name,
            normalized["current_positions"],
            ranked_results,
        ):
            normalized["is_pep"] = False
            normalized["pep_association"] = True
            normalized["basis_for_pep_association"] = relation_hint
            normalized["pep_level"] = "High Risk (Level 2)" if any(
                term in relation_hint.lower() for term in KINSHIP_TERMS
            ) else "Medium Risk (Level 3)"
            normalized["current_positions"] = []
            normalized["previous_positions"] = []
            normalized["organisation_or_party"] = ""
            normalized["titles"] = []
            normalized["reason"] = [f"{subject_name} is the {relation_hint}."]

    normalized["reason"] = _finalize_pep_reasons(
        normalized.get("reason", []),
        normalized["current_positions"],
        normalized["previous_positions"],
        normalized["pep_association"],
    )
 
    # Deceased swap (same logic as Path A above).
    if (
        normalized["alive_or_deceased"].get("status") == "Deceased"
        and normalized["current_positions"]
        and not normalized["previous_positions"]
    ):
        normalized["previous_positions"] = normalized["current_positions"]
        normalized["current_positions"] = []

    if normalized["pep_association"] and not normalized["is_pep"] and not normalized["current_positions"]:
        normalized["organisation_or_party"] = ""

    normalized.pop("_classifier_category", None)
    return normalized
 
 
def normalize_adverse_profile(
    profile: dict[str, Any],
    query: str,
    ranked_results: list[dict[str, Any]],
    country: str = "",
) -> dict[str, Any]:
    """Clean and rescore an adverse media profile dict against the output contract.
 
    Steps performed:
        1. Normalise each model-supplied media item against the ranked evidence.
        2. Drop items that do not pass the :func:`_is_truly_adverse` filter.
        3. If no items survive, backfill up to 3 items directly from ranked evidence.
        4. Recompute ``total``, ``weighted_score``, and ``status`` deterministically.
        5. Blank out all fields for profiles with no significant adverse media.
 
    Args:
        profile:        Raw dict output from the LLM adverse media extractor.
        query:          The entity name as submitted by the caller.
        ranked_results: Ranked adverse result dicts from :func:`rank_adverse_results`.
        country:        Optional country context for country-code normalisation.
 
    Returns:
        Normalised adverse media profile dict conforming to the output contract.
    """
    normalized = dict(profile)
    normalized["query"] = normalized.get("query") or query
    media = normalized.get("media", [])
    if not isinstance(media, list):
        media = []
 
    # Normalise each model-supplied item against ranked evidence, then filter.
    media = [_normalize_media_item(item, ranked_results, country, query) for item in media if isinstance(item, dict)]
    media = [item for item in media if _is_truly_adverse(query, item)]
 
    # Backfill from ranked evidence when the model produced no valid adverse items.
    if not media and ranked_results:
        media = [_result_to_media_item(item, country, query) for item in ranked_results[:3]]
        media = [item for item in media if _is_truly_adverse(query, item)]
 
    normalized["media"] = media
    normalized["total"] = len(media)
    normalized["weighted_score"] = round(_weighted_score(media), 2)
    normalized["status"] = _status_from_score(normalized["weighted_score"], normalized["total"])
    normalized["reason"] = _adverse_reason_from_media(media)
 
    # Blank all fields for clean / no-adverse outcomes.
    if normalized["status"] == "No Significant Adverse Media":
        normalized["reason"] = ""
        normalized["weighted_score"] = 0
        normalized["media"] = []
        normalized["total"] = 0
 
    return normalized
 
 
# ---------------------------------------------------------------------------
# Result scoring helpers
# ---------------------------------------------------------------------------
 
def _pep_result_score(query: str, item: Any, country: str) -> float:
    """Compute a relevance score for a single PEP search result.
 
    Rewards results that directly name the queried person, mention a PEP-related
    keyword, or come from a trusted source.  Penalises results that only match a
    surname while naming a different person, raw archive PDFs, and LinkedIn pages
    (which tend to be profile aggregators rather than definitive public records).
 
    Args:
        query:   The entity name being screened.
        item:    An Exa result object (SDK type).
        country: Country context used to add a geo-match bonus.
 
    Returns:
        Numeric relevance score (higher = more relevant).
    """
    haystack = _combine_text(
        getattr(item, "title", ""),
        getattr(item, "text", ""),
        " ".join(getattr(item, "highlights", []) or []),
    )
    raw_text = " ".join(str(part or "") for part in (
        getattr(item, "title", ""),
        getattr(item, "text", ""),
        " ".join(getattr(item, "highlights", []) or []),
    ))
    score = getattr(item, "score", 0) or 0
 
    score += 20 if _name_overlap(query, haystack) else 0
    score += 28 if _full_name_match(query, raw_text) else 0          # Strongest signal: all name tokens present
    score += 18 if _reversed_two_token_name_match(query, raw_text) else 0  # Surname-first reporting
    score -= 18 if _surname_collision_detected(query, raw_text) else 0     # Another person with same surname
    score += 15 if any(keyword in haystack for keyword in _all_pep_keywords()) else 0
    score += 10 if country and country.lower() in haystack else 0
    score += 12 if _trusted_source(getattr(item, "url", "")) else 0
    score += _freshness_bonus(getattr(item, "published_date", ""))
    score += 8 if _has_current_office_cue(raw_text) else 0           # Language suggesting current office
    if any(
        phrase in haystack for phrase in (
            "mourn",
            "condole",
            "condolence",
            "passing of",
            "passed away",
            "death notice",
            "dies",
            "died",
            "burial",
            "funeral",
            "obituary",
            "loses son",
            "loses daughter",
        )
    ):
        score -= 14
    score -= _archive_noise_penalty(item)
    score -= 8 if "linkedin.com" in (getattr(item, "url", "") or "").lower() else 0
 
    return score
 
 
def _adverse_result_score(query: str, item: dict[str, Any], country: str) -> float:
    """Compute a relevance score for a single adverse-media result dict.
 
    Args:
        query:   The entity name being screened.
        item:    An adverse result dict (as produced by :func:`search_adverse_media`).
        country: Country context used to add a geo-match bonus.
 
    Returns:
        Numeric relevance score (higher = more adverse / more relevant).
    """
    haystack = _combine_text(
        item.get("title", ""),
        item.get("text", ""),
        " ".join(item.get("highlights", []) or []),
    )
    score = float(item.get("score") or 0)
    score += 25 if _name_overlap(query, haystack) else 0
    score += sum(8 for keyword in NEGATIVE_KEYWORDS if keyword in haystack)  # Accumulate per adverse keyword
    score += 10 if bool(item.get("is_credible_source")) else 0
    score += 5 if country and country.lower() in haystack else 0
    return score
 
 
def _is_truly_adverse(query: str, item: dict[str, Any] | Any) -> bool:
    """Determine whether a result is genuinely adverse for the queried entity.
 
    Applies three sequential gates:
        1. **Name match**: The queried person's name must appear in the content.
           For two-token names, requires an ordered or reversed ordered match.
           For longer names, requires token overlap.
        2. **Risk keyword**: At least one adverse keyword from NEGATIVE_KEYWORDS
           must appear in the combined text.
        3. **Neutral context suppression**: Results whose phrasing matches a
           NEUTRAL_CONTEXT_PATTERNS pattern (e.g. "urges police to avoid corruption")
           are excluded even if they contain risk keywords.
 
    Args:
        query: The entity name being screened.
        item:  A result dict (adverse path) or Exa SDK result object (PEP path).
 
    Returns:
        ``True`` if the result passes all three gates; ``False`` otherwise.
    """
    if isinstance(item, dict):
        haystack = _combine_text(
            item.get("headline", "") or item.get("title", ""),
            item.get("excerpt", "") or item.get("text", ""),
            " ".join(item.get("highlights", []) or []),
        )
    else:
        haystack = _combine_text(
            getattr(item, "title", ""),
            getattr(item, "text", ""),
            " ".join(getattr(item, "highlights", []) or []),
        )
 
    # Gate 1 — name match
    query_parts = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "")) if len(part) > 1]
    if len(query_parts) == 2:
        if not (_ordered_name_match(query, haystack) or _reversed_two_token_name_match(query, haystack)):
            return False
    elif not _name_overlap(query, haystack):
        return False
 
    # Gate 2 — risk keyword present
    if not any(keyword in haystack for keyword in NEGATIVE_KEYWORDS):
        return False

    # Soft-profile suppression: generic biography/profile pieces sometimes
    # mention "allegations" in passing ("which he denies") without being a
    # concrete adverse report. Keep stronger criminal / enforcement stories.
    headline = (
        str(item.get("headline", "") or item.get("title", "")) if isinstance(item, dict)
        else str(getattr(item, "title", "") or "")
    )
    lowered_headline = headline.lower()
    if (
        ("allegation" in haystack or "allegations" in haystack)
        and "denies" in haystack
        and not any(keyword in lowered_headline for keyword in (
            "fraud", "corruption", "money laundering", "drug", "heroin", "killing",
            "probe", "investigation", "court", "dismiss", "sanction",
        ))
    ):
        return False

    # Governance-action suppression: when the subject is ordering or directing
    # an investigation into wrongdoing by others, that should not become an
    # adverse hit on the subject.
    if _subject_is_actor_not_target_in_adverse_context(query, headline, haystack):
        return False
    if _query_appears_only_as_relative_reference(query, headline, haystack):
        return False
    if _subject_is_discussing_not_implicated_in_crime(query, headline, haystack):
        return False
    if _subject_is_victim_of_false_claim_or_rumour(query, headline, haystack):
        return False

    # Gate 3 — suppress neutral context patterns
    return not any(re.search(pattern, haystack) for pattern in NEUTRAL_CONTEXT_PATTERNS)
 
 
# ---------------------------------------------------------------------------
# Media item conversion helpers
# ---------------------------------------------------------------------------
 
def _result_to_media_item(item: dict[str, Any], country: str, query: str = "") -> dict[str, Any]:
    """Convert a raw adverse search result dict into the adverse media item contract shape.
 
    Used as a backfill path when the LLM extractor returned no usable adverse
    media items and ranked evidence exists that passes the adverse filter.
 
    Args:
        item:    A ranked adverse result dict from :func:`search_adverse_media`.
        country: Country context for the ``country`` field.
        query:   Entity name used to populate the ``persons`` field.
 
    Returns:
        Adverse media item dict conforming to the output contract.
    """
    title = item.get("title", "")
    highlights = item.get("highlights", []) or []
    excerpt = highlights[0] if highlights else item.get("text", "")
    return {
        "date": item.get("published_date") or "",
        "source": item.get("url", ""),
        "headline": title,
        "excerpt": _trim(excerpt, 220),
        "score": round(_fallback_media_score(float(item.get("score") or 0), _infer_tags(title + " " + excerpt), item), 2),
        "inferring": "Negative",
        "tags": _infer_tags(title + " " + excerpt),
        "language": "English",
        "persons": _normalize_person_entities(
            query,
            _infer_subject_persons(title, excerpt, title),
            title,
            excerpt,
            title,
        ),
        "organizations": [],
        "country": _normalize_country(country),
    }


def _subject_is_actor_not_target_in_adverse_context(query: str, headline: str, text: str) -> bool:
    """Return ``True`` when the subject is acting against wrongdoing rather than being implicated.

    This catches common false positives where a public official is mentioned
    because they ordered a probe, launched an investigation, or led a crackdown.
    """
    lowered = _combine_text(headline, text)
    if not lowered:
        return False

    query_tokens = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "")) if len(part) > 1]
    subject_mentioned = _ordered_name_or_variant_match(query, f"{headline}. {text}")
    if not subject_mentioned and len(query_tokens) >= 2:
        surname = query_tokens[-1].lower()
        if surname in lowered and any(title in lowered for title in ("president", "governor", "minister", "director-general", "prime minister")):
            subject_mentioned = True
    if not subject_mentioned:
        return False

    split_clauses = re.split(r"[;|]", headline or "")
    commentary_verbs = ("lament", "laments", "lamented", "respond", "responds", "responded", "react", "reacts", "reacted", "comment", "comments", "commented", "warn", "warns", "warned")
    if len(split_clauses) > 1:
        for clause in split_clauses[1:]:
            lowered_clause = clause.lower()
            if _ordered_name_or_variant_match(query, clause) and any(verb in lowered_clause for verb in commentary_verbs):
                if not any(marker in lowered_clause for marker in ("accused", "implicated", "charged", "arrested", "convicted", "dismissed", "sanctioned")):
                    return True

    actor_patterns = (
        r"(?:order(?:s|ed)?|direct(?:s|ed)?|launch(?:es|ed)?|call(?:s|ed)? for|demand(?:s|ed)?|seek(?:s|ing)?|raise(?:s|d)? alarm over|warn(?:s|ed)? about|issue(?:s|d)? guidance|announce(?:s|d)? sanctions|order(?:s|ed)? manhunt|lament(?:s|ed)?|react(?:s|ed)? to|respond(?:s|ed)? to|comment(?:s|ed)? on)",
        r"(?:probe|investigation|inquiry|fraud|scam|scheme|manhunt|sanctions?)",
    )
    target_crime_markers = (
        "alleged",
        "claims",
        "drug trafficking",
        "money laundering",
        "corruption",
        "fraud",
        "narcotics",
        "probe",
        "investigation",
        "fraudulent investment scheme",
        "fake video",
        "manhunt",
        "sanctions",
        "fentanyl",
        "cartel",
    )
    direct_implication_markers = (
        "accused",
        "implicated",
        "linked to",
        "charged",
        "arrested",
        "dismissed",
        "sanctioned",
        "convicted",
        "under investigation",
        "prosecuted",
        "laundered",
    )
    positive_enforcement_markers = (
        "crackdown on corruption",
        "crackdown against corruption",
        "fight against corruption",
        "faced down corruption",
        "anti-corruption",
        "combat corruption",
        "reforms",
        "reform agenda",
    )

    actor_regex = rf"\b{actor_patterns[0]}\b[^.]*\b{actor_patterns[1]}\b"
    if re.search(actor_regex, lowered, flags=re.IGNORECASE):
        if any(marker in lowered for marker in target_crime_markers) and not any(marker in lowered for marker in direct_implication_markers):
            return True
    if any(marker in lowered for marker in ("issues guidance", "laments", "reacts to", "commented on", "comments on")):
        if not any(marker in lowered for marker in direct_implication_markers):
            return True
    if re.search(r"\b(?:crackdown|fight|reform)\b", lowered, flags=re.IGNORECASE):
        if any(marker in lowered for marker in positive_enforcement_markers) and not any(marker in lowered for marker in direct_implication_markers):
            return True
    if any(marker in lowered for marker in positive_enforcement_markers):
        if not any(marker in lowered for marker in direct_implication_markers):
            return True

    return False


def _subject_is_victim_of_false_claim_or_rumour(query: str, headline: str, text: str) -> bool:
    """Return ``True`` when the story is about a false claim or rumour about the subject."""
    combined = f"{headline}. {text}"
    lowered = combined.lower()
    if not _ordered_name_or_variant_match(query, combined):
        return False
    rumor_markers = (
        "false claim",
        "false claims",
        "false report",
        "false reports",
        "false obituary",
        "fake obituary",
        "fake video",
        "falsely claiming",
        "rumour",
        "rumor",
        "hoax",
        "misinformation",
    )
    return any(marker in lowered for marker in rumor_markers)


def _query_appears_only_as_relative_reference(query: str, headline: str, text: str) -> bool:
    """Return ``True`` when the query is mentioned only to identify another adverse actor."""
    combined = f"{headline}. {text}"
    lowered = combined.lower()
    if not _ordered_name_or_variant_match(query, combined):
        return False
    query_pattern = re.escape(str(query or ""))
    relation_patterns = (
        rf"\b(?:brother|sister|son|daughter|wife|husband|spouse|father|mother)\s+of\s+{query_pattern}\b",
        rf"\b{query_pattern}\b[^.]*\b(?:brother|sister|son|daughter|wife|husband|spouse|father|mother)\b",
        rf"\b(?:aide|associate|ally|campaign chief|chief of staff)\s+of\s+{query_pattern}\b",
        rf"\b{query_pattern}\b[^.]*\b(?:campaign chief|chief of staff|aide|associate|ally)\b",
    )
    if re.search(
        rf"\b{query_pattern}\b[^.]*\b(?:campaign chief|chief of staff|aide|associate|ally)\b",
        combined,
        flags=re.IGNORECASE,
    ):
        return True
    direct_implication_markers = (
        "accused",
        "implicated",
        "linked to",
        "charged",
        "arrested",
        "dismissed",
        "sanctioned",
        "convicted",
        "under investigation",
        "prosecuted",
        "laundered",
        "bribery saga involving",
    )
    return any(re.search(pattern, combined, flags=re.IGNORECASE) for pattern in relation_patterns) and not any(
        marker in lowered for marker in direct_implication_markers
    )


def _subject_is_discussing_not_implicated_in_crime(query: str, headline: str, text: str) -> bool:
    """Return ``True`` when fraud/corruption appears only as a topic, not an allegation against the subject."""
    combined = f"{headline}. {text}"
    lowered = combined.lower()
    if not _ordered_name_or_variant_match(query, combined):
        return False
    direct_implication_markers = (
        "accused",
        "implicated",
        "linked to",
        "charged",
        "arrested",
        "dismissed",
        "sanctioned",
        "convicted",
        "under investigation",
        "prosecuted",
        "laundered",
    )
    if any(marker in lowered for marker in direct_implication_markers):
        return False
    topical_markers = (
        "conference",
        "keynote address",
        "book review",
        "profile,",
        "radio 4 - profile",
        "message to",
        "attendees",
        "fighting corruption",
        "fraud conference",
        "how fraud and corruption",
        "recovered from corruption probes",
        "recovery from corruption probes",
        "anti-corruption drive",
        "fight against graft",
    )
    if re.search(r"\s(?:-|–|—)\s*[A-Z][A-Za-z' -]+$", headline.strip()):
        return True
    return any(marker in lowered for marker in topical_markers)


def _normalize_media_item(
    item: dict[str, Any],
    ranked_results: list[dict[str, Any]],
    country: str,
    query: str = "",
) -> dict[str, Any]:
    """Normalise a single model-supplied adverse media item against ranked evidence.
 
    Resolves missing URLs by matching against ranked results, fills empty scores
    from ranked evidence or tag-severity fallbacks, cleans excerpts, and
    normalises the tags and persons lists.
 
    Args:
        item:           Raw adverse media item dict from the LLM extractor.
        ranked_results: Ranked adverse result dicts used for URL and score resolution.
        country:        Country context for the ``country`` field.
        query:          Entity name used to normalise the ``persons`` field.
 
    Returns:
        Normalised adverse media item dict.
    """
    ranked_match = _find_ranked_media_match(item, ranked_results)
 
    # Resolve the source URL: prefer the model-supplied value, fall back to ranked match.
    resolved_source = item.get("source") or item.get("source_url", "")
    if resolved_source and not resolved_source.startswith("http"):
        resolved_source = _resolve_source_url(resolved_source, item.get("headline", ""), ranked_results)
    if not resolved_source and ranked_match:
        resolved_source = ranked_match.get("url", "")
 
    score = float(item.get("score") or 0)
    if score == 0 and ranked_match:
        score = float(ranked_match.get("score") or 0)
 
    excerpt = item.get("excerpt") or item.get("description") or ""
    if not excerpt and ranked_match:
        excerpt = (ranked_match.get("highlights") or [ranked_match.get("text", "")])[0]
 
    headline = item.get("headline") or item.get("title", "")
    tags = _normalize_media_tags(item.get("tags"), headline, excerpt)
    score = _fallback_media_score(score, tags, ranked_match)
 
    persons = _normalize_person_entities(
        query,
        item.get("persons") or _infer_subject_persons(
            headline, excerpt, ranked_match.get("title", "") if ranked_match else ""
        ),
        headline,
        excerpt,
        ranked_match.get("title", "") if ranked_match else "",
    )
 
    return {
        "date": item.get("date") or ranked_match.get("published_date") if ranked_match else "",
        "source": resolved_source or item.get("source_url") or "",
        "headline": headline,
        "excerpt": _trim(excerpt, 220),
        "score": round(score, 2),
        "inferring": item.get("inferring") or "Negative",
        "tags": tags,
        "language": item.get("language") or "English",
        "persons": persons,
        "organizations": item.get("organizations") or [],
        "country": _normalize_country(item.get("country") or country),
    }
 
 
def _find_ranked_media_match(item: dict[str, Any], ranked_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Find the closest ranked source item for a model-produced adverse media row.
 
    Matching is attempted first by exact headline equality, then by checking whether
    the model-supplied source URL is a sub-string of the ranked result's URL.
 
    Args:
        item:           A model-supplied adverse media item dict.
        ranked_results: Ranked adverse result dicts from the search layer.
 
    Returns:
        The first matching ranked result dict, or an empty dict if no match is found.
    """
    headline = str(item.get("headline") or item.get("title") or "").strip().lower()
    source = str(item.get("source") or item.get("source_url") or "").strip().lower()
    for ranked in ranked_results:
        ranked_title = str(ranked.get("title") or "").strip().lower()
        ranked_url = str(ranked.get("url") or "").strip().lower()
        if headline and headline == ranked_title:
            return ranked
        if source and source in ranked_url:
            return ranked
    return {}
 
 
def _fallback_media_score(score: float, tags: list[list[Any]], ranked_match: dict[str, Any] | None) -> float:
    """Return the best available score for a media item when the primary score is absent.
 
    Priority order:
        1. The existing score (returned immediately if > 0).
        2. The score from the matched ranked result.
        3. The mean normalised weight of the item's adverse tags.
        4. 0 if no fallback is available.
 
    Args:
        score:        The existing item score (may be 0 or missing).
        tags:         Normalised tag list (list of [label, weight] pairs).
        ranked_match: The matched ranked result dict, or None.
 
    Returns:
        Best available score as a float.
    """
    if score > 0:
        return score
    ranked_match = ranked_match or {}
    ranked_score = float(ranked_match.get("score") or 0)
    if ranked_score > 0:
        return ranked_score
    normalized_tag_weights = [
        _normalize_tag_weight(tag[1])
        for tag in tags
        if isinstance(tag, (list, tuple)) and len(tag) == 2 and tag[1] is not None
    ]
    if normalized_tag_weights:
        return min(sum(normalized_tag_weights) / len(normalized_tag_weights), 100)
    return 0
 
 
def _infer_subject_persons(headline: str, excerpt: str, fallback_title: str = "") -> list[str]:
    """Extract named persons from adverse headline and excerpt text.
 
    Used as a backfill when the LLM extractor left the ``persons`` field empty.
    Only returns names that look like real person names (checked via
    :func:`_looks_like_person_name`).
 
    Args:
        headline:       The article headline.
        excerpt:        The article excerpt or highlight text.
        fallback_title: An additional title string to scan if headline is empty.
 
    Returns:
        Deduplicated list of up to 3 cleaned person name strings.
    """
    combined = " ".join(str(part or "") for part in (headline, excerpt, fallback_title))
    candidates = re.findall(r"\b([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){1,3})\b", combined)
    cleaned: list[str] = []
    for candidate in candidates:
        person = _clean_person_name(candidate)
        if _looks_like_person_name(person):
            cleaned.append(_title_case_preserve(person))
    return _unique_strings(cleaned)[:3]
 
 
def _normalize_media_tags(tags: Any, headline: str, excerpt: str) -> list[list[Any]]:
    """Normalise a raw tag list and fill missing weights from ADVERSE_TAG_WEIGHTS.
 
    If the input tags list is empty or all weights are None, infers tags from
    the headline and excerpt using :func:`_infer_tags`.
 
    Args:
        tags:     Raw tags value from the LLM extractor (may be None, a list of
                  [label, weight] pairs, or other shapes).
        headline: Article headline text used for tag inference.
        excerpt:  Article excerpt text used for tag inference.
 
    Returns:
        Normalised list of [label, weight] pairs.
    """
    normalized: list[list[Any]] = []
    for tag in tags or []:
        if isinstance(tag, (list, tuple)) and len(tag) == 2:
            label = str(tag[0] or "").strip()
            weight = tag[1]
            if label:
                normalized.append([label, _normalize_tag_weight(weight) if weight is not None else None])
    inferred = _infer_tags(" ".join([str(headline), str(excerpt)]))
    if not normalized:
        return inferred
    if all(tag[1] is None for tag in normalized):
        return inferred or [[tag[0], 60] for tag in normalized]
    return normalized
 
 
def _normalize_person_entities(
    query: str,
    persons: list[Any],
    headline: str,
    excerpt: str,
    fallback_title: str = "",
) -> list[str]:
    """Normalise the persons list in an adverse media item.
 
    Cleans each name, then filters to only keep names equivalent to the queried
    entity when the query name appears in the article text (avoids attributing
    another person's adverse result to the subject).
 
    Args:
        query:          The entity name being screened.
        persons:        Raw persons list from the LLM extractor.
        headline:       Article headline used for context matching.
        excerpt:        Article excerpt used for context matching.
        fallback_title: Additional title text for context matching.
 
    Returns:
        Deduplicated list of up to 3 normalised person name strings.
    """
    combined = " ".join(str(part or "") for part in (headline, excerpt, fallback_title))
    cleaned: list[str] = []
    for candidate in persons or []:
        person = _clean_person_name(candidate)
        if _looks_like_person_name(person):
            cleaned.append(_title_case_preserve(person))
    if query and _name_overlap(query, combined):
        # Restrict to names equivalent to the query to avoid mixing in other subjects.
        cleaned = [name for name in cleaned if _names_equivalent(name, query)]
        cleaned.insert(0, _title_case_preserve(query))
    return _unique_strings(cleaned)[:3]
 
 
def _adverse_reason_from_media(media: list[dict[str, Any]]) -> str:
    """Derive a human-readable reason string from the top adverse media item.
 
    Args:
        media: Normalised list of adverse media item dicts.
 
    Returns:
        The headline of the top item, or a trimmed excerpt if no headline exists.
        Returns an empty string if ``media`` is empty.
    """
    if not media:
        return ""
    top = media[0]
    headline = str(top.get("headline") or "").strip()
    excerpt = str(top.get("excerpt") or "").strip()
    if headline:
        return headline
    return _trim(excerpt, 180)
 
 
# ---------------------------------------------------------------------------
# Country / link normalisation helpers
# ---------------------------------------------------------------------------
 
def _normalize_country(value: str) -> str:
    """Normalise a country name or code to an ISO 3166-1 alpha-2 code.
 
    Supports common English names and a small set of aliases used in Nigerian
    KYC/AML workflows. Unknown values are truncated to two characters.
 
    Args:
        value: Raw country string (e.g. "Nigeria", "NIGERIAN", "NG").
 
    Returns:
        Two-character country code string, or empty string if input is blank.
    """
    text = str(value or "").strip().upper()
    if not text:
        return ""
    aliases = {
        "NIGERIA": "NG",
        "NIGERIAN": "NG",
        "ZAMBIA": "ZM",
        "ZAMBIAN": "ZM",
        "UNITED STATES": "US",
        "USA": "US",
        "UNITED KINGDOM": "GB",
        "UK": "GB",
        "INDIA": "IN",
        "INDIAN": "IN",
        "CHINA": "CN",
        "CHINESE": "CN",
        "UKRAINE": "UA",
        "UKRAINIAN": "UA",
        "GHANA": "GH",
        "GHANAIAN": "GH",
        "GERMANY": "DE",
        "GERMAN": "DE",
        "FRANCE": "FR",
        "FRENCH": "FR",
    }
    return aliases.get(text, text[:2])
 
 
def _resolve_country(value: str, inferred: str, preserve_explicit: bool = False) -> str:
    """Choose between a model-supplied country and a context-inferred country.
 
    Prefers the inferred value when it differs from the model-supplied value,
    because inferred country is derived from the actual evidence text and is
    therefore less likely to be a hallucination or placeholder.
 
    Args:
        value:    Model-supplied country string.
        inferred: Country inferred from ranked evidence by :func:`_infer_country_from_context`.
 
    Returns:
        Normalised two-character country code string.
    """
    normalized_value = _normalize_country(value)
    normalized_inferred = _normalize_country(inferred)
    if preserve_explicit:
        return normalized_value or normalized_inferred
    if normalized_inferred and normalized_value and normalized_inferred != normalized_value:
        return normalized_inferred
    return normalized_value or normalized_inferred
 
 
def _normalize_links(query: str, current: list[str], ranked_results: list[Any]) -> list[str]:
    """Return a clean deduplicated list of source URLs.

    Falls back to the URLs of the top 5 ranked results when the model-supplied
    list is empty, but only keeps results that still look related to the
    screened subject.

    Args:
        query:          Canonical name of the screened subject.
        current:        Model-supplied links list.
        ranked_results: Ranked Exa result objects.
 
    Returns:
        Deduplicated list of non-empty URL strings.
    """
    links = [link for link in current if isinstance(link, str) and link.strip()]
    if not links:
        candidates = [
            getattr(item, "url", "")
            for item in ranked_results[:8]
            if _result_has_subject_identity(query, item)
        ]
        # When we have stronger non-social pages, prefer those over incidental
        # LinkedIn/profile links that merely mention the subject.
        non_social = [url for url in candidates if not _is_social_profile_url(url)]
        links = (non_social or candidates)[:5]
    return _unique_strings(links)
 
 
# ---------------------------------------------------------------------------
# PEP level inference
# ---------------------------------------------------------------------------
 
def _infer_pep_level(positions: list[str]) -> str:
    """Infer the PEP risk level from a list of office/position label strings.
 
    Checks the joined position text against ``PEP_RISK_TAXONOMY`` in order
    (highest risk first). Local government chairman positions are always
    classified as Medium Risk (Level 3) regardless of other taxonomy matches.
 
    Args:
        positions: List of position label strings (current + previous + titles).
 
    Returns:
        One of the ``PEP_RISK_TAXONOMY`` keys, or ``"Not Applicable"`` if no
        taxonomy keyword is matched.
    """
    text = " ".join(position.lower() for position in positions)
 
    # Local government chairman / vice-chairman have a fixed risk level that
    # overrides the keyword-order logic below to avoid accidental Level-2 matches.
    if "chairman" in text and (
        "local government" in text or "local government area" in text or "lga" in text or "lcda" in text or "local council" in text
    ):
        return "Medium Risk (Level 3)"
    if "vice chairman" in text and (
        "local government" in text or "local government area" in text or "lga" in text or "lcda" in text or "local council" in text
    ):
        return "Medium Risk (Level 3)"
 
    for risk_level, keywords in PEP_RISK_TAXONOMY.items():
        if any(keyword in text for keyword in keywords):
            return risk_level
 
    return "Not Applicable"
 
 
# ---------------------------------------------------------------------------
# Position normalisation helpers
# ---------------------------------------------------------------------------
 
def _normalize_positions(
    positions: list[Any],
    reasons: list[str] | None = None,
    ranked_results: list[Any] | None = None,
) -> list[str]:
    """Convert raw position payloads into clean label strings.
 
    Runs each item through :func:`_position_to_label`, deduplicates, strips
    generic placeholder phrases, and removes speculative office claims.
 
    Args:
        positions:      Raw list of position payloads (dicts, strings, or serialised
                        dict strings from older LLM outputs).
        reasons:        Model-supplied reason strings; passed to :func:`_is_speculative_position`
                        for context-aware filtering.
        ranked_results: Ranked evidence objects; passed to :func:`_is_speculative_position`.
 
    Returns:
        Deduplicated list of clean position label strings.
    """
    cleaned = _dedupe_position_labels([_position_to_label(position) for position in positions])
    reasons = reasons or []
    ranked_results = ranked_results or []
 
    # When a local government position is confirmed, drop bare "Minister" labels
    # which often leak in from category templates rather than actual evidence.
    if any(_is_local_government_position(position) for position in cleaned):
        cleaned = [position for position in cleaned if position.lower() != "minister"]
 
    # Drop private-sector leadership titles that are not public offices.
    cleaned = [position for position in cleaned if not _looks_like_private_sector_position_label(position)]

    # Drop placeholder LGA references like "Chairman of our Local Government Area".
    cleaned = [position for position in cleaned if not _has_generic_local_government_area(position)]
 
    # Remove positions that appear only in speculative / aspirational language.
    cleaned = [position for position in cleaned if not _is_speculative_position(position, reasons, ranked_results)]
 
    return cleaned
 
 
def _dedupe_position_labels(positions: list[str]) -> list[str]:
    """Collapse tiny punctuation variants so equivalent labels only appear once.
 
    Uses :func:`_position_equivalence_key` to normalise before comparing, which
    strips all whitespace, hyphens, and casing differences.
 
    Args:
        positions: List of raw position label strings.
 
    Returns:
        Deduplicated list preserving first-seen order.
    """
    kept: list[str] = []
    seen: set[str] = set()
    for position in positions:
        if not position:
            continue
        key = _position_equivalence_key(position)
        if key in seen:
            continue
        seen.add(key)
        kept.append(position)
    return kept
 
 
def _position_equivalence_key(position: str) -> str:
    """Normalise a position label for equivalence comparison.
 
    Strips all whitespace and hyphens and lower-cases the result so that
    "Director-General" and "director general" produce the same key.
 
    Args:
        position: A position label string.
 
    Returns:
        Normalised key string suitable for set-based deduplication.
    """
    return re.sub(r"[\s-]+", "", str(position or "")).lower()
 
 
def _reconcile_position_timeline(
    query: str,
    current_positions: list[Any],
    previous_positions: list[Any],
    reasons: list[str],
    ranked_results: list[Any],
    evidence_pack: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Split office history into current vs. former roles using deterministic checks.
 
    Merges positions from the classifier output and the evidence pack, then
    filters each bucket through :func:`_filter_positions_by_identity` to keep
    only positions that are actually attributed to the queried person in evidence.
    Positions that appear in both buckets are moved to ``previous_positions`` only.
 
    Args:
        query:              The entity name being screened.
        current_positions:  Raw current-position list from the classifier.
        previous_positions: Raw previous-position list from the classifier.
        reasons:            Model-supplied reason strings for context.
        ranked_results:     Ranked Exa result objects used for identity support checks.
        evidence_pack:      Optional pre-extracted evidence dict from :func:`_extract_pep_evidence`.
 
    Returns:
        A ``(current, previous)`` tuple of deduplicated, identity-filtered
        position label lists.
    """
    evidence_pack = evidence_pack or {}
    reasons = reasons or []
 
    current_candidates = _normalize_positions(
        [*(current_positions or []), *(evidence_pack.get("current_positions") or [])],
        reasons,
        ranked_results,
    )
    previous_candidates = _normalize_positions(
        [*(previous_positions or []), *(evidence_pack.get("previous_positions") or [])],
        reasons,
        ranked_results,
    )
 
    reason_positions = _extract_positions_from_reasons(reasons)
 
    # Filter each bucket by identity: only keep positions supported for this person.
    current_supported = _filter_positions_by_identity(query, current_candidates, ranked_results)
    previous_supported = _filter_positions_by_identity(
        query,
        [*previous_candidates, *reason_positions["previous"]],
        ranked_results,
        allow_former_markers=True,
    )
 
    # Add reason-derived previous positions when they have direct identity support.
    if reason_positions["previous"] and _has_direct_identity_support(
        query, ranked_results, reasons, reason_positions["previous"]
    ):
        previous_supported = _unique_strings([
            *previous_supported,
            *_normalize_positions(reason_positions["previous"], reasons, ranked_results),
        ])
 
    # Recover current positions from reason text when they have explicit identity support
    # (e.g. "John currently serves as Governor of Lagos").
    explicit_reason_support = any(
        _ordered_name_or_variant_match(query, reason)
        and any(marker in str(reason or "").lower() for marker in ("personally holds", "holds the office of", "current ", "serves as"))
        for reason in reasons
    )
    if not current_supported and reason_positions["current"] and (
        _has_direct_identity_support(query, ranked_results, reasons, reason_positions["current"])
        or explicit_reason_support
    ):
        current_supported = _normalize_positions(reason_positions["current"], reasons, ranked_results)
 
    # If the same title appears in "current" and is also explicitly backed by former-service
    # language, keep it only in previous_positions to avoid contradicting the timeline.
    overlap = {position for position in current_supported if position in previous_supported}
    current_supported = [position for position in current_supported if position not in overlap]
    previous_supported = _unique_strings([*previous_supported, *sorted(overlap)])
 
    return _unique_strings(current_supported), _unique_strings(previous_supported)
 
 
def _filter_positions_by_identity(
    query: str,
    positions: list[str],
    ranked_results: list[Any],
    allow_former_markers: bool = False,
) -> list[str]:
    """Keep only positions that are actually attributed to the queried person in evidence.
 
    Delegates to :func:`_position_supported_by_evidence` per position and
    deduplicates the survivors.
 
    Args:
        query:               The entity name being screened.
        positions:           Candidate position label list to filter.
        ranked_results:      Ranked Exa result objects.
        allow_former_markers: When ``True``, positions backed by former-service
                              language ("served as", "ex-") are also kept.
 
    Returns:
        Deduplicated list of identity-supported position label strings.
    """
    if not ranked_results:
        return positions
    kept: list[str] = []
    for position in positions:
        if _position_supported_by_evidence(query, position, ranked_results, allow_former_markers=allow_former_markers):
            kept.append(position)
    return _unique_strings(kept)
 
 
def _position_supported_by_evidence(
    query: str,
    position: str,
    ranked_results: list[Any],
    allow_former_markers: bool = False,
) -> bool:
    """Require the queried name and the office language to appear together in ranked evidence.
 
    This is one of the primary false-positive filters in the system. Articles
    often mention the screened person next to other politicians or speculative
    offices. This helper ensures a position is only kept when:
        - An explicit role extraction from the evidence matches the position, OR
        - The queried person's name and the role phrase appear in the same sentence
          in a directionally correct way (the office belongs to the person, not
          someone else mentioned nearby).
 
    Args:
        query:               The entity name being screened.
        position:            The position label to validate.
        ranked_results:      Ranked Exa result objects (top 6 are checked).
        allow_former_markers: When ``True``, former-service language is accepted.
 
    Returns:
        ``True`` if at least one evidence item supports the position for this person.
    """
    # Only role-defining words are used here; trailing geography like Lagos or Oyo
    # should not prove the office by itself.
    role_terms = _position_core_terms(position)
    if not role_terms:
        return False
    normalized_position = _clean_position_label(position)
 
    for item in ranked_results[:6]:
        title = getattr(item, "title", "") or ""
        combined = " ".join(_result_snippets(item))
 
        if _is_local_government_position(position):
            # Local government positions require the specific area name to match
            # or a direct title phrase to avoid area confusion.
            expected_area = _expected_local_government_area(position)
            extracted_local = _extract_positions_from_text(query, combined, title)
            if any(_position_equivalence_key(candidate) == _position_equivalence_key(normalized_position) for candidate in extracted_local):
                return True
            if expected_area and _supports_local_government_roster_entry(query, combined, expected_area):
                return True
            if _supports_direct_local_government_title(query, combined, expected_area):
                return True
            continue
 
        # Prefer explicit office extraction first, then fall back to sentence-level checks.
        extracted_current = _extract_positions_from_text(query, combined, title)
        if any(_position_equivalence_key(candidate) == _position_equivalence_key(normalized_position) for candidate in extracted_current):
            return True
 
        extracted_previous = _extract_previous_positions_from_text(query, combined, title)
        if allow_former_markers and any(_position_equivalence_key(candidate) == _position_equivalence_key(normalized_position) for candidate in extracted_previous):
            return True
 
        # Sentence-level fallback: scan each sentence for ordered name + role phrase.
        subject_context = False
        for sentence in _iter_sentences(combined):
            lowered_sentence = sentence.lower()
            direct_subject = _ordered_name_or_variant_match(query, sentence)
            contextual_subject = allow_former_markers and subject_context and re.search(r"\b(he|his|she|her)\b", lowered_sentence)
 
            if not direct_subject and not contextual_subject:
                subject_context = direct_subject
                continue
 
            # Reject sentences with former-service markers when only checking current roles.
            if not allow_former_markers and _has_former_service_marker(lowered_sentence) and _sentence_contains_role_term(lowered_sentence, role_terms):
                subject_context = direct_subject
                continue
 
            if allow_former_markers and (
                _has_former_service_marker(lowered_sentence)
            ) and _sentence_contains_role_term(lowered_sentence, role_terms):
                return True
 
            if (
                direct_subject
                and _sentence_contains_role_term(lowered_sentence, role_terms)
                and _supports_direct_role_phrase(lowered_sentence, role_terms)
                and _subject_linked_to_role_phrase(query, sentence, role_terms)
            ):
                return True
 
            subject_context = direct_subject
    return False
 
 
def _position_core_terms(position: str) -> list[str]:
    """Extract only the role-defining words from a position label.
 
    Splits at the first "of" or "for" preposition to remove trailing geography
    (e.g. "Lagos State" from "Governor of Lagos State"), then returns the
    meaningful tokens from the role phrase only.
 
    Args:
        position: A position label string (e.g. "Governor of Lagos State").
 
    Returns:
        List of lower-case role word tokens (e.g. ["governor"]).
    """
    lowered_position = str(position or "").lower().strip()
    if not lowered_position:
        return []
    role_phrase = re.split(r"\b(?:of|for)\b", lowered_position, maxsplit=1)[0].strip()
    multi_word_roles = (
        "first lady",
        "vice president",
        "prime minister",
        "director-general",
        "director general",
        "member of parliament",
        "police commander",
    )
    for role in multi_word_roles:
        if role in role_phrase:
            return [role]
    terms = [
        term
        for term in re.findall(r"[A-Za-z][A-Za-z'-]+", role_phrase)
        if len(term) > 2 and term not in {"the", "and"}
    ]
    return terms
 
 
def _sentence_contains_role_term(sentence: str, role_terms: list[str]) -> bool:
    """Check whether a sentence contains any role term as a whole word.
 
    Uses word-boundary assertions to avoid partial-word false matches
    (e.g. "governorship" matching "governor").
 
    Args:
        sentence:   Lower-cased sentence text.
        role_terms: List of role-defining word tokens.
 
    Returns:
        ``True`` if any role term appears as a whole word in the sentence.
    """
    return any(re.search(rf"\b{re.escape(term)}\b", sentence) for term in role_terms)
 
 
def _supports_direct_role_phrase(sentence: str, role_terms: list[str]) -> bool:
    """Require an explicit office-assignment phrase, not just loose co-occurrence.
 
    Checks for constructions like "is the governor", "serves as governor",
    "governor of X", and short single-token appositives for common roles.
 
    Args:
        sentence:   Lower-cased sentence text.
        role_terms: List of role-defining word tokens.
 
    Returns:
        ``True`` if an explicit office-assignment construction is found.
    """
    lowered_sentence = str(sentence or "").lower()
    if _has_campaign_or_aspirant_context(lowered_sentence):
        strong_current_markers = (
            "currently serves",
            "current president",
            "current governor",
            "serves as",
            "serving as",
            "appointed",
            "sworn in as",
            "inaugurated as",
            "holds the office of",
            "incumbent",
        )
        if not any(marker in lowered_sentence for marker in strong_current_markers):
            return False

    return any(
        re.search(rf"\b(?:is|was|serves as|served as|serving as|appointed|sworn in as|holds the office of|current|currently serving as)\s+(?:the\s+)?{re.escape(term)}\b", sentence)
        or re.search(rf"\b{re.escape(term)}\s+of\b", sentence)
        or re.search(rf"\b{re.escape(term)}\b", sentence) and len(role_terms) == 1 and term in {"senator", "minister", "commissioner", "ambassador", "speaker", "president", "governor", "prime minister", "vice president"}
        for term in role_terms
    )
 
 
def _subject_linked_to_role_phrase(query: str, sentence: str, role_terms: list[str]) -> bool:
    """Verify that the office phrase belongs to the screened person, not another person.
 
    Checks directional patterns (e.g. "Bola Tinubu, is the President") and blocks
    bridge terms that would indicate the office belongs to a relative or associate.
    Single-token roles are also checked for simple appositive patterns.
 
    Args:
        query:      The entity name being screened.
        sentence:   The original (non-lower-cased) sentence text.
        role_terms: List of role-defining word tokens.
 
    Returns:
        ``True`` if the office phrase is linked to the queried person in the sentence.
    """
    lowered_sentence = sentence.lower()
    query_tokens = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "")) if len(part) > 1]
    query_variants = [str(query or "")]
    if len(query_tokens) >= 3:
        query_variants.append(f"{query_tokens[0]} {query_tokens[-1]}")
    query_patterns = [re.escape(variant) for variant in _unique_strings(query_variants) if variant]
    role_pattern = "|".join(re.escape(term) for term in role_terms)
    if not role_pattern:
        return False

    # Relation bridge terms mean the role belongs to someone else, not the subject.
    blocked_bridge_terms = (
        "associate of",
        "known associate of",
        "son of",
        "daughter of",
        "father of",
        "mother of",
        "brother of",
        "sister of",
        "wife of",
        "husband of",
        "spouse of",
        "ally of",
        "relative of",
    )
    if any(term in lowered_sentence for term in blocked_bridge_terms):
        return False

    # Patterns that directly link the query name to the role phrase.
    for query_pattern in query_patterns:
        directional_patterns = [
            rf"{query_pattern},?\s+(?:is|was|serves as|served as|appointed as|appointed|current)\s+(?:the\s+)?(?:{role_pattern})\b",
            rf"{query_pattern}\b[^.]{{0,180}}\b(?:serving as|serves as|served as|is|was)\b[^.]{{0,80}}\b(?:{role_pattern})\b",
            rf"{query_pattern},?\s+(?:the\s+)?(?:{role_pattern})\s+of\b",
            rf"(?:the\s+)?(?:{role_pattern})\s+of\b[^.]*?\b{query_pattern}\b",
        ]
        if any(re.search(pattern, sentence, flags=re.IGNORECASE) for pattern in directional_patterns):
            return True

    # Additional positional checks for governor and president (high-value roles).
    for query_pattern in query_patterns:
        if "governor" in role_terms and re.search(rf"\b{query_pattern}\b(?:\W+\w+){{0,12}}\W+governor of\b", sentence, flags=re.IGNORECASE):
            return True
        if "president" in role_terms and re.search(rf"\b{query_pattern}\b(?:\W+\w+){{0,12}}\W+president of\b", sentence, flags=re.IGNORECASE):
            return True

    # Single-token roles like senator often appear as appositives right after the name.
    if len(role_terms) == 1 and role_terms[0] in {"senator", "minister", "commissioner", "ambassador", "speaker", "president", "governor", "prime minister", "vice president"}:
        return any(
            re.search(rf"\b{query_pattern}\b(?:\W+\w+){{0,4}}\W+{re.escape(role_terms[0])}\b", lowered_sentence, flags=re.IGNORECASE) is not None
            or re.search(rf"\b{re.escape(role_terms[0])}\b(?:\W+\w+){{0,4}}\W+{query_pattern}\b", lowered_sentence, flags=re.IGNORECASE) is not None
            for query_pattern in query_patterns
        )

    return False
 
 
# ---------------------------------------------------------------------------
# Local government position helpers
# ---------------------------------------------------------------------------
 
def _is_local_government_position(position: str) -> bool:
    """Return ``True`` if the position label describes a local government chairman role.
 
    Args:
        position: A position label string.
 
    Returns:
        ``True`` if "chairman" and any of "local government", "lcda", or
        "local council" appear in the label.
    """
    lowered = str(position or "").lower()
    return "chairman" in lowered and ("local government" in lowered or "lcda" in lowered or "local council" in lowered)
 
 
def _expected_local_government_area(position: str) -> str:
    """Extract the LGA name from a "Chairman of X Local Government Area" label.
 
    Args:
        position: A position label string.
 
    Returns:
        The extracted LGA name in title case, or an empty string if not found.
    """
    match = re.search(r"chairman of (.+?) local government area", str(position or ""), flags=re.IGNORECASE)
    return _title_case_preserve(match.group(1).strip()) if match else ""
 
 
def _has_generic_local_government_area(position: str) -> bool:
    """Return ``True`` if the position label uses a placeholder LGA phrase.
 
    Placeholder phrases like "Chairman of our Local Government Area" are generated
    by some LLM response patterns and must be dropped before classification.
 
    Args:
        position: A position label string.
 
    Returns:
        ``True`` if a generic/placeholder LGA phrase is detected.
    """
    lowered = str(position or "").lower()
    return any(
        phrase in lowered
        for phrase in (
            "chairman of our local government area",
            "chairman of this local government area",
            "executive chairman of our local council development area",
            "executive chairman of this local council development area",
            "executive chairman of our local government area",
            "executive chairman of this local government area",
        )
    )
 
 
def _supports_local_government_roster_entry(query: str, combined: str, expected_area: str) -> bool:
    """Check whether the query name appears as a chairman entry in an LGA roster.
 
    LGA chairmen are often published as colon-separated or dash-separated
    ``Area Name: Chairman Name`` lists. This function scans for both formats.
 
    Args:
        query:         The entity name being screened.
        combined:      Full evidence text to scan.
        expected_area: The LGA name from the position label (may be empty).
 
    Returns:
        ``True`` if the query name is found paired with the expected area in a roster.
    """
    # Colon-separated format: "Surulere: John Doe"
    for match in re.finditer(r"(?:^|\n|\s)(?:\d+\.\s*)?([A-Z][A-Za-z' -]{2,60})\s*:\s*([A-Z][A-Za-z' -]{4,80})", combined):
        area = _title_case_preserve(match.group(1).strip())
        candidate_name = _clean_person_name(match.group(2))
        if not _looks_like_local_government_area(area):
            continue
        if expected_area and area != expected_area:
            continue
        if _ordered_name_or_variant_match(query, candidate_name):
            return True
 
    # Dash-separated format: "John Doe — Surulere"
    for match in re.finditer(r"([A-Z][A-Za-z' -]{4,80})\s+[Ã¢â¬â-]\s+([A-Z][A-Za-z' -]{2,60})", combined):
        raw_name = match.group(1).strip()
        candidate_name = _clean_person_name(raw_name)
        area = _title_case_preserve(match.group(2).strip())
        if _starts_with_office_prefix(raw_name) or not _looks_like_local_government_area(area):
            continue
        if expected_area and area != expected_area:
            continue
        if _ordered_name_or_variant_match(query, candidate_name):
            return True
 
    return False
 
 
def _supports_direct_local_government_title(query: str, combined: str, expected_area: str) -> bool:
    """Check whether any evidence sentence directly names the queried person as an LGA chairman.
 
    Args:
        query:         The entity name being screened.
        combined:      Full evidence text to scan.
        expected_area: The LGA name from the position label (may be empty for any-area match).
 
    Returns:
        ``True`` if a matching LGA chairman sentence is found.
    """
    for sentence in _iter_sentences(combined):
        lowered_sentence = sentence.lower()
        if not _ordered_name_or_variant_match(query, sentence):
            continue
        if not any(phrase in lowered_sentence for phrase in ("executive chairman", "elected chairman", "chairman of")):
            continue
        if expected_area and expected_area.lower() not in lowered_sentence:
            continue
        if "local government" in lowered_sentence or "local council" in lowered_sentence or "lcda" in lowered_sentence:
            return True
    return False


def _has_campaign_or_aspirant_context(text: str) -> bool:
    """Return ``True`` when a sentence describes a campaign, aspiration, or candidacy.

    This keeps phrases like "sole candidate", "chairmanship aspirant", and
    "obtains nomination form" from being promoted into current office labels.
    """
    lowered = str(text or "").lower()
    return any(
        marker in lowered
        for marker in (
            "sole candidate",
            "candidate for",
            "run for president",
            "running for president",
            "ran for president",
            "run for the position of president",
            "declared his intention to run",
            "declared her intention to run",
            "chairmanship candidate",
            "chairmanship aspirant",
            "aspirant",
            "president-elect",
            "president elect",
            "presidential candidate",
            "presidential aspirant",
            "vice-presidential candidate",
            "vice presidential candidate",
            "running mate",
            "flag bearer",
            "nomination form",
            "obtains chairmanship form",
            "obtains nomination form",
            "chairmanship race",
            "campaign",
        )
    )


def _is_speculative_position(position: str, reasons: list[str], ranked_results: list[Any]) -> bool:
    """Return ``True`` if a position only appears in aspirational / speculative language.
 
    Guards against hallucinated or premature office claims (e.g. "considered for
    the role of Governor"). Explicitly whitelists well-established positions that
    are never speculative (e.g. President of Nigeria).
 
    Args:
        position:       The position label to evaluate.
        reasons:        Model-supplied reason strings.
        ranked_results: Ranked evidence objects.
 
    Returns:
        ``True`` if the position should be removed as speculative.
    """
    lowered_position = str(position or "").lower().strip()
    if not lowered_position:
        return True
 
    # Narrow whitelist — keep only roles whose extraction path is already highly
    # constrained and not commonly confused with campaign language.
    if _is_local_government_position(position):
        return False
    if lowered_position.startswith("police commander of "):
        return False
    if lowered_position.startswith("member of ") and "local government service commission" in lowered_position:
        return False
 
    # Collect all evidence text for pattern scanning.
    relevant_terms = [token for token in lowered_position.split() if len(token) > 3]
    evidence_chunks = [str(part or "") for part in reasons]
    evidence_chunks.extend(" ".join(_result_snippets(item)) for item in ranked_results[:5])
    lowered_evidence = " ".join(evidence_chunks).lower()

    # Former-office evidence should not be discarded as speculative. This keeps
    # "former governor" / "former senator" style pages contributing to
    # previous_positions even when the same article also discusses candidacy.
    for chunk in evidence_chunks:
        lowered_chunk = chunk.lower()
        for term in relevant_terms:
            if (
                f"former {term}" in lowered_chunk
                or f"ex-{term}" in lowered_chunk
                or f"served as {term}" in lowered_chunk
                or f"served as the {term}" in lowered_chunk
                or f"previously served as {term}" in lowered_chunk
                or f"previously served as the {term}" in lowered_chunk
            ):
                return False

    # "Minister" is a high-ambiguity label that must appear with explicit current-office
    # language to be accepted.
    if lowered_position == "minister":
        if any(pattern in lowered_evidence for pattern in SPECULATIVE_POSITION_PATTERNS):
            return True
        if "current minister" not in lowered_evidence and "serves as minister" not in lowered_evidence and "appointed minister" not in lowered_evidence:
            return True
 
    # For other positions, reject only when we see speculative role discussion
    # and never see a strong non-speculative support sentence for the same role.
    speculative_found = False
    strong_support_found = False
    for chunk in evidence_chunks:
        for sentence in _iter_sentences(chunk):
            lowered_sentence = sentence.lower()
            if not any(term in lowered_sentence for term in relevant_terms):
                continue
            if any(
                f"serves as {term}" in lowered_sentence
                or f"serving as {term}" in lowered_sentence
                or f"is {term}" in lowered_sentence
                or f"was {term}" in lowered_sentence
                or f"{term} of" in lowered_sentence
                for term in relevant_terms
            ):
                strong_support_found = True
            if any(pattern in lowered_sentence for pattern in SPECULATIVE_POSITION_PATTERNS):
                speculative_found = True

    return speculative_found and not strong_support_found
 
 
# ---------------------------------------------------------------------------
# Organisation normalisation
# ---------------------------------------------------------------------------
 
def _normalize_organisation_or_party(
    value: str,
    positions: list[str],
    ranked_results: list[Any],
    country: str,
) -> str:
    """Normalise the ``organisation_or_party`` field for a PEP profile.
 
    Applies position-context overrides first (police force, LGA, governorship,
    presidency), then validates the candidate value for noise, falling back to
    :func:`_fallback_public_body` if needed.
 
    Args:
        value:          Raw organisation value from the model or evidence.
        positions:      Resolved current position labels (used for context overrides).
        ranked_results: Ranked evidence objects (used to check for noise).
        country:        Resolved country code for the fallback label.
 
    Returns:
        Clean organisation or party name string.
    """
    candidate = _clean_position_label(str(value or "").strip())
 
    # Position-context overrides take priority over the model-supplied value.
    if any("police commander" in str(position or "").lower() for position in positions):
        return "Nigeria Police Force"
    if any(_is_local_government_position(position) for position in positions):
        # Use the LGA name from the position label when available.
        for position in positions:
            match = re.search(r"of\s+(.+)$", position, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return "Local Government"
    for position in positions:
        governor_match = re.search(r"^Governor of (.+?)$", position, flags=re.IGNORECASE)
        if governor_match:
            return f"{_title_case_preserve(governor_match.group(1).replace(' State', '').strip())} State Government"
    for position in positions:
        president_match = re.match(r"^President of (?:the )?(.+?)$", position, flags=re.IGNORECASE)
        if president_match:
            body = _title_case_preserve(president_match.group(1).strip())
            body = re.sub(r"\bOf\b", "of", body)
            body = re.sub(r"\bThe\b", "the", body)
            return body
 
    if _looks_like_noise(candidate):
        return _fallback_public_body(positions, country)
 
    return candidate
 
 
def _infer_organisation(results: list[Any]) -> str:
    """Heuristically extract an organisation name from ranked evidence text.
 
    Scans for title-cased strings that include a TRUSTED_ORG_HINTS token
    (e.g. "Ministry of Finance" or "Democratic Party").
 
    Args:
        results: Ranked Exa result objects to scan.
 
    Returns:
        The first plausible organisation name found, or an empty string.
    """
    for item in results:
        haystack = _combine_text(
            getattr(item, "title", ""),
            getattr(item, "text", ""),
            " ".join(getattr(item, "highlights", []) or []),
        )
        for hint in TRUSTED_ORG_HINTS:
            match = re.search(
                rf"([A-Z][A-Za-z&' -]{{2,80}}{hint}[A-Za-z&' -]{{0,40}})",
                haystack,
                flags=re.IGNORECASE,
            )
            if match:
                candidate = match.group(1).strip()
                if not _looks_like_noise(candidate):
                    return candidate
    return ""
 
 
# ---------------------------------------------------------------------------
# Evidence extraction helpers
# ---------------------------------------------------------------------------
 
def _extract_pep_evidence(query: str, results: list[Any]) -> dict[str, Any]:
    """Pull deterministic PEP fields from ranked evidence snippets.
 
    Scans each ranked result for snippets that mention the queried person, then
    extracts positions, education, relatives, associates, and an organisation
    name using regex-based helpers.  Results are deduplicated before returning.
 
    Args:
        query:   The entity name being screened.
        results: Ranked Exa result objects.
 
    Returns:
        Dict with keys: ``organisation_or_party``, ``current_positions``,
        ``previous_positions``, ``education``, ``relatives``, ``associates``.
    """
    organisation = ""
    current_positions: list[str] = []
    previous_positions: list[str] = []
    education: list[dict[str, Any]] = []
    relatives: list[str] = []
    associates: list[str] = []
 
    for item in results:
        if _profile_like_result_extends_query_to_different_name(query, item):
            continue
        snippets = _result_snippets(item)
        source_url = getattr(item, "url", "") or ""
        # Only process snippets that reference the queried person directly.
        relevant_snippets = [
            snippet for snippet in snippets
            if _ordered_name_or_variant_match(query, snippet) or _ordered_name_or_variant_match(query, getattr(item, "title", ""))
        ]
        for snippet in relevant_snippets:
            if not organisation:
                organisation = _extract_organisation_from_text(snippet)
            current_positions.extend(_extract_positions_from_text(query, snippet, getattr(item, "title", "")))
            previous_positions.extend(_extract_previous_positions_from_text(query, snippet, getattr(item, "title", "")))
            education.extend(_extract_education_from_text(snippet, source_url))
            relatives.extend(_extract_named_relationships(query, snippet, KINSHIP_TERMS))
            associates.extend(_extract_named_relationships(query, snippet, ASSOCIATE_TERMS))
 
    return {
        "organisation_or_party": organisation,
        "current_positions": _unique_strings(current_positions),
        "previous_positions": _unique_strings(previous_positions),
        "education": _dedupe_education(education),
        "relatives": _validate_relationship_entities(relatives, query, results, KINSHIP_TERMS),
        "associates": _validate_relationship_entities(associates, query, results, ASSOCIATE_TERMS),
    }
 
 
def _latest_date_from_results(results: list[Any]) -> str:
    """Return the most recent published date string across a set of Exa results.
 
    Args:
        results: List of Exa result objects.
 
    Returns:
        ISO 8601 date string (YYYY-MM-DD) of the most recently published result,
        or an empty string if no dates are found.
    """
    dates: list[str] = []
    for item in results:
        value = str(getattr(item, "published_date", "") or "").strip()
        if value:
            dates.append(value[:10])
    return max(dates) if dates else ""
 
 
# ---------------------------------------------------------------------------
# Confidence object helpers
# ---------------------------------------------------------------------------
 
def _normalize_confidence_object(value: Any, default_value: str) -> dict[str, str]:
    """Normalise a confidence payload dict and strip angle-bracket placeholder artifacts.
 
    Args:
        value:         Raw value from the LLM output (dict, string, or None).
        default_value: Default for the ``value`` field when the input is empty.
 
    Returns:
        Dict with ``"value"`` and ``"confidence"`` string keys.
    """
    if isinstance(value, dict):
        return {
            "value": _clean_placeholder_text(value.get("value"), default_value),
            "confidence": _clean_placeholder_text(value.get("confidence"), "Low"),
        }
    return {"value": default_value, "confidence": "Low"}
 
 
def _merge_confidence_object(
    current: Any,
    extracted: dict[str, str] | None,
    default_value: str,
) -> dict[str, str]:
    """Prefer deterministic evidence when the model leaves a low-confidence placeholder.
 
    Only replaces the ``value`` field when the current value is the default,
    empty, or "Unknown" — preserving any confident model-supplied value.
 
    Args:
        current:       Raw confidence object from the model output.
        extracted:     Deterministically extracted confidence object, or None.
        default_value: The default string used to detect placeholder values.
 
    Returns:
        Merged confidence object dict.
    """
    normalized = _normalize_confidence_object(current, default_value)
    if not extracted:
        return normalized
    current_value = _clean_placeholder_text(normalized.get("value"), default_value)
    if current_value in {default_value, "", "Unknown"}:
        normalized["value"] = _clean_placeholder_text(extracted.get("value"), current_value)
        normalized["confidence"] = _clean_placeholder_text(extracted.get("confidence"), normalized.get("confidence", "Low"))
    return normalized
 
 
# ---------------------------------------------------------------------------
# Name helpers
# ---------------------------------------------------------------------------
 
def _strip_name_prefixes(candidate: str) -> str:
    """Remove common honorific and office-title prefixes from a candidate name string.
 
    Args:
        candidate: Raw name candidate, possibly starting with titles like "President".
 
    Returns:
        Name string with leading title tokens removed.
 
    Example:
        >>> _strip_name_prefixes("President Bola Tinubu")
        'Bola Tinubu'
    """
    prefixes = {
        "president", "vice", "prime", "governor", "deputy", "minister", "senator",
        "justice", "chief", "general", "hon", "honourable", "commissioner", "ambassador",
    }
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]+", str(candidate or ""))
    while tokens and tokens[0].lower() in prefixes:
        tokens = tokens[1:]
    return " ".join(tokens)
 
 
def _canonical_name_from_evidence(current_name: str, results: list[Any]) -> str:
    """Choose the strongest evidence-backed full name when query token order may be off.
 
    Scans ranked results for title-cased multi-word strings that are re-orderings
    or fuller versions of the current name (e.g. finds "Bola Ahmed Tinubu" when
    ``current_name`` is "Tinubu Bola"). Scoring mirrors the logic in
    :func:`_candidate_name_score` in the search helpers module.
 
    Args:
        current_name: The name string to start from (model output or original query).
        results:      Ranked Exa result objects to mine for candidates.
 
    Returns:
        The best canonical name string found, defaulting to ``current_name``
        if no better candidate scores higher.
    """
    query_tokens = [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(current_name or ""))]
    if len(query_tokens) < 2:
        return _title_case_preserve(str(current_name or ""))
 
    best_name = _title_case_preserve(str(current_name or ""))
    best_score = -1.0
    pattern = re.compile(r"\b([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){1,3})\b")
 
    for item in results[:6]:
        text = " ".join(_result_snippets(item))
        trusted_bonus = 12 if _trusted_source(getattr(item, "url", "") or "") else 0
        for match in pattern.finditer(text):
            candidate = _strip_name_prefixes(
                " ".join(part.capitalize() for part in re.findall(r"[A-Za-z][A-Za-z'-]+", match.group(1)))
            )
            candidate_tokens = [token.lower() for token in candidate.split()]
            if not all(token in candidate_tokens for token in query_tokens):
                continue
            score = len(candidate_tokens) * 10 + trusted_bonus
 
            if len(query_tokens) == 2:
                # Two-token names: first and last must align exactly with the query.
                if not (candidate_tokens[0] == query_tokens[0] and candidate_tokens[-1] == query_tokens[-1]):
                    continue
                score += 20
            else:
                # Three+ token names: only accept exact token sets or pure re-orderings.
                # Heading fragments like "Bola Ahmed Tinubu Official" are rejected.
                if len(candidate_tokens) != len(query_tokens):
                    continue
                if candidate_tokens == query_tokens:
                    score += 20
                elif sorted(candidate_tokens) == sorted(query_tokens):
                    score += 8
                else:
                    continue
 
            if score > best_score:
                best_score = score
                best_name = candidate
 
    return best_name
 
 
def _middle_name_from_full_name(full_name: str, original_query: str) -> str:
    """Extract a middle token when the canonical name clearly contains one.
 
    Only returns a non-empty string for exactly three-token full names where
    the first and last tokens correspond to the first two tokens of the query.
 
    Args:
        full_name:       The resolved canonical full name.
        original_query:  The original query name string.
 
    Returns:
        The middle name token in title case, or an empty string.
 
    Example:
        >>> _middle_name_from_full_name("Bola Ahmed Tinubu", "Bola Tinubu")
        'Ahmed'
    """
    full_tokens = [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(full_name or ""))]
    query_tokens = [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(original_query or ""))]
    if len(full_tokens) == 3 and len(query_tokens) >= 2 and all(
        token.lower() in [part.lower() for part in full_tokens] for token in query_tokens[:2]
    ):
        return _title_case_preserve(full_tokens[1])
    if len(full_tokens) == 3:
        return _title_case_preserve(full_tokens[1])
    return ""


def _validate_middle_name(full_name: str, middle_name: str) -> str:
    """Keep middle_name only when it fits the resolved canonical full name structure."""
    candidate = _clean_placeholder_text(middle_name, "")
    if not candidate:
        return ""
    full_tokens = [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(full_name or ""))]
    candidate_tokens = [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(candidate or ""))]
    if len(full_tokens) < 3 or not candidate_tokens:
        return ""
    expected_middle = [_title_case_preserve(token) for token in full_tokens[1:-1]]
    observed_middle = [_title_case_preserve(token) for token in candidate_tokens]
    return " ".join(observed_middle) if observed_middle == expected_middle else ""


def _filter_other_names(query: str, names: list[str]) -> list[str]:
    """Drop alternate names that only extend a short query into a different trailing surname."""
    query_tokens = [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "")) if len(token) > 1]
    kept: list[str] = []
    for value in names or []:
        cleaned = _clean_person_name(value)
        if not cleaned:
            continue
        candidate_name = _strip_name_prefixes(cleaned)
        if len(query_tokens) == 2 and _query_is_prefix_of_longer_person_name(query_tokens, candidate_name):
            continue
        if not _names_equivalent(query, candidate_name):
            continue
        kept.append(cleaned)
    return _unique_strings(kept)


def _positions_supported_in_ranked_evidence(
    query: str,
    positions: list[str],
    ranked_results: list[Any],
    allow_former_markers: bool = False,
) -> bool:
    """Return ``True`` when at least one position is directly supported in ranked evidence."""
    if not positions or not ranked_results:
        return False
    return any(
        _position_supported_by_evidence(
            query,
            position,
            ranked_results,
            allow_former_markers=allow_former_markers,
        )
        for position in positions
    )
 
 
def _extract_biographic_facts(query: str, results: list[Any]) -> dict[str, Any]:
    """Extract simple biographic facts directly from ranked evidence snippets.
 
    Attempts to find: middle name, date of birth, age, and gender. All facts
    are extracted from snippets that contain the queried name (ordered match).
 
    Args:
        query:   The entity name being screened.
        results: Ranked Exa result objects.
 
    Returns:
        Dict with keys ``middle_name``, ``date_of_birth``, ``gender``, ``age``.
        Values are empty strings / ``None`` when not found.
    """
    facts: dict[str, Any] = {
        "middle_name": "",
        "date_of_birth": "",
        "gender": None,
        "age": None,
    }
    query_tokens = [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or ""))]
 
    # Collect only snippets that reference the queried person.
    relevant_snippets: list[str] = []
    for item in results[:6]:
        if _profile_like_result_extends_query_to_different_name(query, item):
            continue
        title = getattr(item, "title", "") or ""
        for snippet in _result_snippets(item):
            if _ordered_name_match(query, snippet) or _ordered_name_match(query, title):
                relevant_snippets.append(snippet)
    text_blob = "\n".join(relevant_snippets)
 
    # Middle name: look for "FirstName MiddleName LastName" pattern in text.
    if len(query_tokens) == 2:
        pattern = re.compile(
            rf"\b{re.escape(query_tokens[0])}\s+([A-Z][A-Za-z'-]+)\s+{re.escape(query_tokens[-1])}\b",
            flags=re.IGNORECASE,
        )
        match = pattern.search(text_blob)
        if match:
            facts["middle_name"] = _title_case_preserve(match.group(1))
 
    # Date of birth: try multiple common formats in order.
    dob_patterns = (
        r"\b(?:born\s+|date of birth[:\s]+)(\d{1,2}\s+[A-Z][a-z]+\s+\d{4})\b",   # 12 March 1970
        r"\b(?:born\s+|date of birth[:\s]+)([A-Z][a-z]+\s+\d{1,2},\s+\d{4})\b",   # March 12, 1970
        r"\bdate of birth[:\s]+(\d{4}-\d{2}-\d{2})\b",                              # 1970-03-12
        r"\b(?:born\s+in\s+|born\s+|date of birth[:\s]+)(\d{4})\b",                 # born 1970
    )
    for dob_pattern in dob_patterns:
        match = re.search(dob_pattern, text_blob, flags=re.IGNORECASE)
        if match:
            facts["date_of_birth"] = _normalize_date_text(match.group(1))
            break
 
    # Age: look for "N years old" or "aged N".
    age_match = re.search(r"\b(\d{2,3})\s+years?\s+old\b|\baged\s+(\d{2,3})\b", text_blob, flags=re.IGNORECASE)
    if age_match:
        facts["age"] = {"value": next(group for group in age_match.groups() if group), "confidence": "Medium"}
    elif facts["date_of_birth"]:
        # Compute age from DOB when no explicit age mention is found.
        computed_age = _compute_age_from_dob(facts["date_of_birth"], _latest_date_from_results(results))
        if computed_age:
            facts["age"] = {"value": str(computed_age), "confidence": "Medium"}
 
    # Gender: infer from pronoun frequency (he/his vs. she/her).
    lowered = text_blob.lower()
    male_hits = lowered.count(" he ") + lowered.count(" his ")
    female_hits = lowered.count(" she ") + lowered.count(" her ")
    if male_hits > female_hits and male_hits > 0:
        facts["gender"] = {"value": "Male", "confidence": "Medium"}
    elif female_hits > male_hits and female_hits > 0:
        facts["gender"] = {"value": "Female", "confidence": "Medium"}
 
    return facts


def _extract_alive_status_from_results(query: str, results: list[Any]) -> dict[str, str] | None:
    """Extract an explicit alive/deceased signal from evidence snippets.

    Only returns a value when the queried person is named in the same sentence
    as a strong life-status cue, which keeps obituary-style signals from
    bleeding across to nearby names in crowded articles.
    """
    for item in results[:6]:
        title = getattr(item, "title", "") or ""
        for snippet in _result_snippets(item):
            for sentence in _iter_sentences(_combine_text(title, snippet)):
                if not _ordered_name_or_variant_match(query, sentence):
                    continue
                lowered = sentence.lower()
                if not _sentence_asserts_subject_death(query, sentence):
                    continue

                status = "Deceased"
                date_of_death = ""
                for pattern in (
                    r"\b(?:died|passed away|was killed|was shot dead)\s+on\s+(\d{1,2}\s+[A-Z][a-z]+\s+\d{4})\b",
                    r"\b(?:died|passed away|was killed|was shot dead)\s+on\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})\b",
                    r"\bdate of death[:\s]+(\d{4}-\d{2}-\d{2})\b",
                    r"\b(?:died|passed away|date of death[:\s]+)\s+(\d{4})\b",
                ):
                    match = re.search(pattern, sentence, flags=re.IGNORECASE)
                    if match:
                        date_of_death = _normalize_date_text(match.group(1))
                        break
                return {"status": status, "date_of_death": date_of_death}
    return None


# ---------------------------------------------------------------------------
# Date / age helpers
# ---------------------------------------------------------------------------
 
def _normalize_date_text(value: str) -> str:
    """Convert common date string formats into ISO 8601 (YYYY-MM-DD).
 
    Tries three full-date formats in order, then accepts a bare four-digit year.
 
    Args:
        value: Raw date string extracted from text.
 
    Returns:
        ISO 8601 date string, bare year string, or empty string if conversion fails.
    """
    text = str(value or "").strip()
    for fmt in ("%d %B %Y", "%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    if re.fullmatch(r"\d{4}", text):
        return text
    return ""
 
 
def _compute_age_from_dob(date_of_birth: str, reference_date: str) -> int | None:
    """Compute age from a normalised DOB and the freshest evidence date available.
 
    Handles both full ISO dates (YYYY-MM-DD) and bare birth years (YYYY).
 
    Args:
        date_of_birth:  Normalised DOB string (ISO 8601 or bare year).
        reference_date: Reference date string (ISO 8601) from the freshest evidence.
 
    Returns:
        Computed age as an integer, or ``None`` if computation fails.
    """
    if not date_of_birth or not reference_date:
        return None
    if re.fullmatch(r"\d{4}", date_of_birth.strip()):
        try:
            birth_year = int(date_of_birth.strip())
            ref_year = int(reference_date[:4])
        except ValueError:
            return None
        age = ref_year - birth_year
        return age if age >= 0 else None
    try:
        dob = datetime.strptime(date_of_birth[:10], "%Y-%m-%d").date()
        ref = datetime.strptime(reference_date[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    age = ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))
    return age if age >= 0 else None
 
 
def _normalize_alive_status(value: Any) -> dict[str, str]:
    """Normalise the ``alive_or_deceased`` field into the contract shape.
 
    Args:
        value: Raw value from the LLM output (dict or None).
 
    Returns:
        Dict with ``"status"`` (default "Unknown") and ``"date_of_death"`` keys.
    """
    if isinstance(value, dict):
        return {
            "status": _clean_placeholder_text(value.get("status"), "Unknown"),
            "date_of_death": _clean_placeholder_text(value.get("date_of_death"), ""),
        }
    return {"status": "Unknown", "date_of_death": ""}


def _merge_alive_status(current: Any, extracted: dict[str, str] | None) -> dict[str, str]:
    """Merge deterministic life-status evidence into the contract field conservatively.

    Deterministic evidence only overrides when it is stronger than the current
    value, especially for explicit deceased signals that should beat a weak
    model guess sourced from profile-style pages.
    """
    normalized = _normalize_alive_status(current)
    if not extracted:
        return normalized

    extracted_status = _clean_placeholder_text(extracted.get("status"), "Unknown")
    extracted_dod = _clean_placeholder_text(extracted.get("date_of_death"), "")
    current_status = _clean_placeholder_text(normalized.get("status"), "Unknown")

    if extracted_status == "Deceased":
        normalized["status"] = "Deceased"
        if extracted_dod:
            normalized["date_of_death"] = extracted_dod
        return normalized

    if current_status in {"", "Unknown"} and extracted_status in {"Alive", "Deceased"}:
        normalized["status"] = extracted_status
        if extracted_dod:
            normalized["date_of_death"] = extracted_dod
    return normalized
 
 
def _clean_placeholder_text(value: Any, default: str = "") -> str:
    """Strip angle-bracket placeholder artifacts and return the default if blank.
 
    LLM outputs sometimes contain literal ``<string>`` or ``<value>`` placeholders.
    This function removes surrounding angle brackets and returns the default when
    the cleaned string is empty.
 
    Args:
        value:   Raw value to clean (coerced to string).
        default: Fallback value when the cleaned string is empty.
 
    Returns:
        Cleaned string, or ``default`` if empty after cleaning.
    """
    text = str(value or "").strip()
    text = text.strip("<>").strip()
    return text or default
 
 
def _backfill_age_from_birth_year(
    age_obj: Any,
    date_of_birth: str,
    reference_date: str,
) -> dict[str, str]:
    """Keep age conservative but do not leave it blank when only a birth year is known.
 
    Confidence is set to "Low" when only a year is available (no month/day),
    and "Medium" when a full ISO date is used for computation.
 
    Args:
        age_obj:        Current age confidence object from the model output.
        date_of_birth:  Normalised DOB string.
        reference_date: Freshest evidence date for age computation.
 
    Returns:
        Updated age confidence object dict.
    """
    current = _normalize_confidence_object(age_obj, "")
    computed_age = _safe_current_age(date_of_birth, reference_date)
    if current["value"]:
        if computed_age is None:
            return current
        try:
            observed = int(str(current["value"]).strip())
        except ValueError:
            return {"value": str(computed_age), "confidence": "Low" if re.fullmatch(r"\d{4}", str(date_of_birth or "").strip()) else "Medium"}
        if abs(observed - computed_age) <= 2:
            return current
        return {"value": str(computed_age), "confidence": "Low" if re.fullmatch(r"\d{4}", str(date_of_birth or "").strip()) else "Medium"}
    computed_age = computed_age
    if computed_age is None:
        return current
    confidence = "Low" if re.fullmatch(r"\d{4}", str(date_of_birth or "").strip()) else "Medium"
    return {"value": str(computed_age), "confidence": confidence}


def _safe_current_age(date_of_birth: str, reference_date: str) -> int | None:
    """Use the fresher of evidence recency and today's date for age calculation."""
    ref = str(reference_date or "")[:10]
    today = datetime.now().date().isoformat()
    chosen_reference = ref if ref and ref > today else today
    return _compute_age_from_dob(date_of_birth, chosen_reference)
 
 
# ---------------------------------------------------------------------------
# Source / URL quality helpers
# ---------------------------------------------------------------------------
 
def _trusted_source(url: str) -> bool:
    """Return ``True`` if the URL belongs to a high-credibility source.
 
    Checks for government, parliament, assembly, Reuters, BBC, and cabinet domains.
 
    Args:
        url: URL string to evaluate.
 
    Returns:
        ``True`` if any trust-signal token is found in the URL's host.
    """
    host = urlparse(url or "").netloc.lower()
    return any(token in host for token in ("gov", "parliament", "assembly", "reuters", "bbc", "cabinet"))
 
 
def _source_name_from_url(url: str) -> str:
    """Extract a human-readable source name from a URL (the host without www.).
 
    Args:
        url: URL string.
 
    Returns:
        Host string without ``www.`` prefix, or the raw URL if parsing fails.
    """
    host = urlparse(url or "").netloc.lower().replace("www.", "")
    return host or url
 
 
# ---------------------------------------------------------------------------
# Tag / scoring helpers
# ---------------------------------------------------------------------------
 
def _infer_tags(text: str) -> list[list[Any]]:
    """Infer adverse risk tags from free text using ADVERSE_TAG_WEIGHTS.
 
    Scans the lower-cased text for each keyword in ADVERSE_TAG_WEIGHTS and
    returns up to 4 matching [label, weight] pairs.
 
    Args:
        text: Free text to scan (headline + excerpt, typically).
 
    Returns:
        List of up to 4 [label, weight] pairs, ordered by ADVERSE_TAG_WEIGHTS iteration.
    """
    lowered = text.lower()
    tags: list[list[Any]] = []
    for keyword, weight in ADVERSE_TAG_WEIGHTS.items():
        if keyword in lowered:
            tags.append([keyword, weight])
    return tags[:4]
 
 
def _weighted_score(media: list[dict[str, Any]]) -> float:
    """Compute the mean weighted adverse score across all media items.
 
    Each item's score is derived from its raw ``score`` field, boosted by a
    fraction of the normalised tag weights and an extra bump for the most
    serious categories (fraud, corruption, money laundering, sanctions, toxic waste).
    The result is capped at 100 before averaging.
 
    Args:
        media: List of normalised adverse media item dicts.
 
    Returns:
        Mean weighted score as a float; 0.0 if ``media`` is empty.
    """
    if not media:
        return 0
    weights = []
    for item in media:
        base = float(item.get("score") or 0)
        if base <= 1:
            base *= 100  # Normalise [0, 1] scores to [0, 100] range
        tags = item.get("tags") or []
        normalized_tag_weights = [
            _normalize_tag_weight(tag[1])
            for tag in tags
            if isinstance(tag, (list, tuple)) and len(tag) == 2
        ]
        tag_bonus = sum(normalized_tag_weights) / 4
        # Extra boost for the most serious categories.
        if any(
            str(tag[0]).lower() in {"fraud", "corruption", "money laundering", "sanction", "sanctions", "toxic waste"}
            for tag in tags
            if isinstance(tag, (list, tuple)) and len(tag) == 2
        ):
            tag_bonus += 12
        weights.append(min(base + tag_bonus, 100))
    return sum(weights) / len(weights)
 
 
def _status_from_score(weighted_score: float, total: int) -> str:
    """Map a numeric weighted score and item count to a human-readable risk status.
 
    Args:
        weighted_score: Mean weighted adverse score (0–100).
        total:          Total number of adverse media items.
 
    Returns:
        One of: "No Significant Adverse Media", "Potential Low Risk",
        "Potential Medium Risk", or "Potential High Risk".
    """
    if total == 0:
        return "No Significant Adverse Media"
    if weighted_score >= 70:
        return "Potential High Risk"
    if weighted_score >= 35:
        return "Potential Medium Risk"
    return "Potential Low Risk"
 
 
# ---------------------------------------------------------------------------
# Text utility helpers
# ---------------------------------------------------------------------------
 
def _combine_text(*parts: str) -> str:
    """Join text parts with spaces and lower-case the result.
 
    Args:
        *parts: Variable number of text strings (None-safe).
 
    Returns:
        Lower-cased, space-joined string.
    """
    return " ".join(str(part or "") for part in parts).lower()
 
 
def _name_overlap(query: str, haystack: str) -> bool:
    """Return ``True`` if at least min(2, n_tokens) query tokens appear in the haystack.
 
    Used as a broad name-matching gate; does not require ordered or contiguous
    token matching.
 
    Args:
        query:    The entity name being screened.
        haystack: Lower-cased text to search.
 
    Returns:
        ``True`` if the overlap threshold is met.
    """
    query_parts = [part for part in re.split(r"\s+", query.lower()) if len(part) > 2]
    haystack = str(haystack or "").lower()
    if not query_parts:
        return False
    return sum(1 for part in query_parts if part in haystack) >= max(1, min(2, len(query_parts)))
 
 
def _full_name_match(query: str, candidate: str) -> bool:
    """Return ``True`` if all query name tokens appear in the candidate text.
 
    Stronger than :func:`_name_overlap` — every token must be present.
    Used as a high-signal PEP result scoring bonus.
 
    Args:
        query:     The entity name being screened.
        candidate: Text to search (case-insensitive via lower-casing).
 
    Returns:
        ``True`` if every query token (len > 2) appears in the candidate.
    """
    query_tokens = [part for part in re.split(r"\s+", str(query or "").lower()) if len(part) > 2]
    candidate_tokens = [part for part in re.split(r"\s+", str(candidate or "").lower()) if len(part) > 2]
    if len(query_tokens) < 2 or len(candidate_tokens) < 2:
        return False
    return all(token in candidate_tokens for token in query_tokens)
 
 
def _reversed_two_token_name_match(query: str, candidate: str) -> bool:
    """Return ``True`` when evidence flips a two-token name order.
 
    News and official notices sometimes write names as ``Surname Given`` even
    when the search query came in as ``Given Surname``. We reward that signal
    for retrieval, but keep the boost smaller than an exact ordered match so a
    reordered alias cannot dominate stronger canonical evidence by itself.
 
    Args:
        query:     The entity name (expected to have exactly 2 tokens).
        candidate: Text to search for the reversed token pair.
 
    Returns:
        ``True`` if the reversed two-token sequence appears in the candidate.
    """
    query_tokens = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "").lower()) if len(part) > 1]
    candidate_tokens = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(candidate or "").lower()) if len(part) > 1]
    if len(query_tokens) != 2 or len(candidate_tokens) < 2:
        return False
    reversed_query = [query_tokens[1], query_tokens[0]]
    for index in range(len(candidate_tokens) - 1):
        if candidate_tokens[index:index + 2] == reversed_query:
            return True
    return False
 
 
def _freshness_bonus(value: str) -> float:
    """Return a recency bonus for PEP result scoring.
 
    More recently published pages are more likely to reflect a person's current
    office; older pages may describe past roles or have been superseded.
 
    Args:
        value: Published date string from the Exa result.
 
    Returns:
        Bonus float: 12.0 (≤1 year), 8.0 (1–3 years), 4.0 (3–8 years), 0.0 (older or unknown).
    """
    text = str(value or "").strip()
    if not text:
        return 0.0
    published = None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            published = datetime.strptime(text, fmt)
            break
        except ValueError:
            published = None
    if published is None:
        return 0.0
    if published.tzinfo is not None:
        published = published.replace(tzinfo=None)
    age_days = max(0, (datetime.now() - published).days)
    if age_days <= 365:
        return 12.0
    if age_days <= 365 * 3:
        return 8.0
    if age_days <= 365 * 8:
        return 4.0
    return 0.0
 
 
def _has_current_office_cue(text: str) -> bool:
    """Return ``True`` if the text contains language suggesting a currently held office.
 
    Used as a small bonus in PEP result scoring to surface pages that discuss
    active appointments.
 
    Args:
        text: Combined text from the result (title + body + highlights).
 
    Returns:
        ``True`` if any current-office cue phrase is found.
    """
    lowered = str(text or "").lower()
    return any(
        cue in lowered for cue in (
            "appointed",
            "appoints",
            "sworn in",
            "inaugurated",
            "currently serves",
            "serves as",
            "commander",
            "chairman",
            "governor",
            "president",
            "commissioner of police",
        )
    )
 
 
def _archive_noise_penalty(item: Any) -> float:
    """Compute a penalty for raw archive PDFs and blank-title documents.
 
    These pages often outrank fresher identity pages in search but contain
    little structured biographical information useful for PEP classification.
 
    Args:
        item: An Exa result object.
 
    Returns:
        Penalty float to subtract from the result score (18.0 for blank-title PDFs).
    """
    url = str(getattr(item, "url", "") or "").lower()
    title = str(getattr(item, "title", "") or "").strip()
    penalty = 0.0
    if ("bitstream" in url or url.endswith(".pdf") or ".pdf?" in url) and not title:
        penalty += 18.0
    return penalty
 
 
def _surname_collision_detected(query: str, candidate: str) -> bool:
    """Return ``True`` when the candidate matches only a surname while naming a different person.
 
    Detects the common false-positive pattern where an article about another person
    with the same surname scores highly for the queried name.
 
    Args:
        query:     The entity name being screened (at least two tokens needed).
        candidate: Combined text from the result.
 
    Returns:
        ``True`` if the surname matches but the given name does not appear in the text
        alongside another identifiable person's name.
    """
    query_tokens = [part for part in re.split(r"\s+", str(query or "").lower()) if len(part) > 2]
    if len(query_tokens) < 2:
        return False
    given_name = query_tokens[0]
    surname = query_tokens[-1]
    candidate_tokens = [part for part in re.findall(r"[a-z0-9']+", str(candidate or "").lower()) if len(part) > 2]
    if surname not in candidate_tokens:
        return False
    if given_name in candidate_tokens:
        return False
    title_words = {"sen", "senator", "hon", "honourable", "gov", "governor", "president", "minister", "justice"}
    contains_other_name = any(token not in title_words and token != surname for token in candidate_tokens)
    return contains_other_name
 
 
# ---------------------------------------------------------------------------
# Fuzzy name token matching
# ---------------------------------------------------------------------------
 
def _name_tokens_match(query: str, candidate: str) -> bool:
    """Check whether at least min(2, n_tokens) query tokens appear in the candidate.
 
    Equivalent to :func:`_name_overlap` but takes both arguments as raw strings
    rather than requiring a pre-lowered haystack.
 
    Args:
        query:     The entity name being screened.
        candidate: Text to search.
 
    Returns:
        ``True`` if the token overlap threshold is met.
    """
    query_parts = [part for part in re.split(r"\s+", query.lower()) if len(part) > 2]
    candidate_text = str(candidate or "").lower()
    if not query_parts or not candidate_text:
        return False
    return sum(1 for part in query_parts if part in candidate_text) >= max(1, min(2, len(query_parts)))
 
 
def _name_token_match(expected: str, observed: str) -> bool:
    """Return ``True`` if two name tokens match exactly or with at most one-character edit.
 
    Supports a single substitution, insertion, or deletion so that minor
    spelling variants (e.g. "Tinubu" vs. "Tinubu") are tolerated without
    accepting distant names.  Minimum token length of 5 characters is required
    to apply the fuzzy tolerance.
 
    Args:
        expected: The query-side token (lower-case).
        observed: The candidate-side token (lower-case).
 
    Returns:
        ``True`` if tokens match exactly or within an edit distance of 1.
    """
    expected = str(expected or "").lower()
    observed = str(observed or "").lower()
    if expected == observed:
        return True
    if min(len(expected), len(observed)) < 5 or abs(len(expected) - len(observed)) > 1:
        return False
 
    # Linear scan counting edits (at most 1 substitution, insertion, or deletion).
    i = j = edits = 0
    while i < len(expected) and j < len(observed):
        if expected[i] == observed[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(expected) > len(observed):
            i += 1
        elif len(expected) < len(observed):
            j += 1
        else:
            i += 1
            j += 1
    edits += (len(expected) - i) + (len(observed) - j)
    return edits <= 1
 
 
def _ordered_name_match(query: str, candidate: str) -> bool:
    """Return ``True`` if the query appears as an ordered phrase in the candidate text.
 
    For two-token queries, also allows a trusted middle token to appear between
    the first and last name (e.g. "Bola Ahmed Tinubu" matches query "Bola Tinubu").
    Uses :func:`_name_token_match` for each token position so minor spelling
    variants are tolerated.
 
    Args:
        query:     The entity name being screened.
        candidate: Text to search.
 
    Returns:
        ``True`` if the query tokens appear as an ordered subsequence in the candidate.
    """
    query_parts = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "").lower()) if len(part) > 1]
    candidate_parts = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(candidate or "").lower()) if len(part) > 1]
    if len(query_parts) < 2 or len(candidate_parts) < len(query_parts):
        return False
 
    # Sliding window: check every consecutive sub-sequence of the same length.
    window = len(query_parts)
    for index in range(len(candidate_parts) - window + 1):
        if all(_name_token_match(query_parts[offset], candidate_parts[index + offset]) for offset in range(window)):
            return True
 
    # For two-token queries, allow one or more middle names between first and last.
    if len(query_parts) == 2 and len(candidate_parts) >= 3:
        for index in range(len(candidate_parts) - 1):
            if not _name_token_match(query_parts[0], candidate_parts[index]):
                continue
            for end_index in range(index + 2, min(len(candidate_parts), index + 5)):
                if _name_token_match(query_parts[1], candidate_parts[end_index]):
                    return True
    return False
 
 
def _ordered_name_or_variant_match(query: str, candidate: str) -> bool:
    """Match the full query or a compact first+last variant for three-part names.
 
    Extends :func:`_ordered_name_match` with two additional checks:
        - Two-token queries: also accepts reversed token order.
        - Three-or-more-token queries: also checks first-token + last-token shorthand.
 
    Args:
        query:     The entity name being screened.
        candidate: Text to search.
 
    Returns:
        ``True`` if any of the match strategies succeeds.
    """
    if _ordered_name_match(query, candidate):
        return True
    query_parts = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "")) if len(part) > 1]
    if len(query_parts) == 2 and _reversed_two_token_name_match(query, candidate):
        return True
    if len(query_parts) >= 3:
        return _ordered_name_match(f"{query_parts[0]} {query_parts[-1]}", candidate)
    return False
 
 
def _names_equivalent(left: str, right: str) -> bool:
    """Return ``True`` if two name strings share a sufficient number of tokens.
 
    Uses token overlap: at least min(len(left_tokens), len(right_tokens)) tokens
    must appear in both names.
 
    Args:
        left:  First name string.
        right: Second name string.
 
    Returns:
        ``True`` if the names are considered equivalent.
    """
    left_parts = [part for part in re.split(r"\s+", str(left or "").lower()) if len(part) > 1]
    right_parts = [part for part in re.split(r"\s+", str(right or "").lower()) if len(part) > 1]
    if not left_parts or not right_parts:
        return False
    overlap = sum(1 for part in left_parts if part in right_parts)
    return overlap >= max(1, min(len(left_parts), len(right_parts)))
 
 
# ---------------------------------------------------------------------------
# General text utilities
# ---------------------------------------------------------------------------
 
def _iter_sentences(text: str) -> list[str]:
    """Split text into sentences by sentence-ending punctuation or newlines.
 
    Args:
        text: Input text string.
 
    Returns:
        List of non-empty, stripped sentence strings.
    """
    sentences = re.split(r"(?<=[.!?])\s+|\n+", str(text or ""))
    return [sentence.strip() for sentence in sentences if sentence.strip()]
 
 
def _unique_strings(values: list[Any]) -> list[str]:
    """Deduplicate a list of values to unique non-empty strings, preserving order.
 
    Args:
        values: List of any values (coerced to strings).
 
    Returns:
        Ordered list of unique non-empty string values.
    """
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result
 
 
def _clean_dict_list(values: list[Any]) -> list[dict[str, Any]]:
    """Filter a list to only dicts that have at least one non-empty value.
 
    Also drops image/link dicts that have a ``url`` key with an empty value,
    since those are placeholder entries rather than real references.
 
    Args:
        values: List of candidate dict items.
 
    Returns:
        Filtered list of non-empty dicts.
    """
    cleaned: list[dict[str, Any]] = []
    for value in values:
        if isinstance(value, dict) and any(str(item).strip() for item in value.values()):
            if "url" in value and not str(value.get("url") or "").strip():
                continue
            cleaned.append(value)
    return cleaned
 
 
def _trim(value: str, limit: int) -> str:
    """Truncate a string to ``limit`` characters, appending "..." if truncated.
 
    Args:
        value: Input string.
        limit: Maximum character length.
 
    Returns:
        Original string if within limit, otherwise truncated string with "...".
    """
    value = str(value or "").strip()
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."
 
 
def _looks_like_noise(value: str) -> bool:
    """Return ``True`` if a string is too long, empty, or contains noise tokens.
 
    Used to detect organisation strings that are actually article snippets or
    boilerplate rather than real organisation names.
 
    Args:
        value: The candidate string to evaluate.
 
    Returns:
        ``True`` if the string should be treated as noise.
    """
    text = (value or "").strip()
    lowered = text.lower()
    return not text or len(text) > 90 or "article" in lowered or "accordance" in lowered or lowered.startswith("the ")
 
 
def _fallback_public_body(positions: list[str], country: str) -> str:
    """Return a generic public body name when the organisation field is noisy.
 
    Args:
        positions: Resolved current position labels.
        country:   Resolved country code (upper-case).
 
    Returns:
        A generic label like "Government of NG" or an empty string.
    """
    text = " ".join(positions).lower()
    country_label = country.upper() if country else ""
    if "assembly" in text or "parliament" in text or "minister" in text:
        return f"Government of {country_label}" if country_label else "Government"
    return ""
 
 
# ---------------------------------------------------------------------------
# Association / relationship helpers
# ---------------------------------------------------------------------------
 
def _infer_association_basis(relatives: list[str], associates: list[str]) -> str:
    """Build a human-readable PEP-association basis string from PEP-linked entities.
 
    Prefers relatives over associates; returns empty string if both lists are empty.
 
    Args:
        relatives:  Names of PEP-linked relatives (from :func:`_filter_pep_association_entities`).
        associates: Names of PEP-linked associates.
 
    Returns:
        Basis string describing the family or associate relationship, or "".
    """
    if relatives:
        return f"Immediate family member or relative of a politically exposed person: {relatives[0]}"
    if associates:
        return f"Known close associate of a politically exposed person: {associates[0]}"
    return ""
 
 
def _extract_positions_from_reasons(reasons: list[str]) -> dict[str, list[str]]:
    """Infer simple current and former role labels from compact reason text.
 
    Scans for common office patterns (president, governor, senator, etc.) in
    reason strings and classifies them as current or previous based on tense
    and qualifying phrases.
 
    Args:
        reasons: Model-supplied or normaliser-produced reason strings.
 
    Returns:
        Dict with ``"current"`` and ``"previous"`` lists of position label strings.
    """
    current: list[str] = []
    previous: list[str] = []
 
    for reason in reasons:
        lowered = str(reason or "").lower()
        generic_bare_president = re.search(
            r"personally holds or held public office:\s*president(?:[.,]|$)",
            lowered,
        )

        # Skip association-bridge sentences unless they also explicitly describe
        # a position personally held by the subject.
        if any(bridge in lowered for bridge in (
            "associate of", "known associate of", "son of", "daughter of",
            "father of", "mother of", "brother of", "sister of",
            "wife of", "husband of", "spouse of", "ally of", "relative of",
        )):
            if not any(marker in lowered for marker in (
                "personally holds", "personally held", "holds the office of",
                "current ", "serves as", "served as",
            )):
                continue
 
        # President patterns
        if (
            "holds the office of president" in lowered
            or "current president of nigeria" in lowered
            or "president of nigeria" in lowered
            or "president, federal republic of nigeria" in lowered
            or "president of the federal republic of nigeria" in lowered
            or generic_bare_president
            or "personally holds or held public office: president of nigeria" in lowered
        ):
            current.append("President of the Federal Republic of Nigeria")

        president_country_match = re.search(
            r"\b(?:\d{1,2}(?:st|nd|rd|th)\s+)?president of (?:the )?([a-z .'-]+)\b",
            lowered,
        )
        if president_country_match:
            country_name = _title_case_preserve(president_country_match.group(1).strip(" ,.;:"))
            is_former_presidency = (
                "former president" in lowered
                or "vice president" in lowered and "president of the republic of ghana" in lowered
            )
            label = (
                "President of the Federal Republic of Nigeria"
                if country_name.lower() == "federal republic of nigeria"
                else f"President of the {country_name}" if country_name else ""
            )
            if label:
                if is_former_presidency and not any(
                    marker in lowered for marker in ("current president", "serves as", "serving as", "incumbent")
                ):
                    previous.append(label)
                else:
                    current.append(label)
 
        if "vice president" in lowered and "former vice president" not in lowered:
            current.append("Vice President")
        elif "former vice president" in lowered or "served as vice president" in lowered:
            previous.append("Vice President")
 
        # Governor pattern — only if no former-governor language
        governor_match = re.search(r"\bgovernor of ([a-z .'-]+state)\b", lowered)
        if governor_match and "former governor" not in lowered and "ex-governor" not in lowered:
            governor_label = f"Governor of {_title_case_preserve(governor_match.group(1).strip())}"
            if "personally holds or held public office:" in lowered and "president" in lowered:
                previous.append("Governor")
            else:
                current.append(governor_label)
 
        # Director-General pattern
        dg_match = re.search(r"\bdirector-general of ([a-z0-9&' .-]+)", lowered)
        if dg_match and "former director-general" not in lowered and "ex-director-general" not in lowered:
            organisation = _title_case_preserve(dg_match.group(1).strip(" ,.;:"))
            current.append(f"Director-General of {organisation}")
 
        # Commissioner pattern
        commissioner_match = re.search(r"\bcommissioner for ([a-z0-9&' .-]+)", lowered)
        if commissioner_match and "former commissioner" not in lowered and "ex-commissioner" not in lowered:
            portfolio = _title_case_preserve(commissioner_match.group(1).strip(" ,.;:"))
            current.append(f"Commissioner for {portfolio}")
 
        # Local government vice-chairman pattern
        vice_chairman_match = re.search(
            r"\b(?:executive\s+)?vice chairman of ([a-z0-9&' .-]+(?:local government|local council development area|lcda|lga))\b",
            lowered,
        )
        if (
            vice_chairman_match
            and "former vice chairman" not in lowered
            and "ex-vice chairman" not in lowered
            and not _has_campaign_or_aspirant_context(reason)
        ):
            body = _title_case_preserve(vice_chairman_match.group(1).strip(" ,.;:"))
            current.append(f"Executive Vice Chairman of {body}")
 
        # Local Government Service Commission member pattern
        service_commission_match = re.search(
            r"\bmember of (?:the )?([a-z0-9&' .-]+local government service commission)\b",
            lowered,
        )
        if service_commission_match:
            body = _normalize_service_commission_body(service_commission_match.group(1), reason)
            current.append(f"Member of {body}")
 
        if any(phrase in lowered for phrase in (
            "member of the house of representatives",
            "member of house of representatives",
            "house of representatives",
        )):
            current.append("Member of the House of Representatives")
 
        if "current senator" in lowered or "serves as senator" in lowered or re.search(r"\bis senator\b", lowered):
            if "personally holds or held public office:" in lowered and "president" in lowered:
                previous.append("Senator")
            else:
                current.append("Senator")
 
        # Previous roles
        if any(phrase in lowered for phrase in (
            "former senator", "ex-senator", "former senator and governor",
            "former senator and ex-governor", "former governor and senator", "ex-governor and senator",
        )):
            previous.append("Senator")
 
        if any(phrase in lowered for phrase in (
            "former governor", "ex-governor", "former senator and governor",
            "former senator and ex-governor", "former governor and senator", "ex-governor and senator",
        )):
            previous.append("Governor")
 
        if "former minister" in lowered or "ex-minister" in lowered:
            previous.append("Minister")
 
    return {"current": _unique_strings(current), "previous": _unique_strings(previous)}
 
 
def _normalize_reasons(reasons: list[str], current_positions: list[str]) -> list[str]:
    """Drop reason strings that contain speculative language when no positions are confirmed.
 
    Args:
        reasons:           List of reason strings to normalise.
        current_positions: Confirmed current position labels.
 
    Returns:
        Filtered, deduplicated list of reason strings.
    """
    normalized: list[str] = []
    for reason in reasons:
        lowered = str(reason or "").lower()
        if any(pattern in lowered for pattern in SPECULATIVE_POSITION_PATTERNS):
            if not current_positions:
                continue  # Drop speculative reasons when no real positions exist
        normalized.append(str(reason or "").strip())
    return _unique_strings(normalized)
 
 
def _finalize_pep_reasons(
    reasons: list[str],
    current_positions: list[str],
    previous_positions: list[str],
    pep_association: bool,
) -> list[str]:
    """Ensure the human-readable reason strings agree with the final PEP classification.
 
    When ``is_pep=True`` and no association, replaces stale negative/association
    reasons with simple "Holds the position of X" statements derived from the
    confirmed current positions.
 
    Args:
        reasons:           Current reason string list.
        current_positions:  Confirmed current position labels.
        previous_positions: Confirmed previous position labels.
        pep_association:    Whether the final classification is PEP association.
 
    Returns:
        Finalised, deduplicated list of reason strings.
    """
    normalized = _normalize_reasons(_unique_strings(reasons or []), current_positions)
    if pep_association:
        return normalized
    if current_positions and normalized:
        reason_positions = _extract_positions_from_reasons(normalized)
        reason_current_keys = {
            _position_equivalence_key(position)
            for position in reason_positions.get("current", [])
        }
        current_keys = {
            _position_equivalence_key(position)
            for position in current_positions
        }
        if reason_current_keys and not (reason_current_keys & current_keys):
            return [f"Holds the position of {position}" for position in current_positions[:3]]
        current_role_terms = {
            term
            for position in current_positions
            for term in _position_core_terms(position)
        }
        if current_role_terms and not any(
            any(re.search(rf"\b{re.escape(term)}\b", str(reason or "").lower()) for term in current_role_terms)
            for reason in normalized
        ):
            return [f"Holds the position of {position}" for position in current_positions[:3]]
    if current_positions:
        filtered = [
            reason
            for reason in normalized
            if not any(marker in reason.lower() for marker in (
                "known associate of",
                "close associate of",
                "immediate family member",
                "no pep nexus identified",
                "no clear evidence of a pep match",
                "insufficient information",
                "father of",
                "mother of",
                "brother of",
                "sister of",
                "son of",
                "daughter of",
                "wife of",
                "husband of",
                "spouse of",
            ))
        ]
        if filtered:
            return filtered
    # Replace misleading negative/association reasons when direct positions are confirmed.
    if current_positions and (
        not normalized
        or any(
            any(marker in reason.lower() for marker in (
                "insufficient information",
                "no pep nexus identified",
                "no clear evidence of a pep match",
                "known associate of",
                "immediate family member",
                "close associate of",
            ))
            for reason in normalized
        )
    ):
        return [f"Holds the position of {position}" for position in current_positions[:3]]
    if previous_positions and (
        not normalized
        or any(
            any(marker in reason.lower() for marker in (
                "insufficient information",
                "no pep nexus identified",
                "no clear evidence of a pep match",
                "known associate of",
                "immediate family member",
                "close associate of",
            ))
            for reason in normalized
        )
    ):
        return [f"Previously held the position of {position}" for position in previous_positions[:3]]
    if previous_positions and normalized:
        previous_role_terms = {
            term
            for position in previous_positions
            for term in _position_core_terms(position)
        }
        filtered = [
            reason
            for reason in normalized
            if not any(marker in reason.lower() for marker in (
                "known associate of",
                "close associate of",
                "immediate family member",
                "father of",
                "mother of",
                "brother of",
                "sister of",
                "son of",
                "daughter of",
                "wife of",
                "husband of",
                "spouse of",
            ))
        ]
        if filtered and any(
            any(re.search(rf"\b{re.escape(term)}\b", str(reason or "").lower()) for term in previous_role_terms)
            for reason in filtered
        ):
            return filtered
        return [f"Previously held the position of {position}" for position in previous_positions[:3]]
    return normalized
 
 
def _extract_relationships_from_reasons(reasons: list[str]) -> tuple[list[str], list[str]]:
    """Extract named relatives and associates from model-supplied reason strings.
 
    Looks for patterns like "wife of X", "ally of Y" using KINSHIP_TERMS and
    ASSOCIATE_TERMS respectively.
 
    Args:
        reasons: List of reason strings to scan.
 
    Returns:
        Tuple of ``(relatives, associates)`` — deduplicated lists of person name strings.
    """
    relatives: list[str] = []
    associates: list[str] = []
    for reason in reasons:
        reason_text = str(reason or "")
        for term in KINSHIP_TERMS:
            match = re.search(rf"\b{term}\s+of\s+([A-Z][A-Za-z' .-]{{3,80}})", reason_text, flags=re.IGNORECASE)
            if match:
                relatives.append(_clean_person_name(match.group(1)))
        for term in ASSOCIATE_TERMS:
            match = re.search(rf"\b{term}\s+of\s+([A-Z][A-Za-z' .-]{{3,80}})", reason_text, flags=re.IGNORECASE)
            if match:
                associates.append(_clean_person_name(match.group(1)))
    return (
        _unique_strings([name for name in relatives if _looks_like_person_name(name)]),
        _unique_strings([name for name in associates if _looks_like_person_name(name)]),
    )


def _relationship_basis_from_reason_text(reasons: list[str]) -> str:
    """Recover a simple association basis string directly from reason text."""
    for reason in reasons or []:
        lowered = str(reason or "").lower()
        for term in KINSHIP_TERMS:
            match = re.search(
                rf"\b{term}\s+of\s+([A-Z][A-Za-z' .-]{{3,80}})",
                str(reason or ""),
                flags=re.IGNORECASE,
            )
            if match:
                return f"{term} of {_clean_person_name(match.group(1))}"
        for term in ASSOCIATE_TERMS:
            if term in lowered:
                match = re.search(
                    rf"\b{re.escape(term)}\s+of\s+([A-Z][A-Za-z' .-]{{3,80}})",
                    str(reason or ""),
                    flags=re.IGNORECASE,
                )
                if match:
                    return f"{term} of {_clean_person_name(match.group(1))}"
    return ""
 
 
def _explicit_relationship_basis_from_results(query: str, results: list[Any]) -> str:
    """Extract a directionally correct family relationship basis from evidence sentences.
 
    Scans ranked evidence for sentences that explicitly name the queried person
    as a kinship-term relative of another person (e.g. "John is the son of
    Governor Jane"). Only returns a result when both the family term and a
    plausible relative name are found.
 
    Args:
        query:   The entity name being screened.
        results: Ranked Exa result objects.
 
    Returns:
        A descriptive basis string (e.g. "son of Jane Doe, Governor"), or "".
    """
    query_pattern = re.escape(str(query or ""))
    for item in results:
        title = getattr(item, "title", "") or ""
        for snippet in _result_snippets(item):
            for sentence in _iter_sentences(f"{title} {snippet}"):
                if not _ordered_name_or_variant_match(query, sentence):
                    continue
                for term in KINSHIP_TERMS:
                    qualifier_pattern = r"(?:(?:elder|younger|late|only surviving|surviving)\s+)?"
                    patterns = [
                        rf"{query_pattern},?\s+(?:is\s+)?(?:the\s+)?{qualifier_pattern}{term}\s+of\s+([A-Z][A-Za-z' .-]{{3,80}})",
                        rf"{query_pattern},?\s+(?:is\s+)?(?:the\s+)?{qualifier_pattern}{term}\s+of\s+(?:President|Governor|Senator|Minister|Vice President|Prime Minister|Commissioner)\s+([A-Z][A-Za-z' .-]{{3,80}})",
                        rf"{query_pattern}[^.]*?\b{qualifier_pattern}{term}\s+of\s+(?:the\s+state'?s\s+)?(?:[a-z,&' .-]+?,\s+)([A-Z][A-Za-z' .-]{{3,80}})",
                    ]
                    for pattern in patterns:
                        match = re.search(pattern, sentence, flags=re.IGNORECASE)
                        if not match:
                            continue
                        relative_name = _clean_person_name(match.group(1))
                        if not _looks_like_person_name(relative_name):
                            continue
                        position = _extract_public_office_hint(sentence, relative_name)
                        return f"{term} of {relative_name}{f', {position}' if position else ''}"
                    if re.search(rf"\b{qualifier_pattern}{term}\s+of\b", sentence, flags=re.IGNORECASE):
                        extracted_names = _extract_named_relationships_from_sentence(query, sentence, (term,))
                        if extracted_names:
                            relative_name = extracted_names[0]
                            position = _extract_public_office_hint(sentence, relative_name)
                            return f"{term} of {relative_name}{f', {position}' if position else ''}"
    return ""
 
 
def _has_direct_identity_support(
    query: str,
    ranked_results: list[Any],
    reasons: list[str],
    current_positions: list[str],
) -> bool:
    """Require strong person-level support before keeping a direct PEP match.
 
    Guards against false positives where a person is classified as a PEP solely
    because their surname appeared in an article about a different PEP. Requires
    at least one ordered full-name match in the evidence pool when ranked results
    are available.
 
    Support is accumulated as a score across evidence chunks:
        - Token overlap (≥ min(2, n_tokens)) → +1
        - Ordered full-name match → +2
        - Result has PEP keyword but a different person's name → sets conflict flag
 
    Args:
        query:             The entity name being screened.
        ranked_results:    Ranked Exa result objects.
        reasons:           Model-supplied reason strings (also searched).
        current_positions: Confirmed current position labels (also searched).
 
    Returns:
        ``True`` if evidence support is strong enough to keep the direct PEP match.
    """
    query_tokens = [part for part in re.split(r"\s+", query.lower()) if len(part) > 2]
 
    # If upstream provided explicit positions but no ranked evidence,
    # trust the positions without requiring evidence confirmation.
    if current_positions and not ranked_results:
        return True
    if not query_tokens:
        return False
 
    def _direct_identity_name_match(subject_query: str, chunk: str) -> bool:
        if _ordered_name_match(subject_query, chunk):
            return True
        query_parts = [part for part in re.findall(r"[A-Za-z][A-Za-z'-]+", str(subject_query or "")) if len(part) > 1]
        if len(query_parts) >= 3:
            return _ordered_name_match(f"{query_parts[0]} {query_parts[-1]}", chunk)
        return False

    ranked_evidence_chunks: list[str] = []
    for item in ranked_results:
        ranked_evidence_chunks.extend(_result_snippets(item))
    evidence_chunks = ranked_evidence_chunks or [*reasons, *current_positions]
 
    support_count = 0
    conflicting_pep_name = False
 
    for chunk in evidence_chunks:
        lowered = str(chunk or "").lower()
        overlap = sum(1 for token in query_tokens if token in lowered)
        if overlap >= max(1, min(2, len(query_tokens))):
            support_count += 1
        if _direct_identity_name_match(query, chunk):
            support_count += 2
        if any(keyword in lowered for keyword in _all_pep_keywords()):
            # Detect another plausible PEP name in the same passage.
            extracted_names = re.findall(r"[A-Z][A-Za-z'–-]+(?:\s+[A-Z][A-Za-z'–-]+){1,3}", str(chunk or ""))
            for candidate in extracted_names:
                if not _name_tokens_match(query, candidate) and _looks_like_person_name(_clean_person_name(candidate)):
                    conflicting_pep_name = True
                    break
 
    # Hard requirement: at least one ordered full-name match must exist in the evidence.
    if ranked_results and not any(_direct_identity_name_match(query, chunk) for chunk in ranked_evidence_chunks):
        return False
    if current_positions and any(_direct_identity_name_match(query, chunk) for chunk in evidence_chunks):
        return True
    if support_count >= 3:
        return True
 
    # Conservative fallback: allow low support only when no competing PEP name was found.
    return not conflicting_pep_name and support_count >= 1
 
 
def _has_supported_police_alias_identity(
    query: str,
    ranked_results: list[Any],
    positions: list[str],
) -> bool:
    """Allow reversed two-token police-command matches without reopening broad surname collisions.
 
    This is intentionally narrow. It only applies when:
        1. The query has exactly two name tokens.
        2. At least one confirmed position contains "police".
        3. A reversed-token name match is found in evidence.
        4. The matched evidence also supports the police command position via extraction.
 
    Nigerian reporting frequently flips name order for police officers
    (e.g. "Nuhu Usman" vs "Usman Nuhu"), so this exception prevents false negatives
    in that specific context without broadly relaxing identity requirements.
 
    Args:
        query:          The entity name being screened.
        ranked_results: Ranked Exa result objects.
        positions:      Confirmed position labels.
 
    Returns:
        ``True`` if the police-alias identity match succeeds.
    """
    if len(re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or ""))) != 2:
        return False
    if not any("police" in str(position or "").lower() for position in positions):
        return False
    for item in ranked_results[:6]:
        title = getattr(item, "title", "") or ""
        combined = " ".join(_result_snippets(item))
        if not _reversed_two_token_name_match(query, combined):
            continue
        extracted = _extract_positions_from_text(query, combined, title)
        for position in positions:
            if any(
                _position_equivalence_key(candidate) == _position_equivalence_key(position)
                for candidate in extracted
            ):
                return True
    return False
 
 
def _all_pep_keywords() -> tuple[str, ...]:
    """Return a flat tuple of all keywords from the PEP risk taxonomy.
 
    Used in scoring functions as a quick multi-keyword presence check.
 
    Returns:
        Tuple of all taxonomy keyword strings.
    """
    return tuple(keyword for keywords in PEP_RISK_TAXONOMY.values() for keyword in keywords)
 
 
def _extract_additional_information(query: str, results: list[Any]) -> dict[str, Any]:
    """Pull social profile links and lightweight non-adverse achievements from evidence.

    Scans ranked result URLs for social media domains and result titles for
    lightweight achievement language (awards, founding, office-holder mentions)
    that does not contain adverse keywords and still appear to refer to the
    screened person.

    Args:
        query:   Canonical name of the screened subject.
        results: Ranked Exa result objects.
 
    Returns:
        Dict with social profile sub-dicts and a ``notable_achievements`` string list.
    """
    additional: dict[str, Any] = {
        "linkedin_profile": {},
        "instagram_profile": {},
        "facebook_profile": {},
        "twitter_profile": {},
        "notable_achievements": [],
    }
    for item in results:
        url = getattr(item, "url", "") or ""
        lowered = url.lower()
        identity_text = _combine_text(
            getattr(item, "title", "") or "",
            getattr(item, "text", "") or "",
            " ".join(getattr(item, "highlights", []) or []),
            url,
        )
        for domain, field_name in SOCIAL_DOMAINS.items():
            if (
                domain in lowered
                and not additional[field_name]
                and _result_has_subject_identity(query, item)
                and _url_slug_supports_name(query, url)
            ):
                additional[field_name] = {
                    "url": url,
                    "confidence": "High" if _trusted_source(url) else "Medium",
                }
        title = str(getattr(item, "title", "") or "").strip()
        lowered_title = title.lower()
        # Only include titles that are clearly positive/neutral and mention a notable event.
        if (
            title
            and len(title) < 140
            and _result_has_subject_identity(query, item)
            and not any(keyword in lowered_title for keyword in NEGATIVE_KEYWORDS)
            and any(
                token in lowered_title
                for token in ("award", "founded", "chair", "minister", "member of parliament", "president")
            )
        ):
            additional["notable_achievements"].append(title)
    additional["notable_achievements"] = _unique_strings(additional["notable_achievements"])[:5]
    return additional


def _result_has_subject_identity(query: str, item: Any) -> bool:
    """Return ``True`` when a ranked result still looks like it is about the subject."""
    if _profile_like_result_extends_query_to_different_name(query, item):
        return False
    identity_text = _combine_text(
        getattr(item, "title", "") or "",
        getattr(item, "text", "") or "",
        " ".join(getattr(item, "highlights", []) or []),
        getattr(item, "url", "") or "",
    )
    return (
        _ordered_name_or_variant_match(query, identity_text)
        or _full_name_match(query, identity_text)
        or (_name_tokens_match(query, identity_text) and not _surname_collision_detected(query, identity_text))
    )


def _is_social_profile_url(url: str) -> bool:
    lowered = str(url or "").lower()
    return any(domain in lowered for domain in SOCIAL_DOMAINS)


def _url_slug_supports_name(query: str, url: str) -> bool:
    """Require profile-style URLs to carry the subject name in their slug."""
    lowered_url = str(url or "").lower()
    query_tokens = [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "").lower()) if len(token) > 1]
    if not lowered_url or not query_tokens:
        return False
    slug = lowered_url.rsplit("/", 1)[-1]
    return all(token in slug for token in query_tokens[:2]) or (
        len(query_tokens) >= 2 and query_tokens[0] in slug and query_tokens[-1] in slug
    )


def _profile_like_result_extends_query_to_different_name(query: str, item: Any) -> bool:
    """Reject profile-style pages where a two-token query is only a prefix of a longer full name."""
    query_tokens = [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(query or "")) if len(token) > 1]
    if len(query_tokens) != 2 or any("-" in token for token in query_tokens):
        return False
    title = str(getattr(item, "title", "") or "")
    text = str(getattr(item, "text", "") or "")
    url = str(getattr(item, "url", "") or "")
    lowered_url = url.lower()
    looks_profile_like = any(marker in lowered_url for marker in ("linkedin.com", "/profile", "biography", "/profiles/", "/team/"))
    if not looks_profile_like and not any(word in title.lower() for word in ("biography", "profile")):
        return False
    return _query_is_prefix_of_longer_person_name(query_tokens, f"{title} {text}") or _slug_extends_two_token_query(query_tokens, url)


def _query_is_prefix_of_longer_person_name(query_tokens: list[str], text: str) -> bool:
    ignored_descriptors = {
        "profile",
        "biography",
        "official",
        "page",
        "team",
        "office",
        "government",
        "administration",
        "news",
    }
    first, last = [token.lower() for token in query_tokens]
    raw_text = str(text or "")
    patterns = (
        rf"\b{re.escape(query_tokens[0])}\s+{re.escape(query_tokens[1])}\s+([A-Z][A-Za-z'-]+)\b",
        rf"\b{re.escape(query_tokens[1])}\s+{re.escape(query_tokens[0])}\s+([A-Z][A-Za-z'-]+)\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, raw_text):
            third = match.group(1).lower()
            if third not in {first, last} and third not in ignored_descriptors:
                return True
    return False


def _slug_extends_two_token_query(query_tokens: list[str], url: str) -> bool:
    ignored_descriptors = {
        "profile",
        "profiles",
        "biography",
        "official",
        "page",
        "team",
        "office",
        "government",
        "administration",
        "news",
    }
    slug_tokens = [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(url or ""))]
    if len(slug_tokens) < 3:
        return False
    first, last = [token.lower() for token in query_tokens]
    for index in range(len(slug_tokens) - 2):
        a, b, c = slug_tokens[index:index + 3]
        if a == first and b == last and c not in {first, last} and c not in ignored_descriptors:
            return True
        if a == last and b == first and c not in {first, last} and c not in ignored_descriptors:
            return True
    return False


def _education_entry_supported_by_results(query: str, entry: dict[str, Any], ranked_results: list[Any]) -> bool:
    """Keep education entries only when their source page still looks like the same person."""
    source = str((entry or {}).get("source", "") or "").strip()
    if not source:
        return True
    for item in ranked_results:
        if str(getattr(item, "url", "") or "").strip() == source:
            if not _result_has_subject_identity(query, item):
                return False
            lowered = _combine_text(
                getattr(item, "title", "") or "",
                getattr(item, "text", "") or "",
            )
            if any(marker in lowered for marker in (
                "mourn", "condole", "condoles", "condolence", "passing of", "passed away",
                "death", "dies", "died", "burial", "funeral", "obituary",
            )):
                return False
            return True
    return True


def _filter_supported_titles(
    titles: list[str],
    current_positions: list[str],
    previous_positions: list[str],
) -> list[str]:
    """Drop unsupported role-like titles while keeping short honorifics and matching offices."""
    supported_positions = {
        _position_equivalence_key(position)
        for position in [*(current_positions or []), *(previous_positions or [])]
    }
    kept: list[str] = []
    for title in titles or []:
        cleaned = _clean_position_label(title)
        if not cleaned:
            continue
        if _position_equivalence_key(cleaned) in supported_positions:
            kept.append(cleaned)
            continue
        if re.fullmatch(r"[A-Z]{2,6}", cleaned) or len(cleaned.split()) == 1:
            kept.append(cleaned)
    return _unique_strings(kept)


def _sentence_asserts_subject_death(query: str, sentence: str) -> bool:
    """Return ``True`` only when the sentence says the subject is the deceased person."""
    lowered = str(sentence or "").lower()
    if any(
        phrase in lowered
        for phrase in ("mourns", "mourned", "mourning", "tribute", "tributes", "condolence", "condolences", "accompany")
    ):
        return False
    query_pattern = re.escape(str(query or ""))
    if re.search(
        rf"{query_pattern}'s\s+(?:mother|father|brother|sister|son|daughter|wife|husband|spouse|campaign chief|aide|associate)\b[^.]*\b(?:died|passed away|was killed|was shot dead|shot dead)\b",
        sentence,
        flags=re.IGNORECASE,
    ):
        return False
    death_patterns = (
        rf"{query_pattern}[^.]{{0,80}}\b(?:died|passed away|was killed|was shot dead|shot dead)\b",
        rf"\b(?:late|deceased)\s+{query_pattern}\b",
        rf"\b(?:funeral|burial)\s+(?:of|for)\s+{query_pattern}\b",
        rf"{query_pattern}[^.]{{0,80}}\b(?:buried)\b",
    )
    if any(re.search(pattern, sentence, flags=re.IGNORECASE) for pattern in death_patterns):
        return True
    return False
 
 
def _extract_organisation_from_text(text: str) -> str:
    """Heuristically extract a party or government organisation name from text.
 
    Uses two regex patterns: one for political parties/alliances and one for
    government bodies/assemblies. Returns the first non-noisy match.
 
    Args:
        text: Snippet text to scan.
 
    Returns:
        Extracted organisation name in title case, or empty string if not found.
    """
    candidates = [
        # Pattern 1: Political parties and alliances
        r"\b([A-Z][A-Za-z&'().-]*(?:\s+[A-Z][A-Za-z&'().-]*){0,8}\s+(?:Party|Congress|Movement|Alliance|Front)(?:\s+for\s+[A-Z][A-Za-z&'().-]*(?:\s+[A-Z][A-Za-z&'().-]*){0,6})?)\b",
        # Pattern 2: Government bodies and institutions
        r"\b([A-Z][A-Za-z&'().-]*(?:\s+[A-Z][A-Za-z&'().-]*){0,8}\s+(?:National Assembly|Parliament|Government|Cabinet|Ministry))\b",
    ]
    for pattern in candidates:
        match = re.search(pattern, text)
        if match:
            candidate = re.split(r"[.;:]", match.group(1), maxsplit=1)[0].strip(" ,.;:")
            if not _looks_like_noise(candidate):
                return _title_case_preserve(candidate)
    return ""
 
 
def _extract_education_from_text(text: str, source_url: str) -> list[dict[str, Any]]:
    """Extract structured education records from a text snippet.
 
    Skips LinkedIn pages (they have their own structured format that is
    better handled elsewhere). Looks for degree keywords and nearby institution
    names within a window of characters around each match.
 
    Args:
        text:       Snippet text to scan.
        source_url: URL of the source page; used to skip LinkedIn.
 
    Returns:
        List of education record dicts with ``degree``, ``certification``,
        ``institution``, ``graduation_date``, and ``source`` keys.
    """
    entries: list[dict[str, Any]] = []
    if "linkedin.com" in str(source_url or "").lower():
        return entries
 
    degree_patterns = (
        r"\b(Advanced Diploma|Diploma|Bachelor(?:'s)?(?: Degree)?|Master(?:'s)?(?: Degree)?|PhD|Doctorate|LLB|MBA|BSc|BA|MSc|MA)\b",
    )
    institution_patterns = (
        r"\b(?:from|at)\s+([A-Z][A-Za-z&'().-]*(?:\s+(?:of|for|and|the|[A-Z][A-Za-z&'().-]*)){0,8}\s+(?:University|College|Institute|School|Academy|Administration))\b",
    )
    lowered = text.lower()

    # Condolence / obituary pages often mention other people's biographies and
    # should not be mined for the screened subject's education history.
    if any(marker in lowered for marker in (
        "mourn", "condole", "condoles", "condolence", "passing of", "passed away",
        "death", "dies", "died", "burial", "funeral", "obituary",
    )):
        return entries
 
    # Skip snippets with no education signal words.
    if "graduated" not in lowered and "degree" not in lowered and "diploma" not in lowered and "university" not in lowered:
        return entries
 
    for degree_pattern in degree_patterns:
        for match in re.finditer(degree_pattern, text, flags=re.IGNORECASE):
            # Scan a window of characters around the match for the institution name.
            window = text[max(0, match.start() - 80): match.end() + 160]
            institution = ""
            for institution_pattern in institution_patterns:
                institution_match = re.search(institution_pattern, window)
                if institution_match:
                    institution = institution_match.group(1).strip(" ,.;:")
                    break
            entries.append(
                {
                    "degree": _normalize_degree_label(match.group(1)),
                    "certification": "",
                    "institution": institution or "Not specified",
                    "graduation_date": _extract_year(window),
                    "source": source_url,
                }
            )
    return entries
 
 
def _extract_positions_from_text(query: str, text: str, title: str = "") -> list[str]:
    """Extract current office labels from ranked evidence snippets when they are explicit.
 
    Covers: president, vice president, governor, director-general, commissioner,
    vice-chairman, LGA chairman, police commander, member of parliament, and
    local government service commission member roles.
 
    Uses multiple scanning strategies:
        1. Heading-line scan for biography pages (where name and role are on separate lines).
        2. LGA roster scan for pages listing chairmen.
        3. Sentence-level scan for direct office-assignment phrases.
 
    Args:
        query: The entity name being screened.
        text:  Combined evidence text to scan.
        title: Source page title (prepended to the text for heading-line scanning).
 
    Returns:
        Deduplicated list of current office label strings.
    """
    positions: list[str] = []
    combined = f"{title}\n{text}"
    lowered = combined.lower()
    has_subject_match = _ordered_name_or_variant_match(query, combined)
 
    # ------------------------------------------------------------------
    # Strategy 1: Heading-line scan
    # Biography pages often split the name and office across separate
    # heading lines. When the page clearly belongs to the queried person,
    # let short heading lines contribute current-office evidence.
    # ------------------------------------------------------------------
    if has_subject_match:
        heading_lines = combined.splitlines()[:12]
        for index, raw_line in enumerate(heading_lines):
            line = raw_line.strip()
            lowered_line = line.lower().strip("#*- ")
            if not lowered_line:
                continue
            # Only accept a role heading when it is on or immediately follows the name line.
            nearby_heading_context = " ".join(part.strip() for part in heading_lines[max(0, index - 1): index + 1])
            if not _ordered_name_or_variant_match(query, nearby_heading_context):
                continue
            if any(phrase in lowered_line for phrase in (
                "president, federal republic of nigeria",
                "president of the federal republic of nigeria",
                "current president of nigeria",
            )):
                positions.append("President of the Federal Republic of Nigeria")
            president_match = re.search(
                r"\b(\d{1,2}(?:st|nd|rd|th)\s+&\s+\d{1,2}(?:st|nd|rd|th)\s+)?president of the ([A-Z][A-Za-z .'-]+)\b",
                line,
                flags=re.IGNORECASE,
            )
            if president_match:
                country_name = _title_case_preserve(president_match.group(2).strip())
                positions.append(f"President of the {country_name}")
            if (
                "vice president" in lowered_line
                and "former vice president" not in lowered_line
                and _subject_linked_to_role_phrase(query, nearby_heading_context, ["vice president"])
            ):
                positions.append("Vice President")
            if (
                "senator" in lowered_line
                and "former senator" not in lowered_line
                and "ex-senator" not in lowered_line
                and _subject_linked_to_role_phrase(query, nearby_heading_context, ["senator"])
            ):
                positions.append("Senator")
            governor_match = re.search(r"governor of ([A-Z][A-Za-z' -]+State)", line)
            if (
                governor_match
                and not any(marker in lowered_line for marker in ("former governor", "ex-governor", "served as governor"))
                and _subject_linked_to_role_phrase(query, line, ["governor"])
            ):
                positions.append(f"Governor of {_title_case_preserve(governor_match.group(1).strip())}")
 
    # ------------------------------------------------------------------
    # Strategy 2: LGA roster scan
    # Pages listing newly elected local government chairmen often use
    # colon-separated or dash-separated formats.
    # ------------------------------------------------------------------
    if any(phrase in lowered for phrase in (
        "chairmen of local government",
        "chairmen of local government areas",
        "local government council chairmen",
        "local government chairmen",
        "new local government chairmen",
        "newly elected local government council chairmen",
    )):
        # Colon-separated roster: "Area Name: Chairman Name"
        for match in re.finditer(r"(?:^|\n|\s)(?:\d+\.\s*)?([A-Z][A-Za-z' -]{2,60})\s*:\s*([A-Z][A-Za-z' -]{4,80})", combined):
            area = _title_case_preserve(match.group(1).strip())
            candidate_name = _clean_person_name(match.group(2))
            if not _looks_like_local_government_area(area):
                continue
            if _ordered_name_or_variant_match(query, candidate_name):
                positions.append(f"Chairman of {area} Local Government Area")
 
        # Dash-separated roster: "Chairman Name — Area Name"
        for match in re.finditer(r"([A-Z][A-Za-z' -]{4,80})\s+[â-]\s+([A-Z][A-Za-z' -]{2,60})", combined):
            raw_name = match.group(1).strip()
            candidate_name = _clean_person_name(raw_name)
            area = _title_case_preserve(match.group(2).strip())
            if _starts_with_office_prefix(raw_name) or not _looks_like_local_government_area(area):
                continue
            if _ordered_name_or_variant_match(query, candidate_name):
                positions.append(f"Chairman of {area} Local Government Area")
 
    if _ordered_name_or_variant_match(query, combined) and "member of parliament" in lowered:
        positions.append("Member of Parliament")
 
    # ------------------------------------------------------------------
    # Strategy 3: Sentence-level scan
    # For each sentence, check whether the queried person is the subject
    # and whether an office-assignment phrase is present.
    # ------------------------------------------------------------------
    subject_context = False
    for sentence in _iter_sentences(combined):
        lowered_sentence = sentence.lower()
        direct_subject = _ordered_name_or_variant_match(query, sentence)
        # Allow pronoun-based follow-through (he/she) in adjacent sentences.
        contextual_subject = subject_context and re.search(r"\b(he|his|she|her)\b", lowered_sentence)
 
        if not direct_subject and not contextual_subject:
            subject_context = direct_subject
            continue
 
        # LGA direct title
        local_government_position = _extract_direct_local_government_position(sentence)
        if local_government_position and not _has_former_service_marker(lowered_sentence):
            positions.append(local_government_position)
 
        # Director-General
        director_general_match = re.search(r"\bdirector-general of ([A-Z][A-Za-z&' .-]+)\b", sentence, flags=re.IGNORECASE)
        if director_general_match and not _has_former_service_marker(lowered_sentence) and (
            direct_subject or contextual_subject or _subject_linked_to_role_phrase(query, sentence, ["director-general"])
        ):
            organisation = _title_case_preserve(director_general_match.group(1).strip(" ,.;:"))
            positions.append(f"Director-General of {organisation}")
 
        # Local government vice-chairman
        vice_chairman_match = re.search(
            r"\b(?:executive\s+)?vice chairman(?: of)?\s*,?\s*([A-Z][A-Za-z' .-]+?)\s+(local government|local council development area|lcda|lga)\b",
            sentence,
            flags=re.IGNORECASE,
        )
        if (
            vice_chairman_match
            and not _has_former_service_marker(lowered_sentence)
            and not _has_campaign_or_aspirant_context(sentence)
        ):
            body = _title_case_preserve(f"{vice_chairman_match.group(1).strip()} {vice_chairman_match.group(2).strip()}")
            if direct_subject or contextual_subject or _subject_linked_to_role_phrase(query, sentence, ["vice chairman"]):
                positions.append(f"Executive Vice Chairman of {body}")
 
        # Local Government Service Commission member
        service_commission_match = re.search(
            r"\bmember of (?:the )?([A-Z][A-Za-z' .-]+Local Government Service Commission)\b",
            sentence,
            flags=re.IGNORECASE,
        )
        if service_commission_match and not _has_former_service_marker(lowered_sentence):
            body = _normalize_service_commission_body(service_commission_match.group(1), sentence)
            if direct_subject or contextual_subject or _subject_linked_to_role_phrase(query, sentence, ["member"]):
                positions.append(f"Member of {body}")
 
        # Police commander (specific Nigerian Police appointment format)
        police_commander_match = re.search(
            r"\b(?:csp|asp|dsp|cp)\s+([A-Z][A-Za-z' -]+)\s+as\s+(?:the\s+)?commander\s+of\s+the\s+(.+?)(?:\s+for\s+the\s+command|\.|,|;|$)",
            sentence,
            flags=re.IGNORECASE,
        )
        if police_commander_match and not _has_former_service_marker(lowered_sentence):
            officer_name = _clean_person_name(police_commander_match.group(1))
            if not _ordered_name_or_variant_match(query, officer_name):
                continue
            unit = _title_case_preserve(police_commander_match.group(2).strip(" ,.;:("))
            unit = re.sub(r"\([^)]*\)", "", unit)
            unit = re.sub(r"^(?:Newly Established|New|Current)\s+", "", unit, flags=re.IGNORECASE)
            unit = re.sub(r"^(?:Of The\s+)", "", unit, flags=re.IGNORECASE)
            unit = re.sub(r"\s+", " ", unit).strip(" ,.;:")
            if any(term in lowered_sentence for term in ("commissioner of police", "police command", "vcru", "violent crime response unit")):
                positions.append(f"Police Commander of The {unit}")
 
        # Governor
        governor_match = re.search(r"\bgovernor of ([A-Z][A-Za-z' -]+State)\b", sentence)
        if governor_match and not _has_former_service_marker(lowered_sentence) and _subject_linked_to_role_phrase(query, sentence, ["governor"]):
            positions.append(f"Governor of {_title_case_preserve(governor_match.group(1).strip())}")
 
        # President of Nigeria (various phrasings)
        if any(phrase in lowered_sentence for phrase in (
            "president of the federal republic of nigeria",
            "current president of nigeria",
            "president of nigeria",
            "nigeria's president",
        )) and _supports_direct_role_phrase(lowered_sentence, ["president"]) and _subject_linked_to_role_phrase(query, sentence, ["president"]):
            positions.append("President of the Federal Republic of Nigeria")
 
        # Generic president (other countries)
        president_match = re.search(r"\bpresident of the ([A-Z][A-Za-z .'-]+)\b", sentence)
        if president_match and _supports_direct_role_phrase(lowered_sentence, ["president"]) and _subject_linked_to_role_phrase(query, sentence, ["president"]):
            country_name = _title_case_preserve(president_match.group(1).strip())
            positions.append(f"President of the {country_name}")

        if (
            "senator" in lowered_sentence
            and "former senator" not in lowered_sentence
            and "ex-senator" not in lowered_sentence
            and not _has_former_service_marker(lowered_sentence)
            and _subject_linked_to_role_phrase(query, sentence, ["senator"])
        ):
            positions.append("Senator")

        if (
            "member of the 10th nigeria national assembly" in lowered_sentence
            or ("national assembly" in lowered_sentence and "senatorial district" in lowered_sentence)
            or "first elected female senator" in lowered_sentence
        ) and not _has_former_service_marker(lowered_sentence) and (direct_subject or contextual_subject):
            positions.append("Senator")

        # Vice President
        if (
            "vice president" in lowered_sentence
            and "former vice president" not in lowered_sentence
            and _supports_direct_role_phrase(lowered_sentence, ["vice", "president"])
            and _subject_linked_to_role_phrase(query, sentence, ["vice president"])
        ):
            positions.append("Vice President")
 
        subject_context = direct_subject
 
    return _unique_strings(positions)
 
 
def _extract_direct_local_government_position(sentence: str) -> str:
    """Recognise common biography-style LCDA/LGA office phrases for the screened person.
 
    Handles patterns like "executive chairman of Surulere LGA" and the
    "best council chairman" recognition pattern used in some Nigerian media.
 
    Args:
        sentence: A single evidence sentence to scan.
 
    Returns:
        A normalised position label string, or empty string if not found.
    """
    patterns = (
        r"\bexecutive chairman of ([A-Z][A-Za-z' -]+?)\s+(lcda|lga|local council development area|local government area)\b",
        r"(?<!vice\s)\bchairman of ([A-Z][A-Za-z' -]+?)\s+(lcda|lga|local council development area|local government area)\b",
        r"\b([A-Z][A-Za-z' -]+?)\s+(lcda|lga)\s+boss\b",
        r"\bbest council chairman\b",
    )
    lowered_sentence = sentence.lower()
    if _has_campaign_or_aspirant_context(sentence):
        return ""
    for pattern in patterns[:3]:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        area = _title_case_preserve(match.group(1).strip(" ,.;:"))
        if area.lower() in {"our", "this", "their", "his", "her"}:
            continue  # Placeholder area — reject
        suffix = match.group(2).lower()
        if suffix == "lcda" or "local council development area" in suffix:
            return f"Executive Chairman of {area} Local Council Development Area"
        return f"Chairman of {area} Local Government Area"
 
    # Special case: "best council chairman [area] LCDA"
    if "best council chairman" in lowered_sentence and "lcda" in lowered_sentence:
        match = re.search(r"\b([A-Z][A-Za-z' -]+?)\s+lcda\b", sentence, flags=re.IGNORECASE)
        if match:
            area = _title_case_preserve(match.group(1).strip(" ,.;:"))
            return f"Executive Chairman of {area} Local Council Development Area"
 
    return ""


def _normalize_service_commission_body(body: str, context: str = "") -> str:
    """Polish Local Government Service Commission labels with nearby state context.

    Some sources phrase this as ``Member of the Local Government Service Commission, Lagos State``.
    When the state appears just after the commission name, preserve it in the final label.
    """
    cleaned = _title_case_preserve(str(body or "").strip(" ,.;:"))
    lowered_context = str(context or "").lower()
    if cleaned.lower() == "the local government service commission" and "lagos state" in lowered_context:
        return "Lagos State Local Government Service Commission"
    if cleaned.lower() == "local government service commission" and "lagos state" in lowered_context:
        return "Lagos State Local Government Service Commission"
    return cleaned


def _looks_like_private_sector_position_label(position: str) -> bool:
    """Return ``True`` when a normalized position clearly belongs to a private organisation."""
    lowered = str(position or "").lower()
    if not lowered:
        return False
    public_exceptions = (
        "world trade organization",
        "world bank",
        "federal reserve",
        "central bank",
        "european commission",
        "nigeria police",
        "police force",
        "ministry",
        "government",
        "parliament",
        "national assembly",
        "state assembly",
        "local government",
        "local council development area",
        "local government service commission",
        "public corporation",
        "government-owned corporation",
        "state-owned corporation",
    )
    if any(marker in lowered for marker in public_exceptions):
        return False
    private_markers = (
        "group", "plc", "limited", "ltd", "llc", "inc", "company",
        "holdings", "ventures", "capital", "foundation", "university",
        "college", "school", "hotel", "resort", "club",
    )
    return any(marker in lowered for marker in private_markers)
 
 
def _extract_previous_positions_from_text(query: str, text: str, title: str = "") -> list[str]:
    """Extract former office labels when evidence explicitly describes historical roles.
 
    Scans for former-service markers ("former senator", "ex-governor", "served as
    minister", etc.) in sentences that mention the queried person.
 
    Args:
        query: The entity name being screened.
        text:  Combined evidence text.
        title: Source page title (prepended for context).
 
    Returns:
        Deduplicated list of previous office label strings.
    """
    previous: list[str] = []
    combined = f"{title}\n{text}"
    subject_context = False
 
    for sentence in _iter_sentences(combined):
        lowered_sentence = sentence.lower()
        direct_subject = _ordered_name_or_variant_match(query, sentence)
        contextual_subject = subject_context and re.search(r"\b(he|his|she|her)\b", lowered_sentence)
 
        if not direct_subject and not contextual_subject:
            subject_context = direct_subject
            continue
 
        if any(phrase in lowered_sentence for phrase in (
            "former senator", "ex-senator", "from senator to president",
            "former senator and governor", "former senator and ex-governor",
            "former governor and senator", "ex-governor and senator",
        )) or "senator for" in lowered_sentence or "senatorial candidate" in lowered_sentence or "previously served as senator" in lowered_sentence:
            previous.append("Senator")
 
        if any(phrase in lowered_sentence for phrase in (
            "former governor", "ex-governor", "from governor to president",
            "former senator and governor", "former senator and ex-governor",
            "former governor and senator", "ex-governor and senator",
        )) or "served as the governor of" in lowered_sentence or "served as governor of" in lowered_sentence or "previously served as the governor of" in lowered_sentence or "previously served as governor of" in lowered_sentence or (
            "bowed out as" in lowered_sentence and "governor" in lowered_sentence
        ):
            previous.append("Governor")
 
        if "former minister" in lowered_sentence or "ex-minister" in lowered_sentence or "served as minister" in lowered_sentence:
            previous.append("Minister")
 
        if "former member of parliament" in lowered_sentence or "former mp" in lowered_sentence or "served as member of parliament" in lowered_sentence:
            previous.append("Member of Parliament")
 
        subject_context = direct_subject
 
    return _unique_strings(previous)
 
 
def _extract_named_relationships(
    query: str,
    text: str,
    relationship_terms: tuple[str, ...],
) -> list[str]:
    """Extract named persons linked to the query entity via relationship terms.
 
    Delegates to :func:`_extract_named_relationships_from_sentence` per sentence.
 
    Args:
        query:              The entity name being screened.
        text:               Evidence text to scan.
        relationship_terms: Tuple of relationship term strings (KINSHIP_TERMS or ASSOCIATE_TERMS).
 
    Returns:
        List of extracted person name strings (may contain duplicates).
    """
    found: list[str] = []
    for sentence in _iter_sentences(text):
        found.extend(_extract_named_relationships_from_sentence(query, sentence, relationship_terms))
    return found
 
 
def _extract_named_relationships_from_sentence(
    query: str,
    sentence: str,
    relationship_terms: tuple[str, ...],
) -> list[str]:
    """Extract named persons from a single sentence using relationship term patterns.
 
    For each relationship term, tries five directional pattern variants to
    identify the person linked to the query entity via that term.
 
    Args:
        query:              The entity name being screened.
        sentence:           A single sentence from evidence text.
        relationship_terms: Tuple of relationship term strings.
 
    Returns:
        List of extracted, cleaned person name strings from this sentence.
    """
    found: list[str] = []
    query_pattern = re.escape(query)
    if query.lower() not in sentence.lower():
        return found
 
    qualifier_pattern = r"(?:(?:elder|younger|late|only surviving|surviving)\s+)?"
    for term in relationship_terms:
        patterns = [
            rf"{query_pattern}'s\s+([A-Z][A-Za-z' -]{{2,60}})\s+{qualifier_pattern}{term}",
            rf"{query_pattern}'s\s+(?:the\s+)?{qualifier_pattern}{term}\s+([A-Z][A-Za-z' -]{{2,60}})",
            rf"{query_pattern},?\s+(?:is\s+)?(?:the\s+)?{qualifier_pattern}{term}\s+of\s+([A-Z][A-Za-z' -]{{2,60}})",
            rf"([A-Z][A-Za-z' -]{{2,60}}),?\s+(?:the\s+)?{qualifier_pattern}{term}\s+of\s+{query_pattern}",
            rf"{qualifier_pattern}{term}\s+([A-Z][A-Za-z' -]{{2,60}})\s+of\s+{query_pattern}",
            rf"{query_pattern}[^.]*?\b{qualifier_pattern}{term}\s+of\s+(?:the\s+state'?s\s+)?(?:[a-z,&' .-]+?,\s+)([A-Z][A-Za-z' -]{{2,60}})",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, sentence, flags=re.IGNORECASE):
                name = _clean_person_name(match.group(1))
                if not _looks_like_person_name(name):
                    continue
                found.append(name)
 
    return found
 
 
def _merge_additional_information(current: dict[str, Any], extracted: dict[str, Any]) -> dict[str, Any]:
    """Merge deterministically extracted additional info into the model-supplied dict.
 
    Social profile dicts are only filled when the current value is empty.
    Notable achievements are concatenated and deduplicated.
 
    Args:
        current:   Model-supplied additional_information dict.
        extracted: Deterministically extracted dict from :func:`_extract_additional_information`.
 
    Returns:
        Merged additional_information dict.
    """
    merged = dict(current)
    for key, value in extracted.items():
        if key == "notable_achievements":
            merged[key] = _unique_strings([*(merged.get(key, []) or []), *value])
        elif not merged.get(key):
            merged[key] = value
    return merged
 
 
def _result_snippets(item: Any) -> list[str]:
    """Return all available text snippets from an Exa result object.
 
    Collects title, body text, summary text, and highlights into a flat list,
    filtering out empty strings.
 
    Args:
        item: An Exa result object (SDK type).
 
    Returns:
        List of non-empty snippet strings.
    """
    title = str(getattr(item, "title", "") or "")
    text = str(getattr(item, "text", "") or "")
    highlights = [str(highlight) for highlight in (getattr(item, "highlights", []) or [])]
    summary = getattr(item, "summary", "")
    if isinstance(summary, dict):
        summary_text = " ".join(str(part or "") for part in summary.values())
    else:
        summary_text = str(summary or "")
    return [snippet for snippet in [title, text, summary_text, *highlights] if snippet.strip()]
 
 
def _resolve_source_url(source: str, headline: str, ranked_results: list[dict[str, Any]]) -> str:
    """Attempt to resolve a partial or domain-only source string to a full URL.
 
    Tries to match the source against ranked result URLs (sub-string match)
    or by exact headline match.
 
    Args:
        source:         Partial source string (domain name or non-URL string).
        headline:       Article headline for title-based matching.
        ranked_results: Ranked adverse result dicts.
 
    Returns:
        Full URL string if a match is found; original source if it starts with
        "http"; empty string otherwise.
    """
    lowered_source = source.lower()
    lowered_headline = (headline or "").lower()
    for item in ranked_results:
        url = item.get("url", "")
        title = (item.get("title", "") or "").lower()
        if lowered_source in url.lower():
            return url
        if lowered_headline and lowered_headline == title:
            return url
    return source if source.startswith("http") else ""
 
 
# ---------------------------------------------------------------------------
# Education dedup and year helpers
# ---------------------------------------------------------------------------
 
def _dedupe_education(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate education records by (degree, institution, graduation_date).
 
    Args:
        entries: List of raw education record dicts.
 
    Returns:
        Deduplicated list with normalised degree labels.
    """
    seen: set[tuple[str, str, str]] = set()
    result: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        degree = _normalize_degree_label(entry.get("degree", ""))
        key = (
            degree.strip().lower(),
            str(entry.get("institution", "")).strip().lower(),
            str(entry.get("graduation_date", "")).strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        entry = dict(entry)
        entry["degree"] = degree
        result.append(entry)
    return result
 
 
def _extract_year(text: str) -> str:
    """Extract the first four-digit year string (19xx or 20xx) from text.
 
    Args:
        text: Input text string.
 
    Returns:
        Four-digit year string, or empty string if not found.
    """
    match = re.search(r"\b(19|20)\d{2}\b", text)
    return match.group(0) if match else ""
 
 
def _normalize_tag_weight(value: Any) -> float:
    """Normalise a tag weight value to the 0–100 scale.
 
    Exa scores and some tag weights arrive in the [0, 1] range. Values ≤ 1
    are multiplied by 100; values already in the [1, 100] range are returned
    as-is.
 
    Args:
        value: Raw weight value (float, int, or None-like).
 
    Returns:
        Weight as a float in the 0–100 range.
    """
    weight = float(value or 0)
    return weight * 100 if weight <= 1 else weight
 
 
def _infer_country_from_context(
    results: list[Any],
    links: list[str] | None = None,
    reasons: list[str] | None = None,
) -> str:
    """Infer the subject's country from ranked evidence text, reason strings, and links.
 
    Checks for "nigeria/nigerian" and "zambia/zambian" keywords in evidence and
    reasons, and for country-code TLDs (.ng, .zm) in link URLs.
 
    Args:
        results: Ranked Exa result objects.
        links:   Model-supplied links list (may be None).
        reasons: Model-supplied reason strings (may be None).
 
    Returns:
        ISO 3166-1 alpha-2 country code ("NG", "ZM"), or empty string if inconclusive.
    """
    links = links or []
    reasons = reasons or []
 
    country_keywords = (
        ("nigeria", "NG"),
        ("nigerian", "NG"),
        ("zambia", "ZM"),
        ("zambian", "ZM"),
        ("india", "IN"),
        ("indian", "IN"),
        ("china", "CN"),
        ("chinese", "CN"),
        ("ukraine", "UA"),
        ("ukrainian", "UA"),
        ("ghana", "GH"),
        ("ghanaian", "GH"),
        ("united states", "US"),
        ("american", "US"),
        ("germany", "DE"),
        ("german", "DE"),
        ("france", "FR"),
        ("french", "FR"),
    )
    for item in results:
        haystack = " ".join(_result_snippets(item)).lower()
        for keyword, code in country_keywords:
            if keyword in haystack:
                return code

    joined_reasons = " ".join(reasons).lower()
    for keyword, code in country_keywords:
        if keyword in joined_reasons:
            return code

    for link in links:
        if isinstance(link, dict):
            link = link.get("url") or link.get("source") or link.get("href") or ""
        if not isinstance(link, str):
            continue
        host = urlparse(link or "").netloc.lower()
        if host.endswith(".ng"):
            return "NG"
        if host.endswith(".zm"):
            return "ZM"
        if host.endswith(".in"):
            return "IN"
        if host.endswith(".cn"):
            return "CN"
        if host.endswith(".ua"):
            return "UA"
        if host.endswith(".gh"):
            return "GH"

    return ""
 
 
def _title_case_preserve(text: str) -> str:
    """Title-case a string while preserving short all-caps abbreviations (e.g. "APC", "LGA").
 
    Each word is capitalised; hyphenated words are handled per-part. Words that
    are entirely upper-case and ≤ 4 characters are kept as-is.
 
    Args:
        text: Input string.
 
    Returns:
        Title-cased string with abbreviations preserved.
    """
    words = str(text or "").split()
    normalized_words: list[str] = []
    for word in words:
        if word.isupper() and len(word) <= 4:
            normalized_words.append(word.upper())
            continue
        parts = word.split("-")
        normalized_parts = [
            part.upper() if part.isupper() and len(part) <= 4 else part.capitalize()
            for part in parts
        ]
        normalized_words.append("-".join(normalized_parts))
    return " ".join(normalized_words)
 
 
def _normalize_degree_label(value: Any) -> str:
    """Map common degree abbreviations and variants to a standard label.
 
    Args:
        value: Raw degree string from the LLM extractor.
 
    Returns:
        Standardised degree label (e.g. "Bachelor", "Master").
    """
    lowered = str(value or "").strip().lower()
    mappings = {
        "ba": "Bachelor",
        "bachelor": "Bachelor",
        "bachelor degree": "Bachelor",
        "master": "Master",
        "master's": "Master",
        "master degree": "Master",
        "master's degree": "Master",
        "ma": "Master",
        "msc": "Master",
        "bsc": "Bachelor",
    }
    return mappings.get(lowered, _title_case_preserve(str(value or "")))
 
 
def _position_to_label(value: Any) -> str:
    """Convert raw position payloads or serialised dicts into readable label strings.
 
    Handles three input shapes:
        1. A dict with ``title`` and/or ``organisation`` keys.
        2. A serialised dict string (``"{...}"``).
        3. A plain string.
 
    Args:
        value: Raw position value from the LLM extractor.
 
    Returns:
        Clean, readable position label string.
    """
    if isinstance(value, dict):
        title = _clean_placeholder_text(value.get("title"), "")
        organisation = _clean_placeholder_text(value.get("organisation") or value.get("organization"), "")
        if title and organisation:
            return _clean_position_label(f"{title} of {organisation}")
        return _clean_position_label(title or organisation)
 
    text = _clean_placeholder_text(value, "")
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = literal_eval(text)
        except Exception:
            return text
        if isinstance(parsed, dict):
            return _position_to_label(parsed)
 
    return _clean_position_label(text)
 
 
def _clean_position_label(text: str) -> str:
    """Apply a series of regex fixes to normalise a raw position label string.
 
    Handles common LLM output patterns:
        - "President of Nigeria" → "President of the Federal Republic of Nigeria"
        - "Federal Republic Of Nigeria" → correct capitalisation
        - Repeated "of Government of" → deduplicated
        - Unclosed parentheses → removed
        - Repeated phrase patterns → deduplicated
 
    Args:
        text: Raw position label string.
 
    Returns:
        Normalised position label string.
    """
    text = str(text or "").strip()
    text = re.sub(r"^(President of [^.]+?)\..*$", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"^(Governor of [^.]+?)\..*$", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"^(President of [A-Z][A-Za-z' -]+?)\s+(?:From|Since|In|For)\b.*$", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"^(Director-General of [A-Z][A-Za-z' -]+?)\s+(?:From|Since|In|For)\b.*$", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"^(Director-General of [A-Z][A-Za-z&' .-]+?)\s+(?:Ngozi Okonjo-Iweala Speaks|At A|Who|During|As She|Madame|Christine Lagarde|Resigned)\b.*$", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"^(President of the [A-Z][A-Za-z&' .-]+?)\s+(?:For Five Months|From|During|At A|Who|Resigned)\b.*$", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\bSince\s+[A-Z][A-Za-z]+\b.*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^President of Nigeria\b", "President of the Federal Republic of Nigeria", text, flags=re.IGNORECASE)
    text = re.sub(r"^President of the United States\b.*$", "President of the United States", text, flags=re.IGNORECASE)
    text = re.sub(r"^President of the European Commission\b.*$", "President of the European Commission", text, flags=re.IGNORECASE)
    text = re.sub(r"Federal Republic Of Nigeria", "Federal Republic of Nigeria", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+of\s+Government of\s+", " of ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+of\s+Federal Republic of Nigeria\b", " of the Federal Republic of Nigeria", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\(LGAs\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\([^)]*$", "", text)                          # Unclosed parenthesis
    text = re.sub(r"\b(of\s+[A-Z][A-Za-z' -]+)\s+\1\b", r"\1", text, flags=re.IGNORECASE)  # "of X of X" → "of X"
    if re.match(r"^President of the Federal Republic of Nigeria\b", text, flags=re.IGNORECASE):
        return "President of the Federal Republic of Nigeria"
    return text.strip(" ,.;:")
 
 
def _has_former_service_marker(text: str) -> bool:
    """Return ``True`` if the text contains language indicating a past role.
 
    Args:
        text: Lower-cased text to check.
 
    Returns:
        ``True`` if any former-service marker is found.
    """
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in (
        "former", "ex-", "served as", "bowed out as",
        "previously served as", "previously was", "previously held",
        "before his current position", "before her current position",
    ))
 
 
def _looks_like_person_name(value: str) -> bool:
    """Return ``True`` if a string looks like a valid person name.
 
    Requires at least two space-separated tokens, at least 4 characters total,
    not all-caps (which usually indicates an acronym), and no token in the
    PERSON_NAME_BLOCKLIST.
 
    Args:
        value: Candidate name string.
 
    Returns:
        ``True`` if the string passes the person-name heuristics.
    """
    value = str(value or "").strip()
    if len(value) < 4 or len(value.split()) < 2:
        return False
    if value.isupper():
        return False
    lowered = value.lower()
    tokens = [token.strip(".,") for token in lowered.split()]
    return not any(token in PERSON_NAME_BLOCKLIST for token in tokens)
 
 
def _starts_with_office_prefix(value: str) -> bool:
    """Return ``True`` if a string starts with a known office-title prefix.
 
    Used when scanning LGA roster formats to avoid misidentifying office titles
    as person names (e.g. "Governor John Doe" — "Governor" is a prefix).
 
    Args:
        value: Candidate string to check.
 
    Returns:
        ``True`` if the first one or two tokens are in PEP_NAME_PREFIXES.
    """
    tokens = [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(value or ""))]
    if not tokens:
        return False
    prefix = " ".join(tokens[:2])
    return tokens[0] in PEP_NAME_PREFIXES or prefix in PEP_NAME_PREFIXES
 
 
def _looks_like_local_government_area(value: str) -> bool:
    """Return ``True`` if a string looks like a plausible LGA or area name.
 
    Rejects strings that are too long (> 5 words) or contain words associated
    with news/organisation names rather than geographic areas.
 
    Args:
        value: Candidate area name string.
 
    Returns:
        ``True`` if the string could be a Nigerian LGA name.
    """
    lowered = str(value or "").strip().lower()
    if not lowered or len(lowered.split()) > 5:
        return False
    blocked_terms = {
        "radio", "station", "news", "newspaper", "forum", "government",
        "profile", "president", "governor", "minister", "party", "assembly",
        "nigeria", "state",
    }
    return not any(term in lowered.split() for term in blocked_terms)
 
 
def _clean_person_name(value: str) -> str:
    """Extract a clean person name by removing leading office-title prefixes.
 
    Keeps at most four title-cased tokens that remain after stripping known
    prefix terms (President, Governor, etc.).
 
    Args:
        value: Raw name candidate string.
 
    Returns:
        Cleaned name string (up to 4 tokens).
    """
    tokens = re.findall(r"[A-Z][A-Za-z'–-]*", str(value or ""))
    title_prefixes = {
        "President", "Vice", "Prime", "Governor", "Deputy", "Minister",
        "Senator", "Justice", "Chief", "General", "Hon", "Honourable",
        "Commissioner", "Ambassador",
    }
    while tokens and tokens[0] in title_prefixes:
        tokens = tokens[1:]
    return " ".join(tokens[:4]).strip(" '")
 
 
def _extract_public_office_hint(text: str, relative_name: str) -> str:
    """Lift a compact office hint for a related PEP from the same evidence sentence.
 
    Checks for the most common high-value offices (president, governor, senator,
    minister) in the sentence text and returns a short description.
 
    Args:
        text:          Evidence sentence text.
        relative_name: The name of the relative (used for scoping, currently unused).
 
    Returns:
        Short office description string (e.g. "Governor of Lagos State"), or "".
    """
    lowered = str(text or "").lower()
    if "president" in lowered:
        if "nigeria" in lowered:
            return "President of Nigeria"
        if "united states" in lowered:
            return "President of the United States"
        return "President"
    if "governor" in lowered:
        match = re.search(r"\bgovernor of ([A-Z][A-Za-z' -]+State)\b", text)
        if match:
            return f"Governor of {_title_case_preserve(match.group(1).strip())}"
        return "Governor"
    if "senator" in lowered:
        return "Senator"
    if "minister" in lowered:
        return "Minister"
    return ""
 
 
def _collapse_repeated_name(value: str) -> str:
    """Remove a repeated name duplicate where the full name was doubled by concatenation.
 
    Handles cases where the canonical name resolution produces output like
    "Bola Tinubu Bola Tinubu" and collapses it to "Bola Tinubu".
 
    Args:
        value: Candidate name string.
 
    Returns:
        De-duplicated name string, or the original value unchanged.
    """
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]+", str(value or ""))
    if len(tokens) >= 4 and len(tokens) % 2 == 0:
        midpoint = len(tokens) // 2
        if [token.lower() for token in tokens[:midpoint]] == [token.lower() for token in tokens[midpoint:]]:
            return " ".join(tokens[:midpoint])
    return str(value or "").strip()
 
 
# ---------------------------------------------------------------------------
# Relationship validation helpers
# ---------------------------------------------------------------------------
 
def _validate_relationship_entities(
    values: list[Any],
    query: str,
    results: list[Any],
    relationship_terms: tuple[str, ...],
    allow_reason_fallback: bool = False,
) -> list[str]:
    """Validate and filter a list of relationship entity names.
 
    Keeps only names that:
        1. Look like valid person names (via :func:`_looks_like_person_name`).
        2. Have an explicit relationship phrase linking them to the query
           person in ranked evidence (via :func:`_has_explicit_relationship_to_query`).
        3. OR (if ``allow_reason_fallback=True``) are backed by PEP evidence
           even without a direct relationship phrase.
 
    Args:
        values:               Raw list of candidate name strings.
        query:                The entity name being screened.
        results:              Ranked Exa result objects.
        relationship_terms:   KINSHIP_TERMS or ASSOCIATE_TERMS.
        allow_reason_fallback: When ``True``, accepts names backed by PEP evidence
                               even without an explicit relationship phrase.
 
    Returns:
        Validated, deduplicated list of person name strings.
    """
    validated: list[str] = []
    for value in _unique_strings(values):
        name = _clean_person_name(value)
        if not _looks_like_person_name(name):
            continue
        if not _has_explicit_relationship_to_query(name, query, results, relationship_terms):
            if not allow_reason_fallback or not _is_evidence_backed_pep_candidate(name, results):
                continue
        validated.append(name)
    return _unique_strings(validated)
 
 
def _has_explicit_relationship_to_query(
    name: str,
    query: str,
    results: list[Any],
    relationship_terms: tuple[str, ...],
) -> bool:
    """Return ``True`` if a named person is explicitly linked to the query via a relationship term.
 
    Args:
        name:               The candidate relative/associate name to look for.
        query:              The entity name being screened.
        results:            Ranked Exa result objects.
        relationship_terms: KINSHIP_TERMS or ASSOCIATE_TERMS.
 
    Returns:
        ``True`` if any evidence sentence contains a relationship extraction that
        is equivalent to ``name``.
    """
    for item in results:
        for snippet in _result_snippets(item):
            for sentence in _iter_sentences(snippet):
                extracted = _extract_named_relationships_from_sentence(query, sentence, relationship_terms)
                if any(_names_equivalent(name, candidate) for candidate in extracted):
                    return True
    return False
 
 
def _is_evidence_backed_pep_candidate(name: str, results: list[Any]) -> bool:
    """Return ``True`` if a name appears alongside PEP keywords in ranked evidence.
 
    Used as a fallback gate for relative names when no explicit relationship
    phrase is found. Requires a score of ≥ 3 from:
        - Trusted source bonus: +1
        - PEP keyword co-occurrence: +2
        - Title-prefix pattern match: +2
        - Appositive linking pattern: +1
 
    Args:
        name:    The candidate name string.
        results: Ranked Exa result objects.
 
    Returns:
        ``True`` if the name passes the minimum evidence-backed PEP threshold.
    """
    name_parts = [part.lower() for part in name.split() if len(part) > 1]
    if len(name_parts) < 2:
        return False
 
    prefixes = "|".join(re.escape(prefix) for prefix in PEP_NAME_PREFIXES)
 
    for item in results:
        trusted_bonus = 1 if _trusted_source(getattr(item, "url", "") or "") else 0
        for snippet in _result_snippets(item):
            lowered = snippet.lower()
            if sum(1 for part in name_parts if part in lowered) < len(name_parts):
                continue  # Name not fully present in this snippet
 
            score = trusted_bonus
            if any(keyword in lowered for keyword in _all_pep_keywords()):
                score += 2
            if re.search(rf"(?:{prefixes})\s+{re.escape(name)}", snippet, flags=re.IGNORECASE):
                score += 2
            if re.search(rf"{re.escape(name)},?\s+(?:is|was|served as|serves as|who serves as|the)\b", snippet, flags=re.IGNORECASE):
                score += 1
            if score >= 3:
                return True
 
    return False
 
 
def _filter_pep_association_entities(values: list[str], results: list[Any]) -> list[str]:
    """Keep only names that pass the PEP-evidence-backed threshold.
 
    Used to filter relatives and associates before deriving an association basis,
    so that only names with real PEP evidence are used.
 
    Args:
        values:  List of candidate name strings.
        results: Ranked Exa result objects.
 
    Returns:
        Filtered list of names backed by PEP evidence.
    """
    return [value for value in values if _is_evidence_backed_pep_candidate(value, results)]
 
