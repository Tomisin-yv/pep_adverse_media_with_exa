"""Integration and unit tests for the PEP and adverse-media screening pipeline.

Test organisation
-----------------
Tests are grouped loosely by the layer they exercise:

    Schema validation
        test_screening_request_supports_new_contract

    PEP normalisation — level inference and field cleanup
        test_pep_normalization_infers_level_from_positions
        test_pep_normalization_classifies_local_government_chairman_as_direct_pep
        test_pep_normalization_overrides_noisy_organisation_and_level
        test_pep_normalization_extracts_deterministic_fields_from_ranked_evidence
        test_pep_normalization_extracts_local_government_chairman_from_list_evidence
        test_pep_taxonomy_covers_additional_requested_offices
        test_stringified_position_objects_are_normalized
        test_local_council_profile_overrides_generic_minister_and_cleans_noise
        test_incoming_generic_local_council_position_is_removed_during_normalization
        test_generic_our_local_council_phrase_does_not_create_fake_extra_position

    PEP normalisation — classification path correctness
        test_associated_person_is_marked_as_pep_association_not_direct_pep
        test_association_validation_rejects_generic_entities_and_non_pep_relatives
        test_classifier_relative_guess_does_not_survive_without_evidence
        test_folashade_direct_offices_override_associate_only_payload
        test_non_pep_cleanup_resets_pep_level_to_not_applicable
        test_classified_non_pep_payload_clears_spurious_biography_fields
        test_direct_pep_claim_without_recoverable_office_is_downgraded
        test_direct_local_government_role_overrides_weak_association_flag
        test_police_alias_rescue_promotes_direct_pep_for_reversed_two_token_name
        test_lcda_executive_chairman_profile_is_classified_as_direct_pep

    PEP normalisation — position extraction from evidence and reasons
        test_reason_position_fallback_keeps_explicit_current_role_when_ranked_evidence_is_thin
        test_reason_position_fallback_keeps_house_of_representatives_role_when_explicit
        test_reason_positions_and_placeholder_cleanup_fill_bola_tinubu_contract
        test_reason_positions_handle_former_senator_and_ex_governor_wording
        test_reason_backfill_keeps_president_position_when_official_page_is_sparse
        test_reason_text_can_trigger_pep_association_for_family_member
        test_association_governor_sentence_does_not_turn_subject_into_governor
        test_extract_positions_supports_local_government_vice_chair_and_service_commission_member
        test_vice_chairman_sentence_does_not_also_create_full_chairman_role
        test_classified_timeline_cleanup_moves_historical_roles_out_of_current_positions
        test_previous_positions_can_be_extracted_from_evidence_when_reasons_are_sparse
        test_previous_positions_can_be_inferred_from_historical_service_phrases
        test_three_part_name_can_use_common_name_variant_for_previous_position_evidence

    PEP normalisation — false-positive guards
        test_family_bridge_sentence_does_not_assign_relative_office_to_subject
        test_reason_bridge_sentence_does_not_assign_relative_office_to_subject
        test_son_of_president_sentence_does_not_create_direct_president_position
        test_heading_role_extraction_does_not_borrow_neighboring_office_from_team_page
        test_speculative_minister_reference_does_not_create_direct_pep_role
        test_surname_collision_does_not_create_direct_pep_match
        test_family_association_does_not_turn_subject_into_governor
        test_chairmanship_aspirant_sentence_does_not_create_current_chairman_role
        test_local_campaign_sentence_does_not_become_current_office
        test_dash_titles_do_not_create_fake_local_government_positions
        test_pronoun_only_kinship_reference_is_rejected_without_explicit_subject_anchor
        test_local_government_extraction_requires_ordered_name_match
        test_two_token_query_does_not_accept_reordered_full_name_as_direct_identity
        test_two_token_queries_do_not_canonicalize_to_different_first_name
        test_positions_must_be_supported_by_ordered_name_evidence
        test_negative_titles_are_not_treated_as_notable_achievements

    PEP normalisation — explicit relationship overrides
        test_explicit_evidence_relationship_overrides_inverted_classifier_basis
        test_official_president_heading_extracts_non_nigeria_presidency

    PEP normalisation — name and biography
        test_biographic_facts_fill_middle_name_dob_age_and_gender_from_evidence
        test_canonical_name_is_normalized_from_evidence_even_when_query_order_is_wrong
        test_age_can_be_computed_from_year_only_birth_date

    Adverse media normalisation
        test_adverse_normalization_keeps_extrajudicial_killing_story_for_reversed_two_token_name
        test_adverse_normalization_filters_neutral_graft_statement
        test_adverse_normalization_accepts_asset_forfeiture_style_hits
        test_fractional_adverse_tag_weights_are_scaled_correctly
        test_normalize_media_item_backfills_source_and_score_from_ranked_results
        test_normalize_media_item_uses_tag_severity_when_score_is_zero
        test_media_headline_fragments_do_not_survive_as_person_entities

    Query building
        test_build_pep_queries_include_local_government_titles
        test_build_pep_queries_include_exact_phrase_variant
        test_build_adverse_queries_include_common_alias_for_three_part_name
        test_two_token_queries_include_reversed_alias_for_recall
        test_queries_cover_police_commander_and_police_abuse_language

    Name variants and ranking
        test_build_name_variants_adds_common_short_form_for_formal_name
        test_build_name_variants_mines_formal_name_from_trusted_evidence
        test_name_variants_can_recover_canonical_order_from_scrambled_query
        test_rank_pep_results_prefers_recent_current_office_page_over_archive_pdf
        test_rank_pep_results_prefers_exact_full_name_over_surname_collision

    Variant search gating
        test_variant_does_not_trigger_extra_search_when_base_queries_already_cover_it
        test_variant_still_triggers_extra_search_when_base_queries_never_cover_it

    Compaction helpers
        test_compact_adverse_results_dedupes_repetitive_stories
        test_compact_pep_results_respects_budget_and_limits

    Exa search mocking
        test_search_pep_skips_second_wave_when_first_wave_is_already_sufficient
        test_search_adverse_skips_second_wave_when_first_wave_has_credible_hit

    Full screening integration
        test_run_full_screening_skips_llm_calls_when_both_retrievals_are_empty

Shared test infrastructure
--------------------------
    StubResult   – Minimal Exa result object substitute for unit tests that
                   need SDK-shaped objects without a real Exa call.
"""

import asyncio
from unittest.mock import AsyncMock, patch

from backend.app.schemas.screening import ScreeningRequest
from backend.app.services.exa_service import (
    build_adverse_hard_case_queries,
    build_adverse_media_queries,
    build_name_variants,
    build_pep_hard_case_queries,
    build_pep_queries,
    search_adverse_media,
    search_pep,
)
from backend.app.services.confidence_service import build_confidence_summary
from backend.app.services.identity_rerank_service import (
    rerank_adverse_identity_matches,
    rerank_pep_identity_matches,
)
from backend.app.services.llm_service import _compact_adverse_results, _compact_pep_results
from backend.app.services.normalization_service import (
    _extract_direct_local_government_position,
    _extract_education_from_text,
    _extract_positions_from_text,
    _extract_positions_from_reasons,
    normalize_adverse_profile,
    normalize_pep_profile,
    rank_adverse_results,
    rank_pep_results,
)
from backend.app.services.risk_engine import build_aggregate_risk
from backend.app.services.screening_service import (
    _recover_adverse_from_pep_evidence,
    _should_run_hard_case_fallback,
    _should_run_ambiguity_fallback,
    _variant_needs_separate_search,
    run_full_screening,
)


# ---------------------------------------------------------------------------
# Shared test infrastructure
# ---------------------------------------------------------------------------

class StubResult:
    """Minimal stand-in for an Exa SDK result object.

    Used wherever a test needs to pass ranked results to a normalisation or
    ranking helper without making a real Exa API call.  All attributes that the
    service layer accesses on Exa result objects are present here with safe
    defaults, so individual tests only need to specify the fields that matter
    for their scenario.

    Attributes:
        title:          Page title string.
        text:           Page body text string.
        highlights:     List of highlight snippet strings.
        url:            Source URL string used for deduplication and trust checks.
        published_date: ISO 8601 publication date string; affects freshness scoring.
        score:          Numeric relevance score (default 50, mid-range).
    """

    def __init__(
        self,
        title: str = "",
        text: str = "",
        highlights: list[str] | None = None,
        url: str = "",
        published_date: str = "",
    ):
        self.title = title
        self.text = text
        self.highlights = highlights or []
        self.url = url
        self.published_date = published_date
        self.score = 50


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

def test_screening_request_supports_new_contract():
    """ScreeningRequest schema parses all expected fields from a valid payload dict."""
    payload = ScreeningRequest.model_validate(
        {
            "query": "Credo Nanjuwa",
            "country": "ZM",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }
    )

    assert payload.query == "Credo Nanjuwa"
    assert payload.country == "ZM"
    assert payload.start_date.isoformat() == "2024-01-01"
    assert payload.end_date.isoformat() == "2024-12-31"


# ---------------------------------------------------------------------------
# PEP normalisation — level inference and field cleanup
# ---------------------------------------------------------------------------

def test_pep_normalization_infers_level_from_positions():
    """PEP level is inferred as High Risk (Level 2) when positions include minister/MP roles."""
    profile = {
        "name": "Credo Nanjuwa",
        "is_pep": True,
        "pep_level": "",
        "current_positions": ["Minister of Central Province of Zambia", "Member of Parliament"],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Credo Nanjuwa", [], "ZM")
    assert normalized["pep_level"] == "High Risk (Level 2)"
    assert normalized["country"] == "ZM"


def test_pep_normalization_classifies_local_government_chairman_as_direct_pep():
    """A confirmed LGA chairman position produces is_pep=True at Medium Risk (Level 3)."""
    profile = {
        "name": "Matthew Inalegwu",
        "is_pep": False,
        "pep_level": "",
        "current_positions": ["Chairman of Okpokwu Local Government Area"],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Matthew Inalegwu", [], "NG")
    assert normalized["is_pep"] is True
    assert normalized["pep_level"] == "Medium Risk (Level 3)"


def test_pep_normalization_overrides_noisy_organisation_and_level():
    """Noisy organisation strings (article fragments) are replaced with the correct fallback."""
    profile = {
        "name": "Credo Nanjuwa",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "organisation_or_party": "ministers are appointed by the president from amongst members of parliament in accordance with article",
        "current_positions": ["Provincial Minister for Southern Province", "Member of the National Assembly of Zambia"],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Credo Nanjuwa", [], "ZM")
    assert normalized["pep_level"] == "High Risk (Level 2)"
    assert normalized["organisation_or_party"] == "Government of ZM"


def test_pep_normalization_extracts_deterministic_fields_from_ranked_evidence():
    """Education, organisation, relatives, and associates are extracted from ranked evidence."""
    ranked_results = [
        StubResult(
            title="Credo Nanjuwa",
            text=(
                "Credo Nanjuwa is a member of the United Party for National Development. "
                "He holds an Advanced Diploma from Zambia Institute of Public Administration in 2001. "
                "Credo Nanjuwa's brother John Nanjuwa attended the swearing-in ceremony. "
                "Credo Nanjuwa's associate Peter Daka served as his advisor."
            ),
            highlights=[
                "Advanced Diploma from Zambia Institute of Public Administration in 2001.",
                "Member of the United Party for National Development.",
                "Credo Nanjuwa's associate Peter Daka served as his advisor.",
            ],
            url="https://www.parliament.gov.zm/node/5339",
            published_date="2024-02-01",
        )
    ]
    profile = {
        "name": "Credo Nanjuwa",
        "is_pep": True,
        "pep_level": "",
        "organisation_or_party": "",
        "current_positions": ["Member of Parliament"],
        "previous_positions": [],
        "titles": [],
        "education": [],
        "relatives": [],
        "associates": [],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Credo Nanjuwa", ranked_results, "ZM")
    assert normalized["organisation_or_party"] == "United Party For National Development"
    assert normalized["education"][0]["degree"] == "Advanced Diploma"
    assert normalized["education"][0]["institution"] == "Zambia Institute of Public Administration"
    assert "John Nanjuwa" in normalized["relatives"]
    assert "Peter Daka" in normalized["associates"]


def test_pep_normalization_extracts_local_government_chairman_from_list_evidence():
    """LGA chairman is extracted from a colon-separated roster page in ranked evidence."""
    ranked_results = [
        StubResult(
            title="Chairmen of Local Government Areas (LGAs) in Benue State",
            text=(
                "Benue State Governor, Hyacinth Alia, on Monday 7 October 2024, inaugurated 23 newly elected "
                "Local Government Council Chairmen of the State. "
                "18. Okpokwu: Adah Matthew Inalegwu"
            ),
            highlights=[
                "18. Okpokwu: Adah Matthew Inalegwu",
                "newly elected Local Government Council Chairmen of the State",
            ],
            url="https://soluap.com/chairmen-of-local-government-areas-lgas-in-benue-state/",
            published_date="2024-10-08",
        )
    ]
    profile = {
        "name": "Matthew Inalegwu",
        "is_pep": False,
        "pep_level": "",
        "organisation_or_party": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Matthew Inalegwu", ranked_results, "NG")
    assert "Chairman of Okpokwu Local Government Area" in normalized["current_positions"]
    assert normalized["is_pep"] is True
    assert normalized["pep_level"] == "Medium Risk (Level 3)"


def test_pep_taxonomy_covers_additional_requested_offices():
    """Special Adviser, State Assembly Member, SOE MD, and Court of Appeal Justice are all PEP roles."""
    profile = {
        "name": "Example Official",
        "is_pep": False,
        "pep_level": "",
        "current_positions": [
            "Special Adviser to the Governor",
            "Member of State House of Assembly",
            "Managing Director of a Government-Owned Corporation",
            "Justice of the Court of Appeal",
        ],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Example Official", [], "NG")
    assert normalized["is_pep"] is True
    assert normalized["pep_level"] in {"High Risk (Level 1)", "High Risk (Level 2)"}


def test_stringified_position_objects_are_normalized():
    """Positions serialised as Python dict strings (e.g. from older LLM outputs) are parsed correctly."""
    profile = {
        "name": "Hammed Olalekan Aroyewun",
        "is_pep": True,
        "pep_level": "",
        "current_positions": [
            "{'title': 'Executive Chairman', 'organisation': 'Igbogbo-Bayeku Local Council Development Area', 'start_date': '2025-07-28'}"
        ],
        "previous_positions": [],
        "titles": [],
        # Blank-URL image dicts should be stripped by _clean_dict_list
        "image": [{"url": "", "confidence": "Low", "description": "", "source": {"link": "", "name": ""}}],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Hammed Olalekan Aroyewun", [], "NG")
    assert normalized["current_positions"] == ["Executive Chairman of Igbogbo-Bayeku Local Council Development Area"]
    assert normalized["organisation_or_party"] == "Igbogbo-Bayeku Local Council Development Area"
    assert normalized["image"] == []


def test_local_council_profile_overrides_generic_minister_and_cleans_noise():
    """A confirmed LCDA chairman role removes spurious 'Minister' position and deduplicates education."""
    ranked_results = [
        StubResult(
            title="Executive Chairman - Official Website of Igbogbo-Bayeku Local Council Development Area",
            text=(
                "Hammed Olalekan Aroyewun serves as Executive Chairman of Igbogbo-Bayeku Local Council Development Area. "
                "Citizens Compass reported support for ambulance donation to the community."
            ),
            highlights=[
                "Executive Chairman of Igbogbo-Bayeku Local Council Development Area",
                "Support for ambulance donation to the community",
            ],
            url="https://igbogbobayekulcda.lg.gov.ng/executives/executive-chairman/",
            published_date="2025-08-01",
        )
    ]
    profile = {
        "name": "Hammed Olalekan Aroyewun",
        "is_pep": True,
        "pep_level": "High Risk (Level 2)",
        "organisation_or_party": "Federal Ministry",
        "current_positions": [
            "Executive Chairman of Igbogbo-Bayeku Local Council Development Area",
            "Minister",  # Should be dropped — LGA position present
        ],
        "previous_positions": [],
        "titles": [],
        "education": [
            {"degree": "BA", "certification": "", "institution": "Not specified", "graduation_date": "", "source": "a"},
            {"degree": "Bachelor", "certification": "", "institution": "Not specified", "graduation_date": "", "source": "b"},
        ],
        "relatives": ["CITIZENS COMPASS", "For Ambulance Donation To"],  # Should be filtered as non-persons
        "associates": [],
        "reason": ["Insufficient information to determine PEP status"],
    }

    normalized = normalize_pep_profile(profile, "Hammed Olalekan Aroyewun", ranked_results, "NG")
    assert normalized["pep_level"] == "Medium Risk (Level 3)"
    assert normalized["current_positions"] == ["Executive Chairman of Igbogbo-Bayeku Local Council Development Area"]
    assert normalized["organisation_or_party"] == "Igbogbo-Bayeku Local Council Development Area"
    assert normalized["relatives"] == []
    assert normalized["reason"] == ["Holds the position of Executive Chairman of Igbogbo-Bayeku Local Council Development Area"]
    assert len(normalized["education"]) == 1
    assert normalized["education"][0]["degree"] == "Bachelor"


def test_incoming_generic_local_council_position_is_removed_during_normalization():
    """Placeholder LGA phrases like 'Executive Chairman of Our Local Council Development Area' are dropped."""
    normalized = normalize_pep_profile({
        "name": "Mayor Dele Oshinowo",
        "is_pep": True,
        "pep_level": "Medium Risk (Level 3)",
        "organisation_or_party": "Agboyi Ketu Local Council Development Area",
        "current_positions": [
            "Executive Chairman of Agboyi Ketu Local Council Development Area",
            "Executive Chairman of Our Local Council Development Area",  # Placeholder — should be dropped
        ],
        "previous_positions": [],
        "titles": [],
        "reason": ["No PEP nexus identified from available evidence."],
        "country": "NG",
    }, "Mayor Dele Oshinowo", [], "NG")
    assert normalized["current_positions"] == ["Executive Chairman of Agboyi Ketu Local Council Development Area"]
    assert normalized["reason"] == ["Holds the position of Executive Chairman of Agboyi Ketu Local Council Development Area"]


def test_generic_our_local_council_phrase_does_not_create_fake_extra_position():
    """Evidence containing 'our local council development area' does not create a second phantom position."""
    ranked_results = [
        StubResult(
            title="Council update",
            text="Mayor Dele Oshinowo remains the Executive Chairman of Agboyi Ketu LCDA and promised to keep improving our local council development area.",
            url="https://example.com/dele-oshinowo-update",
            published_date="2025-08-03",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Mayor Dele Oshinowo",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["No PEP nexus identified from available evidence."],
        "country": "NG",
    }, "Mayor Dele Oshinowo", ranked_results, "NG")
    assert normalized["current_positions"] == ["Executive Chairman of Agboyi Ketu Local Council Development Area"]
    assert normalized["reason"] == ["Holds the position of Executive Chairman of Agboyi Ketu Local Council Development Area"]


# ---------------------------------------------------------------------------
# PEP normalisation — classification path correctness
# ---------------------------------------------------------------------------

def test_associated_person_is_marked_as_pep_association_not_direct_pep():
    """A person whose only evidence link is being a relative of a PEP gets is_pep=False, pep_association=True."""
    ranked_results = [
        StubResult(
            title="Profile",
            text=(
                "Example Child, the son of Seyi Makinde, attended a public event. "
                "Seyi Makinde is the Governor of Oyo State."
            ),
            url="https://oyostate.gov.ng/profile",
            published_date="2024-06-01",
        )
    ]
    profile = {
        "name": "Example Child",
        "is_pep": False,
        "pep_level": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "relatives": ["Seyi Makinde"],
        "associates": [],
    }

    normalized = normalize_pep_profile(profile, "Example Child", ranked_results, "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert "Seyi Makinde" in normalized["basis_for_pep_association"]


def test_sibling_of_pep_can_be_inferred_from_evidence_and_marked_deceased():
    """Explicit sibling evidence should produce PEP association and deceased status."""
    ranked_results = [
        StubResult(
            title="Christopher Inalegwu remembered",
            text=(
                "Christopher Inalegwu, brother of Senator Matthew Inalegwu, passed away on 12 March 2024. "
                "Family members paid tribute to Christopher Inalegwu at the funeral."
            ),
            url="https://example.ng/christopher-inalegwu-obituary",
            published_date="2024-03-15",
        ),
        StubResult(
            title="Senator Matthew Inalegwu",
            text="Senator Matthew Inalegwu addressed supporters in Benue State.",
            url="https://example.ng/matthew-inalegwu",
            published_date="2024-03-10",
        ),
    ]
    profile = {
        "name": "Christopher Inalegwu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "relatives": [],
        "associates": [],
        "alive_or_deceased": {"status": "Alive", "date_of_death": ""},
        "reason": ["No clear evidence of a PEP match found in the search results"],
    }

    normalized = normalize_pep_profile(profile, "Christopher Inalegwu", ranked_results, "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert normalized["basis_for_pep_association"].startswith("brother of Matthew Inalegwu")
    assert normalized["alive_or_deceased"]["status"] == "Deceased"
    assert normalized["alive_or_deceased"]["date_of_death"] == "2024-03-12"


def test_relationship_patterns_support_title_before_relative_name():
    """Family association extraction should handle office descriptors before the relative's name."""
    ranked_results = [
        StubResult(
            title="Christopher Inalegwu: Commissioner's Brother Shot Dead",
            text=(
                "Christopher Inalegwu, elder brother of the state's commissioner of information, Michael Inalegwu, "
                "passed away after an attack."
            ),
            url="https://example.ng/christopher-inalegwu",
            published_date="2024-02-01",
        ),
    ]
    profile = {
        "name": "Christopher Inalegwu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "relatives": [],
        "associates": [],
        "reason": ["No clear evidence of a PEP match found in the search results"],
    }

    normalized = normalize_pep_profile(profile, "Christopher Inalegwu", ranked_results, "NG")
    assert normalized["pep_association"] is True
    assert "Michael Inalegwu" in normalized["basis_for_pep_association"]
    assert normalized["organisation_or_party"] == ""


def test_association_validation_rejects_generic_entities_and_non_pep_relatives():
    """Blocklisted non-name tokens ('Tasks Govt', 'House Representatives') are rejected as relatives/associates."""
    ranked_results = [
        StubResult(
            title="Matthew Inalegwu",
            text=(
                "Matthew Inalegwu attended the ceremony with his brother Tasks Govt. "
                "He later met House Representatives Speaker Kogi State House."
            ),
            url="https://example.com/report",
            published_date="2024-03-10",
        )
    ]
    profile = {
        "name": "Matthew Inalegwu",
        "is_pep": False,
        "pep_level": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "relatives": ["Tasks Govt"],
        "associates": ["House Representatives"],
    }

    normalized = normalize_pep_profile(profile, "Matthew Inalegwu", ranked_results, "NG")
    assert normalized["relatives"] == []
    assert normalized["associates"] == []
    assert normalized["pep_association"] is False
    assert normalized["basis_for_pep_association"] == ""


def test_classifier_relative_guess_does_not_survive_without_evidence():
    """A classifier-supplied association basis is cleared when ranked evidence does not support it."""
    ranked_results = [
        StubResult(
            title="Tobi Makinde profile",
            text="Tobi Makinde is a Nollywood actor and filmmaker known for Jenifa's Diary.",
            highlights=["Tobi Makinde is a Nollywood actor and filmmaker."],
            url="https://example.com/tobi-profile",
            published_date="2026-04-15",
        )
    ]
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Tobi Makinde",
        "is_pep": False,
        "pep_level": "Medium Risk (Level 3)",
        "organisation_or_party": "Some movement",
        "current_positions": [],
        "previous_positions": [],
        "relatives": ["Funke Akindele"],
        "reason": ["Tobi Makinde is a known associate of Funke Akindele."],
        "pep_association": True,
        "basis_for_pep_association": "Close associate of Funke Akindele",
        "country": "NG",
    }, "Tobi Makinde", ranked_results, "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is False
    assert normalized["relatives"] == []
    assert normalized["basis_for_pep_association"] == ""


def test_folashade_direct_offices_override_associate_only_payload():
    """When ranked evidence confirms direct offices, a classifier-only association payload is upgraded to direct PEP."""
    ranked_results = [
        StubResult(
            title="Folashade Olabanji-Oba appointed to Lagos State Local Government Service Commission",
            text=(
                "Princess (Hon.) Folashade Olabanji-Oba has been appointed as a Member of the Lagos State Local Government Service Commission. "
                "She is also the outgoing Vice Chairman of Ikorodu Local Government in Lagos State."
            ),
            highlights=[
                "appointed as a Member of the Lagos State Local Government Service Commission",
                "outgoing Vice Chairman of Ikorodu Local Government in Lagos State",
            ],
            url="https://example.com/folashade-service-commission",
            published_date="2026-04-16",
        )
    ]
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Folashade Olabanji-oba",
        "is_pep": False,
        "pep_level": "Medium Risk (Level 3)",
        "organisation_or_party": "Ikorodu Local Government",
        "current_positions": [],
        "previous_positions": [],
        "reason": ["Folashade Olabanji-oba is a known associate of Bola Tinubu."],
        "pep_association": True,
        "basis_for_pep_association": "Close associate of Bola Tinubu",
        "country": "NG",
    }, "Folashade Olabanji-oba", ranked_results, "NG")
    assert normalized["is_pep"] is True
    assert normalized["pep_association"] is False
    assert "Executive Vice Chairman of Ikorodu Local Government" in normalized["current_positions"]
    assert "Member of Lagos State Local Government Service Commission" in normalized["current_positions"]


def test_non_pep_cleanup_resets_pep_level_to_not_applicable():
    """When no PEP nexus is found, pep_level is reset to 'Not Applicable' even if the classifier set a level."""
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Abdulkareem Gbenga Shittu",
        "is_pep": False,
        "pep_level": "Medium Risk (Level 3)",
        "organisation_or_party": "All Progressives Congress",
        "current_positions": [],
        "previous_positions": [],
        "titles": ["Honourable"],
        "reason": ["No clear evidence of a PEP match found in the search results"],
        "country": "NG",
    }, "Abdulkareem Gbenga Shittu", [], "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is False
    assert normalized["pep_level"] == "Not Applicable"


def test_classified_non_pep_payload_clears_spurious_biography_fields():
    """When the final decision is NOT A PEP, DOB, age, and education fields are cleared."""
    ranked_results = [
        StubResult(
            title="Gada Usman Nuhu profile",
            text="Gada Usman Nuhu was born on 23 April 1919 and had a long public career.",
            url="https://blerf.org/index.php/biography/gada-usman-nuhu/",
            published_date="2024-01-01",
        )
    ]
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Usman Nuhu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "Local Government",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "date_of_birth": "1919-04-23",
        "age": {"value": "107", "confidence": "Medium"},
        "education": [{"degree": "Diploma", "certification": "", "institution": "Not specified", "graduation_date": "1973", "source": "https://blerf.org/index.php/biography/gada-usman-nuhu/"}],
        "reason": ["No PEP nexus identified from available evidence."],
        "country": "NG",
    }, "Usman Nuhu", ranked_results, "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is False
    assert normalized["date_of_birth"] == ""
    assert normalized["age"]["value"] == ""
    assert normalized["education"] == []


def test_direct_pep_claim_without_recoverable_office_is_downgraded():
    """A classifier is_pep=True that cannot be supported by any recoverable office is downgraded to NOT A PEP."""
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Prince Oba Dare Osikoya",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "organisation_or_party": "Federal Government of Nigeria",
        "current_positions": [],
        "previous_positions": [],
        "titles": ["Prince"],
        "reason": [
            "Prince Oba Dare Osikoya personally holds or held public office: Senator of the Federal Republic(Lagos West), Senator of the Federal Republic(Akwaibom North-West), Senator of the Federal Republic of Nigeria, Ekiti Central."
        ],
        "country": "NG",
    }, "Prince Oba Dare Osikoya", [], "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_level"] == "Not Applicable"
    assert normalized["current_positions"] == []


def test_direct_local_government_role_overrides_weak_association_flag():
    """A confirmed LCDA chairman role in current_positions overrides a stale pep_association=True from the classifier."""
    ranked_results = [
        StubResult(
            title="Agboyi-Ketu LCDA Boss Mayor Dele Oshinowo Wins Best Council Chairman Award",
            text="Agboyi-Ketu LCDA boss, Mayor Dele Oshinowo, won best council chairman award.",
            url="https://www.thegazellenews.com/agboyi-ketu-lcda-boss-mayor-dele-oshinowo-wins-best-council-chairman-award/",
            published_date="2025-08-03",
        )
    ]
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Mayor Dele Oshinowo",
        "is_pep": False,
        "pep_level": "Medium Risk (Level 3)",
        "organisation_or_party": "Agboyi Ketu Local Council Development Area",
        "current_positions": ["Executive Chairman of Agboyi Ketu Local Council Development Area"],
        "previous_positions": [],
        "titles": ["Mayor", "Executive Chairman"],
        "reason": ["Mayor Dele Oshinowo is a known associate of Sanwo-Olu, unknown."],
        "pep_association": True,
        "basis_for_pep_association": "Close associate of Sanwo-Olu, unknown",
        "country": "NG",
    }, "Mayor Dele Oshinowo", ranked_results, "NG")
    assert normalized["is_pep"] is True
    assert normalized["pep_association"] is False
    assert normalized["basis_for_pep_association"] == ""
    assert normalized["reason"] == ["Holds the position of Executive Chairman of Agboyi Ketu Local Council Development Area"]


def test_police_alias_rescue_promotes_direct_pep_for_reversed_two_token_name():
    """A classifier NOT A PEP result is rescued to direct PEP when reversed-name police evidence is found."""
    ranked_results = [
        StubResult(
            title="FCT Police appoint CSP Nuhu Usman as VCRU Commander",
            text="FCT Police Command has appointed CSP Nuhu Usman as Commander of the newly established Violent Crime Response Unit (VCRU).",
            highlights=["CSP Nuhu Usman as Commander of the newly established Violent Crime Response Unit (VCRU)."],
            url="https://example.com/vcru",
            published_date="2026-04-25",
        ),
    ]
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Usman Nuhu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["No clear evidence of a PEP match found in the search results"],
        "country": "NG",
    }, "Usman Nuhu", ranked_results, "NG")
    assert normalized["is_pep"] is True
    assert normalized["pep_association"] is False
    assert normalized["current_positions"] == ["Police Commander of The Violent Crime Response Unit"]
    assert normalized["organisation_or_party"] == "Nigeria Police Force"


def test_lcda_executive_chairman_profile_is_classified_as_direct_pep():
    """An LCDA executive chairman found in biography-style evidence pages is classified as direct PEP."""
    ranked_results = [
        StubResult(
            title="The Executive Chairman of Agboyi Ketu lcda, Mayor Dele Oshinowo 2017 to date achievements",
            text="The Executive Chairman of Agboyi Ketu LCDA, Mayor Dele Oshinowo, has led several projects.",
            url="https://kosofepost.com/2021/06/05/the-executive-chairman-of-agboyi-ketu-lcda-mayor-dele-oshinowo-2017-to-date-achievements/",
            published_date="2021-06-05",
        ),
        StubResult(
            title="Agboyi-Ketu LCDA Boss Mayor Dele Oshinowo Wins Best Council Chairman Award",
            text="Agboyi-Ketu LCDA boss, Mayor Dele Oshinowo, won best council chairman award.",
            url="https://www.thegazellenews.com/agboyi-ketu-lcda-boss-mayor-dele-oshinowo-wins-best-council-chairman-award/",
            published_date="2025-08-03",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Mayor Dele Oshinowo",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "All Progressive Congress",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["No PEP nexus identified from available evidence."],
        "country": "NG",
        "relatives": [],
        "associates": [],
    }, "Mayor Dele Oshinowo", ranked_results, "NG")
    assert normalized["is_pep"] is True
    assert normalized["pep_level"] == "Medium Risk (Level 3)"
    assert "Executive Chairman of Agboyi Ketu Local Council Development Area" in normalized["current_positions"]
    assert normalized["reason"] == ["Holds the position of Executive Chairman of Agboyi Ketu Local Council Development Area"]


# ---------------------------------------------------------------------------
# PEP normalisation — position extraction from evidence and reasons
# ---------------------------------------------------------------------------

def test_reason_position_fallback_keeps_explicit_current_role_when_ranked_evidence_is_thin():
    """Director-General role is recovered from reason text when ranked evidence is empty."""
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "name": "Toyin Gafar Bolowotan",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "organisation_or_party": "Lagos State Sports Commission",
            "current_positions": [],
            "previous_positions": [],
            "titles": ["Director-General"],
            "reason": [
                "Toyin Gafar Bolowotan personally holds or held public office: Director-General of the Lagos State Sports Commission."
            ],
            "country": "NG",
        },
        "Toyin Gafar Bolowotan",
        [],
        "NG",
    )
    assert normalized["current_positions"] == ["Director-General of The Lagos State Sports Commission"]


def test_reason_position_fallback_keeps_house_of_representatives_role_when_explicit():
    """Member of the House of Representatives role is recovered from reason text."""
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "name": "Abdulkareem Gbenga Shittu",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "organisation_or_party": "Federal Government of Nigeria",
            "current_positions": [],
            "previous_positions": [],
            "titles": ["Honourable"],
            "reason": [
                "Abdulkareem Gbenga Shittu personally holds or held public office: Member of the House of Representatives."
            ],
            "country": "NG",
        },
        "Abdulkareem Gbenga Shittu",
        [],
        "NG",
    )
    assert normalized["is_pep"] is True
    assert normalized["current_positions"] == ["Member of the House of Representatives"]


def test_reason_positions_and_placeholder_cleanup_fill_bola_tinubu_contract():
    """Angle-bracket placeholder values in gender and alive_or_deceased are stripped; reasons produce positions."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu - State House",
            text="Bola Ahmed Tinubu is the President of the Federal Republic of Nigeria and former governor of Lagos State.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2025-11-18",
        )
    ]
    profile = {
        "name": "bola ahmed tinubu",
        "gender": {"value": "<Unknown>", "confidence": "<Low>"},  # Placeholder values to be cleaned
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": [],
        "previous_positions": [],
        "titles": ["{'title': 'GCFR'}"],  # Stringified dict title
        "reason": ["Current President of Nigeria", "Former Senator and Governor"],
        "alive_or_deceased": {"status": "<Alive>", "date_of_death": ""},
    }

    normalized = normalize_pep_profile(profile, "bola ahmed tinubu", ranked_results, "NG")
    assert "President of the Federal Republic of Nigeria" in normalized["current_positions"]
    assert "Senator" in normalized["previous_positions"]
    assert "Governor" in normalized["previous_positions"]
    assert normalized["gender"]["value"] == "Unknown"
    assert normalized["alive_or_deceased"]["status"] == "Alive"
    assert normalized["titles"] == ["GCFR"]


def test_reason_positions_handle_former_senator_and_ex_governor_wording():
    """'Former senator and ex-governor' phrase in reason text produces both previous position entries."""
    normalized = normalize_pep_profile({
        "name": "bola tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": [],
        "titles": [],
        "reason": ["Current President of the Federal Republic of Nigeria", "Former senator and ex-governor"],
    }, "bola tinubu", [], "NG")
    assert "Senator" in normalized["previous_positions"]
    assert "Governor" in normalized["previous_positions"]


def test_reason_backfill_keeps_president_position_when_official_page_is_sparse():
    """'Holds the office of President' reason phrase populates current_positions from a sparse evidence page."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu",
            text="Official profile page.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2025-10-23",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Bola Ahmed Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["Holds the office of President, Federal Republic of Nigeria"],
    }, "Bola Ahmed Tinubu", ranked_results, "NG")
    assert normalized["current_positions"] == ["President of the Federal Republic of Nigeria"]


def test_reason_text_can_trigger_pep_association_for_family_member():
    """Reason text containing 'Son of President' triggers pep_association with correct country inference."""
    ranked_results = [
        StubResult(
            title="Seyi Tinubu profile",
            text=(
                "Seyi Tinubu, son of President Bola Ahmed Tinubu, led a movement event in Nigeria."
            ),
            url="https://example.ng/seyi-tinubu",
            published_date="2026-02-03",
        )
    ]
    profile = {
        "name": "seyi tinubu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "South East Cityboy Movement",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["Son of President Bola Ahmed Tinubu"],
        "links": ["https://example.ng/seyi-tinubu"],
        "country": "",
        "relatives": [],
        "associates": [],
    }

    normalized = normalize_pep_profile(profile, "seyi tinubu", ranked_results, "")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert "Bola Ahmed Tinubu" in normalized["basis_for_pep_association"]
    assert normalized["country"] == "NG"


def test_association_governor_sentence_does_not_turn_subject_into_governor():
    """An 'associate of Governor X' sentence does not assign the governor's office to the subject."""
    ranked_results = [
        StubResult(
            title="Toyin Gafar Bolowotan profile",
            text=(
                "Toyin Gafar Bolowotan personally holds or held public office: Director-General of the Lagos State Sports Commission. "
                "Toyin Gafar Bolowotan is a known associate of Babajide Sanwo-Olu, Governor of Lagos State."
            ),
            url="https://example.com/toyin-bolowotan",
            published_date="2022-05-01",
        )
    ]
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Toyin Gafar Bolowotan",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "organisation_or_party": "Lagos State Government",
        "current_positions": ["Governor of Lagos State"],  # Spurious — should be removed
        "previous_positions": [],
        "titles": ["Director-General"],
        "reason": [
            "toyin gafar bolowotan personally holds or held public office: Director-General of the Lagos State Sports Commission.",
            "toyin gafar bolowotan is a known associate of Babajide Sanwo-Olu, Governor of Lagos State.",
        ],
        "relatives": ["Babajide Sanwo-Olu"],
        "associates": [],
        "country": "NG",
    }, "Toyin Gafar Bolowotan", ranked_results, "NG")
    assert normalized["is_pep"] is True
    assert normalized["pep_association"] is False
    assert normalized["current_positions"] == ["Director-General of The Lagos State Sports Commission"]
    assert "Governor of Lagos State" not in normalized["current_positions"]


def test_extract_positions_supports_local_government_vice_chair_and_service_commission_member():
    """Vice Chairman and Local Government Service Commission Member are extracted from a combined sentence."""
    text = (
        "Princess Folashade Olabanji-Oba is the outgoing Vice Chairman of Ikorodu Local Government in Lagos State. "
        "She was recently appointed as a Member of the Lagos State Local Government Service Commission."
    )
    positions = _extract_positions_from_text(
        "Folashade Olabanji-oba",
        text,
        "Folashade Olabanji-Oba public service profile",
    )
    assert "Executive Vice Chairman of Ikorodu Local Government" in positions
    assert "Member of Lagos State Local Government Service Commission" in positions


def test_vice_chairman_sentence_does_not_also_create_full_chairman_role():
    """A Vice Chairman sentence does not also produce a 'Chairman of ...' position."""
    text = "Dr. Princess Folashade Olabanji-Oba is the Executive Vice Chairman of the Ikorodu local government area."
    positions = _extract_positions_from_text(
        "Folashade Olabanji-oba",
        text,
        "Folashade Olabanji-Oba public service profile",
    )
    assert "Executive Vice Chairman of The Ikorodu Local Government" in positions
    assert "Chairman of The Ikorodu Local Government Area" not in positions


def test_classified_timeline_cleanup_moves_historical_roles_out_of_current_positions():
    """Senator and Governor listed as current positions are moved to previous when evidence shows they are historical."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu - State House",
            text="Bola Ahmed Tinubu is President of the Federal Republic of Nigeria.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2026-04-14",
        ),
        StubResult(
            title="Bola Tinubu: From senator to president",
            text="Bola Ahmed Tinubu, former senator and ex-governor of Lagos State, now serves as President of the Federal Republic of Nigeria.",
            url="https://example.com/bola-history",
            published_date="2023-03-01",
        ),
    ]
    normalized = normalize_pep_profile({
        "_classified": True,
        "name": "Bola Ahmed Adekunle Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "organisation_or_party": "The State House, Abuja",
        "current_positions": ["President of Nigeria", "Senator", "Governor"],  # Senator/Governor should move to previous
        "previous_positions": [],
        "titles": [],
        "reason": ["Bola Ahmed Adekunle Tinubu personally holds or held public office: President of Nigeria, Senator, Governor."],
        "country": "NI",  # Wrong country — should be corrected to NG from evidence
        "date_of_birth": "1952",
        "age": {"value": "", "confidence": "Low"},
    }, "Bola Ahmed Adekunle Tinubu", ranked_results, "")
    assert normalized["current_positions"] == ["President of the Federal Republic of Nigeria"]
    assert "Senator" in normalized["previous_positions"]
    assert "Governor" in normalized["previous_positions"]
    assert normalized["organisation_or_party"] == "Federal Republic of Nigeria"
    assert normalized["country"] == "NG"
    assert normalized["age"]["value"] == "74"


def test_previous_positions_can_be_extracted_from_evidence_when_reasons_are_sparse():
    """Senator and Governor are extracted from evidence text even when reason strings only mention president."""
    ranked_results = [
        StubResult(
            title="Bola Tinubu: From senator to president",
            text="Bola Ahmed Tinubu, former senator and ex-governor of Lagos State, now serves as President of the Federal Republic of Nigeria.",
            url="https://example.com/bola-history",
            published_date="2026-04-14",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Bola Ahmed Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": [],
        "titles": [],
        "reason": ["Current President of the Federal Republic of Nigeria", "Served as President since 2023"],
    }, "Bola Ahmed Tinubu", ranked_results, "NG")
    assert "Senator" in normalized["previous_positions"]
    assert "Governor" in normalized["previous_positions"]


def test_previous_positions_can_be_inferred_from_historical_service_phrases():
    """'Before his current position … served as Governor' and 'served as Senator' produce previous positions."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu (GCFR) - The State House, Abuja",
            text=(
                "Bola Ahmed Tinubu is President of the Federal Republic of Nigeria. "
                "Before his current position as president, he served as the Governor of Lagos State for eight years."
            ),
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2026-04-14",
        ),
        StubResult(
            title="Bola Ahmed Adekunle Tinubu",
            text="Bola Ahmed Tinubu served as Senator for Lagos West during the brief Third Republic.",
            url="https://example.com/bola-senator",
            published_date="2023-03-01",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Bola Ahmed Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": [],
        "titles": [],
        "reason": ["Current President of the Federal Republic of Nigeria"],
    }, "Bola Ahmed Tinubu", ranked_results, "NG")
    assert "Governor" in normalized["previous_positions"]
    assert "Senator" in normalized["previous_positions"]


def test_three_part_name_can_use_common_name_variant_for_previous_position_evidence():
    """A common-name evidence page ('Bola Tinubu') contributes previous positions for a three-part query."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu - State House",
            text="Bola Ahmed Tinubu is the President of the Federal Republic of Nigeria.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2026-04-14",
        ),
        StubResult(
            title="Bola Tinubu: Who is Nigeria's new president-elect?",
            text="Bola Tinubu is a former governor of Lagos State and former senator who later became president-elect.",
            url="https://example.com/reuters-like-profile",
            published_date="2023-03-01",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Bola Ahmed Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": [],
        "titles": [],
        "reason": ["Current President of the Federal Republic of Nigeria"],
    }, "Bola Ahmed Tinubu", ranked_results, "NG")
    assert "President of the Federal Republic of Nigeria" in normalized["current_positions"]
    assert "Senator" in normalized["previous_positions"]
    assert "Governor" in normalized["previous_positions"]


# ---------------------------------------------------------------------------
# PEP normalisation — false-positive guards
# ---------------------------------------------------------------------------

def test_family_bridge_sentence_does_not_assign_relative_office_to_subject():
    """'X is the father of Governor Y' does not add Governor of Oyo State to X's positions."""
    text = "Tobi Makinde is the father of Seyi Makinde, Governor of Oyo State."
    positions = _extract_positions_from_text("Tobi Makinde", text, "")
    assert "Governor of Oyo State" not in positions


def test_reason_bridge_sentence_does_not_assign_relative_office_to_subject():
    """Same sentence in reason text does not produce a current governor position."""
    extracted = _extract_positions_from_reasons(
        ["Tobi Makinde is the father of Seyi Makinde, Governor of Oyo State."]
    )
    assert extracted["current"] == []


def test_son_of_president_sentence_does_not_create_direct_president_position():
    """'Son of President X' sentence produces PEP association, not a direct president position."""
    ranked_results = [
        StubResult(
            title="Seyi Tinubu profile",
            text="Seyi Tinubu, son of President Bola Ahmed Tinubu, led a movement event in Nigeria.",
            url="https://example.ng/seyi-tinubu",
            published_date="2026-02-03",
        )
    ]
    profile = {
        "name": "Seyi Tinubu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": [],
        "relatives": [],
        "associates": [],
    }

    normalized = normalize_pep_profile(profile, "Seyi Tinubu", ranked_results, "NG")
    assert normalized["current_positions"] == []
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert "Bola Ahmed Tinubu" in normalized["basis_for_pep_association"]


def test_heading_role_extraction_does_not_borrow_neighboring_office_from_team_page():
    """Vice President heading directly below the Tinubu heading on a team page is not attributed to Tinubu."""
    text = """### Bola Ahmed Tinubu (GCFR)
## President, Federal Republic of Nigeria

### Kashim Shettima (GCON)
#### Vice President, Federal Republic of Nigeria
"""
    positions = _extract_positions_from_text("Bola Ahmed Tinubu", text, "The Leadership - The State House, Abuja")
    assert "President of the Federal Republic of Nigeria" in positions
    assert "Vice President" not in positions


def test_speculative_minister_reference_does_not_create_direct_pep_role():
    """'Should be appointed minister' language is rejected; the family association is correctly identified instead."""
    ranked_results = [
        StubResult(
            title="Appoint Seyi Minister - Daily Trust",
            text="Commentators say Seyi Tinubu should be appointed minister. Seyi Tinubu is the son of President Bola Ahmed Tinubu.",
            highlights=["Appoint Seyi minister", "son of President Bola Ahmed Tinubu"],
            url="https://dailytrust.com/appoint-seyi-minister/",
            published_date="2025-04-07",
        )
    ]
    profile = {
        "name": "seyi tinubu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "All Progressives Congress (APC)",
        "current_positions": ["Minister"],  # Should be dropped as speculative
        "previous_positions": [],
        "titles": [],
        "reason": [
            "Seyi Tinubu is the son of President Bola Ahmed Tinubu.",
            "Seyi Tinubu has been mentioned as a potential cabinet member.",
        ],
        "links": ["https://dailytrust.com/appoint-seyi-minister/"],
        "country": "",
        "relatives": [],
        "associates": [],
    }

    normalized = normalize_pep_profile(profile, "seyi tinubu", ranked_results, "NG")
    assert normalized["current_positions"] == []
    assert normalized["is_pep"] is False
    assert normalized["pep_level"] == "Medium Risk (Level 3)"
    assert normalized["pep_association"] is True
    assert "Bola Ahmed Tinubu" in normalized["basis_for_pep_association"]
    assert all("potential cabinet member" not in reason.lower() for reason in normalized["reason"])


def test_surname_collision_does_not_create_direct_pep_match():
    """Evidence about 'Sen. Adeniyi Adegbonmire' does not create a PEP match for 'tomisin adeniyi'."""
    ranked_results = [
        StubResult(
            title="Meet 12 members of the 10th National Assembly from Ondo State",
            text=(
                "Sen. Adeniyi Adegbonmire is a senator in the National Assembly of Nigeria. "
                "Ondo State has three senators representing the three senatorial districts and all are from APC."
            ),
            highlights=[
                "Sen. ADENIYI ADEGBONMIRE is a senator in the National Assembly of Nigeria.",
                "Ondo State has three senators representing the three senatorial districts and all are from APC.",
            ],
            url="https://parliamentreports.com/meet-12-members-of-the-10th-national-assembly-from-ondo-state/",
            published_date="2024-09-19",
        )
    ]
    profile = {
        "name": "tomisin adeniyi",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "organisation_or_party": "All Progressives Congress (APC)",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": [
            "Sen. ADENIYI ADEGBONMIRE is a senator in the National Assembly of Nigeria.",
            "Ondo State has three senators representing the three senatorial districts and all are from the All Progressives Congress (APC).",
        ],
        "country": "NG",
        "state": "Ondo State",
        "relatives": [],
        "associates": [],
    }

    normalized = normalize_pep_profile(profile, "tomisin adeniyi", ranked_results, "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is False
    assert normalized["pep_level"] == "Not Applicable"
    assert normalized["current_positions"] == []


def test_family_association_does_not_turn_subject_into_governor():
    """'Rumoured ambition to become Governor' language does not create a current Governor position."""
    ranked_results = [
        StubResult(
            title="Seyi Tinubu birthday event",
            text="Seyi Tinubu, son of President Bola Tinubu, was celebrated at an empowerment programme in Lagos.",
            url="https://example.com/seyi-birthday",
            published_date="2026-03-10",
        ),
        StubResult(
            title="Seyi Tinubu's Lagos Governorship Project: Prospects And Drawbacks",
            text="The rumoured ambition of Mr. Seyi Tinubu to vie for Lagos governorship in 2027 has not been confirmed.",
            url="https://example.com/seyi-governorship-project",
            published_date="2025-05-03",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Seyi Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "organisation_or_party": "Lagos State Government",
        "current_positions": ["Governor of Lagos State"],  # Spurious — rumoured only
        "previous_positions": [],
        "titles": [],
        "reason": ["Son of President Bola Tinubu"],
        "relatives": ["Bola Tinubu"],
        "associates": [],
    }, "Seyi Tinubu", ranked_results, "NG")
    assert normalized["is_pep"] is False
    assert normalized["current_positions"] == []
    assert normalized["pep_association"] is True
    assert "Bola Tinubu" in normalized["basis_for_pep_association"]


def test_chairmanship_aspirant_sentence_does_not_create_current_chairman_role():
    """'Chairmanship aspirant' language is rejected and does not produce a current chairman position."""
    text = "Princess Folashade Olabanji-Oba obtained chairmanship form and remains a chairmanship aspirant for Ikorodu Local Government."
    positions = _extract_positions_from_text("Folashade Olabanji-oba", text, "Ikorodu 2025")
    assert all("Chairman of Ikorodu Local Government Area" != position for position in positions)


def test_local_government_campaign_sentence_does_not_become_current_office():
    """A campaign-nominee sentence does not trigger _extract_direct_local_government_position."""
    sentence = "Lagos council polls: Agboyi-Ketu APC presents Mayor Dele Oshinowo as sole candidate for Agboyi-Ketu LCDA."
    assert _extract_direct_local_government_position(sentence) == ""


def test_dash_titles_do_not_create_fake_local_government_positions():
    """Page title format 'Governor Seyi Makinde - Radio Nigeria Ibadan' does not create a fake LGA chairman position."""
    ranked_results = [
        StubResult(
            title="Governor Seyi Makinde - Radio Nigeria Ibadan Zonal Station",
            text="Latest updates on Governor Seyi Makinde.",
            url="https://radionigeriaibadan.gov.ng/tag/governor-seyi-makinde/",
            published_date="2021-05-24",
        ),
        StubResult(
            title="Oyo State Government | MEET GOV. SEYI MAKINDE",
            text="Seyi Makinde currently serves as Governor of Oyo State.",
            url="https://oyostate.gov.ng/meet-gov-seyi-makinde/",
            published_date="2024-01-01",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Seyi Makinde",
        "is_pep": True,
        "pep_level": "Medium Risk (Level 3)",
        "organisation_or_party": "Oyo State of Government of Oyo State",
        "current_positions": [
            "Governor of Oyo State of Government of Oyo State",  # Noisy label — should be cleaned
            "Chairman of Radio Nigeria Ibadan Zonal Station Local Government Area",  # Phantom — should be dropped
        ],
        "previous_positions": [],
        "titles": [],
        "reason": ["Governor of Oyo State", "Member of PDP"],
    }, "Seyi Makinde", ranked_results, "NG")
    assert normalized["current_positions"] == ["Governor of Oyo State"]
    assert normalized["pep_level"] == "High Risk (Level 1)"


def test_pronoun_only_kinship_reference_is_rejected_without_explicit_subject_anchor():
    """'His brother X' where 'his' refers to the subject only via pronoun is not validated as a relative."""
    ranked_results = [
        StubResult(
            title="News report",
            text=(
                "Hammed Olalekan Aroyewun attended the ceremony. "
                "His brother Sunday Ayodele also greeted supporters."
            ),
            url="https://example.com/news",
            published_date="2025-08-01",
        )
    ]
    profile = {
        "name": "Hammed Olalekan Aroyewun",
        "is_pep": True,
        "pep_level": "",
        "current_positions": ["Executive Chairman of Igbogbo-Bayeku Local Council Development Area"],
        "previous_positions": [],
        "titles": [],
        "relatives": [],
        "associates": [],
        "reason": [],
    }

    normalized = normalize_pep_profile(profile, "Hammed Olalekan Aroyewun", ranked_results, "NG")
    assert normalized["relatives"] == []


def test_local_government_extraction_requires_ordered_name_match():
    """An LGA roster entry for 'James Inalegwu Matthew' does not match query 'Matthew Inalegwu'."""
    ranked_results = [
        StubResult(
            title="Chairmen of Local Government Areas (LGAs) in Benue State",
            text="18. Okpokwu: James Inalegwu Matthew",
            highlights=["18. Okpokwu: James Inalegwu Matthew"],
            url="https://example.com/benue-lgas",
            published_date="2024-10-08",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Matthew Inalegwu",
        "is_pep": False,
        "pep_level": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }, "Matthew Inalegwu", ranked_results, "NG")
    assert normalized["current_positions"] == []


def test_two_token_query_does_not_accept_reordered_full_name_as_direct_identity():
    """Evidence about 'James Inalegwu Matthew' does not confirm PEP status for two-token query 'Matthew Inalegwu'."""
    ranked_results = [
        StubResult(
            title="James Inalegwu Matthew profile",
            text="James Inalegwu Matthew was the Police Commissioner of Kogi State.",
            url="https://example.com/james-inalegwu-matthew",
            published_date="2025-09-09",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Matthew Inalegwu",
        "is_pep": True,
        "pep_level": "High Risk (Level 2)",
        "current_positions": ["Police Commissioner"],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }, "Matthew Inalegwu", ranked_results, "NG")
    assert normalized["is_pep"] is False


def test_two_token_queries_do_not_canonicalize_to_different_first_name():
    """Evidence about 'James Inalegwu Matthew' does not rename two-token query 'Matthew Inalegwu'."""
    ranked_results = [
        StubResult(
            title="James Inalegwu Matthew profile",
            text="James Inalegwu Matthew is the Medical Director of a hospital.",
            url="https://example.com/james-inalegwu-matthew",
            published_date="2025-09-09",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Matthew Inalegwu",
        "middle_name": "",
        "gender": {"value": "Unknown", "confidence": "Low"},
        "age": {"value": "", "confidence": "Low"},
        "date_of_birth": "",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }, "Matthew Inalegwu", ranked_results, "NG")
    assert normalized["name"] == "Matthew Inalegwu"
    assert normalized["middle_name"] == ""


def test_positions_must_be_supported_by_ordered_name_evidence():
    """Positions attributed to a different person in evidence are not kept for the queried person."""
    ranked_results = [
        StubResult(
            title="James Inalegwu Matthew profile",
            text="James Inalegwu Matthew was the Police Commissioner of Kogi State and later served in government.",
            url="https://example.com/james-inalegwu-matthew",
            published_date="2025-09-09",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Matthew Inalegwu",
        "is_pep": True,
        "pep_level": "High Risk (Level 2)",
        "current_positions": ["Police Commissioner"],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }, "Matthew Inalegwu", ranked_results, "NG")
    assert normalized["current_positions"] == []
    assert normalized["is_pep"] is False


def test_negative_titles_are_not_treated_as_notable_achievements():
    """Titles containing adverse keywords ('sacked') are not added to notable_achievements."""
    ranked_results = [
        StubResult(
            title="Wale Edun, Dangiwa, other ministers Tinubu has sacked",
            text="Political fallout story.",
            url="https://example.com/story",
            published_date="2025-11-18",
        )
    ]

    normalized = normalize_pep_profile({
        "name": "bola ahmed tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": [],
        "titles": [],
        "reason": [],
    }, "bola ahmed tinubu", ranked_results, "NG")
    assert normalized["additional_information"]["notable_achievements"] == []


def test_notable_achievements_require_subject_identity_support():
    """Unrelated high-ranking titles should not leak into achievements for a different person."""
    ranked_results = [
        StubResult(
            title="The Honourable Minister – Federal Ministry of Labour and Employment",
            text="Sen. Dr. Chris Nwabueze Ngige serves as minister in the federal ministry.",
            url="https://labour.gov.ng/the-honourable-minister/",
            published_date="2026-01-05",
        ),
        StubResult(
            title="Christopher Inalegwu Audu",
            text="Engineering profile for Christopher Inalegwu Audu in Lagos State.",
            url="https://linkedin.com/in/engr-christopher-inalegwu-audu-37548a144",
            published_date="2026-01-04",
        ),
    ]

    normalized = normalize_pep_profile({
        "name": "Christopher Inalegwu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["No clear evidence of a PEP match found in the search results"],
    }, "Christopher Inalegwu", ranked_results, "NG")
    assert normalized["additional_information"]["notable_achievements"] == []
    assert normalized["links"] == []
    assert normalized["additional_information"]["linkedin_profile"] == {}


# ---------------------------------------------------------------------------
# PEP normalisation — explicit relationship overrides
# ---------------------------------------------------------------------------

def test_explicit_evidence_relationship_overrides_inverted_classifier_basis():
    """Evidence showing 'son of President X' corrects a classifier basis that had the relationship reversed."""
    ranked_results = [
        StubResult(
            title="Seyi Tinubu profile",
            text="Seyi Tinubu, son of President Bola Ahmed Tinubu, led a movement event in Nigeria.",
            url="https://example.ng/seyi-tinubu",
            published_date="2026-02-03",
        )
    ]
    profile = {
        "_classified": True,
        "name": "Seyi Tinubu",
        "is_pep": False,
        "pep_level": "High Risk (Level 2)",
        "organisation_or_party": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["Seyi Tinubu is the father of Bola Ahmed Tinubu, President."],  # Inverted — Seyi is the son
        "pep_association": True,
        "basis_for_pep_association": "father of Bola Ahmed Tinubu, President",
        "relatives": ["Bola Ahmed Tinubu"],
        "associates": [],
    }

    normalized = normalize_pep_profile(profile, "Seyi Tinubu", ranked_results, "NG")
    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert normalized["basis_for_pep_association"].startswith("son of Bola Ahmed Tinubu")
    assert "father of" not in normalized["basis_for_pep_association"].lower()


def test_official_president_heading_extracts_non_nigeria_presidency():
    """'45th & 47th President of the United States' heading correctly produces a non-Nigeria presidency position."""
    ranked_results = [
        StubResult(
            title="President Donald J. Trump",
            text=(
                "# Donald J. Trump\n"
                "45th & 47th President of the United States\n"
                "Donald J. Trump is returning to the White House."
            ),
            url="https://www.whitehouse.gov/administration/donald-j-trump",
            published_date="2025-01-20",
        )
    ]
    profile = {
        "_classified": True,
        "name": "Donald Trump",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "organisation_or_party": "",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["No PEP nexus identified from available evidence."],
        "pep_association": False,
        "basis_for_pep_association": "",
        "relatives": [],
        "associates": [],
    }

    normalized = normalize_pep_profile(profile, "Donald Trump", ranked_results, "US")
    assert normalized["is_pep"] is True
    assert "President of the United States" in normalized["current_positions"]
    assert normalized["pep_level"] == "High Risk (Level 1)"


# ---------------------------------------------------------------------------
# PEP normalisation — name and biography
# ---------------------------------------------------------------------------

def test_biographic_facts_fill_middle_name_dob_age_and_gender_from_evidence():
    """Middle name, DOB, age, and gender are all extracted from a single rich evidence snippet."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu profile",
            text="Bola Ahmed Tinubu, born 29 March 1952, is a Nigerian politician. He is 73 years old and currently serves as President of Nigeria.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2025-04-01",
        )
    ]
    profile = {
        "name": "bola tinubu",
        "middle_name": "",
        "gender": {"value": "Unknown", "confidence": "Low"},
        "age": {"value": "", "confidence": "Low"},
        "date_of_birth": "",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["Current President of the Federal Republic of Nigeria"],
    }

    normalized = normalize_pep_profile(profile, "bola tinubu", ranked_results, "NG")
    assert normalized["middle_name"] == "Ahmed"
    assert normalized["date_of_birth"] == "1952-03-29"
    assert normalized["age"]["value"] == "73"
    assert normalized["gender"]["value"] == "Male"


def test_canonical_name_is_normalized_from_evidence_even_when_query_order_is_wrong():
    """A scrambled query 'Tinubu Bola Ahmed' is corrected to 'Bola Ahmed Tinubu' from evidence."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu profile",
            text="Bola Ahmed Tinubu is the President of Nigeria.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2025-04-01",
        )
    ]
    normalized = normalize_pep_profile({
        "name": "Tinubu Bola Ahmed",
        "middle_name": "",
        "gender": {"value": "Unknown", "confidence": "Low"},
        "age": {"value": "", "confidence": "Low"},
        "date_of_birth": "",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["Current President of Nigeria"],
    }, "Tinubu Bola Ahmed", ranked_results, "NG")
    assert normalized["name"] == "Bola Ahmed Tinubu"
    assert normalized["middle_name"] == "Ahmed"


def test_age_can_be_computed_from_year_only_birth_date():
    """Age is computed from a year-only DOB string with Low confidence."""
    normalized = normalize_pep_profile({
        "name": "Bola Tinubu",
        "gender": {"value": "Male", "confidence": "Medium"},
        "age": {"value": "", "confidence": "Low"},
        "date_of_birth": "1952",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": [],
        "titles": [],
        "reason": ["Current President of Nigeria"],
        "information_recency": "2026-04-14",
    }, "Bola Tinubu", [], "NG")
    assert normalized["age"]["value"] == "74"
    assert normalized["age"]["confidence"] == "Low"


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

def test_confidence_summary_scores_direct_pep_with_trusted_support_high():
    """Direct PEPs backed by multiple identity-supported trusted sources should score high."""
    ranked_pep_results = [
        StubResult(
            title="President Bola Ahmed Tinubu",
            text="Bola Ahmed Tinubu is the President of the Federal Republic of Nigeria.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2026-04-14",
        ),
        StubResult(
            title="BOLA TINUBU: Former senator, ex-governor, political icon, now President of Nigeria",
            text="Bola Ahmed Tinubu served as governor and senator before becoming president.",
            url="https://parliamentreports.com/bola-tinubu-former-senator-ex-governor-political-icon-now-president-of-nigeria/",
            published_date="2024-04-04",
        ),
    ]
    pep_profile = {
        "is_pep": True,
        "pep_association": False,
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": ["Senator", "Governor"],
    }
    adverse_profile = {"total": 0, "status": "No Significant Adverse Media"}

    confidence, diagnostics = build_confidence_summary(
        query="Bola Ahmed Tinubu",
        pep_profile=pep_profile,
        adverse_profile=adverse_profile,
        ranked_pep_results=ranked_pep_results,
        ranked_adverse_results=[],
        pep_search_payload={"thin_footprint": False},
        adverse_search_payload={"thin_footprint": False},
    )

    assert confidence["identity_confidence"] == "High"
    assert confidence["evidence_strength"] == "High"
    assert confidence["overall_confidence"] == "High"
    assert diagnostics["identity_supported_pep_result_count"] >= 2
    assert diagnostics["trusted_pep_source_count"] >= 1


def test_confidence_summary_marks_thin_non_pep_case_low():
    """Thin-footprint non-PEP cases should surface low confidence and ambiguity."""
    pep_profile = {
        "is_pep": False,
        "pep_association": False,
        "current_positions": [],
        "previous_positions": [],
    }
    adverse_profile = {"total": 0, "status": "No Significant Adverse Media"}

    confidence, diagnostics = build_confidence_summary(
        query="Nobody Example",
        pep_profile=pep_profile,
        adverse_profile=adverse_profile,
        ranked_pep_results=[],
        ranked_adverse_results=[],
        pep_search_payload={"thin_footprint": True},
        adverse_search_payload={"thin_footprint": True},
    )

    assert confidence["overall_confidence"] == "Low"
    assert diagnostics["thin_footprint"] is True
    assert diagnostics["identity_ambiguous"] is True


def test_aggregate_risk_scores_direct_pep_with_high_risk_adverse_as_high():
    """Direct PEP plus strong adverse media should produce a high aggregate band."""
    aggregate = build_aggregate_risk(
        pep_profile={
            "is_pep": True,
            "pep_association": False,
            "pep_level": "High Risk (Level 1)",
        },
        adverse_profile={
            "status": "Potential High Risk",
            "weighted_score": 100,
            "total": 1,
        },
        confidence={"overall_confidence": "High"},
    )

    assert aggregate["risk_band"] == "High"
    assert aggregate["risk_score"] >= 75
    assert "Direct PEP match" in aggregate["risk_explanation"]


def test_aggregate_risk_scores_thin_clean_non_pep_as_low():
    """Thin-footprint clean cases should stay low aggregate risk."""
    aggregate = build_aggregate_risk(
        pep_profile={
            "is_pep": False,
            "pep_association": False,
            "pep_level": "Not Applicable",
        },
        adverse_profile={
            "status": "No Significant Adverse Media",
            "weighted_score": 0,
            "total": 0,
        },
        confidence={"overall_confidence": "Low"},
    )

    assert aggregate["risk_band"] == "Low"
    assert aggregate["risk_score"] < 45


# ---------------------------------------------------------------------------
# Identity reranking
# ---------------------------------------------------------------------------

def test_identity_reranker_filters_noise_when_strong_subject_match_exists():
    """When one result strongly matches the subject, unrelated same-domain noise should be filtered out."""
    ranked_results = [
        StubResult(
            title="Christopher Inalegwu: Commissioner's Brother Shot Dead",
            text="Christopher Inalegwu, elder brother of Michael Inalegwu, was shot dead in Benue.",
            url="https://www.legit.ng/nigeria/1454115-breaking-benue-commissioners-brother-shot-dead-farm/",
            published_date="2022-02-01",
        ),
        StubResult(
            title="The Honourable Minister – Federal Ministry of Labour and Employment",
            text="Sen. Dr. Chris Nwabueze Ngige served as minister of labour.",
            url="https://labour.gov.ng/the-honourable-minister/",
            published_date="2026-02-24",
        ),
    ]

    kept, metadata = rerank_pep_identity_matches("Christopher Inalegwu", ranked_results, "NG")
    assert len(kept) == 1
    assert kept[0].url == "https://www.legit.ng/nigeria/1454115-breaking-benue-commissioners-brother-shot-dead-farm/"
    assert metadata["mode"] == "filtered"
    assert metadata["strong_match_count"] >= 1


def test_identity_reranker_passes_through_when_identity_is_thin():
    """Sparse or weak identity evidence should not be aggressively filtered."""
    ranked_results = [
        StubResult(
            title="Public Service Profile",
            text="A community profile mentioning nobody clearly.",
            url="https://example.com/profile",
            published_date="2025-01-01",
        ),
        StubResult(
            title="Another civic mention",
            text="General public administration write-up.",
            url="https://example.com/second",
            published_date="2025-01-02",
        ),
    ]

    kept, metadata = rerank_pep_identity_matches("Nobody Example", ranked_results, "NG")
    assert len(kept) == 2
    assert metadata["mode"] == "passthrough"


def test_adverse_identity_reranker_prefers_named_subject_hit():
    """Adverse reranking should keep the clearly named adverse hit when one exists."""
    ranked_results = [
        {
            "title": "Police Dismiss ASP Nuhu Usman Over Extrajudicial Killing",
            "text": "ASP Nuhu Usman was dismissed over the extrajudicial killing of a civilian.",
            "url": "https://www.thisdaylive.com/2026/04/29/police-dismiss-asp-nuhu-usman-others-over-extrajudicial-killing-of-mene-ogidi/",
            "highlights": [],
            "score": 60,
        },
        {
            "title": "Corruption investigation widens",
            "text": "A broad anti-corruption roundup with no mention of the screened subject.",
            "url": "https://example.com/noise",
            "highlights": [],
            "score": 65,
        },
    ]

    kept, metadata = rerank_adverse_identity_matches("Usman Nuhu", ranked_results, "NG")
    assert kept[0]["url"] == "https://www.thisdaylive.com/2026/04/29/police-dismiss-asp-nuhu-usman-others-over-extrajudicial-killing-of-mene-ogidi/"
    assert metadata["strong_match_count"] >= 1


# ---------------------------------------------------------------------------
# Adverse media normalisation
# ---------------------------------------------------------------------------

def test_adverse_normalization_keeps_extrajudicial_killing_story_for_reversed_two_token_name():
    """A reversed-name adverse hit ('Nuhu Usman' for query 'Usman Nuhu') passes the adverse filter."""
    ranked = [
        {
            "title": "Police Dismiss ASP Nuhu Usman, Others Over Extrajudicial Killing of Mene Ogidi",
            "url": "https://www.thisdaylive.com/2026/04/29/police-dismiss-asp-nuhu-usman-others-over-extrajudicial-killing-of-mene-ogidi/",
            "published_date": "2026-04-29T20:02:03.000Z",
            "highlights": [
                "The Nigeria Police Force has ordered the immediate dismissal of ASP Nuhu Usman and other officers implicated in the extrajudicial killing of an unarmed civilian."
            ],
            "text": "The Nigeria Police Force has ordered the immediate dismissal of ASP Nuhu Usman and other officers implicated in the extrajudicial killing of an unarmed civilian.",
            "score": 60,
            "is_credible_source": True,
        }
    ]
    normalized = normalize_adverse_profile(
        {"query": "Usman Nuhu", "media": [], "weighted_score": 0, "reason": "", "status": "No Significant Adverse Media"},
        "Usman Nuhu",
        ranked,
        "NG",
    )
    assert normalized["total"] == 1
    assert normalized["status"] == "Potential High Risk"


def test_adverse_normalization_filters_neutral_graft_statement():
    """A headline 'tells practitioners to avoid graft' matches a NEUTRAL_CONTEXT_PATTERN and is removed."""
    profile = {
        "query": "Credo Nanjuwa",
        "total": 1,
        "media": [
            {
                "date": "2024-04-13",
                "source": "Daily Mail",
                "headline": "Avoid graft practices, Nanjuwa tells HR practitioners",
                "excerpt": "Nanjuwa tells HR practitioners to avoid graft practices.",
                "score": 84.0,
                "inferring": "Negative",
                "tags": [["corruption", 70]],
                "language": "English",
                "persons": ["Credo Nanjuwa"],
                "organizations": [],
                "country": "ZM",
            }
        ],
        "weighted_score": 70,
        "reason": "He mentioned graft.",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "Credo Nanjuwa", [], "ZM")
    assert normalized["total"] == 0
    assert normalized["status"] == "No Significant Adverse Media"


def test_adverse_normalization_accepts_asset_forfeiture_style_hits():
    """An adverse result with 'asset forfeiture' and 'proceeds of crime' passes the filter."""
    ranked_results = [
        {
            "title": "Bola Tinubu linked to asset forfeiture case",
            "url": "https://example.com/forfeiture",
            "published_date": "2023-05-02",
            "highlights": ["Bola Tinubu linked to asset forfeiture and proceeds of crime allegations."],
            "text": "Bola Tinubu linked to asset forfeiture and proceeds of crime allegations.",
            "score": 0.82,
            "is_credible_source": True,
        }
    ]

    normalized = normalize_adverse_profile(
        {"query": "bola tinubu", "total": 0, "media": [], "weighted_score": 0, "reason": "", "status": "No Significant Adverse Media"},
        "bola tinubu",
        ranked_results,
        "NG",
    )
    assert normalized["total"] == 1
    assert normalized["status"] != "No Significant Adverse Media"


def test_fractional_adverse_tag_weights_are_scaled_correctly():
    """Tag weights in [0, 1] range (e.g. 0.9) are scaled to [0, 100] before scoring."""
    profile = {
        "query": "seyi tinubu",
        "total": 1,
        "media": [
            {
                "date": "2023-05-02",
                "source": "https://example.com/story",
                "headline": "Fraud-linked mansion purchase",
                "excerpt": "Seyi Tinubu linked to a mansion under fraud investigation.",
                "score": 0.8,
                "inferring": "Negative",
                "tags": [["Fraud", 0.9], ["Money Laundering", 0.7]],
                "language": "English",
                "persons": ["Seyi Tinubu"],
                "organizations": [],
                "country": "NG",
            }
        ],
        "weighted_score": 0,
        "reason": "",
        "status": "Potential Low Risk",
    }

    normalized = normalize_adverse_profile(profile, "seyi tinubu", [], "NG")
    assert normalized["weighted_score"] >= 70
    assert normalized["status"] == "Potential High Risk"


def test_normalize_media_item_backfills_source_and_score_from_ranked_results():
    """Empty source URL and zero score in a model-supplied item are backfilled from the matched ranked result."""
    ranked_results = [{
        "title": "FBI, DEA Must Release Investigative Files on Bola Ahmed TINUBU Heroin Drug Network Probe-United States Court",
        "url": "https://example.com/court-story",
        "published_date": "2025-04-14T22:55:34.000Z",
        "highlights": ["Verified complaint filed in the United States court."],
        "text": "Verified complaint filed in the United States court.",
        "score": 0.84,
        "is_credible_source": True,
    }]
    normalized = normalize_adverse_profile({
        "query": "bola ahmed tinubu",
        "total": 1,
        "media": [{
            "date": "2025-04-14T22:55:34.000Z",
            "source": "",  # Empty — should be backfilled
            "headline": "FBI, DEA Must Release Investigative Files on Bola Ahmed TINUBU Heroin Drug Network Probe-United States Court",
            "excerpt": "",
            "score": 0,  # Zero — should be backfilled
            "inferring": "Negative",
            "tags": [["drug trafficking", 88]],
            "language": "en",
            "persons": ["Bola Ahmed Tinubu"],
            "organizations": ["FBI", "DEA"],
            "country": "US",
        }],
        "weighted_score": 0,
        "reason": "",
        "status": "Potential High Risk",
    }, "bola ahmed tinubu", ranked_results, "NG")
    assert normalized["media"][0]["source"] == "https://example.com/court-story"
    assert normalized["media"][0]["score"] == 0.84
    assert "Bola Ahmed Tinubu" in normalized["media"][0]["persons"]


def test_normalize_media_item_uses_tag_severity_when_score_is_zero():
    """When both item score and ranked match score are zero, tag-weight average is used as the fallback score."""
    normalized = normalize_adverse_profile({
        "query": "Bola Tinubu",
        "total": 1,
        "media": [{
            "date": "2023-08-01T00:00:00.000Z",
            "source": "https://example.com/transcend",
            "headline": "Bola Tinubu linked to corruption and drug trafficking",
            "excerpt": "Documents reviewed allege corruption and drug trafficking.",
            "score": 0,
            "inferring": "Negative",
            "tags": [["corruption", 82], ["drug trafficking", 88]],
            "language": "English",
            "persons": [],
            "organizations": [],
            "country": "NG",
        }],
        "weighted_score": 0,
        "reason": "",
        "status": "Potential High Risk",
    }, "Bola Tinubu", [], "NG")
    assert normalized["media"][0]["score"] > 0
    assert "Bola Tinubu" in normalized["media"][0]["persons"]


def test_media_headline_fragments_do_not_survive_as_person_entities():
    """Headline fragments ('Notebook Contract Scandal', 'It's Time To Resign') are rejected as person names."""
    normalized = normalize_adverse_profile({
        "query": "Seyi Makinde",
        "total": 1,
        "media": [{
            "date": "2022-10-12T16:13:04.000Z",
            "source": "https://independent.ng/notebook-contract-scandal-its-time-to-resign-as-threatened-oyo-apc-tells-makinde/",
            "headline": "Notebook Contract Scandal: It's Time To Resign As Threatened, Oyo APC Tells Makinde | Independent Newspaper Nigeria",
            "excerpt": "The Oyo State Chapter of the APC asked Governor Seyi Makinde to resign after allegations surfaced.",
            "score": 68.67,
            "inferring": "Negative",
            "tags": [["fraud", 84], ["investigation", 64], ["scandal", 58]],
            "language": "English",
            "persons": ["Notebook Contract Scandal", "It's Time To Resign", "As Threatened"],  # Fake persons — should be replaced
            "organizations": [],
            "country": "",
        }],
        "weighted_score": 100,
        "reason": "Conviction by EFCC",
        "status": "Potential High Risk",
    }, "Seyi Makinde", [], "NG")
    assert normalized["media"][0]["persons"] == ["Seyi Makinde"]


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------

def test_build_pep_queries_include_local_government_titles():
    """PEP query set includes LGA-specific phrase templates for local government chairman roles."""
    queries = build_pep_queries("Matthew Inalegwu", "NG")
    joined = " | ".join(queries).lower()
    assert "chairman local government area" in joined
    assert "local government chairman elected" in joined


def test_build_pep_queries_include_exact_phrase_variant():
    """Quoted exact-phrase query is always present as a high-priority tier-1 variant."""
    queries = build_pep_queries("Matthew Inalegwu", "NG")
    assert '"Matthew Inalegwu" government official biography' in queries


def test_build_pep_queries_expand_country_codes_to_search_friendly_names():
    """ISO country codes should be expanded before they are embedded in search queries."""
    queries = build_pep_queries("Christopher Inalegwu", "NG")
    joined = " | ".join(queries)
    assert "Christopher Inalegwu Nigeria government official biography" in joined
    assert "Christopher Inalegwu NG government official biography" not in joined


def test_build_adverse_queries_include_common_alias_for_three_part_name():
    """Adverse queries include the compact 'Bola Tinubu' alias for the full three-part name."""
    queries = build_adverse_media_queries("Bola Ahmed Tinubu", "NG")
    joined = " | ".join(queries)
    assert "Bola Tinubu fraud corruption investigation" in joined
    assert "Bola Tinubu asset forfeiture proceeds of crime" in joined
    assert "Bola Tinubu heroin drug network money launderer" in joined


def test_two_token_queries_include_reversed_alias_for_recall():
    """Two-token names produce reversed-order alias queries to capture surname-first Nigerian reporting."""
    pep_queries = build_pep_queries("Usman Nuhu", "NG")
    adverse_queries = build_adverse_media_queries("Usman Nuhu", "NG")
    assert any("Nuhu Usman" in query for query in pep_queries)
    assert any("Nuhu Usman" in query for query in adverse_queries)


def test_queries_cover_police_commander_and_police_abuse_language():
    """PEP queries cover police command roles; adverse queries cover police brutality and extrajudicial killing."""
    pep_queries = build_pep_queries("Usman Nuhu", "NG")
    adverse_queries = build_adverse_media_queries("Usman Nuhu", "NG")
    pep_joined = " | ".join(pep_queries).lower()
    adverse_joined = " | ".join(adverse_queries).lower()
    assert "police commander area commander tactical commander" in pep_joined
    assert "police brutality extrajudicial killing civilian" in adverse_joined
    assert "nuhu usman police brutality extrajudicial killing civilian" in adverse_joined


def test_build_pep_queries_include_obituary_and_sibling_recall():
    """Sparse names should probe obituary and sibling-of-PEP evidence in the broader recall tier."""
    queries = build_pep_queries("Christopher Inalegwu", "NG")
    joined = " | ".join(queries).lower()
    assert '"christopher inalegwu" obituary' in joined
    assert '"christopher inalegwu" brother of governor commissioner senator minister politician' in joined


def test_hard_case_query_builders_stay_small_and_semantic():
    """Hard-case query packs should stay tiny and use natural-language ambiguity recovery phrasing."""
    pep_queries = build_pep_hard_case_queries("Christopher Inalegwu", "NG")
    adverse_queries = build_adverse_hard_case_queries("Usman Nuhu", "NG")
    assert len(pep_queries) <= 3
    assert len(adverse_queries) <= 3
    assert any("current or former government office biography" in query.lower() for query in pep_queries)
    assert any("accused investigated arrested dismissed sanctioned wrongdoing" in query.lower() for query in adverse_queries)


# ---------------------------------------------------------------------------
# Name variants and ranking
# ---------------------------------------------------------------------------

def test_build_name_variants_adds_common_short_form_for_formal_name():
    """Three-part name produces a two-token shorthand variant."""
    assert build_name_variants("Bola Ahmed Tinubu") == ["Bola Ahmed Tinubu", "Bola Tinubu"]


def test_build_name_variants_mines_formal_name_from_trusted_evidence():
    """A two-token query produces the formal three-part name when a trusted-domain result contains it."""
    ranked_results = [
        StubResult(
            title="President Bola Ahmed Tinubu meets cabinet",
            text="President Bola Ahmed Tinubu met ministers at the State House in Abuja.",
            url="https://statehouse.gov.ng/news/president-bola-ahmed-tinubu-meets-cabinet",
            published_date="2026-04-01",
        )
    ]

    assert "Bola Ahmed Tinubu" in build_name_variants("Bola Tinubu", ranked_results)


def test_name_variants_can_recover_canonical_order_from_scrambled_query():
    """A scrambled query 'Tinubu Bola Ahmed' resolves to 'Bola Ahmed Tinubu' as a variant from evidence."""
    ranked_results = [
        StubResult(
            title="Bola Ahmed Tinubu profile",
            text="Bola Ahmed Tinubu is the President of Nigeria.",
            url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
            published_date="2025-04-01",
        )
    ]
    assert "Bola Ahmed Tinubu" in build_name_variants("Tinubu Bola Ahmed", ranked_results)


def test_rank_pep_results_prefers_recent_current_office_page_over_archive_pdf():
    """A fresh news page about a police appointment outranks a blank-title archive PDF."""
    results = [
        StubResult(
            title="",  # Blank title — archive PDF noise
            text="FEDERAL REPUBLIC OF NIGERIA parliamentary debates mention senator Usman Nuhu in an old archive.",
            url="https://ir.nilds.gov.ng/bitstream/handle/123456789/547/SenateDebates.pdf?sequence=1",
            published_date="",
        ),
        StubResult(
            title="FCT CP appoints CSP Nuhu Usman as VCRU Commander",
            text="The Commissioner of Police, FCT Command, CP Ahmed Sanusi, has appointed CSP Nuhu Usman as commander of the newly established Violent Crime Response Unit.",
            url="https://blueprint.ng/fct-cp-appoints-csp-nuhu-usman-vcru-commander/",
            published_date="2026-04-23",
        ),
    ]
    ranked = rank_pep_results("Usman Nuhu", results, "NG", limit=2)
    assert ranked[0].url == "https://blueprint.ng/fct-cp-appoints-csp-nuhu-usman-vcru-commander/"


def test_rank_pep_results_prefers_exact_full_name_over_surname_collision():
    """A result naming 'Tomisin Adeniyi' outranks one naming 'Sen. Adeniyi Adegbonmire'."""
    exact = StubResult(
        title="Tomisin Adeniyi profile",
        text="Tomisin Adeniyi leads a civic initiative in Ondo State.",
        highlights=["Tomisin Adeniyi profile"],
        url="https://example.com/tomisin",
        published_date="2024-09-19",
    )
    collision = StubResult(
        title="Sen. Adeniyi Adegbonmire",
        text="Sen. Adeniyi Adegbonmire is a senator in the National Assembly of Nigeria.",
        highlights=["Adeniyi Adegbonmire is a senator."],
        url="https://example.com/adegbonmire",
        published_date="2024-09-19",
    )

    ranked = rank_pep_results("tomisin adeniyi", [collision, exact], "NG")
    assert ranked[0].url == "https://example.com/tomisin"


# ---------------------------------------------------------------------------
# Variant search gating
# ---------------------------------------------------------------------------

def test_variant_does_not_trigger_extra_search_when_base_queries_already_cover_it():
    """'Bola Tinubu' is covered by an existing query string and does not need a separate search."""
    used_queries = [
        "Bola Ahmed Tinubu fraud corruption investigation arrested",
        "Bola Tinubu money laundering financial crime charges",
    ]
    assert _variant_needs_separate_search("Bola Tinubu", used_queries) is False


def test_variant_still_triggers_extra_search_when_base_queries_never_cover_it():
    """'Bola Tinubu' is NOT covered by queries containing only the full formal name and needs a separate search."""
    used_queries = [
        '"Bola Ahmed Tinubu" government official biography',
        "Bola Ahmed Tinubu NG politician minister senator",
    ]
    assert _variant_needs_separate_search("Bola Tinubu", used_queries) is True


def test_ambiguity_fallback_triggers_when_rerank_leaves_only_one_pep_match():
    """Post-rerank fallback should trigger when raw search volume was mostly wrong-person noise."""
    pep_result = {
        "results": [1, 2, 3, 4],
        "thin_footprint": False,
    }
    adverse_result = {
        "results": [1, 2],
        "thin_footprint": False,
    }
    pep_rerank = {
        "kept_count": 1,
        "filtered_out_count": 3,
        "strong_match_count": 1,
    }
    adverse_rerank = {
        "kept_count": 2,
        "filtered_out_count": 0,
        "strong_match_count": 1,
    }

    assert _should_run_ambiguity_fallback(pep_result, adverse_result, pep_rerank, adverse_rerank) is True


def test_ambiguity_fallback_stays_off_when_rerank_keeps_enough_signal():
    """Well-supported identity matches should not pay for the extra retrieval pass."""
    pep_result = {
        "results": [1, 2, 3, 4],
        "thin_footprint": False,
    }
    adverse_result = {
        "results": [1, 2],
        "thin_footprint": False,
    }
    pep_rerank = {
        "kept_count": 3,
        "filtered_out_count": 1,
        "strong_match_count": 2,
    }
    adverse_rerank = {
        "kept_count": 1,
        "filtered_out_count": 0,
        "strong_match_count": 1,
    }

    assert _should_run_ambiguity_fallback(pep_result, adverse_result, pep_rerank, adverse_rerank) is False


def test_hard_case_fallback_only_triggers_for_more_severe_post_rerank_ambiguity():
    """The semantic-style fallback should stay behind a stricter gate than the ambiguity fallback."""
    pep_result = {
        "results": [1, 2, 3, 4],
        "thin_footprint": False,
    }
    adverse_result = {
        "results": [1, 2],
        "thin_footprint": False,
    }
    mild_pep_rerank = {
        "kept_count": 1,
        "filtered_out_count": 3,
        "strong_match_count": 1,
    }
    severe_pep_rerank = {
        "kept_count": 1,
        "filtered_out_count": 4,
        "strong_match_count": 0,
    }
    steady_adverse_rerank = {
        "kept_count": 2,
        "filtered_out_count": 0,
        "strong_match_count": 1,
    }

    assert _should_run_hard_case_fallback(pep_result, adverse_result, mild_pep_rerank, steady_adverse_rerank) is False
    assert _should_run_hard_case_fallback(pep_result, adverse_result, severe_pep_rerank, steady_adverse_rerank) is True


# ---------------------------------------------------------------------------
# Compaction helpers
# ---------------------------------------------------------------------------

def test_compact_adverse_results_dedupes_repetitive_stories():
    """Near-duplicate headlines are deduplicated; only one highlight per item is retained."""
    results = [
        {
            "title": "Seyi Tinubu under scrutiny for $10.8m London mansion purchase linked to fraud case",
            "url": "https://a.example/story1",
            "published_date": "2023-05-02",
            "highlights": ["Same event repeated with a long highlight " * 10],
            "is_credible_source": True,
            "score": 0.8,
        },
        {
            "title": "Seyi Tinubu under scrutiny for $10.8m London mansion purchase linked to fraud case",  # Duplicate headline
            "url": "https://b.example/story2",
            "published_date": "2023-05-03",
            "highlights": ["Same event repeated with another long highlight " * 10],
            "is_credible_source": True,
            "score": 0.7,
        },
        {
            "title": "Bloomberg: How Tinubu's Son Bought $11m London Mansion Targeted By EFCC",  # Distinct headline
            "url": "https://c.example/story3",
            "published_date": "2023-05-03",
            "highlights": ["Different framing of the same adverse story " * 10],
            "is_credible_source": True,
            "score": 0.8,
        },
    ]

    compacted = _compact_adverse_results(results)
    assert len(compacted) <= 3
    assert all(len(item["highlights"]) <= 1 for item in compacted)
    assert len({item["title"] for item in compacted}) == len(compacted)  # All titles unique


def test_compact_pep_results_respects_budget_and_limits():
    """At most 4 results are returned; each item has at most 1 highlight."""
    ranked_results = [
        StubResult(
            title=f"Profile {index}",
            text="",
            highlights=["Very long highlight " * 20, "Another long highlight " * 20],
            url=f"https://example.com/{index}",
            published_date="2024-01-01",
        )
        for index in range(8)
    ]

    compacted = _compact_pep_results(ranked_results)
    assert len(compacted) <= 4
    assert all(len(item["highlights"]) <= 1 for item in compacted)


# ---------------------------------------------------------------------------
# Exa search mocking
# ---------------------------------------------------------------------------

def test_search_pep_skips_second_wave_when_first_wave_is_already_sufficient():
    """search_pep fires exactly 4 concurrent tasks and correctly deduplicates by URL."""
    class StubResponse:
        def __init__(self, urls):
            self.results = [StubResult(url=url, title="Official profile", text="Official biography") for url in urls]

    async def _exercise():
        with patch("backend.app.services.exa_service._run_search", new=AsyncMock(side_effect=[
            StubResponse(["https://statehouse.gov.ng/team/bola-ahmed-tinubu/"]),
            StubResponse(["https://reuters.com/world/africa/bola-tinubu-profile"]),
            StubResponse([]),
            StubResponse([]),
        ])) as mocked:
            payload = await search_pep("Bola Tinubu", "NG")
            assert mocked.await_count == 4
            assert payload["result_count"] == 2

    asyncio.run(_exercise())


def test_search_adverse_skips_second_wave_when_first_wave_has_credible_hit():
    """search_adverse_media fires exactly 6 concurrent tasks (8 priority + 3 credible-domain = 11 total,
    capped at 6 initial tasks in practice) and deduplicates correctly."""
    class StubResponse:
        def __init__(self, urls):
            self.results = [StubResult(url=url, title="Investigation", text="Fraud probe") for url in urls]

    async def _exercise():
        with patch("backend.app.services.exa_service._run_search", new=AsyncMock(side_effect=[
            StubResponse([]),
            StubResponse([]),
            StubResponse([]),
            StubResponse([]),
            StubResponse(["https://reuters.com/world/africa/sample-adverse-story"]),
            StubResponse([]),
        ])) as mocked:
            payload = await search_adverse_media("Bola Tinubu", "NG")
            assert mocked.await_count == 6
            assert payload["result_count"] == 1

    asyncio.run(_exercise())


# ---------------------------------------------------------------------------
# Full screening integration
# ---------------------------------------------------------------------------

def test_run_full_screening_skips_llm_calls_when_both_retrievals_are_empty():
    """When both PEP and adverse searches return empty results, LLM analysis is skipped entirely."""
    async def _exercise():
        with patch("backend.app.services.screening_service._validate_runtime_configuration"), \
             patch("backend.app.services.screening_service.search_pep", new=AsyncMock(return_value={
                 "query_variants_used": [],
                 "results": [],
                 "result_count": 0,
                 "thin_footprint": True,
                 "errors": [],
             })), \
             patch("backend.app.services.screening_service.search_adverse_media", new=AsyncMock(return_value={
                 "query_variants_used": [],
                 "results": [],
                 "result_count": 0,
                 "thin_footprint": True,
                 "errors": [],
             })), \
             patch("backend.app.services.screening_service.analyse_pep", side_effect=AssertionError("analyse_pep should not run")), \
             patch("backend.app.services.screening_service.analyse_adverse_media", side_effect=AssertionError("analyse_adverse_media should not run")), \
             patch("backend.app.services.screening_service.log_screening_event", new=AsyncMock()):
            result = await run_full_screening("Nobody Example", "NG")
        assert result["pep"]["is_pep"] is False
        assert result["adverse_media"]["status"] == "No Significant Adverse Media"
        assert result["confidence"]["overall_confidence"] == "Low"
        assert result["diagnostics"]["thin_footprint"] is True

    asyncio.run(_exercise())


def test_run_full_screening_does_not_fail_when_audit_logging_errors():
    """Audit logging failures should be reported in diagnostics, not as a request failure."""
    async def _exercise():
        with patch("backend.app.services.screening_service._validate_runtime_configuration"), \
             patch("backend.app.services.screening_service.search_pep", new=AsyncMock(return_value={
                 "query_variants_used": [],
                 "results": [],
                 "result_count": 0,
                 "thin_footprint": True,
                 "errors": [],
             })), \
             patch("backend.app.services.screening_service.search_adverse_media", new=AsyncMock(return_value={
                 "query_variants_used": [],
                 "results": [],
                 "result_count": 0,
                 "thin_footprint": True,
                 "errors": [],
             })), \
             patch("backend.app.services.screening_service.log_screening_event", new=AsyncMock(side_effect=RuntimeError("db offline"))):
            result = await run_full_screening("Nobody Example", "NG")
        assert result["diagnostics"]["audit_log_error"] == "db offline"
        assert result["pep"]["is_pep"] is False

    asyncio.run(_exercise())


def test_run_full_screening_strips_internal_classifier_fields_from_response():
    """The final API contract must not expose internal classifier helper fields."""
    async def _exercise():
        with patch("backend.app.services.screening_service._validate_runtime_configuration"), \
             patch("backend.app.services.screening_service.search_pep", new=AsyncMock(return_value={
                 "query_variants_used": [],
                 "results": [],
                 "result_count": 0,
                 "thin_footprint": True,
                 "errors": [],
             })), \
             patch("backend.app.services.screening_service.search_adverse_media", new=AsyncMock(return_value={
                 "query_variants_used": [],
                 "results": [],
                 "result_count": 0,
                 "thin_footprint": True,
                 "errors": [],
             })), \
             patch("backend.app.services.screening_service.analyse_pep", return_value={
                 "_classified": True,
                 "_classifier_category": "family_rca",
                 "name": "Feyi Makinde",
                 "is_pep": False,
                 "pep_level": "High Risk (Level 2)",
                 "pep_association": True,
                 "basis_for_pep_association": "child of Seyi Makinde, Governor of Oyo State",
                 "current_positions": [],
                 "previous_positions": [],
                 "reason": ["Feyi Makinde is the child of Seyi Makinde, Governor of Oyo State."],
                 "country": "NG",
             }), \
             patch("backend.app.services.screening_service.log_screening_event", new=AsyncMock()):
            result = await run_full_screening("Feyi Makinde", "NG")
        assert "_classified" not in result["pep"]
        assert "_classifier_category" not in result["pep"]

    asyncio.run(_exercise())


def test_run_full_screening_triggers_ambiguity_fallback_only_when_rerank_is_effectively_thin():
    """A noisy base PEP retrieval can trigger one small fallback pass after reranking strips the noise away."""
    base_pep = {
        "query_variants_used": ['"Bola Tinubu" government official biography'],
        "results": [
            StubResult(
                title="Bola Ahmed Tinubu biography",
                text="Bola Ahmed Tinubu is President of Nigeria.",
                url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
                published_date="2026-01-01",
            ),
            StubResult(
                title="Tinubu climate aide",
                text="Special Assistant to President Bola Tinubu on climate matters.",
                url="https://linkedin.com/in/tinubu-aide-1",
                published_date="2026-01-02",
            ),
            StubResult(
                title="Tinubu community aide",
                text="Senior Special Assistant to President Bola Ahmed Tinubu on community engagement.",
                url="https://linkedin.com/in/tinubu-aide-2",
                published_date="2026-01-03",
            ),
            StubResult(
                title="Tinubu party volunteer",
                text="Volunteer supporting President Bola Tinubu.",
                url="https://linkedin.com/in/tinubu-aide-3",
                published_date="2026-01-04",
            ),
        ],
        "result_count": 4,
        "thin_footprint": False,
        "errors": [],
    }
    fallback_pep = {
        "query_variants_used": ['"Bola Ahmed Tinubu" government official biography'],
        "results": [
            StubResult(
                title="The President of the Federal Republic of Nigeria",
                text="Bola Ahmed Tinubu currently serves as President of the Federal Republic of Nigeria.",
                url="https://nigeria.gov.ng/the-president",
                published_date="2026-01-05",
            )
        ],
        "result_count": 1,
        "thin_footprint": True,
        "errors": [],
    }
    base_adverse = {
        "query_variants_used": ["Bola Tinubu fraud corruption charges"],
        "results": [
            {
                "title": "Bola Tinubu profile background",
                "headline": "Bola Tinubu profile background",
                "text": "Bola Tinubu remains in office in Nigeria.",
                "excerpt": "Bola Tinubu remains in office in Nigeria.",
                "url": "https://example.com/profile-1",
                "source": "https://example.com/profile-1",
                "highlights": [],
                "score": 10,
                "published_date": "2026-01-03",
                "is_credible_source": False,
            },
            {
                "title": "Tinubu administration update",
                "headline": "Tinubu administration update",
                "text": "Government update mentioning Bola Tinubu.",
                "excerpt": "Government update mentioning Bola Tinubu.",
                "url": "https://example.com/profile-2",
                "source": "https://example.com/profile-2",
                "highlights": [],
                "score": 12,
                "published_date": "2026-01-04",
                "is_credible_source": False,
            },
        ],
        "result_count": 2,
        "thin_footprint": False,
        "errors": [],
    }

    async def _exercise():
        with patch("backend.app.services.screening_service._validate_runtime_configuration"), \
             patch("backend.app.services.screening_service.search_pep", new=AsyncMock(side_effect=[base_pep, fallback_pep])) as mocked_search_pep, \
             patch("backend.app.services.screening_service.search_adverse_media", new=AsyncMock(return_value=base_adverse)), \
             patch(
                 "backend.app.services.screening_service.rerank_pep_identity_matches",
                 side_effect=[
                     (
                         [base_pep["results"][0]],
                         {"mode": "filtered", "kept_count": 1, "filtered_out_count": 3, "strong_match_count": 1, "moderate_match_count": 0},
                     ),
                     (
                         [base_pep["results"][0], fallback_pep["results"][0]],
                         {"mode": "filtered", "kept_count": 2, "filtered_out_count": 3, "strong_match_count": 2, "moderate_match_count": 0},
                     ),
                 ],
             ), \
             patch(
                 "backend.app.services.screening_service.rerank_adverse_identity_matches",
                 return_value=(
                     base_adverse["results"],
                     {"mode": "passthrough", "kept_count": 2, "filtered_out_count": 0, "strong_match_count": 1, "moderate_match_count": 1},
                 ),
             ), \
             patch("backend.app.services.screening_service.analyse_pep", return_value={
                 "name": "Bola Ahmed Tinubu",
                 "is_pep": True,
                 "pep_level": "High Risk (Level 1)",
                 "current_positions": ["President of the Federal Republic of Nigeria"],
                 "previous_positions": [],
                 "titles": [],
                 "reason": ["President of the Federal Republic of Nigeria"],
             }), \
             patch("backend.app.services.screening_service.analyse_adverse_media", return_value={
                 "query": "Bola Tinubu",
                 "total": 0,
                 "media": [],
                 "weighted_score": 0,
                 "reason": "",
                 "status": "No Significant Adverse Media",
             }), \
             patch("backend.app.services.screening_service.log_screening_event", new=AsyncMock()):
            result = await run_full_screening("Bola Tinubu", "NG")

        assert mocked_search_pep.await_count == 2
        assert result["diagnostics"]["retrieval_fallback"]["triggered"] is True
        assert result["diagnostics"]["retrieval_fallback"]["pep_requested"] == 1
        assert "pep_effectively_thin_after_rerank" in result["diagnostics"]["retrieval_fallback"]["reason"]

    asyncio.run(_exercise())


def test_run_full_screening_triggers_hard_case_fallback_only_for_severe_remaining_ambiguity():
    """After cheaper passes, severe post-rerank ambiguity can trigger the tiny semantic-style retrieval fallback."""
    base_pep = {
        "query_variants_used": ['"Christopher Inalegwu" government official biography'],
        "results": [
            StubResult(
                title="Public service mention",
                text="Christopher Inalegwu was mentioned in a civic roundup.",
                url="https://example.com/noise-1",
                published_date="2026-01-01",
            ),
            StubResult(
                title="Another roundup",
                text="A roundup mentioning Inalegwu without a clear role.",
                url="https://example.com/noise-2",
                published_date="2026-01-02",
            ),
            StubResult(
                title="Profile page",
                text="Brief Christopher Inalegwu profile with no public office evidence.",
                url="https://example.com/noise-3",
                published_date="2026-01-03",
            ),
            StubResult(
                title="Directory listing",
                text="Directory listing for Christopher Inalegwu.",
                url="https://example.com/noise-4",
                published_date="2026-01-04",
            ),
        ],
        "result_count": 4,
        "thin_footprint": False,
        "errors": [],
    }
    base_adverse = {
        "query_variants_used": ["Christopher Inalegwu fraud corruption charges"],
        "results": [],
        "result_count": 0,
        "thin_footprint": True,
        "errors": [],
    }
    hard_case_pep = {
        "query_variants_used": ['"Christopher Inalegwu" Nigeria brother sister son daughter spouse associate of politician government official obituary'],
        "results": [
            StubResult(
                title="Christopher Inalegwu: Commissioner's Brother Shot Dead",
                text="Christopher Inalegwu, elder brother of Michael Inalegwu, was shot dead in Benue.",
                url="https://www.legit.ng/nigeria/1454115-breaking-benue-commissioners-brother-shot-dead-farm/",
                published_date="2022-02-01",
            )
        ],
        "result_count": 1,
        "thin_footprint": True,
        "errors": [],
    }
    hard_case_adverse = {
        "query_variants_used": ['"Christopher Inalegwu" Nigeria accused investigated arrested dismissed sanctioned wrongdoing'],
        "results": [],
        "result_count": 0,
        "thin_footprint": True,
        "errors": [],
    }

    async def _exercise():
        with patch("backend.app.services.screening_service._validate_runtime_configuration"), \
             patch("backend.app.services.screening_service.search_pep", new=AsyncMock(return_value=base_pep)), \
             patch("backend.app.services.screening_service.search_adverse_media", new=AsyncMock(return_value=base_adverse)), \
             patch("backend.app.services.screening_service.search_pep_hard_case", new=AsyncMock(return_value=hard_case_pep)) as mocked_hard_pep, \
             patch("backend.app.services.screening_service.search_adverse_hard_case", new=AsyncMock(return_value=hard_case_adverse)) as mocked_hard_adverse, \
             patch(
                 "backend.app.services.screening_service.rerank_pep_identity_matches",
                 side_effect=[
                     (
                         [base_pep["results"][0]],
                         {"mode": "filtered", "kept_count": 1, "filtered_out_count": 4, "strong_match_count": 0, "moderate_match_count": 1},
                     ),
                     (
                         [base_pep["results"][0]],
                         {"mode": "filtered", "kept_count": 1, "filtered_out_count": 4, "strong_match_count": 0, "moderate_match_count": 1},
                     ),
                     (
                         [hard_case_pep["results"][0], base_pep["results"][0]],
                         {"mode": "filtered", "kept_count": 2, "filtered_out_count": 4, "strong_match_count": 1, "moderate_match_count": 1},
                     ),
                 ],
             ), \
             patch(
                 "backend.app.services.screening_service.rerank_adverse_identity_matches",
                 side_effect=[
                     (
                         [],
                         {"mode": "empty", "kept_count": 0, "filtered_out_count": 0, "strong_match_count": 0, "moderate_match_count": 0},
                     ),
                     (
                         [],
                         {"mode": "empty", "kept_count": 0, "filtered_out_count": 0, "strong_match_count": 0, "moderate_match_count": 0},
                     ),
                     (
                         [],
                         {"mode": "empty", "kept_count": 0, "filtered_out_count": 0, "strong_match_count": 0, "moderate_match_count": 0},
                     ),
                 ],
             ), \
             patch("backend.app.services.screening_service.analyse_pep", return_value={
                 "name": "Christopher Inalegwu",
                 "is_pep": False,
                 "pep_level": "Not Applicable",
                 "current_positions": [],
                 "previous_positions": [],
                 "titles": [],
                 "reason": ["No clear evidence of a PEP match found in the search results"],
             }), \
             patch("backend.app.services.screening_service.analyse_adverse_media", return_value={
                 "query": "Christopher Inalegwu",
                 "total": 0,
                 "media": [],
                 "weighted_score": 0,
                 "reason": "",
                 "status": "No Significant Adverse Media",
             }), \
             patch("backend.app.services.screening_service.log_screening_event", new=AsyncMock()):
            result = await run_full_screening("Christopher Inalegwu", "NG")

        assert mocked_hard_pep.await_count == 1
        assert mocked_hard_adverse.await_count == 0
        assert result["diagnostics"]["hard_case_retrieval"]["triggered"] is True
        assert "pep_hard_case_ambiguity" in result["diagnostics"]["hard_case_retrieval"]["reason"]
        assert "adverse_hard_case_ambiguity" not in result["diagnostics"]["hard_case_retrieval"]["reason"]

    asyncio.run(_exercise())


# ---------------------------------------------------------------------------
# Exa search: LinkedIn extraction
# ---------------------------------------------------------------------------

def test_linkedin_profile_does_not_generate_education_entries():
    """Education extraction is skipped entirely for LinkedIn source URLs."""
    text = "Special Assistant to President Bola Tinubu on Climate Change Matters. MBA from Somewhere University."
    assert _extract_education_from_text(text, "https://linkedin.com/in/example-profile") == []


# ---------------------------------------------------------------------------
# Position extraction: edge cases
# ---------------------------------------------------------------------------

def test_reversed_two_token_name_counts_as_evidence_variant():
    """A police appointment notice with reversed name order ('Nuhu Usman') produces the correct position."""
    positions = _extract_positions_from_text(
        "Usman Nuhu",
        "The Commissioner of Police, FCT Command, CP Ahmed Sanusi, has appointed CSP Nuhu Usman as commander of the newly established Violent Crime Response Unit.",
        "FCT CP appoints CSP Nuhu Usman as VCRU Commander",
    )
    assert "Police Commander of The Violent Crime Response Unit" in positions


def test_reversed_two_token_police_command_with_parenthetical_alias_normalizes_cleanly():
    """Parenthetical acronym '(VCRU)' in the unit name is stripped from the position label."""
    positions = _extract_positions_from_text(
        "Usman Nuhu",
        "FCT Police Command has appointed CSP Nuhu Usman as Commander of the newly established Violent Crime Response Unit (VCRU).",
        "FCT Police appoint CSP Nuhu Usman as VCRU Commander",
    )
    assert positions == ["Police Commander of The Violent Crime Response Unit"]


def test_bola_mourning_pages_do_not_mark_subject_deceased_or_keep_unrelated_linkedin():
    """Condolence pages should not flip the mourner to deceased or attach unrelated assistant profiles."""
    ranked_results = [
        StubResult(
            title="President Tinubu Mourns Ebun Oyagbola",
            text=(
                "President Bola Ahmed Tinubu mourns former minister Ebun Oyagbola and sends condolences "
                "to her family."
            ),
            url="https://statehouse.gov.ng/press-releases/president-tinubu-mourns-ebun-oyagbola/",
            published_date="2025-10-25",
        ),
        StubResult(
            title="Yussuf Olatunji Kelani | Special Assistant to President Bola Ahmed Tinubu on Climate Change Matters",
            text="Special Assistant to President Bola Ahmed Tinubu on climate change matters.",
            url="https://linkedin.com/in/yussuf-olatunji-kelani-121aa5119",
            published_date="2025-10-24",
        ),
    ]

    normalized = normalize_pep_profile({
        "name": "Bola Ahmed Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": [],
        "previous_positions": ["Senator", "Governor"],
        "titles": ["President"],
        "reason": [
            "Bola Ahmed Tinubu personally holds or held public office: President.",
            "Bola Ahmed Tinubu is a known associate of Shettima, .",
        ],
        "alive_or_deceased": {"status": "Alive", "date_of_death": ""},
    }, "Bola Ahmed Tinubu", ranked_results, "NG")

    assert normalized["alive_or_deceased"]["status"] == "Alive"
    assert normalized["current_positions"] == ["President of the Federal Republic of Nigeria"]
    assert not normalized["additional_information"]["linkedin_profile"]
    assert all("associate of" not in reason.lower() for reason in normalized["reason"])


def test_christopher_relationship_and_deceased_status_can_be_recovered_from_obituary_style_page():
    """A sibling-of-PEP obituary page should produce association and deceased status."""
    ranked_results = [
        StubResult(
            title="Christopher Inalegwu: Commissioner's Brother Shot Dead",
            text=(
                "Christopher Inalegwu, elder brother of the state's commissioner of information, "
                "Michael Inalegwu, was shot dead in Benue on 24 February 2026."
            ),
            url="https://news.example.com/christopher-inalegwu-shot-dead",
            published_date="2026-02-24",
        ),
    ]

    normalized = normalize_pep_profile({
        "name": "Christopher Inalegwu",
        "is_pep": False,
        "pep_level": "Not Applicable",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["No clear evidence of a PEP match found in the search results"],
    }, "Christopher Inalegwu", ranked_results, "NG")

    assert normalized["pep_association"] is True
    assert "Michael Inalegwu" in normalized["basis_for_pep_association"]
    assert normalized["alive_or_deceased"]["status"] == "Deceased"
    assert normalized["links"] == ["https://news.example.com/christopher-inalegwu-shot-dead"]


def test_adverse_candidates_can_be_recovered_from_pep_evidence_when_dedicated_adverse_lane_is_empty():
    """Clearly adverse PEP-side evidence can seed the adverse normalizer when adverse retrieval misses."""
    ranked_pep_results = [
        StubResult(
            title="Police Dismiss ASP Nuhu Usman, Others Over Extrajudicial Killing of Mene Ogidi",
            text=(
                "The Nigeria Police Force has ordered the immediate dismissal of ASP Nuhu Usman "
                "and other officers implicated in the extrajudicial killing of an unarmed civilian."
            ),
            url="https://www.thisdaylive.com/2026/04/29/police-dismiss-asp-nuhu-usman-others-over-extrajudicial-killing-of-mene-ogidi/",
            published_date="2026-04-29",
        ),
    ]

    recovered = _recover_adverse_from_pep_evidence("Usman Nuhu", ranked_pep_results, "NG")
    ranked_adverse = rank_adverse_results("Usman Nuhu", recovered, "NG")
    normalized = normalize_adverse_profile(
        {"query": "Usman Nuhu", "media": [], "weighted_score": 0, "reason": "", "status": "No Significant Adverse Media"},
        "Usman Nuhu",
        ranked_adverse,
        "NG",
    )

    assert ranked_adverse
    assert normalized["status"] == "Potential High Risk"
    assert normalized["total"] >= 1
    assert "extrajudicial killing" in normalized["media"][0]["headline"].lower()


def test_profile_page_with_extra_third_name_token_does_not_pollute_christopher_identity():
    """A LinkedIn profile for 'Christopher Inalegwu Audu' should not be treated as the screened Christopher."""
    ranked_results = [
        StubResult(
            title="Christopher Inalegwu Audu",
            text="Engineering profile for Christopher Inalegwu Audu in Lagos State.",
            url="https://linkedin.com/in/engr-christopher-inalegwu-audu-37548a144",
            published_date="2026-01-04",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Christopher Inalegwu",
        "middle_name": "Inalegwu Audu",
        "other_names": ["Engr. Christopher Inalegwu Audu"],
        "is_pep": False,
        "pep_level": "Not Applicable",
        "current_positions": [],
        "previous_positions": [],
        "titles": [],
        "reason": ["No clear evidence of a PEP match found in the search results"],
    }, "Christopher Inalegwu", ranked_results, "NG")

    assert normalized["middle_name"] == ""
    assert normalized["other_names"] == []
    assert normalized["links"] == []
    assert normalized["additional_information"]["linkedin_profile"] == {}


def test_nuhu_admin_finance_profile_does_not_survive_as_title_or_education():
    """A profile for a longer-name Nuhu variant should not create admin-finance titles or education."""
    ranked_results = [
        StubResult(
            title="Admin and Finance",
            text=(
                "Nuhu Usman Reme serves as Director Admin and Finance. He attended Government Science Secondary School "
                "and Ahmadu Bello University."
            ),
            url="https://www.gmchma.gm.gov.ng/profiles/admin-and-finance",
            published_date="2026-02-01",
        ),
        StubResult(
            title="FCT CP appoints CSP Nuhu Usman as VCRU Commander",
            text="The Commissioner of Police appointed CSP Nuhu Usman as commander of the Violent Crime Response Unit.",
            url="https://wbnmedia.com/fct-police-appoint-csp-nuhu-usman-as-vcru-commander-emphasise-professionalism/",
            published_date="2026-03-01",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Nuhu Usman",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["Police Commander of The Violent Crime Response Unit"],
        "previous_positions": [],
        "titles": ["ASP", "Director Admin and Finance"],
        "education": [
            {
                "degree": "Bachelor",
                "institution": "Government Science Secondary School",
                "source": "https://www.gmchma.gm.gov.ng/profiles/admin-and-finance",
            }
        ],
        "reason": ["nuhu usman personally holds or held public office: Director Admin and Finance."],
    }, "Nuhu Usman", ranked_results, "NG")

    assert normalized["current_positions"] == ["Police Commander of The Violent Crime Response Unit"]
    assert normalized["titles"] == ["ASP"]
    assert normalized["education"] == []
    assert normalized["reason"] == ["Holds the position of Police Commander of The Violent Crime Response Unit"]


def test_tinubu_condolence_pages_do_not_supply_education_or_stale_age():
    """Condolence/death pages should not leak education, and age should be recomputed sanely from DOB."""
    ranked_results = [
        StubResult(
            title="President Tinubu Condoles with Dr Tunji Olowolafe on the Passing of His Wife",
            text=(
                "President Bola Ahmed Tinubu condoles with Dr Tunji Olowolafe on the passing of his wife. "
                "The family described her as a graduate of the University of Lagos."
            ),
            url="https://statehouse.gov.ng/press-releases/president-tinubu-condoles-with-dr-tunji-olowolafe-on-the-passing-of-his-wife/",
            published_date="2025-07-18",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Bola Ahmed Tinubu",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["President of the Federal Republic of Nigeria"],
        "previous_positions": [],
        "titles": ["President"],
        "date_of_birth": "29 March 1952",
        "age": {"value": "49", "confidence": "Medium"},
        "education": [
            {
                "degree": "Diploma",
                "institution": "Not specified",
                "source": "https://statehouse.gov.ng/press-releases/president-tinubu-condoles-with-dr-tunji-olowolafe-on-the-passing-of-his-wife/",
            }
        ],
        "reason": ["Bola Ahmed Tinubu personally holds or held public office: President."],
    }, "Bola Ahmed Tinubu", ranked_results, "NG")

    assert normalized["education"] == []
    assert int(normalized["age"]["value"]) >= 73
    assert normalized["current_positions"] == ["President of the Federal Republic of Nigeria"]


def test_soft_biography_allegation_line_does_not_become_adverse_media():
    """A generic profile piece that only notes denied allegations should not survive the adverse gate."""
    ranked_results = [
        {
            "title": "Bola Tinubu - the 'godfather' who has been sworn in as Nigeria's president",
            "url": "https://www.bbc.com/news/world-africa-profile-tinubu",
            "published_date": "2023-05-29",
            "highlights": ["There are also allegations of corruption against Mr Tinubu, which he denies."],
            "text": "There are also allegations of corruption against Mr Tinubu, which he denies.",
            "score": 0.8,
        }
    ]
    normalized = normalize_adverse_profile(
        {
            "query": "bola tinubu",
            "total": 1,
            "media": [
                {
                    "headline": "Bola Tinubu - the 'godfather' who has been sworn in as Nigeria's president",
                    "excerpt": "There are also allegations of corruption against Mr Tinubu, which he denies.",
                    "score": 0.8,
                    "tags": [["Corruption", 8]],
                    "persons": ["Bola Tinubu"],
                }
            ],
            "weighted_score": 94,
            "reason": "Bola Tinubu - the 'godfather' who has been sworn in as Nigeria's president",
            "status": "Potential High Risk",
        },
        "bola tinubu",
        ranked_results,
        "NG",
    )

    assert normalized["status"] == "No Significant Adverse Media"


def test_subject_ordering_probe_of_others_does_not_become_adverse_media():
    """A subject ordering a probe into others should not be treated as the adverse actor."""
    profile = {
        "query": "John Mahama",
        "media": [
            {
                "date": "2025-04-01T20:21:39.000Z",
                "source": "https://www.pulse.com.gh/articles/news/mahama-orders-nib-cid-nacoc-to-probe-minoritys-drug-money-laundering-claims-2025040120213977319",
                "headline": "Mahama orders NIB, CID, NACOC to probe Minority’s drug, money laundering claims | Pulse Ghana",
                "excerpt": "President John Dramani Mahama has directed a full-scale investigation into allegations of suspected drug trafficking and money laundering.",
                "score": 76,
                "inferring": "Negative",
                "tags": [["money laundering", 92], ["investigation", 64], ["drug trafficking", 88]],
                "language": "English",
                "persons": ["John Mahama", "John Dramani Mahama"],
                "organizations": [],
                "country": "",
            }
        ],
        "weighted_score": 100,
        "reason": "Mahama orders probe",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "John Mahama", [], "GH")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_biography_about_crackdown_on_corruption_is_not_subject_adverse_media():
    """A profile mentioning the subject's corruption crackdown should not become adverse media."""
    profile = {
        "query": "Ngozi Okonjo-Iweala",
        "media": [
            {
                "date": "2021-02-05T22:30:00.000Z",
                "source": "https://www.bbc.com/news/world-africa-54903788",
                "headline": "Ngozi Okonjo-Iweala makes history at WTO",
                "excerpt": "But her reforms and especially her crackdown on corruption in the fuel sector, where some powerful importers claimed huge sums of money in subsidies.",
                "score": 82,
                "inferring": "Negative",
                "tags": [["corruption", 82]],
                "language": "English",
                "persons": ["Ngozi Okonjo-Iweala"],
                "organizations": [],
                "country": "",
            }
        ],
        "weighted_score": 100,
        "reason": "Ngozi Okonjo-Iweala makes history at WTO",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "Ngozi Okonjo-Iweala", [], "NG")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_profile_piece_about_facing_down_corruption_is_not_subject_adverse_media():
    """A profile praising the subject for confronting corruption should not become adverse media."""
    profile = {
        "query": "Ngozi Okonjo-Iweala",
        "media": [
            {
                "date": "2021-02-20T20:49:09.000Z",
                "source": "https://www.bbc.co.uk/programmes/m000sgw3",
                "headline": "BBC Radio 4 - Profile, Ngozi Okonjo-Iweala",
                "excerpt": "As Nigeria's finance minister she faced down corruption, as a child she survived the country's civil war.",
                "score": 82,
                "inferring": "Negative",
                "tags": [["corruption", 82]],
                "language": "English",
                "persons": ["Ngozi Okonjo-Iweala"],
                "organizations": [],
                "country": "NG",
            }
        ],
        "weighted_score": 100,
        "reason": "BBC Radio 4 - Profile, Ngozi Okonjo-Iweala",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "Ngozi Okonjo-Iweala", [], "NG")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_fraud_conference_keynote_is_not_subject_adverse_media():
    """A keynote or conference appearance about fraud should not become adverse media for the speaker."""
    profile = {
        "query": "Ngozi Okonjo-Iweala",
        "media": [
            {
                "date": "2025-06-23T22:34:39.000Z",
                "source": "https://www.fraudconferencenews.com/home/ngozi-okonjo-iweala-36th-annual-acfe-global-fraud-conference",
                "headline": "Ngozi Okonjo-Iweala's Keynote Address at the ACFE Global Fraud Conference — Fraud Conference News",
                "excerpt": "How fraud and corruption corrode every level of society was Dr. Ngozi Okonjo-Iweala’s message to conference attendees.",
                "score": 83,
                "inferring": "Negative",
                "tags": [["fraud", 84], ["corruption", 82]],
                "language": "English",
                "persons": ["Ngozi Okonjo-Iweala"],
                "organizations": [],
                "country": "NG",
            }
        ],
        "weighted_score": 100,
        "reason": "conference keynote",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "Ngozi Okonjo-Iweala", [], "NG")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_subject_warning_public_about_fraud_scheme_is_not_subject_adverse_media():
    """A subject raising alarm about a fraud scheme should not become the adverse actor."""
    profile = {
        "query": "Ngozi Okonjo-Iweala",
        "media": [
            {
                "date": "2026-02-11T11:36:01.000Z",
                "source": "https://nporeports.com/okonjo-iweala-raises-alarm-over-fake-video-promoting-fraudulent-investment-scheme-to-nigerians/",
                "headline": "Okonjo-Iweala Raises Alarm over Fake Video Promoting Fraudulent Investment Scheme to Nigerians - NPO Reports",
                "excerpt": "The World Trade Organisation Director-General, Ngozi Okonjo-Iweala, has raised alarm over a fake video promoting a fraudulent investment scheme to Nigerians.",
                "score": 84,
                "inferring": "Negative",
                "tags": [["fraud", 84]],
                "language": "English",
                "persons": ["Ngozi Okonjo-Iweala"],
                "organizations": [],
                "country": "NG",
            }
        ],
        "weighted_score": 100,
        "reason": "warning about fraud",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "Ngozi Okonjo-Iweala", [], "NG")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_relative_bribery_story_does_not_become_subject_adverse_media():
    """A bribery story about the subject's relative should not attach to the subject."""
    profile = {
        "query": "John Mahama",
        "media": [
            {
                "date": "",
                "source": "",
                "headline": "Airbus bribery saga: Interpol declares Samuel Mahama, 3 others fugitives …orders their arrest",
                "excerpt": "Interpol has declared Samuel Mahama, brother of John Mahama, and 3 others fugitives in the Airbus bribery saga.",
                "score": 0.8,
                "inferring": "Negative",
                "tags": [["Bribery", 8], ["Fugitive", 9]],
                "language": "English",
                "persons": ["John Mahama"],
                "organizations": ["Airbus", "Interpol"],
                "country": "GH",
            }
        ],
        "weighted_score": 84,
        "reason": "relative bribery story",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "John Mahama", [], "GH")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0
    assert normalized["total"] == 0


def test_false_rumour_story_is_not_subject_adverse_media():
    """False-rumour stories about the subject should not count as adverse media."""
    profile = {
        "query": "Tony Elumelu",
        "total": 1,
        "media": [
            {
                "headline": "Three suspects arrested for falsely claiming Tony Elumelu divorces wife",
                "excerpt": "Police arrested three suspects for falsely claiming Tony Elumelu had divorced his wife.",
                "score": 82,
                "tags": [["fraud", 84]],
                "persons": ["Tony Elumelu"],
            }
        ],
        "weighted_score": 82,
        "reason": "False rumour story",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "Tony Elumelu", [], "NG")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_subject_commentary_on_corruption_probe_is_not_adverse_media():
    """Commentary about corruption-probe recoveries should not become adverse on the speaker."""
    profile = {
        "query": "John Mahama",
        "total": 1,
        "media": [
            {
                "headline": "GH₵600 million recovered from corruption probes – Mahama",
                "excerpt": "President John Dramani Mahama said GH₵600 million had been recovered from corruption probes launched by his administration.",
                "score": 82,
                "tags": [["corruption", 82]],
                "persons": ["John Mahama"],
                "country": "GH",
            }
        ],
        "weighted_score": 82,
        "reason": "GH₵600 million recovered from corruption probes – Mahama",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "John Mahama", [], "GH")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_semicolon_aggregation_headline_does_not_make_commentary_adverse():
    """An adverse first clause should not spill into a later commentary clause about the subject."""
    profile = {
        "query": "Tony Elumelu",
        "total": 1,
        "media": [
            {
                "headline": "EFCC arrests Willie Obiano; Tony Elumelu laments increasing poverty, energy crisis",
                "excerpt": "Tony Elumelu lamented increasing poverty and energy crisis while the first clause discussed a separate EFCC arrest.",
                "score": 84,
                "tags": [["fraud", 84]],
                "persons": ["Tony Elumelu"],
                "country": "NG",
            }
        ],
        "weighted_score": 84,
        "reason": "Aggregation headline",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "Tony Elumelu", [], "NG")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_ordered_manhunt_story_is_not_subject_adverse_media():
    """Ordering a manhunt into others should not count as adverse media."""
    profile = {
        "query": "John Mahama",
        "total": 1,
        "media": [
            {
                "headline": "NSA scandal: President Mahama orders manhunt for NSA suspects",
                "excerpt": "President John Dramani Mahama ordered a manhunt and full investigation into the scandal.",
                "score": 76,
                "tags": [["investigation", 64], ["scandal", 58]],
                "persons": ["John Mahama", "John Dramani Mahama"],
            }
        ],
        "weighted_score": 76,
        "reason": "Orders manhunt",
        "status": "Potential High Risk",
    }

    normalized = normalize_adverse_profile(profile, "John Mahama", [], "GH")

    assert normalized["status"] == "No Significant Adverse Media"
    assert normalized["total"] == 0


def test_makinde_relative_death_page_does_not_mark_governor_deceased_or_demote_current_office():
    """A page about the death of Seyi Makinde's relative should not mark Seyi deceased."""
    ranked_results = [
        StubResult(
            title="Governor Seyi Makinde loses elder brother Sunday Makinde",
            text=(
                "Governor Seyi Makinde announced the passing of his elder brother, late Sunday Makinde. "
                "Seyi Makinde currently serves as Governor of Oyo State."
            ),
            url="https://oyostate.example/makinde-loses-brother",
            published_date="2025-08-10",
        ),
        StubResult(
            title="Oyo State Government | MEET GOV. SEYI MAKINDE",
            text="Seyi Makinde currently serves as Governor of Oyo State.",
            url="https://oyostate.gov.ng/meet-gov-seyi-makinde/",
            published_date="2025-08-11",
        ),
    ]
    normalized = normalize_pep_profile({
        "name": "Seyi Makinde",
        "is_pep": True,
        "pep_level": "High Risk (Level 1)",
        "current_positions": ["Governor of Oyo State"],
        "previous_positions": [],
        "reason": [
            "Seyi Makinde Seyi Makinde personally holds or held public office: Governor of Oyo State.",
            "Seyi Makinde Seyi Makinde is the elder brother of Sunday Makinde, .",
        ],
        "alive_or_deceased": {"status": "Alive", "date_of_death": ""},
    }, "Seyi Makinde", ranked_results, "NG")

    assert normalized["alive_or_deceased"]["status"] == "Alive"
    assert normalized["current_positions"] == ["Governor of Oyo State"]
    assert normalized["previous_positions"] == []
    assert all("brother of" not in reason.lower() for reason in normalized["reason"])


def test_relative_death_sentence_does_not_mark_subject_deceased():
    """A relative's death should not flip the subject to deceased."""
    ranked_results = [
        StubResult(
            title="Narendra Modi mourns death of his mother",
            text="Narendra Modi's mother died in Ahmedabad. Prime Minister Narendra Modi visited the family.",
            url="https://example.com/modi-mother-died",
            published_date="2025-08-10",
        )
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Narendra Modi",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "current_positions": ["Prime Minister"],
            "previous_positions": [],
            "reason": ["Holds the position of Prime Minister"],
            "alive_or_deceased": {"status": "Unknown", "date_of_death": ""},
        },
        "Narendra Modi",
        ranked_results,
        "IN",
    )

    assert normalized["alive_or_deceased"]["status"] != "Deceased"


def test_elder_brother_of_commissioner_sentence_promotes_pep_association():
    """An explicit elder-brother-of-commissioner sentence should produce a PEP association."""
    ranked_results = [
        StubResult(
            title="Christopher Inalegwu: Commissioner's Brother Shot Dead on the Farm in Benue",
            text=(
                "Unknown men killed Christopher Inalegwu, the elder brother of the state's commissioner "
                "of information, Michael Inalegwu, in Benue."
            ),
            url="https://news.example.com/christopher-inalegwu-shot-dead",
            published_date="2022-02-01",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Christopher Inalegwu",
            "is_pep": False,
            "pep_level": "Not Applicable",
            "pep_association": False,
            "basis_for_pep_association": "",
            "current_positions": [],
            "previous_positions": [],
            "titles": [],
            "reason": ["No clear evidence of a PEP match found in the search results"],
        },
        "Christopher Inalegwu",
        ranked_results,
        "NG",
    )

    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert "Michael Inalegwu" in normalized["basis_for_pep_association"]
    assert "brother of" in normalized["reason"][0].lower()


def test_natasha_wiki_style_senator_sentence_recovers_direct_pep():
    """A senator biography sentence should recover a direct PEP match without needing the LLM to say it."""
    ranked_results = [
        StubResult(
            title="Natasha Akpoti - Wikipedia",
            text=(
                "Natasha Hadiza Akpoti is a Nigerian politician and lawyer who serves as a member of the 10th Nigeria "
                "National Assembly representing Kogi Central Senatorial District since 2023. "
                "She is the first elected female senator in Kogi State."
            ),
            url="https://en.wikipedia.org/wiki/Natasha_Akpoti",
            published_date="2026-05-01",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Natasha Akpoti",
            "is_pep": False,
            "pep_level": "Not Applicable",
            "current_positions": [],
            "previous_positions": [],
            "titles": [],
            "reason": ["No clear evidence of a PEP match found in the search results"],
        },
        "Natasha Akpoti",
        ranked_results,
        "NG",
    )

    assert normalized["is_pep"] is True
    assert "Senator" in normalized["current_positions"]
    assert normalized["pep_level"] != "Not Applicable"


def test_bola_tinubu_current_president_beats_previous_governor_sentence():
    """Current-president wording should win over former-governor biography text for Bola Tinubu."""
    ranked_results = [
        StubResult(
            title="Bola Tinubu",
            text=(
                "Asiwaju Bola Ahmed Adekunle Tinubu GCFR (born 29 March 1952) is a Nigerian politician serving as the "
                "16th and current president of Nigeria since 2023. He previously served as the governor of Lagos State "
                "from 1999 to 2007 and senator for Lagos West in the Third Republic."
            ),
            url="https://en.wikipedia.org/wiki/Tinubu",
            published_date="2026-03-28",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Bola Tinubu",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "current_positions": [],
            "previous_positions": [],
            "titles": ["Asiwaju"],
            "reason": [],
        },
        "Bola Tinubu",
        ranked_results,
        "NG",
    )

    assert normalized["current_positions"] == ["President of the Federal Republic of Nigeria"]
    assert "Governor" in normalized["previous_positions"]
    assert normalized["date_of_birth"] == "1952-03-29"


def test_private_sector_president_title_does_not_create_direct_pep():
    """Corporate presidency should not become a direct public office."""
    normalized = normalize_pep_profile(
        {
            "name": "Aliko Dangote",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "current_positions": ["President of the Dangote Group"],
            "previous_positions": [],
            "reason": ["Holds the position of President of the Dangote Group"],
        },
        "Aliko Dangote",
        [],
        "NG",
    )

    assert normalized["is_pep"] is False
    assert normalized["pep_level"] == "Not Applicable"
    assert normalized["current_positions"] == []


def test_spouse_reason_without_direct_office_is_not_upgraded_to_direct_pep():
    """Spouse association should beat unsupported office leakage."""
    normalized = normalize_pep_profile(
        {
            "name": "Michelle Obama",
            "_classified": True,
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "pep_association": False,
            "basis_for_pep_association": "",
            "current_positions": ["President of the United States", "Vice President"],
            "previous_positions": [],
            "organisation_or_party": "United States Government",
            "reason": ["Michelle Obama is the spouse of Barack Obama, President of the United States."],
            "links": [],
        },
        "Michelle Obama",
        [],
        "US",
    )

    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert normalized["current_positions"] == []
    assert "spouse of Barack Obama" in normalized["basis_for_pep_association"]


def test_classifier_family_association_is_preserved_even_without_evidence_pack_relatives():
    """A classified family association should not be erased during normalization."""
    normalized = normalize_pep_profile(
        {
            "name": "Hunter Biden",
            "_classified": True,
            "_classifier_category": "family_rca",
            "is_pep": False,
            "pep_level": "High Risk (Level 2)",
            "pep_association": True,
            "basis_for_pep_association": "child of Joe Biden, President",
            "current_positions": [],
            "previous_positions": [],
            "reason": ["Hunter Biden is the child of Joe Biden, President."],
            "country": "US",
        },
        "Hunter Biden",
        [],
        "US",
    )

    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert normalized["basis_for_pep_association"] == "child of Joe Biden, President"
    assert normalized["country"] == "US"


def test_family_classifier_does_not_keep_leaked_high_office_positions():
    """Family RCA outputs must not retain rescued high office labels as the subject's own office."""
    normalized = normalize_pep_profile(
        {
            "name": "Tomisin Abimbola Adeniyi",
            "_classified": True,
            "_classifier_category": "family_rca",
            "is_pep": False,
            "pep_level": "High Risk (Level 2)",
            "pep_association": True,
            "basis_for_pep_association": "child of Ola Adeniji, Special Assistant to the President of Nigeria",
            "current_positions": [
                "President of the Federal Republic of Nigeria",
                "President of the Nigeria",
            ],
            "previous_positions": [],
            "organisation_or_party": "Federal Republic of Nigeria",
            "reason": [
                "Tomisin Abimbola Adeniyi is the child of Ola Adeniji, Special Assistant to the President of Nigeria."
            ],
            "country": "NG",
        },
        "Tomisin Abimbola Adeniyi",
        [],
        "NG",
    )

    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is True
    assert normalized["current_positions"] == []
    assert normalized["organisation_or_party"] == ""
    assert normalized["pep_level"] == "High Risk (Level 2)"


def test_first_lady_position_infers_non_na_pep_level():
    """First Lady roles should map to a real PEP level instead of Not Applicable."""
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "_classifier_category": "direct",
            "name": "Tamunominini Olufunke Makinde",
            "is_pep": True,
            "pep_level": "Not Applicable",
            "pep_association": False,
            "basis_for_pep_association": "",
            "current_positions": ["First Lady of Oyo State"],
            "previous_positions": [],
            "reason": [
                "Tamunominini Olufunke Makinde personally holds or held public office: First Lady of Oyo State."
            ],
            "country": "NG",
        },
        "Tamunominini Olufunke Makinde",
        [],
        "NG",
    )

    assert normalized["is_pep"] is True
    assert normalized["pep_level"] != "Not Applicable"


def test_wrong_person_reason_text_does_not_count_as_direct_identity_support():
    """A classifier's self-affirming reason should not rescue a wrong-person direct PEP match."""
    ranked_results = [
        StubResult(
            title="Oyo State Government | MEET GOV. SEYI MAKINDE",
            text="Seyi Makinde currently serves as Governor of Oyo State.",
            url="https://oyostate.gov.ng/meet-gov-seyi-makinde/",
            published_date="2026-01-28",
        ),
        StubResult(
            title="Oluwaseyi Abiodun Makinde biography",
            text="Seyi Makinde is the Executive Governor of Oyo State.",
            url="https://example.com/seyi-makinde-biography",
            published_date="2026-01-27",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "_classifier_category": "direct",
            "name": "Feyi Makinde",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "pep_association": False,
            "basis_for_pep_association": "",
            "current_positions": ["Executive Governor of Oyo"],
            "previous_positions": [],
            "other_names": ["Seyi Makinde"],
            "reason": [
                "Feyi Makinde personally holds or held public office: Executive Governor of Oyo."
            ],
            "country": "NG",
        },
        "Feyi Makinde",
        ranked_results,
        "NG",
    )

    assert normalized["is_pep"] is False
    assert normalized["pep_association"] is False
    assert normalized["current_positions"] == []
    assert "Seyi Makinde" not in normalized["other_names"]
    assert "_classifier_category" not in normalized


def test_tag_page_does_not_keep_classified_direct_pep_without_office_evidence():
    """A tag/archive page naming the subject is not enough to keep a classifier direct-PEP office."""
    ranked_results = [
        StubResult(
            title="Feyi Makinde - Punch Tags",
            text="Latest updates mentioning Feyi Makinde.",
            url="https://punchng.com/tags/feyi-makinde/",
            published_date="2025-12-31",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "_classifier_category": "direct",
            "name": "Feyi Makinde",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "pep_association": False,
            "basis_for_pep_association": "",
            "organisation_or_party": "Government of Oyo State",
            "current_positions": ["Executive Governor of Oyo"],
            "previous_positions": [],
            "reason": [
                "Feyi Makinde personally holds or held public office: Executive Governor of Oyo."
            ],
            "country": "NG",
        },
        "Feyi Makinde",
        ranked_results,
        "NG",
    )

    assert normalized["is_pep"] is False
    assert normalized["current_positions"] == []
    assert normalized["pep_level"] == "Not Applicable"
    assert "_classifier_category" not in normalized


def test_first_lady_pages_do_not_leak_presidency_onto_michelle_obama():
    """Nearby Barack Obama presidency mentions should not be assigned to Michelle Obama."""
    ranked_results = [
        StubResult(
            title="The Obamas",
            text=(
                "President Barack Obama served as the 44th President of the United States from 2009 to 2017. "
                "Michelle Obama served as First Lady of the United States from 2009 to 2017."
            ),
            url="https://example.com/the-obamas",
            published_date="2024-01-01",
        ),
        StubResult(
            title="First Lady Michelle Obama",
            text="First Lady Michelle Obama served as First Lady of the United States from 2009 to 2017.",
            url="https://example.com/michelle-obama",
            published_date="2024-01-02",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "_classifier_category": "direct",
            "name": "Michelle Obama",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "pep_association": False,
            "basis_for_pep_association": "",
            "current_positions": ["First Lady of the United States"],
            "previous_positions": [],
            "reason": ["Michelle Obama personally holds or held public office: First Lady of the United States."],
            "country": "US",
        },
        "Michelle Obama",
        ranked_results,
        "US",
    )

    assert "President of the United States" not in normalized["current_positions"]


def test_biography_page_outranks_mourning_page_for_pep_ranking():
    """Mourning/obituary pages should not outrank a real biography page for the same public official."""
    ranked = rank_pep_results(
        "Bola Ahmed Tinubu",
        [
            StubResult(
                title="Bola Tinubu loses first son",
                text="National leader Bola Tinubu loses first son as leaders condole with the family.",
                url="https://example.com/tinubu-loses-son",
                published_date="2026-02-16",
            ),
            StubResult(
                title="State House | Bola Ahmed Tinubu",
                text="Bola Ahmed Tinubu currently serves as President of the Federal Republic of Nigeria.",
                url="https://statehouse.gov.ng/team/bola-ahmed-tinubu/",
                published_date="2026-02-15",
            ),
        ],
        "NG",
        limit=2,
    )

    assert ranked[0].url == "https://statehouse.gov.ng/team/bola-ahmed-tinubu/"


def test_overlong_president_label_is_clipped_to_clean_country_label():
    """Trailing party/appositive noise should be clipped off a president label."""
    normalized = normalize_pep_profile(
        {
            "name": "Donald Trump",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "current_positions": ["President of the United States. A Member Of The Republican Party"],
            "previous_positions": [],
            "titles": [],
            "reason": ["Donald Trump personally holds or held public office: 47th President of the United States."],
        },
        "Donald Trump",
        [],
        "US",
    )

    assert normalized["current_positions"] == ["President of the United States"]


def test_dict_links_do_not_crash_country_inference():
    """Country inference must tolerate dict-shaped links from model output."""
    normalized = normalize_pep_profile(
        {
            "name": "Christine Lagarde",
            "is_pep": True,
            "pep_level": "High Risk (Level 2)",
            "current_positions": ["President of the European Commission"],
            "previous_positions": [],
            "reason": ["Holds the position of President of the European Commission"],
            "links": [{"url": "https://example.fr/christine-lagarde"}],
        },
        "Christine Lagarde",
        [],
        "",
    )

    assert normalized["name"] == "Christine Lagarde"


def test_explicit_country_context_beats_conflicting_inferred_country():
    """Evidence-country drift should not override explicit caller or model country context."""
    ranked_results = [
        StubResult(
            title="Hunter Biden joins board of Chinese investment firm",
            text="Hunter Biden later joined a Chinese private equity firm while his father was vice president.",
            url="https://example.com/hunter-biden-china",
            published_date="2024-11-29",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Hunter Biden",
            "_classified": True,
            "_classifier_category": "family_rca",
            "is_pep": False,
            "pep_level": "High Risk (Level 2)",
            "pep_association": True,
            "basis_for_pep_association": "child of Joe Biden, President",
            "current_positions": [],
            "previous_positions": [],
            "reason": ["Hunter Biden is the child of Joe Biden, President."],
            "country": "US",
        },
        "Hunter Biden",
        ranked_results,
        "US",
    )

    assert normalized["country"] == "US"


def test_hyphenated_surname_biography_page_is_not_rejected_as_profile_mismatch():
    """Hyphenated surnames should not trip the two-token profile-mismatch guard."""
    ranked_results = [
        StubResult(
            title="Biography – Dr Ngozi Okonjo-Iweala",
            text=(
                "Ngozi Okonjo-Iweala is the Director-General of the World Trade Organization (WTO), "
                "the first woman and first African to hold the position."
            ),
            url="https://ngoziokonjoiweala.org/biography-2/",
            published_date="2024-11-29",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Ngozi Okonjo-Iweala",
            "is_pep": False,
            "pep_level": "Not Applicable",
            "current_positions": [],
            "previous_positions": [],
            "titles": [],
            "reason": ["No clear evidence of a PEP match found in the search results"],
        },
        "Ngozi Okonjo-Iweala",
        ranked_results,
        "NG",
    )

    assert normalized["is_pep"] is True
    assert [value.lower() for value in normalized["current_positions"]] == ["director-general of the world trade organization"]


def test_hyphenated_surname_biography_can_rescue_false_negative_classifier_path():
    """A classified false negative should still be rescued from strong DG evidence."""
    ranked_results = [
        StubResult(
            title="Biography - Dr Ngozi Okonjo-Iweala",
            text=(
                "Ngozi Okonjo-Iweala is the Director-General of the World Trade Organization (WTO), "
                "the first woman and first African to hold the position."
            ),
            url="https://ngoziokonjoiweala.org/biography-2/",
            published_date="2024-11-29",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "name": "Ngozi Okonjo-Iweala",
            "is_pep": False,
            "pep_level": "Not Applicable",
            "pep_association": False,
            "basis_for_pep_association": "",
            "current_positions": [],
            "previous_positions": [],
            "titles": [],
            "reason": ["No clear evidence of a PEP match found in the search results"],
        },
        "Ngozi Okonjo-Iweala",
        ranked_results,
        "NG",
    )

    assert normalized["is_pep"] is True
    assert normalized["pep_level"] == "High Risk (Level 2)"
    assert [value.lower() for value in normalized["current_positions"]] == ["director-general of the world trade organization"]


def test_unrelated_appointment_sentence_does_not_make_director_general_role_speculative():
    """A separate appointment sentence should not suppress a supported DG role."""
    ranked_results = [
        StubResult(
            title="Biography - Dr Ngozi Okonjo-Iweala",
            text=(
                "Ngozi Okonjo-Iweala is the Director-General of the World Trade Organization. "
                "She was appointed as African Union Special Envoy to mobilise support."
            ),
            url="https://ngoziokonjoiweala.org/biography-2/",
            published_date="2024-11-29",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "_classified": True,
            "name": "Ngozi Okonjo-Iweala",
            "is_pep": True,
            "pep_level": "High Risk (Level 2)",
            "pep_association": False,
            "basis_for_pep_association": "",
            "current_positions": ["Director-General of the World Trade Organization"],
            "previous_positions": [],
            "titles": [],
            "reason": ["Ngozi Okonjo-Iweala personally holds or held public office: Director-General of the World Trade Organization."],
        },
        "Ngozi Okonjo-Iweala",
        ranked_results,
        "NG",
    )

    assert normalized["is_pep"] is True
    assert [value.lower() for value in normalized["current_positions"]] == ["director-general of the world trade organization"]


def test_reason_president_fallback_does_not_turn_us_president_into_nigeria_president():
    """Reason parsing must not map a U.S. president to Nigeria when the country is explicit."""
    normalized = normalize_pep_profile(
        {
            "name": "Donald Trump",
            "is_pep": True,
            "pep_level": "High Risk (Level 1)",
            "current_positions": [],
            "previous_positions": [],
            "titles": [],
            "reason": ["Donald Trump personally holds or held public office: President of the United States."],
        },
        "Donald Trump",
        [],
        "US",
    )

    assert normalized["current_positions"] == ["President of the United States"]


def test_president_elect_campaign_language_does_not_create_current_presidency():
    """Election or president-elect coverage should not mint a current presidency."""
    ranked_results = [
        StubResult(
            title="Peter Obi: Nigeria presidential candidate profile",
            text=(
                "Peter Obi is a former governor of Anambra State and presidential candidate "
                "who ran in the 2023 election. Supporters discussed whether Obi could become president."
            ),
            url="https://example.com/peter-obi-profile",
            published_date="2023-03-02",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Peter Obi",
            "is_pep": False,
            "pep_level": "Not Applicable",
            "current_positions": [],
            "previous_positions": [],
            "titles": [],
            "reason": ["No clear evidence of a PEP match found in the search results"],
        },
        "Peter Obi",
        ranked_results,
        "NG",
    )

    assert "President of the Federal Republic of Nigeria" not in normalized["current_positions"]
    assert "Governor" in normalized["previous_positions"]
    assert normalized["reason"] == ["Previously held the position of Governor"]


def test_run_for_position_of_president_language_does_not_create_current_presidency():
    """Running-for-president language should not mint a current presidency."""
    ranked_results = [
        StubResult(
            title="About Peter Obi",
            text=(
                "Peter Obi served as Governor of Anambra State from 2006 to 2014. "
                "On 24 March 2022, Peter Obi declared his intention to run for the position of President of Nigeria."
            ),
            url="https://example.com/about-peter-obi",
            published_date="2024-01-01",
        ),
    ]
    normalized = normalize_pep_profile(
        {
            "name": "Peter Obi",
            "is_pep": False,
            "pep_level": "Not Applicable",
            "current_positions": [],
            "previous_positions": [],
            "titles": [],
            "reason": ["No clear evidence of a PEP match found in the search results"],
        },
        "Peter Obi",
        ranked_results,
        "NG",
    )

    assert "President of the Federal Republic of Nigeria" not in normalized["current_positions"]
    assert "Governor" in normalized["previous_positions"]
