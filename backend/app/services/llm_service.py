"""Prompt construction and payload compaction for LiteLLM structured calls.
 
This module is the interface between the retrieval layer (Exa search results) and
the LLM extraction / classification layer.  It provides two public entry-points:
 
    - analyse_pep()            – Extract PEP facts then classify deterministically.
    - analyse_adverse_media()  – Build a structured adverse-media profile via the LLM.
 
Internal pipeline (PEP path)
-----------------------------
    1. _compact_pep_results()   – Shrink ranked Exa results into a prompt-sized payload.
    2. _extract_pep_facts()     – Ask the LLM to extract raw facts only (no classification).
    3. _classify_pep()          – Apply deterministic classification rules in Python.
    4. Result is stamped ``_classified: True`` so the downstream normaliser knows
       to skip its own re-classification block.
 
Internal pipeline (adverse media path)
---------------------------------------
    1. _compact_adverse_results() – Shrink ranked results into a prompt-sized payload.
    2. analyse_adverse_media()    – Single LLM call to produce the adverse media contract.
 
All LLM calls are routed through :func:`_call_structured_json`, which includes
an automatic JSON-repair retry on malformed responses.
"""
 
import json
import logging
import re
from datetime import date
from typing import Any
 
from backend.app.services.llm_provider import call_llm, parse_json_response
 
logger = logging.getLogger(__name__)
 
# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------
 
# System prompt for the PEP extraction LLM call.
# Intentionally kept separate from the classification logic — the LLM only
# extracts facts; all is_pep / pep_level decisions are made deterministically.
PEP_SYSTEM_PROMPT = """You are a compliance analyst producing structured PEP screening profiles.
 
Your responsibilities:
1. Classify the queried person into exactly one category:
   - DIRECT PEP: personally holds or held a formal public office with legal authority
   - FAMILY RCA: immediate family member of a Direct PEP (no office held personally)
   - ASSOCIATE RCA: known close associate of a PEP (no office held personally)
   - NOT A PEP: no meaningful PEP nexus found
   Only DIRECT PEP sets is_pep=true. FAMILY RCA and ASSOCIATE RCA set is_pep=false
   and pep_association=true. NOT A PEP sets both to false.
2. Extract only evidence supported by the search results.
3. Prefer official government, parliamentary, party, or major news sources.
4. If a field is unknown, return an empty string, empty list, empty object,
   or false as appropriate.
5. Country values must use ISO-2 codes when confidently known.
6. Output only valid JSON matching the requested schema exactly."""
 
# System prompt for the adverse media extraction LLM call.
ADVERSE_MEDIA_SYSTEM_PROMPT = """You are a financial crime analyst producing structured adverse media screening outputs.
 
Your responsibilities:
1. Identify only genuinely negative or risky media items related to the queried person.
2. Ignore neutral biography content unless it clearly supports risk context.
3. Distinguish allegations, investigations, and confirmed findings.
4. Keep the output concise, structured, and evidence based.
5. Output only valid JSON matching the requested schema exactly."""
 
 
# ---------------------------------------------------------------------------
# Position classification constants
# ---------------------------------------------------------------------------
 
# Role keywords that disqualify a position from being a PEP role.
# These describe private-sector, honorary, or civil-society positions that
# do not carry formal public authority under FATF PEP guidelines.
_NON_PEP_ROLES = {
    "entrepreneur", "businessman", "business man", "businesswoman",
    "philanthropist", "investor", "activist", "influencer", "celebrity",
    "musician", "actor", "artist", "model", "media personality",
    "youth leader", "chieftaincy", "traditional", "honorary",
    "brand ambassador", "content creator", "socialite",
}

_PRIVATE_SECTOR_ORG_MARKERS = {
    "group", "plc", "limited", "ltd", "llc", "inc", "corp", "corporation",
    "company", "bank", "holdings", "ventures", "capital", "foundation",
    "university", "college", "school", "hotel", "resort", "club",
}
 
# Keywords that signal a formal governmental, judicial, military, or
# legislative position. At least one must be present for a position to qualify
# as a PEP role under our classification rules.
_GOVERNMENTAL_SIGNALS = {
    "minister", "commissioner", "governor", "senator", "president",
    "director general", "ambassador", "secretary", "chairman local goverment",
    "member of parliament", "mp", "lawmaker", "judge", "justice",
    "general", "admiral", "inspector general", "director",
    "permanent secretary", "special adviser", "coordinator",
    "comptroller", "registrar", "attorney general", "solicitor general",
    "chief of staff", "national security", "vice president",
    "deputy governor", "speaker", "house of representatives",
    "national assembly", "state assembly", "local government chairman",
    "prime minister", "first lady", "federal reserve", "director-general",
    "treasury secretary", "european commission",
}
 
 
# ---------------------------------------------------------------------------
# Position normalisation helpers
# ---------------------------------------------------------------------------
 
def _position_text(position: Any) -> str:
    """Normalise a model-produced position payload into a single comparable string.
 
    Handles two shapes of position payload:
        - A dict with ``title`` and/or ``organisation``/``organization`` keys.
        - A plain string.
 
    Args:
        position: Raw position value from the LLM extractor output.
 
    Returns:
        A clean, stripped position string suitable for keyword matching.
 
    Examples:
        >>> _position_text({"title": "Governor", "organisation": "Lagos State"})
        'Governor of Lagos State'
        >>> _position_text("Senator")
        'Senator'
    """
    if isinstance(position, dict):
        title = str(position.get("title", "") or "").strip()
        organisation = str(
            position.get("organisation") or position.get("organization") or ""
        ).strip()
        if title and organisation:
            return f"{title} of {organisation}".strip()
        return title or organisation
    return str(position or "").strip()
 
 
def _is_governmental_position(position: Any) -> bool:
    """Return ``True`` only if the position string describes a formal public office."""
    lowered = _position_text(position).lower()
    if not lowered:
        return False
    if any(role in lowered for role in _NON_PEP_ROLES):
        return False
    if _looks_like_private_sector_position(lowered):
        return False
    return any(signal in lowered for signal in _GOVERNMENTAL_SIGNALS)


def _looks_like_private_sector_position(lowered: str) -> bool:
    """Return ``True`` when a title belongs to a private rather than public body."""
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
        "public corporation",
        "government-owned corporation",
        "state-owned corporation",
    )
    if any(marker in lowered for marker in public_exceptions):
        return False
    return any(marker in lowered for marker in _PRIVATE_SECTOR_ORG_MARKERS)


# ---------------------------------------------------------------------------
# Relative validation helper
# ---------------------------------------------------------------------------
 
def _validate_relatives(
    relatives: list[dict[str, Any]],
    subject_dob: str,
) -> list[dict[str, Any]]:
    """Drop relatives whose stated relationship is directionally impossible given the subject's DOB.
 
    Specifically, if the subject was born after 1960 and a relative is described
    as "father", "mother", or "parent", the claim is almost certainly an LLM
    hallucination or a reversed relationship (the relative is actually the
    subject's child, not their parent). Such entries are dropped with a debug log.
 
    Args:
        relatives:   List of relative dicts from the LLM extractor, each expected
                     to have at least ``name``, ``relationship``, and ``position`` keys.
        subject_dob: The subject's date-of-birth as an ISO 8601 string (may be empty).
 
    Returns:
        Filtered list of relative dicts with directionally impossible entries removed.
    """
    validated = []
    for rel in relatives:
        relationship = rel.get("relationship", "").lower()
        if subject_dob and any(r in relationship for r in ["father", "mother", "parent"]):
            try:
                born = date.fromisoformat(subject_dob)
                # A subject born after 1960 is almost certainly too young to have
                # a senior PEP as their parent — flag as a reversed relationship.
                if born.year > 1960:
                    logger.debug(
                        "Dropping inverted relative claim: %s is '%s' of %s",
                        rel.get("name"),
                        relationship,
                        subject_dob,
                    )
                    continue
            except ValueError:
                pass  # Malformed DOB — keep the relative to avoid false negatives
        validated.append(rel)
    return validated
 
 
# ---------------------------------------------------------------------------
# Age computation helper
# ---------------------------------------------------------------------------
 
def _compute_age(dob: str) -> tuple[str, str]:
    """Compute the current age from an ISO 8601 date string.
 
    Args:
        dob: Date-of-birth string in ISO 8601 format (YYYY-MM-DD).
             Returns low-confidence empty values when blank or malformed.
 
    Returns:
        A ``(age_string, confidence)`` tuple where:
            - ``age_string`` is the computed age as a string, or ``""`` on failure.
            - ``confidence`` is ``"High"`` on success, ``"Low"`` on failure.
    """
    if not dob:
        return "", "Low"
    try:
        born = date.fromisoformat(dob)
        today = date.today()
        age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        return str(age), "High"
    except ValueError:
        return "", "Low"


def _relationship_from_query_perspective(relationship: str, gender: dict[str, Any] | Any) -> str:
    """Convert a relative's relationship-to-query into query-to-relative wording."""
    relation = str(relationship or "").strip().lower()
    gender_value = ""
    if isinstance(gender, dict):
        gender_value = str(gender.get("value", "") or "").strip().lower()
    inverse = {
        "father": "son" if gender_value == "male" else "daughter" if gender_value == "female" else "child",
        "mother": "son" if gender_value == "male" else "daughter" if gender_value == "female" else "child",
        "son": "parent",
        "daughter": "parent",
        "brother": "sibling",
        "sister": "sibling",
        "husband": "spouse",
        "wife": "spouse",
        "spouse": "spouse",
        "grandson": "grandparent",
        "granddaughter": "grandparent",
        "widow": "spouse",
    }
    return inverse.get(relation, relation or "relative")
 
 
# ---------------------------------------------------------------------------
# Text compaction helpers
# ---------------------------------------------------------------------------
 
def _trim_text(value: str, limit: int = 320) -> str:
    """Clip a text string to ``limit`` characters, appending "..." if truncated.
 
    Keeps prompt token budgets predictable by preventing single evidence
    snippets from dominating the payload.
 
    Args:
        value: Input string (None-safe).
        limit: Maximum character length (default 320).
 
    Returns:
        Original string if within limit, otherwise truncated with "...".
    """
    text = (value or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
 
 
def _headline_fingerprint(value: str) -> str:
    """Create a simple deduplication key for near-identical headlines.
 
    Strips stop-words and punctuation, then takes the first 12 meaningful
    words. Two headlines that differ only in minor phrasing will produce the
    same fingerprint and be deduplicated by :func:`_distinct_items`.
 
    Args:
        value: Headline or title string.
 
    Returns:
        Space-joined string of up to 12 meaningful lowercase words.
    """
    words = [
        word
        for word in re.findall(r"[a-z0-9]+", str(value or "").lower())
        if word not in {"the", "a", "an", "and", "of", "to", "for", "in", "by"}
    ]
    return " ".join(words[:12])
 
 
def _distinct_items(
    items: list[dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    """Keep the first ``max_items`` non-repetitive evidence items in rank order.
 
    Uses :func:`_headline_fingerprint` to detect and skip near-duplicate items.
    Falls back to the ``url`` field when the title is empty.
 
    Args:
        items:     List of compacted evidence item dicts in ranked order.
        max_items: Maximum number of distinct items to return.
 
    Returns:
        Deduplicated list of up to ``max_items`` evidence dicts.
    """
    seen: set[str] = set()
    distinct: list[dict[str, Any]] = []
    for item in items:
        fingerprint = (
            _headline_fingerprint(item.get("title", "")) or item.get("url", "")
        )
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        distinct.append(item)
        if len(distinct) >= max_items:
            break
    return distinct
 
 
def _apply_budget(
    items: list[dict[str, Any]],
    max_chars: int,
) -> list[dict[str, Any]]:
    """Stop adding evidence items once the serialised prompt budget is exhausted.
 
    Counts characters in the JSON-serialised representation of each item and
    stops when adding the next item would exceed ``max_chars``. Always includes
    at least one item to avoid returning an empty payload.
 
    Args:
        items:     List of compacted evidence item dicts.
        max_chars: Maximum total character budget for the serialised payload.
 
    Returns:
        List of evidence dicts that fit within the character budget.
    """
    selected: list[dict[str, Any]] = []
    total = 2  # Account for the surrounding JSON array brackets
    for item in items:
        encoded = json.dumps(item, default=str)
        if selected and total + len(encoded) > max_chars:
            break
        selected.append(item)
        total += len(encoded)
    return selected or items[:1]  # Always return at least one item
 
 
def _compact_pep_results(
    search_results: list[Any],
    max_results: int = 4,
    max_chars: int = 2600,
) -> list[dict[str, Any]]:
    """Shrink PEP evidence into a non-repetitive, budget-bounded prompt payload.
 
    Extracts only the fields the LLM needs (title, URL, published date, first
    highlight), deduplicates by headline fingerprint, then trims to fit within
    the character budget.
 
    Args:
        search_results: Ranked Exa result objects from :func:`search_pep`.
        max_results:    Target number of distinct results to include (default 4).
        max_chars:      Maximum character budget for the serialised payload (default 2600).
 
    Returns:
        List of compacted evidence dicts ready to be embedded in the LLM prompt.
    """
    compacted: list[dict[str, Any]] = []
    for item in search_results[: max_results * 2]:  # Over-fetch before deduplication
        highlights = getattr(item, "highlights", []) or []
        compacted.append(
            {
                "title": _trim_text(getattr(item, "title", ""), 160),
                "url": getattr(item, "url", ""),
                "published_date": str(getattr(item, "published_date", "")),
                # Only the first highlight is included to limit token usage
                "highlights": [_trim_text(str(h), 200) for h in highlights[:1]],
            }
        )
    compacted = _distinct_items(compacted, max_results)
    return _apply_budget(compacted, max_chars)
 
 
def _compact_adverse_results(
    search_results: list[dict[str, Any]],
    max_results: int = 3,
    max_chars: int = 2000,
) -> list[dict[str, Any]]:
    """Shrink adverse evidence while preserving distinct risk signals.
 
    Includes the ``is_credible_source`` flag and Exa score in the payload so
    the LLM can weight credible-source hits more heavily in its output.
 
    Args:
        search_results: Ranked adverse result dicts from :func:`search_adverse_media`.
        max_results:    Target number of distinct results to include (default 3).
        max_chars:      Maximum character budget for the serialised payload (default 2000).
 
    Returns:
        List of compacted adverse evidence dicts ready for the LLM prompt.
    """
    compacted: list[dict[str, Any]] = []
    for item in search_results[: max_results * 3]:  # Over-fetch before deduplication
        highlights = item.get("highlights", []) or []
        compacted.append(
            {
                "title": _trim_text(str(item.get("title", "")), 160),
                "url": item.get("url", ""),
                "published_date": item.get("published_date"),
                "highlights": [_trim_text(str(h), 140) for h in highlights[:1]],
                # Credibility flag helps the LLM prioritise wire-service results
                "is_credible_source": bool(item.get("is_credible_source", False)),
                "score": item.get("score"),
            }
        )
    compacted = _distinct_items(compacted, max_results)
    return _apply_budget(compacted, max_chars)
 
 
# ---------------------------------------------------------------------------
# LLM extraction layer — facts only, no classification decisions
# ---------------------------------------------------------------------------
 
def _extract_pep_facts(
    query: str,
    country: str,
    search_results: list[Any],
    thin_footprint: bool = False,
) -> dict[str, Any]:
    """Ask the LLM to extract raw PEP facts from ranked evidence — no classification.
 
    The LLM is explicitly instructed not to make ``is_pep`` or ``pep_level``
    decisions. It only populates factual fields (positions, relatives, education,
    etc.). All classification logic is handled deterministically by
    :func:`_classify_pep`.
 
    The prompt includes a critical extraction rule: if a position belongs to a
    relative or associate, it must go into ``relatives_who_are_peps`` or
    ``associates_who_are_peps``, not ``personal_positions``. This prevents the
    most common LLM false-positive pattern (attributing a relative's office to
    the subject).
 
    Args:
        query:          The entity name being screened.
        country:        Country context string (ISO-2 or full name).
        search_results: Ranked Exa result objects from :func:`search_pep`.
        thin_footprint: When ``True``, adds a caution note instructing the LLM
                        to only extract what is explicitly stated (guards against
                        hallucination on sparse evidence).
 
    Returns:
        Raw facts dict from the LLM; keys include ``personal_positions``,
        ``relatives_who_are_peps``, ``associates_who_are_peps``, ``date_of_birth``,
        ``education``, etc.
    """
    results_text = json.dumps(
        _compact_pep_results(search_results), indent=2, default=str
    )
 
    thin_note = (
        "Evidence is sparse. Only extract what is explicitly stated."
        if thin_footprint
        else ""
    )
 
    # This system prompt is deliberately minimal — the LLM should act as a
    # fact extractor, not a classifier.
    system_prompt = """You are a data extraction assistant.
Extract only facts that are explicitly stated in the search results.
Do not infer, classify, or make judgement calls.
Output only valid JSON."""
 
    user_prompt = f"""Extract factual information about {query} from the search results below.
{thin_note}
 
CRITICAL EXTRACTION RULE:
{query} may appear in documents alongside relatives or associates who hold public office.
Only extract positions, organisations, and roles that {query} PERSONALLY holds or held.
If a position belongs to a relative or associate, put that person in
`relatives_who_are_peps` or `associates_who_are_peps` instead.
 
QUERY: {query}
COUNTRY HINT: {country or "Unknown"}
 
SEARCH RESULTS:
{results_text}
 
Return this JSON:
{{
  "name": "{query}",
  "gender": {{"value": "<Male|Female|Unknown>", "confidence": "<High|Medium|Low>"}},
  "middle_name": "",
  "date_of_birth": "",
  "aliases": [],
  "other_names": [],
  "titles": [],
  "state": "",
  "country": "",
  "alive_or_deceased": {{"status": "<Alive|Deceased|Unknown>", "date_of_death": ""}},
  "personal_positions": [],
  "personal_organisation": "",
  "relatives_who_are_peps": [
    {{"name": "", "relationship": "", "position": ""}}
  ],
  "associates_who_are_peps": [
    {{"name": "", "relationship": "", "position": ""}}
  ],
  "education": [],
  "links": [],
  "information_recency": "",
  "notable_achievements": [],
  "image": []
}}
 
Rules:
1. `personal_positions` — only formal public offices {query} personally holds or held.
   Do NOT include: entrepreneur, businessman, philanthropist, activist, or any
   private-sector or honorary role. Only government, judicial, military, or
   legislative offices qualify.
2. `personal_organisation` — only the government body {query} personally belongs to.
3. `relatives_who_are_peps` — family members who hold public office.
   The `relationship` field must describe how they relate TO {query}
   (e.g. "father", "mother", "spouse") — never the reverse.
4. `associates_who_are_peps` — non-family associates who hold public office.
5. Use [] for any list with no supported evidence.
6. Return only the JSON. No commentary. No markdown fences."""
 
    return _call_structured_json(system_prompt, user_prompt, max_tokens=1400)
 
 
# ---------------------------------------------------------------------------
# Deterministic classifier — no LLM involvement
# ---------------------------------------------------------------------------
 
def _classify_pep(query: str, facts: dict[str, Any]) -> dict[str, Any]:
    """Apply PEP classification rules deterministically from LLM-extracted facts.
 
    Classification is entirely rule-based — no LLM is involved at this stage.
    This design choice makes the classification auditable, reproducible, and
    immune to LLM hallucination in the decision-making layer.
 
    Classification gate order (first match wins):
        1. Personal office confirmed → ``is_pep=True``, ``pep_association=False``
        2. PEP relative confirmed    → ``is_pep=False``, ``pep_association=True`` (Family RCA)
        3. PEP associate confirmed   → ``is_pep=False``, ``pep_association=True`` (Associate RCA)
        4. No nexus                  → ``is_pep=False``, ``pep_association=False``
 
    The output dict is stamped with ``_classified: True`` so that
    :func:`normalize_pep_profile` (in the normalisation module) knows to
    skip its own re-classification block and trust this result.
 
    Args:
        query: The entity name being screened.
        facts: Raw facts dict from :func:`_extract_pep_facts`.
 
    Returns:
        Fully classified PEP profile dict with ``_classified: True``.
    """
    # Filter extracted positions to confirmed governmental offices only.
    # Non-PEP roles (businessman, philanthropist, etc.) are silently dropped here.
    raw_positions = facts.get("personal_positions") or []
    personal_positions = [
        _position_text(p) for p in raw_positions if _is_governmental_position(p)
    ]
 
    # Validate relative direction using the subject's DOB before using them
    # in classification (drops directionally impossible parent claims).
    dob = facts.get("date_of_birth", "")
    relatives = _validate_relatives(facts.get("relatives_who_are_peps") or [], dob)
    associates = facts.get("associates_who_are_peps") or []
 
    has_personal_office = bool(personal_positions)
    has_pep_relative = bool(relatives)
    has_pep_associate = bool(associates)
 
    # ------------------------------------------------------------------
    # Deterministic classification gate — order matters.
    # A direct office always takes priority over an association.
    # ------------------------------------------------------------------
    if has_personal_office:
        # DIRECT PEP: subject personally holds or held a formal public office.
        is_pep = True
        pep_association = False
        pep_level = "High Risk (Level 1)"
        basis = ""
        organisation = facts.get("personal_organisation", "")
        classifier_category = "direct"

    elif has_pep_relative:
        # FAMILY RCA: subject is an immediate family member of a Direct PEP.
        is_pep = False
        pep_association = True
        pep_level = "High Risk (Level 2)"
        rel = relatives[0]
        basis = (
            f"{_relationship_from_query_perspective(rel.get('relationship', ''), facts.get('gender'))} of "
            f"{rel.get('name', '')}, {rel.get('position', '')}"
        ).strip(", ")
        organisation = ""
        classifier_category = "family_rca"

    elif has_pep_associate:
        # ASSOCIATE RCA: subject is a known close associate of a PEP.
        is_pep = False
        pep_association = True
        pep_level = "Medium Risk (Level 3)"
        assoc = associates[0]
        basis = (
            f"Close associate of {assoc.get('name', '')}, "
            f"{assoc.get('position', '')}"
        ).strip(", ")
        organisation = ""
        classifier_category = "associate_rca"

    else:
        # NOT A PEP: no meaningful PEP nexus found.
        is_pep = False
        pep_association = False
        pep_level = "Not Applicable"
        basis = ""
        organisation = ""
        classifier_category = "not_pep"
 
    # Compute age from DOB if available; confidence is "High" for ISO-date DOBs.
    age_value, age_confidence = _compute_age(dob)
 
    # Build human-readable reason strings from verified facts only.
    # These propagate to the final profile and are visible to compliance reviewers.
    reason: list[str] = []
    if has_personal_office:
        reason.append(
            f"{query} personally holds or held public office: "
            f"{', '.join(personal_positions)}."
        )
    if has_pep_relative:
        for rel in relatives:
            reason.append(
                f"{query} is the {_relationship_from_query_perspective(rel.get('relationship', ''), facts.get('gender'))} of "
                f"{rel.get('name', '')}, {rel.get('position', '')}."
            )
    if has_pep_associate:
        for assoc in associates:
            reason.append(
                f"{query} is a known associate of "
                f"{assoc.get('name', '')}, {assoc.get('position', '')}."
            )
    if not reason:
        reason.append("No PEP nexus identified from available evidence.")
 
    # Flatten relative and associate names for the ``relatives`` field.
    relatives_names = [r.get("name", "") for r in relatives] + [
        a.get("name", "") for a in associates
    ]
 
    return {
        # Sentinel consumed by normalize_pep_profile to skip re-classification.
        "_classified": True,
        "_classifier_category": classifier_category,
 
        # Identity fields
        "name": facts.get("name", query),
        "gender": facts.get("gender", {"value": "Unknown", "confidence": "Low"}),
        "middle_name": facts.get("middle_name", ""),
        "aliases": facts.get("aliases", []),
        "other_names": facts.get("other_names", []),
 
        # Classification outcome
        "is_pep": is_pep,
        "pep_level": pep_level,
        "pep_association": pep_association,
        "basis_for_pep_association": basis,
 
        # Position and organisation fields
        "organisation_or_party": organisation,
        "current_positions": personal_positions if is_pep else [],
        "previous_positions": [],  # Will be resolved by normalize_pep_profile
 
        # Biographic fields
        "date_of_birth": dob,
        "age": {"value": age_value, "confidence": age_confidence},
        "state": facts.get("state", ""),
        "country": facts.get("country", ""),
        "alive_or_deceased": facts.get(
            "alive_or_deceased", {"status": "Unknown", "date_of_death": ""}
        ),
 
        # Relationship fields
        "relatives": relatives_names,
        "associates": [],  # Resolved downstream by normalize_pep_profile
 
        # Supporting fields
        "education": facts.get("education", []),
        "links": facts.get("links", []),
        "titles": facts.get("titles", []),
        "information_recency": facts.get("information_recency", ""),
        "image": facts.get("image", []),
 
        # Human-readable classification explanation
        "reason": reason,
 
        # Additional information (social profiles, achievements)
        "additional_information": {
            "linkedin_profile": {},
            "instagram_profile": {},
            "facebook_profile": {},
            "twitter_profile": {},
            "notable_achievements": facts.get("notable_achievements", []),
        },
    }
 
 
# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
 
def analyse_pep(
    query: str,
    country: str,
    search_results: list[Any],
    thin_footprint: bool = False,
) -> dict[str, Any]:
    """Extract raw PEP facts from evidence, then classify deterministically in code.
 
    This is the main public entry-point for PEP analysis.  It separates
    fact extraction (LLM) from classification (deterministic Python rules)
    to produce auditable, reproducible results.
 
    Args:
        query:          The entity name being screened.
        country:        Country context string used in the LLM prompt.
        search_results: Ranked Exa result objects from :func:`search_pep`.
        thin_footprint: When ``True``, instructs the LLM to be conservative
                        and only extract what is explicitly stated in evidence.
 
    Returns:
        Classified PEP profile dict (with ``_classified: True``) ready to be
        passed to :func:`normalize_pep_profile`.
    """
    facts = _extract_pep_facts(query, country, search_results, thin_footprint)
    logger.debug("Raw extractor output for %r: %s", query, json.dumps(facts, indent=2))
    return _classify_pep(query, facts)
 
 
def analyse_adverse_media(
    query: str,
    country: str,
    search_results: list[dict[str, Any]],
    thin_footprint: bool = False,
) -> dict[str, Any]:
    """Ask the LLM to produce a structured adverse-media profile from ranked evidence.
 
    Unlike the PEP path, adverse media classification is done entirely by the
    LLM in a single call (no separate deterministic gate). The LLM output is
    then passed to :func:`normalize_adverse_profile` for cleaning and rescoring.
 
    Args:
        query:          The entity name being screened.
        country:        Country context string used in the LLM prompt.
        search_results: Ranked adverse result dicts from :func:`search_adverse_media`.
        thin_footprint: When ``True``, adds a caution note asking the LLM not
                        to invent adverse media when evidence is sparse.
 
    Returns:
        Raw adverse media profile dict conforming to the output contract,
        ready to be passed to :func:`normalize_adverse_profile`.
    """
    results_text = json.dumps(
        _compact_adverse_results(search_results), indent=2, default=str
    )
 
    thin_note = (
        "Evidence may be sparse. Return status conservatively and do not "
        "invent negative media if the results do not support it."
        if thin_footprint
        else ""
    )
 
    user_prompt = f"""Build a structured adverse media result for this person from the search results.
{thin_note}
 
QUERY:
Name: {query}
Country hint: {country or "Unknown"}
 
SEARCH RESULTS:
{results_text}
 
Return exactly this JSON structure:
{{
  "query": "{query}",
  "total": <integer>,
  "media": [
    {{
      "date": "",
      "source": "",
      "headline": "",
      "excerpt": "",
      "score": <float>,
      "inferring": "<Negative | Neutral | Positive>",
      "tags": [["<tag>", <integer score>]],
      "language": "",
      "persons": [],
      "organizations": [],
      "country": ""
    }}
  ],
  "weighted_score": <float>,
  "reason": "",
  "status": "<Potential High Risk | Potential Medium Risk | Potential Low Risk | No Significant Adverse Media>"
}}
 
Rules:
1. Include only adverse or risk-relevant media items in `media`.
1a. Do NOT include articles where the subject is acting in an official capacity against alleged wrongdoing by others
    (for example ordering an investigation, directing a probe, cracking down on corruption, or responding to claims).
1b. Do NOT include biography or profile pieces that merely mention the subject's anti-corruption work, reforms, or
    historical background unless the subject is personally accused, investigated, charged, sanctioned, arrested,
    convicted, dismissed for misconduct, or otherwise directly implicated.
2. Prefer ISO country codes in `country` when confidently known, otherwise empty string.
3. `weighted_score` should be 0 if there are no adverse items.
4. `reason` should be one short sentence summarising the main adverse signal.
5. If there is no meaningful adverse media, return `total: 0`, `media: []`,
   `weighted_score: 0`, `reason: ""`, and
   `status: "No Significant Adverse Media"`."""
 
    return _call_structured_json(
        ADVERSE_MEDIA_SYSTEM_PROMPT, user_prompt, max_tokens=1200
    )
 
 
# ---------------------------------------------------------------------------
# LLM call helper with JSON-repair retry
# ---------------------------------------------------------------------------
 
def _call_structured_json(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Call the LLM once, then retry with a repair prompt if the response is malformed JSON.
 
    Retry strategy
    --------------
    On the first attempt, the LLM is expected to return valid JSON.  If parsing
    fails (malformed JSON or non-dict response), the raw text is fed back to the
    LLM in a repair prompt that asks it to fix the output without repeating
    the full task.  The repair call uses a reduced ``max_tokens`` cap (900) to
    avoid wasting budget on a verbose second response.
 
    Args:
        system_prompt: The system-role prompt string for the LLM call.
        user_prompt:   The user-role prompt string containing the task and evidence.
        max_tokens:    Maximum tokens for the primary LLM call.
 
    Returns:
        Parsed dict from the LLM response.
 
    Raises:
        RuntimeError: If both the primary call and the repair retry fail to
                      produce a valid JSON object.
    """
    raw = call_llm(
        system_prompt, user_prompt, max_tokens=max_tokens, temperature=0.0
    )
    try:
        parsed = parse_json_response(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass  # Fall through to repair retry
 
    # Repair retry: feed the malformed output back and ask for a clean re-emission.
    repair_prompt = f"""The previous answer was not valid JSON.
 
Return only valid JSON for the same task. Do not include markdown fences,
commentary, or explanation.
 
PREVIOUS ANSWER:
{raw}
"""
    repaired = call_llm(
        system_prompt,
        repair_prompt,
        max_tokens=min(max_tokens, 900),  # Reduced cap — repair should be concise
        temperature=0.0,
    )
    parsed = parse_json_response(repaired)
    if not isinstance(parsed, dict):
        raise RuntimeError("Structured LLM response was not a JSON object")
    return parsed
 
