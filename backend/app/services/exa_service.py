"""Search-query builders and Exa retrieval helpers for screening workflows.
 
This module provides two public async entry-points:
    - search_pep()            – Politically Exposed Person (PEP) retrieval
    - search_adverse_media()  – Adverse media / negative-news retrieval
 
Supporting layers (all internal):
    - Query builders  (build_pep_queries, build_adverse_media_queries)
    - Name utilities  (build_name_variants, _name_tokens, _extract_formal_name_candidate, …)
    - Exa I/O helpers (_run_search, _content_options, _get_exa_client)
    - Dedup / guards  (_dedupe_queries, _raise_if_exa_unavailable)
 
Typical call flow
-----------------
    results = await search_pep("Bola Tinubu", country="Nigeria", role_hint="president")
    results = await search_adverse_media("John Doe", country="Nigeria", entity_type="person")
"""
 
import asyncio
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
 
try:
    from exa_py import Exa
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal local test envs
    Exa = None
 
from backend.app.config import settings
 
 
# ---------------------------------------------------------------------------
# Client initialisation
# ---------------------------------------------------------------------------
 
def _get_exa_client() -> Exa:
    """Create and return a configured Exa API client.
 
    Validates that the ``exa_py`` package is installed and that a real API key
    has been set in the application config before constructing the client.
 
    Raises:
        RuntimeError: If ``exa_py`` is not installed.
        RuntimeError: If ``EXA_API_KEY`` is still the placeholder value.
 
    Returns:
        An authenticated :class:`exa_py.Exa` client instance.
    """
    if Exa is None:
        raise RuntimeError("exa_py is not installed. Install backend dependencies before running Exa searches.")
    if settings.is_placeholder_secret(settings.exa_api_key):
        raise RuntimeError("EXA_API_KEY is not configured. Set a real key in .env before running live screenings.")
    return Exa(api_key=settings.exa_api_key)
 
 
# ---------------------------------------------------------------------------
# Generic dedup / text utilities
# ---------------------------------------------------------------------------
 
def _dedupe_queries(queries: list[str]) -> list[str]:
    """Remove empty strings and duplicate queries while preserving insertion order.
 
    This keeps the query fan-out stable: the highest-priority variants built
    earlier in a tier list always survive deduplication.
 
    Args:
        queries: Raw list of query strings, possibly containing duplicates or
                 empty/whitespace-only entries.
 
    Returns:
        Ordered list of unique, non-empty query strings.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for query in queries:
        cleaned = query.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique.append(cleaned)
    return unique
 
 
def _name_tokens(value: str) -> list[str]:
    """Tokenise a person's name into individual word components.
 
    Extracts alphabetic tokens (including hyphens and apostrophes) so that
    names like "O'Brien" or "Smith-Jones" are kept intact as single tokens.
 
    Args:
        value: Raw name string; ``None`` is coerced to an empty string.
 
    Returns:
        List of name word tokens; empty list if none are found.
 
    Example:
        >>> _name_tokens("John Ahmed Doe")
        ['John', 'Ahmed', 'Doe']
    """
    return [token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", str(value or "")) if token]


def _country_query_text(value: str) -> str:
    """Expand common ISO country codes into search-friendly country names."""
    code = str(value or "").strip().upper()
    aliases = {
        "NG": "Nigeria",
        "US": "United States",
        "GB": "United Kingdom",
        "ZM": "Zambia",
    }
    return aliases.get(code, str(value or "").strip())
 
 
def _result_text(item: Any) -> str:
    """Flatten a single Exa search result into a plain-text blob.
 
    Combines the result's title, body text, and highlights into one string so
    that name-variant mining can run a single regex pass over the whole item.
 
    Args:
        item: Either a plain ``dict`` (from the adverse-media path, which
              serialises results) or an Exa SDK result object (PEP path).
 
    Returns:
        Space-joined concatenation of title, text body, and highlights.
    """
    if isinstance(item, dict):
        parts = [
            item.get("title", ""),
            item.get("text", ""),
            " ".join(item.get("highlights", []) or []),
            _summary_text(item.get("summary")),
        ]
    else:
        parts = [
            getattr(item, "title", ""),
            getattr(item, "text", ""),
            " ".join(getattr(item, "highlights", []) or []),
            _summary_text(getattr(item, "summary", "")),
        ]
    return " ".join(str(part or "") for part in parts)


def _summary_text(value: Any) -> str:
    """Flatten Exa summary payloads into a plain string for downstream scoring and parsing."""
    if isinstance(value, dict):
        return " ".join(str(part or "") for part in value.values())
    return str(value or "")


def _merge_exa_result_sets(
    result_sets: list[Any],
    serialise_result: Callable[[Any], Any] | None = None,
) -> tuple[list[Any], list[str]]:
    """Collect successful Exa result sets, dropping duplicate URLs and surfacing soft errors.

    Args:
        result_sets: Mixed list of Exa responses and gathered exceptions.
        serialise_result: Optional serializer applied before appending each unique result.

    Returns:
        Tuple of ``(deduped_results, errors)``.
    """
    deduped: list[Any] = []
    seen_urls: set[str] = set()
    errors: list[str] = []
    for result_set in result_sets:
        if isinstance(result_set, Exception):
            errors.append(str(result_set))
            continue
        for result in getattr(result_set, "results", []) or []:
            url = getattr(result, "url", "") or ""
            if url in seen_urls:
                continue
            seen_urls.add(url)
            deduped.append(serialise_result(result) if serialise_result else result)
    return deduped, errors


def _pep_first_wave_is_sufficient(results: list[Any]) -> bool:
    """Decide whether the first PEP retrieval wave already has enough signal.

    We stay conservative here: skip the second wave only when we already have
    multiple distinct hits and at least one looks like a trusted official or
    mainstream source, or when the first wave is simply rich enough on volume.
    """
    if len(results) >= 4:
        return True
    trusted_hits = sum(1 for item in results if _trusted_like_source(getattr(item, "url", "")))
    return len(results) >= 2 and trusted_hits >= 1


def _adverse_first_wave_is_sufficient(results: list[dict[str, Any]]) -> bool:
    """Decide whether the first adverse-media wave is already rich enough.

    A single weak open-web hit is not enough to skip broader retrieval, but a
    couple of distinct hits or one credible-source hit usually is.
    """
    if len(results) >= 3:
        return True
    credible_hits = sum(1 for item in results if item.get("is_credible_source"))
    return len(results) >= 2 or credible_hits >= 1
 
 
# ---------------------------------------------------------------------------
# Name-variant mining helpers
# ---------------------------------------------------------------------------
 
def _trusted_like_source(url: str) -> bool:
    """Heuristically determine whether a URL looks like a high-credibility source.
 
    Checks for common tokens associated with government portals, legislative
    bodies, or well-known wire services – used to weight name candidates found
    on these pages more heavily during formal-name extraction.
 
    Args:
        url: The URL string to evaluate (case-insensitive).
 
    Returns:
        ``True`` if any trust-signal token is found in the URL; ``False`` otherwise.
    """
    lowered = str(url or "").lower()
    return any(token in lowered for token in ("gov", "parliament", "assembly", "reuters", "bbc", "statehouse", "presidency"))
 
 
def _strip_name_prefixes(candidate: str) -> str:
    """Remove common honorific and office-title prefixes from a candidate name string.
 
    When scraping names from political or government text, extracted strings
    often include titles like "President", "Governor", or "Chief" that are not
    part of the person's actual name.  This strips those leading tokens so the
    remaining string is suitable for use as a name variant.
 
    Args:
        candidate: Raw name candidate string, possibly starting with titles.
 
    Returns:
        Name string with leading title tokens removed; original tokens joined
        by single spaces.
 
    Example:
        >>> _strip_name_prefixes("President Bola Tinubu")
        'Bola Tinubu'
    """
    prefixes = {
        "president", "vice", "prime", "governor", "deputy", "minister",
        "senator", "justice", "chief", "general", "hon", "honourable",
        "commissioner", "ambassador",
    }
    tokens = _name_tokens(candidate)
    while tokens and tokens[0].lower() in prefixes:
        tokens = tokens[1:]
    return " ".join(tokens)
 
 
def _candidate_name_score(query_tokens: list[str], candidate: str, trusted: bool) -> float:
    """Score a candidate name extracted from evidence against the original query tokens.
 
    Used by :func:`_extract_formal_name_candidate` to select the best formal
    name from all candidates mined across the top Exa results.
 
    Scoring rationale
    -----------------
    - A valid replacement must contain *every* query token (guards against
      unrelated people sharing a partial name).
    - Longer candidates score higher because formal/canonical names tend to
      include middle names or full given names.
    - Strong positional alignment (same first and last token) gives a large
      bonus; loose reverse-order alignment (common in some African naming
      conventions) gives a smaller bonus.
    - Results from trusted domains (government, Reuters, BBC) receive an extra
      boost because they are more likely to carry the canonical spelling.
    - No duplicate tokens: a small bonus rewards clean extractions vs. noisy
      repeated fragments.
 
    Args:
        query_tokens: Lowercase token list derived from the original query name.
        candidate: Raw candidate name string from a regex match in evidence text.
        trusted: Whether the source URL was considered high-credibility.
 
    Returns:
        Numeric score (higher = better fit). Returns ``-1`` if the candidate
        fails a mandatory constraint and should be discarded.
    """
    candidate_tokens = [token.lower() for token in _name_tokens(candidate)]
    query_tokens = [token.lower() for token in query_tokens]
 
    # Reject empty or obviously shorter candidates up front. A full-name replacement should
    # have at least as much name information as the original query, not less.
    if len(candidate_tokens) < len(query_tokens) or not query_tokens:
        return -1
 
    # Every query token must still exist somewhere in the candidate. This allows us to accept
    # fuller names like "Bola Ahmed Tinubu" for "Bola Tinubu" while rejecting unrelated people.
    if not all(token in candidate_tokens for token in query_tokens):
        return -1
 
    # Start by preferring fuller names. Longer candidates are often the formal or canonical form.
    score = len(candidate_tokens) * 10
 
    # For simple two-part names we are stricter: the first and last tokens should stay in place.
    # This prevents us from treating arbitrary reorderings as equivalent when the query is short.
    if len(query_tokens) == 2 and not (candidate_tokens[0] == query_tokens[0] and candidate_tokens[-1] == query_tokens[-1]):
        return -1
 
    # Exact first-token / last-token alignment is the strongest signal that the candidate is just
    # a fuller version of the same person, so we give it the biggest bonus.
    if candidate_tokens[0] == query_tokens[0] and candidate_tokens[-1] == query_tokens[-1]:
        score += 20
 
    # For longer names we also allow a lighter bonus when the tokens appear reversed. This helps
    # when evidence contains unusual orderings like surname-first or scrambled query input.
    elif len(query_tokens) >= 3 and candidate_tokens[-1] == query_tokens[0] and candidate_tokens[0] == query_tokens[-1]:
        score += 8
 
    # Trusted domains like government or Reuters pages are more likely to contain the canonical form.
    if trusted:
        score += 12
 
    # Small tie-breaker: repeated tokens usually indicate noisy extraction rather than a clean name.
    if len(candidate_tokens) == len(set(candidate_tokens)):
        score += 3
 
    return score
 
 
def _extract_formal_name_candidate(query: str, results: list[Any]) -> str:
    """Mine the best formal full-name candidate from a set of Exa result objects.
 
    Scans the top 8 results for title-cased multi-word strings that could be a
    more complete or canonical form of the query name (e.g. finding "Bola Ahmed
    Tinubu" when the query is "Bola Tinubu").  Delegates scoring to
    :func:`_candidate_name_score` and returns the highest-scoring match.
 
    This function is intentionally tolerant of unusual token orderings (e.g.
    surname-first) so it works across diverse African naming conventions.
 
    Args:
        query: The original name string as submitted by the caller.
        results: List of Exa result objects (SDK objects or plain dicts) to scan.
 
    Returns:
        The best formal name candidate string, or an empty string if none clears
        the minimum score threshold.
    """
    query_tokens = [token.lower() for token in _name_tokens(query)]
    if len(query_tokens) < 2:
        # Need at least two tokens to meaningfully compare names.
        return ""
 
    best_name = ""
    best_score = 0.0
 
    # Match sequences of 2–4 consecutive title-cased words — the typical shape
    # of a full personal name in English-language evidence text.
    candidate_pattern = re.compile(r"\b([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){1,3})\b")
 
    for item in results[:8]:
        text = _result_text(item)
        trusted = _trusted_like_source(
            getattr(item, "url", "") if not isinstance(item, dict) else item.get("url", "")
        )
        for match in candidate_pattern.finditer(text):
            # Normalise each matched token to title case and strip leading titles
            # before scoring so that "PRESIDENT BOLA TINUBU" and "Bola Tinubu"
            # resolve to the same candidate.
            candidate = _strip_name_prefixes(
                " ".join(part.capitalize() for part in _name_tokens(match.group(1)))
            )
            score = _candidate_name_score(query_tokens, candidate, trusted)
            if score > best_score:
                best_score = score
                best_name = candidate
 
    return best_name
 
 
def build_name_variants(entity_name: str, evidence_results: list[Any] | None = None) -> list[str]:
    """Return a deduplicated list of high-value name variants for an entity.
 
    Produces up to three variants:
        1. The normalised base name (whitespace-cleaned token join).
        2. A compact ``"FirstName LastName"`` shorthand for three-or-more-token names.
        3. A formal canonical name mined from ``evidence_results`` (if provided).
 
    These variants are used downstream to broaden retrieval recall when a subject
    is known by both common and formal names (e.g. "Tinubu" vs "Bola Ahmed Tinubu").
 
    Args:
        entity_name: Raw name string as provided by the caller.
        evidence_results: Optional list of Exa result objects from a prior search
                          pass; when supplied, the function attempts to extract a
                          fuller canonical name from them.
 
    Returns:
        Ordered, deduplicated list of name variant strings.  Returns an empty
        list if ``entity_name`` yields no valid tokens.
    """
    base = " ".join(_name_tokens(entity_name))
    if not base:
        return []
 
    tokens = _name_tokens(base)
    variants = [base]
 
    # For names with three or more tokens, add a compact first+last shorthand
    # so that retrieval still hits results that omit the middle name(s).
    if len(tokens) >= 3:
        variants.append(f"{tokens[0]} {tokens[-1]}")
 
    # If prior-pass evidence is available, attempt to resolve a fuller formal name
    # (e.g. "Bola Ahmed Tinubu" from "Bola Tinubu") to improve recall on official sources.
    if evidence_results:
        formal_candidate = _extract_formal_name_candidate(base, evidence_results)
        if formal_candidate:
            variants.append(formal_candidate)
 
    return _dedupe_queries(variants)


def _derived_query_aliases(entity_name: str) -> list[str]:
    """Generate low-priority search aliases for retrieval, not identity resolution.

    These aliases are intentionally broader than :func:`build_name_variants`.
    They are only used inside query builders to improve recall when reporting
    flips token order (for example ``"Nuhu Usman"`` vs ``"Usman Nuhu"``) or
    omits middle names. We keep them out of canonical-name selection so a
    broader search alias cannot silently become the resolved person name.

    Rules:
        - 3+ tokens: add a compact ``First Last`` alias.
        - exactly 2 tokens: add the reversed order as a low-priority alias.

    Args:
        entity_name: Full name string of the entity.

    Returns:
        List of derived alias strings ordered from safest to loosest.
    """
    tokens = _name_tokens(entity_name)
    if len(tokens) >= 3:
        return [f"{tokens[0]} {tokens[-1]}"]
    if len(tokens) == 2:
        return [f"{tokens[1]} {tokens[0]}"]
    return []
 
 
# ---------------------------------------------------------------------------
# PEP query builder
# ---------------------------------------------------------------------------
 
def build_pep_queries(
    entity_name: str,
    country: str = "",
    role_hint: str = "",
    organisation: str = "",
    dob_year: str = "",
    alias: str = "",
) -> list[str]:
    """Build a prioritised list of PEP-oriented search query strings.
 
    Queries are arranged in three tiers so that the highest-signal variants
    always occupy the first slots in the list.  :func:`search_pep` caps its
    concurrent fan-out at 7 queries (``queries[:7]``), so Tier 1 entries
    **must** stay at the front.
 
    Tier 1 — High-signal identity queries (always fired first)
        • Role-hint expansions (strongest signal when a role is known).
        • Quoted biography query.
        • Geo-scoped name queries.
        • Organisation and date-of-birth anchors.
 
    Tier 2 — PEP category template expansion (broad recall)
        Cross-product of the entity name with every PEP category phrase list
        covering political, legislative, executive, judicial, military,
        diplomatic, SOE, party, and RCA (Relatives and Close Associates) roles.
 
    Tier 3 — Alias expansion (lowest priority)
        Same category templates repeated for each alias variant so that
        formal/common name mismatches don't produce false negatives.
 
    Args:
        entity_name:  Full name of the person to screen.
        country:      Jurisdiction/country context (improves disambiguation).
        role_hint:    Known or suspected role (e.g. "governor", "minister").
        organisation: Organisation affiliation (e.g. a state-owned enterprise).
        dob_year:     Four-digit year of birth string for disambiguation.
        alias:        Known alias or alternate spelling of the name.
 
    Returns:
        Deduplicated, priority-ordered list of query strings ready to be passed
        to :func:`search_pep`.
    """
 
    base = entity_name.strip()
    geo = _country_query_text(country)
 
    # Derive alias candidates: the explicit alias plus any programmatically
    # generated compact variants (first + last name only).
    alias_candidates = [alias.strip(), *_derived_query_aliases(base)]
 
    # ------------------------------------------------------------------
    # PEP category phrase templates
    # Each string is appended to the entity name to form a query.
    # Organised by role category for readability and easy extension.
    # ------------------------------------------------------------------
 
    # General political / elected office
    political = [
        "government official politician biography",
        "public office holder minister senator parliament",
        "president vice president cabinet member",
        "governor deputy governor state government",
        "chairman local government area council politician",
        "local government chairman elected council",
        "local government council chairman newly elected",
        "mayor local government chairman council",
    ]
 
    # National/state legislature
    legislative = [
        "member of parliament MP senator house of representatives",
        "national assembly lawmaker politician",
    ]
 
    # Executive branch / civil service leadership
    executive = [
        "minister commissioner director general government",
        "special adviser aide government official",
    ]
 
    # Judicial officers
    judiciary = [
        "judge justice court supreme court appeal",
        "chief justice judicial officer biography",
    ]
 
    # Armed forces and security agencies
    military_security = [
        "military officer general army navy air force",
        "police chief inspector general security agency",
        "police commander area commander tactical commander",
        "intelligence service director security official",
    ]
 
    # Diplomatic corps
    diplomatic = [
        "ambassador diplomat embassy foreign affairs",
        "permanent representative united nations",
    ]
 
    # State-owned enterprises and public-sector boards
    soe = [
        "state owned enterprise CEO managing director government corporation",
        "public sector executive board member government owned company",
    ]
 
    # Political party leadership (FATF PEP category)
    political_party = [
        "party chairman political party official secretary",
        "party leadership executive committee member",
    ]
 
    # Relatives and Close Associates (RCA) — FATF PEP extension
    rca = [
        "son of president daughter of governor",
        "brother of governor sister of senator relative of politician",
        "wife of minister husband of senator",
        "associate of politician close ally government official",
        "linked to politically exposed person",
    ]
 
    # Flat list of all category phrase templates for tier-2 expansion.
    all_categories = (
        political
        + legislative
        + executive
        + judiciary
        + military_security
        + diplomatic
        + soe
        + political_party
        + rca
    )
 
    # ------------------------------------------------------------------
    # TIER 1 — Always fired first.
    # search_pep caps at queries[:7] so these MUST occupy those slots.
    # Role hint and geo+name are placed here because they are the most
    # discriminative when available.
    # ------------------------------------------------------------------
    tier1: list[str] = []
 
    # Role hint is the single strongest signal — goes first if present.
    if role_hint:
        tier1.append(f"{base} {role_hint}")
        tier1.append(f"{base} {role_hint} biography government")
        if geo:
            tier1.append(f"{role_hint} {geo} {base}".strip())
 
    # Direct biography query with quoted name is universally high-signal.
    tier1.append(f'"{base}" government official biography')

    # For longer formal names, also surface the compact alias early. This helps
    # when official pages use the short public form more often than the fully
    # expanded legal name (for example "Bola Tinubu" vs "Bola Ahmed Tinubu").
    promoted_aliases = [
        alias_text
        for alias_text in _dedupe_queries(alias_candidates)
        if alias_text and alias_text.lower() != base.lower()
    ]
    for alias_text in promoted_aliases[:1]:
        tier1.append(f'"{alias_text}" government official biography')
        if geo:
            tier1.append(f"{alias_text} {geo} government official biography")

    # Geo-scoped queries are reliable disambiguation anchors.
    if geo:
        tier1.extend([
            f"{base} {geo} government official biography",
            f"{base} {geo} politician minister senator",
            f"government official {geo} named {base}",
        ])
 
    # Organisation context is high-signal when provided.
    if organisation:
        tier1.append(f"{base} {organisation}")
        tier1.append(f"{base} executive director {organisation}")
 
    # DOB is a strong disambiguator — include early.
    if dob_year:
        tier1.append(f"{base} born {dob_year} politician")
 
    # ------------------------------------------------------------------
    # TIER 2 — Category template expansion.
    # Broad coverage across all PEP categories; fires after tier1.
    # Provides recall for edge cases where tier1 returns a thin footprint.
    # ------------------------------------------------------------------
    tier2: list[str] = [
        f'"{base}" obituary',
        f'"{base}" death notice',
        f'"{base}" brother of governor commissioner senator minister politician',
        f'"{base}" sister of governor commissioner senator minister politician',
        *[f'"{base}" {terms}' for terms in all_categories],
    ]
 
    # Geo registry queries are powerful but broad — keep them in tier2.
    if geo:
        tier2.extend([
            f"{geo} government officials directory {base}",
            f"{geo} public office holders list {base}",
            f"{geo} state owned enterprises board {base}",
            f"{base} {geo} public office holder profile",
        ])
 
    if organisation:
        tier2.append(f"{organisation} government owned company {base}")
 
    # ------------------------------------------------------------------
    # TIER 3 — Alias expansion.
    # Lowest priority: only useful when the entity is known by a
    # materially different name. Kept last so alias noise does not crowd
    # out canonical evidence in the capped fan-out.
    # ------------------------------------------------------------------
    tier3: list[str] = []
    for alias_text in _dedupe_queries(alias_candidates):
        if not alias_text or alias_text.lower() == base.lower():
            continue  # Skip empty or identical aliases
        for terms in all_categories:
            tier3.append(f'"{alias_text}" {terms}')
        tier3.append(f"{base} alias {alias_text} politician government official")
 
    # Combine tiers in priority order and deduplicate while preserving order.
    return _dedupe_queries(tier1 + tier2 + tier3)
 
 
# ---------------------------------------------------------------------------
# Adverse media query builder
# ---------------------------------------------------------------------------
 
def build_adverse_media_queries(
    entity_name: str,
    country: str = "",
    entity_type: str = "person",
    organisation: str = "",
    alias: str = "",
) -> list[str]:
    """Build a prioritised list of adverse-media search query strings.
 
    Query construction mirrors :func:`build_pep_queries` in structure but uses
    risk-oriented phrase templates instead of PEP category templates.
 
    Tier 1 — Highest-yield risk queries (always fired first)
        Financial crime, money laundering, drug trafficking, and asset
        forfeiture are placed upfront because they are the most common and
        most impactful adverse flags in KYC/AML workflows.
 
    Tier 2 — Full risk category expansion
        Cross-product of the entity name with all risk category phrase lists.
 
    Tier 3 — Alias expansion
        Same risk templates repeated for each alias variant.  Alias variants
        are also injected into tier1 so they survive the capped fan-out in
        :func:`search_adverse_media`.
 
    Args:
        entity_name:  Full name of the person or company to screen.
        country:      Jurisdiction/country context for geo-scoped risk queries.
        entity_type:  ``"person"`` or ``"company"`` — selects entity-specific
                      query templates appended after the core tiers.
        organisation: Associated organisation name for combined risk queries.
        alias:        Known alias or alternate spelling of the name.
 
    Returns:
        Deduplicated, priority-ordered list of query strings ready to be passed
        to :func:`search_adverse_media`.
    """
 
    base = entity_name.strip()
    geo = _country_query_text(country)
 
    # Derive alias candidates: explicit alias + compact first+last variant.
    alias_candidates = [alias.strip(), *_derived_query_aliases(base)]
 
    # ------------------------------------------------------------------
    # Risk category phrase templates
    # Each string is appended to the entity name to form a search query.
    # ------------------------------------------------------------------
 
    # Financial crime — highest-frequency adverse flag category
    financial_crime = [
        "fraud corruption investigation arrested",
        "money laundering financial crime charges",
        "bribery embezzlement misappropriation",
        "asset forfeiture proceeds of crime",
    ]
 
    # Regulatory enforcement and sanctions
    regulatory = [
        "sanctions blacklist designated banned",
        "regulatory violation enforcement fine penalty",
        "court case lawsuit criminal convicted",
    ]
 
    # Violent / serious crime
    violent_crime = [
        "murder homicide killing suspect",
        "kidnapping abduction hostage",
        "armed robbery violent crime gang",
        "assault battery attack suspect",
    ]
 
    # Organised crime networks
    organized_crime = [
        "drug trafficking narcotics cartel",
        "heroin cocaine drug network",
        "human trafficking smuggling ring",
        "arms trafficking illegal weapons",
    ]
 
    # Cybercrime and digital fraud
    cybercrime = [
        "cybercrime hacking data breach",
        "identity theft scam phishing fraud",
    ]
 
    # Terrorism and extremism
    terrorism = [
        "terrorism terrorist financing extremist group",
        "insurgency militant activity security threat",
    ]
 
    # Sexual offences
    sexual_offences = [
        "rape sexual assault abuse charges",
        "sexual exploitation misconduct scandal",
    ]
 
    # Human rights violations (relevant for PEP adverse media)
    human_rights = [
        "human rights abuse violation torture",
        "war crimes crimes against humanity",
        "police brutality extrajudicial killing civilian",
    ]
 
    # Flat list of all risk templates for tier-2 expansion.
    risk_terms = (
        financial_crime
        + regulatory
        + violent_crime
        + organized_crime
        + cybercrime
        + terrorism
        + sexual_offences
        + human_rights
    )
 
    # ------------------------------------------------------------------
    # TIER 1 — Highest-yield risk queries (always fired first).
    # search_adverse_media only fans out over the first few variants,
    # so the most impactful risk phrases must occupy these slots.
    # ------------------------------------------------------------------
    tier1 = [
        f"{base} fraud corruption investigation arrested",
        f"{base} money laundering financial crime charges",
        f"{base} asset forfeiture proceeds of crime",
        f"{base} drug trafficking narcotics cartel",
        f"{base} heroin drug network money launderer",
        f"{base} police brutality extrajudicial killing civilian",
    ]
 
    # Full risk category cross-product forms tier2.
    tier2 = [f"{base} {terms}" for terms in risk_terms]
 
    tier3: list[str] = []
 
    # Alias variants are injected into tier1 (not only tier3) so that they
    # survive the capped adverse fan-out and avoid false negatives from
    # formal/common name mismatches.
    for alias_text in _dedupe_queries(alias_candidates):
        if not alias_text or alias_text.lower() == base.lower():
            continue  # Skip empty or identical aliases
 
        # High-priority alias risk queries — go into tier1 for early firing.
        alias_tokens = _name_tokens(alias_text)
        base_tokens = _name_tokens(base)
        if len(alias_tokens) == 2 and len(base_tokens) == 2 and alias_tokens == list(reversed(base_tokens)):
            tier1.extend([
                f"{alias_text} police brutality extrajudicial killing civilian",
                f"{alias_text} fraud corruption investigation arrested",
                f"{alias_text} money laundering financial crime charges",
            ])
        else:
            tier1.extend([
                f"{alias_text} fraud corruption investigation arrested",
                f"{alias_text} money laundering financial crime charges",
                f"{alias_text} heroin drug network money launderer",
            ])
 
        # Full alias × risk cross-product goes into tier3 (lower priority).
        for terms in risk_terms:
            tier3.append(f"{alias_text} {terms}")
        tier3.append(f"{base} alias {alias_text} sanctions lawsuit crime")
 
    queries = _dedupe_queries(tier1 + tier2 + tier3)
 
    # ------------------------------------------------------------------
    # Geo-scoped and organisation-scoped augmentations
    # Added after the core tiers; they extend recall without displacing
    # the high-priority tier1 entries.
    # ------------------------------------------------------------------
 
    if geo:
        queries.extend([
            f"{base} {geo} murder kidnapping arrest investigation",
            f"{base} {geo} crime scandal probe charges",
            f"{geo} corruption fraud official {base}",
        ])
 
    if organisation:
        queries.extend([
            f"{base} {organisation} fraud investigation",
            f"{organisation} scandal crime investigation {base}",
        ])
 
    # ------------------------------------------------------------------
    # Entity-type-specific queries
    # Company screens include corporate / regulatory enforcement angles.
    # Person screens include PEP and known-associate angles.
    # ------------------------------------------------------------------
 
    if entity_type == "company":
        queries.extend([
            f"{base} corporate fraud SEC EFCC ICPC enforcement",
            f"{base} company directors charged crime scandal",
            f"{base} financial irregularity audit failure restatement",
        ])
    else:  # entity_type == "person"
        queries.extend([
            f"{base} politically exposed person sanctions",
            f"{base} known associate criminal investigation",
        ])
 
    # Broad government-official crime query for person screens with geo context.
    if geo and entity_type == "person":
        queries.append(
            f"government official {geo} arrested corruption murder kidnapping fraud {entity_name}"
        )
 
    return _dedupe_queries(queries)


def build_pep_hard_case_queries(
    entity_name: str,
    country: str = "",
) -> list[str]:
    """Build a tiny natural-language query pack for ambiguous or thin PEP cases.

    These queries are intentionally broader and more semantic than the main
    keyword packs. They are not part of the default retrieval path; they exist
    only as a fallback when the cheaper staged queries plus reranking still
    leave us with too little trustworthy identity support.
    """
    base = entity_name.strip()
    geo = _country_query_text(country)
    queries = [
        f'"{base}" biography public office government official',
        f'"{base}" current or former government office biography',
        f'"{base}" brother sister son daughter spouse associate of politician government official obituary',
    ]
    if geo:
        queries = [
            f'"{base}" {geo} biography public office government official',
            f'"{base}" {geo} current or former government office biography',
            f'"{base}" {geo} brother sister son daughter spouse associate of politician government official obituary',
        ]
    return _dedupe_queries(queries)


def build_adverse_hard_case_queries(
    entity_name: str,
    country: str = "",
) -> list[str]:
    """Build a tiny natural-language query pack for ambiguous or thin adverse cases.

    The aim is to widen semantic coverage for hard cases without globally
    increasing query fan-out. These queries are only used behind an explicit
    diagnostics gate in the orchestration layer.
    """
    base = entity_name.strip()
    geo = _country_query_text(country)
    queries = [
        f'"{base}" accused investigated arrested dismissed sanctioned wrongdoing',
        f'"{base}" corruption fraud abuse violence killing scandal probe',
        f'"{base}" extrajudicial killing police brutality investigation',
    ]
    if geo:
        queries = [
            f'"{base}" {geo} accused investigated arrested dismissed sanctioned wrongdoing',
            f'"{base}" {geo} corruption fraud abuse violence killing scandal probe',
            f'"{base}" {geo} extrajudicial killing police brutality investigation',
        ]
    return _dedupe_queries(queries)
 
 
# ---------------------------------------------------------------------------
# Internal alias derivation helper
# ---------------------------------------------------------------------------
 
# ---------------------------------------------------------------------------
# Low-level Exa I/O helpers
# ---------------------------------------------------------------------------
 
async def _run_search(query: str, **kwargs: Any):
    """Execute a single Exa ``search_and_contents`` call in the event loop's thread executor.
 
    Wraps the blocking Exa SDK call with :func:`asyncio.get_running_loop().run_in_executor`
    so it can be awaited alongside other concurrent search tasks via
    :func:`asyncio.gather` without blocking the event loop.
 
    Args:
        query:    The search query string to submit to Exa.
        **kwargs: Additional keyword arguments forwarded verbatim to
                  ``exa.search_and_contents()`` (e.g. ``type``, ``num_results``,
                  ``include_domains``, ``start_published_date``).
 
    Returns:
        The raw :class:`exa_py.SearchResponse` object returned by the Exa SDK.
    """
    loop = asyncio.get_running_loop()
    exa = _get_exa_client()
    return await loop.run_in_executor(None, lambda: exa.search_and_contents(query, **kwargs))
 
 
def _content_options(query: str = "", kind: str = "pep") -> dict[str, Any]:
    """Return the standard content retrieval options for Exa search calls.
 
    Requesting both ``text`` and ``highlights`` gives downstream rankers and
    LLM extraction steps enough material to work with without fetching full
    page HTML (which would be much more expensive and slower).
 
    Returns:
        Dict of Exa ``search_and_contents`` content parameters.
    """
    options = {
        "text": True,
        "highlights": True,
    }
    if settings.exa_use_structured_summaries:
        options["summary"] = {
            "query": _structured_summary_query(query, kind),
            "schema": _structured_summary_schema(kind),
        }
    return options


def _structured_summary_query(query: str, kind: str) -> str:
    if kind == "adverse":
        return (
            f"For {query}, extract whether the article is about the subject, any allegation or offense, "
            "named people and organizations, and a short grounded event summary."
        )
    return (
        f"For {query}, extract the exact public office or role held by the subject, whether it is current or former, "
        "organization/body, country, and any closely tied aliases explicitly supported by the page."
    )


def _structured_summary_schema(kind: str) -> dict[str, Any]:
    if kind == "adverse":
        return {
            "type": "object",
            "properties": {
                "subject_match": {"type": "boolean"},
                "event_summary": {"type": "string"},
                "allegation_tags": {"type": "array", "items": {"type": "string"}},
                "people": {"type": "array", "items": {"type": "string"}},
                "organizations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["subject_match"],
        }
    return {
        "type": "object",
        "properties": {
            "subject_match": {"type": "boolean"},
            "current_roles": {"type": "array", "items": {"type": "string"}},
            "former_roles": {"type": "array", "items": {"type": "string"}},
            "organization": {"type": "string"},
            "country": {"type": "string"},
            "aliases": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["subject_match"],
    }
 
 
def _raise_if_exa_unavailable(raw_results: list[Any], deduped: list[Any], search_kind: str) -> None:
    """Raise a descriptive error when every Exa search call failed.
 
    Without this guard, a complete retrieval failure would silently return an
    empty results list, which downstream callers could incorrectly interpret as
    a clean / negative screening outcome.
 
    Args:
        raw_results:  The raw list of results-or-exceptions returned by
                      ``asyncio.gather(..., return_exceptions=True)``.
        deduped:      The de-duplicated list of successfully retrieved results.
                      If non-empty, at least one call succeeded and we return
                      normally rather than raising.
        search_kind:  Human-readable label for the search type (e.g. ``"PEP"``
                      or ``"adverse media"``) used in the error message.
 
    Raises:
        RuntimeError: If all calls failed due to exhausted Exa credits.
        RuntimeError: If all calls failed for any other reason (uses the first
                      error message as representative).
    """
    if deduped:
        return  # At least one successful result — no error to raise.
    errors = [str(item) for item in raw_results if isinstance(item, Exception)]
    if not errors:
        return  # No exceptions and no results — legitimate empty response.
    if all("NO_MORE_CREDITS" in error or "exceeded your credits limit" in error.lower() for error in errors):
        raise RuntimeError(f"Exa credits exhausted during {search_kind} retrieval.")
    if len(errors) == len(raw_results):
        raise RuntimeError(f"Exa {search_kind} retrieval failed: {errors[0]}")
 
 
# ---------------------------------------------------------------------------
# Public async entry-points
# ---------------------------------------------------------------------------
 
async def search_pep(
    entity_name: str,
    country: str = "",
    role_hint: str = "",
    organisation: str = "",
    dob_year: str = "",
    alias: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    num_results: int = 10,
) -> dict[str, Any]:
    """Run the PEP retrieval fan-out and return de-duplicated Exa results.
 
    Fires up to 7 concurrent Exa searches (the cap keeps costs predictable
    under live traffic) built from :func:`build_pep_queries`.  Results from
    all calls are merged and de-duplicated by URL so each unique page appears
    only once in the output.
 
    Fan-out structure
    -----------------
    - Slot 0:  queries[0]  — role-hint or biography query (``category="people"``)
    - Slot 1:  queries[1]  — second-highest priority variant
    - Slot 2:  queries[2]  — third-highest priority variant
    - Slot 3:  geo-scoped search on LinkedIn / Bloomberg / Reuters (if country given)
    - Slots 4–6: queries[3–5] — next tier variants
 
    Args:
        entity_name:  Full name of the person to screen.
        country:      Jurisdiction / nationality for geo-scoped queries.
        role_hint:    Known or suspected role (e.g. ``"governor"``).
        organisation: Associated organisation for additional disambiguation.
        dob_year:     Four-digit birth year for disambiguation.
        alias:        Alternate name or spelling.
        start_date:   ISO-8601 date string; filters results to pages published
                      on or after this date (passed to Exa).
        end_date:     ISO-8601 date string; upper bound for publication date.
        num_results:  Number of results to request per individual Exa call.
 
    Returns:
        A dict with the following keys:
 
        ``query_variants_used`` (list[str])
            The first 6 query strings built by :func:`build_pep_queries`.
 
        ``results`` (list)
            De-duplicated list of Exa result objects (SDK result type).
 
        ``result_count`` (int)
            Total number of unique results after de-duplication.
 
        ``thin_footprint`` (bool)
            ``True`` when fewer than 3 results were returned — signals that
            the entity may have a very limited public presence (or an
            incorrect name was used).
 
        ``errors`` (list[str])
            String representations of any Exa exceptions encountered.
    """
    queries = build_pep_queries(entity_name, country, role_hint, organisation, dob_year, alias)
 
    # ------------------------------------------------------------------
    # Build the concurrent task list.
    # Slots 0–2 are unconditional; slots 3–6 are added when the relevant
    # optional parameters are provided or enough queries exist.
    # ------------------------------------------------------------------
 
    # Slot 0 — Highest-priority query, searched within the "people" category
    # for better person-focused result ranking.
    wave1_tasks = [
        _run_search(
            queries[0],
            type="auto",
            category="people",
            num_results=num_results,
            start_published_date=start_date,
            end_published_date=end_date,
            **_content_options(queries[0], "pep"),
        ),
        # Slot 1 — Second-priority query, unconstrained category.
        _run_search(
            queries[1],
            type="auto",
            num_results=num_results,
            start_published_date=start_date,
            end_published_date=end_date,
            **_content_options(queries[1], "pep"),
        ),
        # Slot 2 — Third-priority query.
        _run_search(
            queries[2],
            type="auto",
            num_results=num_results,
            start_published_date=start_date,
            end_published_date=end_date,
            **_content_options(queries[2], "pep"),
        ),
    ]
 
    # Slot 3 — Geo-scoped search restricted to high-quality professional profiles
    # and business news sources (only added when a country is provided).
    if country:
        wave1_tasks.append(
            _run_search(
                f"{entity_name} {country} government official",
                type="auto",
                num_results=num_results,
                include_domains=["linkedin.com", "bloomberg.com", "reuters.com"],
                start_published_date=start_date,
                end_published_date=end_date,
                **_content_options(f"{entity_name} {country} government official", "pep"),
            )
        )
 
    # Slots 4–6 — Additional query variants from the priority-ordered list.
    wave2_queries = queries[3:6]
 
    raw_results = await asyncio.gather(*wave1_tasks, return_exceptions=True)
    deduped, errors = _merge_exa_result_sets(raw_results)
    if wave2_queries and not _pep_first_wave_is_sufficient(deduped):
        raw_results += await asyncio.gather(
            *(
                _run_search(
                    query,
                    type="auto",
                    num_results=num_results,
                    start_published_date=start_date,
                    end_published_date=end_date,
                    **_content_options(query, "pep"),
                )
                for query in wave2_queries
            ),
            return_exceptions=True,
        )
        deduped, errors = _merge_exa_result_sets(raw_results)
 
    # Raise loudly if *every* call failed rather than returning a silent false negative.
    _raise_if_exa_unavailable(raw_results, deduped, "PEP")
 
    return {
        "query_variants_used": queries[:6],
        "results": deduped,
        "result_count": len(deduped),
        # Fewer than 3 results suggests either a very limited public profile or
        # a name/spelling that didn't match well — worth flagging for review.
        "thin_footprint": len(deduped) < 3,
        "errors": errors,
    }
 
 
async def search_adverse_media(
    entity_name: str,
    country: str = "",
    entity_type: str = "person",
    organisation: str = "",
    alias: str = "",
    lookback_years: int = 7,
    start_date: str | None = None,
    end_date: str | None = None,
    num_results: int = 10,
) -> dict[str, Any]:
    """Run adverse-media retrieval and return the strongest distinct results.
 
    Fires multiple concurrent Exa searches covering a broad range of risk
    categories (financial crime, organised crime, terrorism, regulatory
    enforcement, etc.) plus two credible-domain-restricted passes that
    prioritise wire services, international NGOs, and relevant regulators.
 
    Results are serialised into plain dicts (rather than SDK objects) so they
    can be JSON-serialised directly for API responses or database storage.
 
    Fan-out structure
    -----------------
    - Slots 0–1:  queries[0:2] — searched under ``category="news"`` for maximum
                  newsworthiness ranking.
    - Slots 2–7:  queries[2:8] — searched with ``type="auto"`` (broader).
    - Slot 8:     ``entity_name + "investigation fraud corruption"`` restricted
                  to the credible-domain allow-list.
    - Slot 9:     ``entity_name`` alone restricted to the credible-domain allow-list
                  (catches sanctions list hits and official enforcement pages).
    - Slot 10:    ``entity_name + "asset forfeiture money laundering"`` (open web).
 
    Args:
        entity_name:     Full name of the person or company to screen.
        country:         Jurisdiction / nationality for geo-scoped queries.
        entity_type:     ``"person"`` or ``"company"`` — selects entity-specific
                         query templates in :func:`build_adverse_media_queries`.
        organisation:    Associated organisation name for combined queries.
        alias:           Known alias or alternate spelling of the name.
        lookback_years:  How many years back to search when ``start_date`` is
                         not explicitly provided (default 7 years).
        start_date:      ISO-8601 date string (overrides ``lookback_years`` if set).
        end_date:        ISO-8601 date string upper bound for publication date.
        num_results:     Number of results to request per individual Exa call.
 
    Returns:
        A dict with the following keys:
 
        ``query_variants_used`` (list[str])
            The first 6 query strings built by :func:`build_adverse_media_queries`.
 
        ``results`` (list[dict])
            De-duplicated list of result dicts, each containing:
            ``title``, ``url``, ``published_date``, ``highlights``, ``text``,
            ``score``, and ``is_credible_source`` (bool).
 
        ``result_count`` (int)
            Total number of unique results after de-duplication.
 
        ``thin_footprint`` (bool)
            ``True`` when fewer than 3 results were returned.
 
        ``errors`` (list[str])
            String representations of any Exa exceptions encountered.
    """
    queries = build_adverse_media_queries(entity_name, country, entity_type, organisation, alias)
 
    # Default lookback window: ``lookback_years`` years from today if not explicitly provided.
    start_date = start_date or (datetime.now(timezone.utc) - timedelta(days=365 * lookback_years)).date().isoformat()
 
    # Allow-list of credible sources used for the domain-restricted search passes.
    # Prioritises international wire services, investigative NGOs, financial regulators,
    # and Nigerian enforcement agencies (EFCC, judiciary) for Nigeria-market use cases.
    credible_domains = [
        "reuters.com",
        "bbc.com",
        "bbc.co.uk",
        "theguardian.com",
        "ft.com",
        "bloomberg.com",
        "ap.org",
        "aljazeera.com",
        "occrp.org",           # Organised Crime and Corruption Reporting Project
        "transparency.org",    # Transparency International
        "globalwitness.org",
        "icij.org",            # International Consortium of Investigative Journalists
        "interpol.int",
        "ofac.treas.gov",      # US OFAC sanctions list
        "sanctionsmap.eu",     # EU sanctions
        "judiciary.gov.ng",    # Nigerian Federal Judiciary
        "efcc.gov.ng",         # Nigerian EFCC
    ]
 
    # ------------------------------------------------------------------
    # Build the concurrent task list.
    # Slots 0–1 use category="news" for better news-article ranking;
    # slots 2–7 use type="auto" for broader coverage.
    # Slots 8–10 are credible-domain and thematic passes.
    # ------------------------------------------------------------------
    wave1_tasks = [
        # Slots 0–7: Priority queries from build_adverse_media_queries
        *[
            _run_search(
                query,
                type="auto",
                # First two slots use the "news" category for recency-weighted ranking.
                category="news" if index < 2 else "auto",
                num_results=num_results,
                start_published_date=start_date,
                end_published_date=end_date,
                **_content_options(query, "adverse"),
            )
            for index, query in enumerate(queries[:4])
        ],
        # Slot 8: Credible-domain pass — fraud/corruption investigation framing.
        _run_search(
            f"{entity_name} {country} investigation fraud corruption".strip(),
            type="auto",
            num_results=num_results,
            include_domains=credible_domains,
            start_published_date=start_date,
            end_published_date=end_date,
            **_content_options(f"{entity_name} {country} investigation fraud corruption".strip(), "adverse"),
        ),
        # Slot 9: Credible-domain pass — bare name (catches sanctions and enforcement pages).
        _run_search(
            f"{entity_name} {country}".strip(),
            type="auto",
            num_results=num_results,
            include_domains=credible_domains,
            start_published_date=start_date,
            end_published_date=end_date,
            **_content_options(f"{entity_name} {country}".strip(), "adverse"),
        ),
    ]
    wave2_queries = queries[4:8]
    wave2_thematic_query = f"{entity_name} {country} asset forfeiture money laundering under scrutiny".strip()
 
    def _serialise_adverse_result(result: Any) -> dict[str, Any]:
        url = result.url or ""
        return {
            "title": result.title,
            "url": url,
            "published_date": str(result.published_date) if result.published_date else None,
            "highlights": result.highlights or [],
            "text": getattr(result, "text", "") or "",
            "summary": getattr(result, "summary", None),
            "score": result.score,
            # Flag results from the credible-domain allow-list for
            # prioritisation in downstream ranking / LLM extraction.
            "is_credible_source": any(domain in url for domain in credible_domains),
        }

    raw_results = await asyncio.gather(*wave1_tasks, return_exceptions=True)
    deduped, errors = _merge_exa_result_sets(raw_results, _serialise_adverse_result)
    if (wave2_queries or wave2_thematic_query) and not _adverse_first_wave_is_sufficient(deduped):
        raw_results += await asyncio.gather(
            *(
                _run_search(
                    query,
                    type="auto",
                    category="auto",
                    num_results=num_results,
                    start_published_date=start_date,
                    end_published_date=end_date,
                    **_content_options(query, "adverse"),
                )
                for query in wave2_queries
            ),
            _run_search(
                wave2_thematic_query,
                type="auto",
                num_results=num_results,
                start_published_date=start_date,
                end_published_date=end_date,
                **_content_options(wave2_thematic_query, "adverse"),
            ),
            return_exceptions=True,
        )
        deduped, errors = _merge_exa_result_sets(raw_results, _serialise_adverse_result)
 
    # Raise loudly if *every* call failed rather than returning a silent false negative.
    _raise_if_exa_unavailable(raw_results, deduped, "adverse media")
 
    return {
        "query_variants_used": queries[:6],
        "results": deduped,
        "result_count": len(deduped),
        # Fewer than 3 results may indicate a genuinely low-risk entity or a
        # name/spelling mismatch — worth flagging for manual review.
        "thin_footprint": len(deduped) < 3,
        "errors": errors,
    }


async def search_pep_hard_case(
    entity_name: str,
    country: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    num_results: int = 4,
) -> dict[str, Any]:
    """Run a minimal semantic-style Exa retrieval pass for hard PEP cases only."""
    queries = build_pep_hard_case_queries(entity_name, country)
    raw_results = await asyncio.gather(
        *[
            _run_search(
                query,
                type="auto",
                category="people" if index == 0 else "auto",
                num_results=num_results,
                start_published_date=start_date,
                end_published_date=end_date,
                **_content_options(query, "pep"),
            )
            for index, query in enumerate(queries[:3])
        ],
        return_exceptions=True,
    )
    deduped, errors = _merge_exa_result_sets(raw_results)
    _raise_if_exa_unavailable(raw_results, deduped, "PEP hard-case")
    return {
        "query_variants_used": queries[:3],
        "results": deduped,
        "result_count": len(deduped),
        "thin_footprint": len(deduped) < 2,
        "errors": errors,
    }


async def search_adverse_hard_case(
    entity_name: str,
    country: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    num_results: int = 4,
) -> dict[str, Any]:
    """Run a minimal semantic-style Exa retrieval pass for hard adverse cases only."""
    queries = build_adverse_hard_case_queries(entity_name, country)
    raw_results = await asyncio.gather(
        *[
            _run_search(
                query,
                type="auto",
                category="news" if index == 0 else "auto",
                num_results=num_results,
                start_published_date=start_date,
                end_published_date=end_date,
                **_content_options(query, "adverse"),
            )
            for index, query in enumerate(queries[:3])
        ],
        return_exceptions=True,
    )

    def _serialise_adverse_result(result: Any) -> dict[str, Any]:
        url = result.url or ""
        return {
            "title": result.title,
            "url": url,
            "published_date": str(result.published_date) if result.published_date else None,
            "highlights": result.highlights or [],
            "text": getattr(result, "text", "") or "",
            "summary": getattr(result, "summary", None),
            "score": result.score,
            "is_credible_source": _trusted_like_source(url),
        }

    deduped, errors = _merge_exa_result_sets(raw_results, _serialise_adverse_result)
    _raise_if_exa_unavailable(raw_results, deduped, "adverse hard-case")
    return {
        "query_variants_used": queries[:3],
        "results": deduped,
        "result_count": len(deduped),
        "thin_footprint": len(deduped) < 2,
        "errors": errors,
    }
