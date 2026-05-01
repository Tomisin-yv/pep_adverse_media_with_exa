# Services Directory Overview

The `backend/app/services` package is the operational core of the PEP and adverse-media screening system. It is responsible for taking a screening request, retrieving relevant public-web evidence, running a structured LLM analysis through LiteLLM, applying deterministic controls to reduce false positives and false negatives, and producing the final contract returned by the API.

This layer was intentionally designed as a hybrid system rather than a pure agentic workflow.

The current architecture blends:
- deterministic retrieval and result ranking
- LLM-based structured extraction
- deterministic normalization and validation
- audit logging and rate limiting

That balance matters. It gives the system enough flexibility to work with messy public-web evidence while still keeping critical classification logic, risk mapping, and schema cleanup under programmatic control.

## What This Layer Does

At a high level, a screening request follows this path:

1. The API receives a request such as `query`, optional `country`, and optional date window.
2. `screening_service.py` fans out PEP and adverse-media retrievals in parallel.
3. `exa_service.py` generates multiple search variants and runs Exa searches.
4. Ranked results are split into two uses:
   - a compact top slice for LLM analysis
   - a broader ranked slice for deterministic normalization and evidence checks
5. `llm_service.py` builds constrained prompts and asks the configured LiteLLM model for structured PEP and adverse-media JSON.
6. `llm_provider.py` handles the actual provider call, fallback behavior, and JSON parsing resilience.
7. `normalization_service.py` reconciles the LLM output with hard rules, evidence checks, and the product contract.
8. `audit_service.py` writes the screening event to persistent storage.
9. `rate_limit_service.py` protects the endpoint from abusive or overly expensive request volume.

The result is a system that does not blindly trust either search retrieval or the LLM. Each stage has a different job and a different failure boundary.

---

## Service-by-Service Breakdown

## `screening_service.py`

### Purpose
`screening_service.py` is the main orchestrator for end-to-end screening. It coordinates retrieval, variant expansion, LLM analysis, normalization, and audit logging.

### Main responsibilities
- validate runtime configuration before any expensive work starts
- execute PEP and adverse-media retrieval concurrently
- decide whether name-variant expansion is needed
- keep latency under control by separating:
  - a smaller LLM evidence slice
  - a broader deterministic evidence slice
- run PEP and adverse-media LLM analysis in parallel
- normalize both outputs into the final contract
- persist audit metadata for traceability

### Key design choices

#### 1. Parallel retrieval and parallel analysis
The service retrieves PEP and adverse-media evidence concurrently, and later runs both LLM analysis steps concurrently as well. This reduced response latency without changing the external contract.

#### 2. Conditional variant expansion
Variant expansion is not always run. It is triggered when the initial retrieval looks sparse or weak. This helps preserve latency on straightforward requests while still supporting harder names such as:
- common vs formal names
- multi-part names
- evidence that references a shorter or fuller name variant

#### 3. Different evidence windows for different jobs
One of the most important refinements in the current design is that the LLM does not receive the same evidence volume as the deterministic normalizer.

The LLM gets a compact top slice so prompts stay small and fast.
The normalizer gets a somewhat wider ranked slice so it can recover things the LLM may miss, especially:
- previous positions
- biographic details
- relationship evidence
- direct-vs-associated PEP distinctions

This is a practical compromise between latency and recall.

### Main entry point
- `run_full_screening(...)`

This function returns the final two-part contract:
- `pep`
- `adverse_media`

It is the canonical orchestration entry used by the API route.

---

## `exa_service.py`

### Purpose
`exa_service.py` is responsible for all Exa retrieval behavior. It translates a single user query into multiple targeted search expressions and merges the results into a ranked evidence pool.

### Main responsibilities
- build query variants for PEP retrieval
- build query variants for adverse-media retrieval
- derive alternate name forms from the query and from evidence
- call the Exa SDK asynchronously
- merge and deduplicate results across query fan-out
- return enough metadata for downstream logic to behave conservatively when retrieval is weak

### Important behaviors

#### 1. Name variant generation
The system does not rely on only the input string. It can generate and reuse variants such as:
- a shorter common name from a formal full name
- a fuller name inferred from trusted evidence
- alternate search forms for adverse media

This is especially important for cases where:
- official pages use the full formal name
- news or investigative pieces use a shorter common form

#### 2. Purpose-built query builders
The PEP and adverse-media search builders are different on purpose.

PEP queries emphasize:
- office holding
- public appointments
- party affiliation
- local-government rosters
- parliamentary and government records

Adverse-media queries emphasize:
- fraud
- corruption
- sanctions
- lawsuits
- money laundering
- drug network / narcotics language
- enforcement or investigation context

#### 3. Deduplication and thin-footprint signaling
Results are deduplicated by URL and query noise is reduced before ranking.
The service also marks retrieval as `thin_footprint` when the evidence base is shallow. That signal is used downstream to encourage conservative extraction behavior.

### Why this service matters
Many of the product-quality issues we encountered were not purely LLM problems. They were retrieval-shape problems.
Examples include:
- common-name vs formal-name adverse-media gaps
- local-government chairman roster discovery
- sparse evidence for historical roles
- false negatives caused by over-narrow formal-name search behavior

A large part of system quality now depends on this service producing a strong, diverse, deduplicated evidence set.

---

## `llm_provider.py`

### Purpose
`llm_provider.py` is the thin but important resilience layer around LiteLLM.

### Main responsibilities
- expose the configured provider credentials safely
- call the configured primary model
- fall back when rate-limit behavior or provider failures require it
- parse structured JSON from imperfect LLM responses

### Important behaviors

#### 1. Groq as the active inference provider
The current implementation uses Groq for inference, but it does so through LiteLLM. That means the application code is not tightly coupled to Groq-specific client code.

This was an intentional design choice so the system can switch providers later with less churn.

#### 2. JSON robustness
The provider layer helps deal with LLM output that is not perfectly clean JSON. It can strip surrounding markdown fences and recover structured payloads more reliably than a naive parse.

#### 3. Runtime guardrails
It fails fast when provider credentials are missing or still set to placeholders. This prevents confusing mid-pipeline failures.

### Why this service matters
This module is not where business logic lives, but it is where a large number of operational failures are caught and made survivable.

Without it, issues such as provider formatting noise, fallback handling, or key misconfiguration would bubble up as opaque failures.

---

## `llm_service.py`

### Purpose
`llm_service.py` owns prompt construction, evidence compaction, and structured extraction instructions.

### Main responsibilities
- build the PEP system prompt
- build the adverse-media system prompt
- compact and deduplicate search results before they reach the model
- enforce practical prompt budgets
- request structured JSON output for both screening domains

### Important behaviors

#### 1. Prompt compaction
This service aggressively trims result payloads before they reach the model. That includes:
- shortening long snippets
- deduplicating repeated headlines
- limiting the number of retained results
- applying character-budget constraints

This became necessary because some queries, especially politically prominent names, generated repetitive and noisy evidence bundles that increased latency and caused provider failures.

#### 2. Structured extraction, not free-form summarization
The prompts are designed to return JSON that can be normalized into the contract. The model is not being asked to write prose analysis for end users. It is being asked to produce structured compliance-oriented outputs.

#### 3. Conservative bias for sparse evidence
When retrieval is thin, the LLM is instructed more conservatively so it is less likely to hallucinate unsupported fields.

### Why this service matters
If retrieval controls what evidence the model sees, `llm_service.py` controls how much of it the model sees and in what form.

This is one of the main latency and reliability levers in the system.

---

## `normalization_service.py`

### Purpose
`normalization_service.py` is the deterministic trust boundary of the system.

It is by far the most important post-processing module in the current design. The LLM provides a structured first pass, but this service decides what actually survives into the final contract.

### Main responsibilities
- rank PEP and adverse-media results before LLM use
- normalize and validate the PEP contract
- normalize and validate the adverse-media contract
- infer risk levels and statuses from deterministic mappings
- clean malformed or noisy fields
- enforce evidence-backed direct-office logic
- distinguish direct PEPs from relatives and associates
- extract additional facts from evidence when the model leaves blanks or drifts

### Major areas of logic

#### 1. PEP taxonomy
The module contains the deterministic PEP risk taxonomy. This helps map offices into standardized levels such as:
- `High Risk (Level 1)`
- `High Risk (Level 2)`
- `Medium Risk (Level 3)`
- `Low Risk (Level 4)`

The taxonomy covers the main categories we needed to support, including:
- President and Vice President
- Governors and Deputy Governors
- Ministers, Commissioners, Special Advisers
- National Assembly members
- State House of Assembly members
- Local Government Council members and chairmen
- Supreme Court and Court of Appeal justices
- military and police command roles
- senior executives of government-owned corporations
- important political party officials

#### 2. Adverse-media scoring rubric
The module also contains deterministic adverse-media weight mappings. These weights are used to derive:
- per-item fallback severity
- aggregate weighted score
- final adverse-media status

This is important because raw LLM or search scores alone are not enough for consistent compliance-style outputs.

#### 3. Result ranking
Before the LLM sees anything, this module helps rank evidence based on:
- name overlap
- full-name vs surname-only behavior
- trusted source signals
- keyword relevance
- adverse-media risk cues

That ranking layer is a major defense against bad context going into the model.

#### 4. Identity normalization
This service contains a lot of the practical identity logic we had to add over time, including:
- recovering canonical full names from evidence
- handling common-name vs formal-name variants
- allowing three-part names to match trusted two-part variants when appropriate
- avoiding surname-collision false positives

#### 5. Direct PEP vs PEP association
One of the most important behaviors in this module is the distinction between:
- a person who directly holds or held public office
- a person who is only associated with a PEP, such as a family member

The logic now intentionally prevents family-of-PEP evidence from being promoted into a fake direct office classification.

For example:
- a son of a president should not become `is_pep: true` unless there is separate evidence that he actually holds office
- family association should set `pep_association: true` and populate `basis_for_pep_association`

#### 6. Position support validation
The system no longer trusts loose sentence co-occurrence as evidence of office holding.
It now relies more heavily on:
- explicit extracted office phrases
- role-defining words rather than place names
- whole-word office matching
- stronger evidence checks for previous positions

This was necessary to stop errors like:
- treating `governorship project` as proof of `governor`
- treating family-of-PEP political chatter as proof of direct office
- turning nearby mentions of other office holders into the screened person's office

#### 7. Historical role extraction
The module now supports previous-position recovery from biography-style phrasing such as:
- `former senator`
- `ex-governor`
- `served as the Governor of ...`
- `Senator for ...`
- `bowed out as Lagos governor`

This is especially important for official biography pages and reputable profile articles that describe earlier public roles in sentence patterns rather than structured lists.

#### 8. Deterministic fact extraction
To avoid over-relying on the LLM for sparse or unstable fields, this module can deterministically extract or backfill fields such as:
- current positions
- previous positions
- organisation or party
- education
- relatives
- associates
- country
- information recency
- some biographic hints like gender or date-of-birth where explicitly supported

The system is still conservative here. It does not force DOB or age when explicit support is absent.

#### 9. Adverse-media cleanup
The adverse-media side also relies heavily on this module for cleanup:
- discard neutral or non-adverse material
- normalize tags
- repair item-level metadata
- backfill named persons when the subject is clearly named
- replace zero item scores with fallback severity or ranked-result support

### Why this service matters
If the LLM is the flexible part of the system, `normalization_service.py` is the control system that prevents that flexibility from becoming unreliability.

Most of the product-quality improvements over time have ended up here.

---

## `audit_service.py`

### Purpose
`audit_service.py` is responsible for persisting a record of completed screenings.

### Main responsibilities
- open an async database session
- write a `ScreeningAuditLog` record
- store screening metadata and the final payload
- persist a disclaimer that the result is based on open-web intelligence rather than a licensed AML/KYC dataset

### Why this service matters
This supports traceability, operational review, and downstream compliance workflows.

Even when the API contract is the main product surface, the audit trail is critical for internal accountability.

---

## `rate_limit_service.py`

### Purpose
`rate_limit_service.py` provides basic protection against abuse and runaway cost.

### Main responsibilities
- increment a Redis-backed per-user screening counter
- enforce an hourly threshold
- throw `HTTP 429` when the quota is exceeded

### Why this service matters
This system performs live web retrieval and LLM inference. Both have cost and latency implications. Even a simple Redis-backed limiter meaningfully reduces operational risk.

---

## How the Pieces Work Together

The service layer is best understood as four stacked concerns.

### 1. Retrieval
Handled primarily by:
- `exa_service.py`
- ranking helpers in `normalization_service.py`

Goal:
- gather evidence
- diversify name/query forms
- suppress obvious noise early

### 2. Structured inference
Handled primarily by:
- `llm_service.py`
- `llm_provider.py`

Goal:
- transform messy web evidence into contract-shaped structured output

### 3. Deterministic control
Handled primarily by:
- `normalization_service.py`

Goal:
- keep only evidence-backed claims
- apply taxonomy and scoring rules
- resolve direct-vs-associated classification
- repair or reject weak model outputs

### 4. Operational governance
Handled by:
- `audit_service.py`
- `rate_limit_service.py`
- orchestration in `screening_service.py`

Goal:
- ensure the system behaves safely and predictably in production

---

## What Has Been Improved Over Time

The current service layer reflects a lot of practical refinement. Important improvements include:
- Groq inference through LiteLLM instead of a local Ollama dependency
- query variant fusion for common vs formal names
- prompt compaction to reduce latency and provider failures
- deterministic PEP taxonomy and adverse-media scoring rubrics
- stronger direct PEP vs family/associate handling
- more robust previous-position extraction from biography-style evidence
- improved adverse-media recall for common investigative patterns
- better adverse-item cleanup for persons, scores, sources, and tags
- tighter office-support validation so speculative political chatter does not create fake direct office holding
- better handling of local-government roster pages and chairman-style evidence

---

## Current Strengths

The service layer is now strongest in these areas:
- end-to-end orchestration is stable
- retrieval is flexible enough to support different naming variants
- the final contract shape is enforced consistently
- direct PEP, former-role, and PEP-association distinctions are much better controlled than before
- adverse-media classification is no longer dependent only on raw model prose
- latency is improved by parallelization and by keeping the LLM evidence slice compact

---

## Current Constraints and Remaining Watchouts

This service layer is much stronger than the initial version, but there are still practical limits to be aware of.

### 1. Open-web dependence
The system depends on what Exa can surface at screening time. If high-quality evidence is not retrieved, neither the model nor the deterministic layer can fully compensate.

### 2. Source-quality variance
Not all public-web sources are equally reliable. The ranking and normalization layers help, but evidence quality still matters greatly.

### 3. Sparse biographic fields
Fields like:
- DOB
- age
- some education details
- some images
still depend heavily on explicit evidence availability.

The system intentionally avoids forcing these fields when support is weak.

### 4. Adverse-media recall remains the hardest problem
False negatives are much lower than they were, but adverse-media recall is still the trickiest part of the product because it depends on:
- query design
- source surfacing
- whether the same person is described under multiple naming variants
- how directly an article frames allegations or legal findings

### 5. Not a licensed watchlist replacement
The output is suitable as an intelligence-enrichment and screening-support layer, but not as a substitute for licensed sanctions, AML, or proprietary compliance datasets.

---

## Why This Architecture Was Chosen

A fully agentic system was considered, but the current implementation intentionally stays mostly non-agentic.

That choice was deliberate for three reasons:

1. The main problems encountered were retrieval quality, evidence ranking, deterministic validation, and schema discipline.
2. Those problems are usually better solved with controlled search, normalization, and scoring than with a free-form agent loop.
3. Predictability matters for compliance use cases.

The current design therefore treats the LLM as a structured extraction component inside a larger deterministic framework, not as an autonomous decision-maker.

That gives the system a better balance of:
- flexibility
- explainability
- latency
- operational control

---

## Summary

The services package is not just a collection of helpers. It is the intelligence layer of the screening application.

Each module has a clear role:
- `screening_service.py` orchestrates
- `exa_service.py` retrieves
- `llm_provider.py` connects to the model safely
- `llm_service.py` shapes structured inference
- `normalization_service.py` enforces trust boundaries and business rules
- `audit_service.py` preserves traceability
- `rate_limit_service.py` protects cost and stability

Taken together, these services implement a production-minded screening flow that is fast enough for live use, structured enough for downstream systems, and controlled enough to avoid many of the common failure modes of naive search-plus-LLM pipelines.
