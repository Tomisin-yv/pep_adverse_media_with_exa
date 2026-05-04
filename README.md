# PEP and Adverse Media Screening

Production-oriented open-web screening for PEP detection, PEP association, and adverse media.

The system is built as a hybrid pipeline:

- Exa for staged retrieval
- Groq via LiteLLM for compact structured extraction
- deterministic normalization for final classification
- confidence, diagnostics, and aggregate risk layering on top

The goal is not just to find links. It is to return a screening contract that is reviewable, conservative, and harder to break on ambiguous names.

## What the System Does

For each screening request, the system:

1. retrieves PEP evidence from Exa
2. retrieves adverse-media evidence from Exa
3. reranks noisy identity results and optionally expands retrieval for thin or ambiguous cases
4. runs compact LLM extraction for PEP and adverse media
5. normalizes, reconciles, and validates the final output deterministically
6. builds confidence, diagnostics, and aggregate risk
7. stores an audit record of the screening

The current design is intentionally not fully agentic. It relies on:

- high-signal retrieval
- compact model inference
- strong deterministic post-processing

This keeps the system easier to reason about, cheaper to run, and safer to review.

## Stack

- Backend: FastAPI, SQLAlchemy, PostgreSQL, Redis, Celery
- Frontend: React, TypeScript, Tailwind CSS, React Query
- Search: Exa
- LLM inference: Groq via LiteLLM

## Repository Structure

- [backend](./backend) - API, workers, retrieval, LLM, normalization, tests
- [frontend](./frontend) - user interface

Key backend services:

- [backend/app/services/screening_service.py](./backend/app/services/screening_service.py) - top-level screening orchestration
- [backend/app/services/exa_service.py](./backend/app/services/exa_service.py) - Exa query building and retrieval
- [backend/app/services/llm_service.py](./backend/app/services/llm_service.py) - compact structured extraction prompts
- [backend/app/services/llm_provider.py](./backend/app/services/llm_provider.py) - LiteLLM provider access and fallback handling
- [backend/app/services/normalization_service.py](./backend/app/services/normalization_service.py) - deterministic cleanup, ranking, evidence validation, and final contract shaping
- [backend/app/services/identity_rerank_service.py](./backend/app/services/identity_rerank_service.py) - identity-aware result filtering before model analysis
- [backend/app/services/confidence_service.py](./backend/app/services/confidence_service.py) - confidence scoring and diagnostics
- [backend/app/services/risk_engine.py](./backend/app/services/risk_engine.py) - aggregate risk scoring
- [backend/app/services/audit_service.py](./backend/app/services/audit_service.py) - screening audit persistence

## Current Architecture Notes

### Retrieval

The system uses staged Exa retrieval:

- Wave 1: smaller high-signal query set
- Wave 2: broader recall only when the first wave looks thin
- Ambiguity fallback: small variant expansion when reranking strips noisy results down too far
- Hard-case fallback: narrow extra query pack for severe remaining ambiguity

This is true for both:

- `search_pep()`
- `search_adverse_media()`

This design reduces unnecessary Exa calls on the happy path without dropping harder-case recall.

### LLM Use

The LLM does not see the full Exa result set.

Instead:

- PEP evidence is compacted before prompting
- adverse-media evidence is compacted before prompting
- one side is skipped entirely when retrieval returns nothing
- the LLM is used for extraction, not final truth

This keeps token usage and latency under better control.

### Deterministic Normalization

The normalizer is the final decision-making layer for:

- direct PEP vs PEP association
- office validation
- current vs previous position reconciliation
- relationship cleanup
- adverse-media filtering and rescoring
- biography field cleanup
- internal-field stripping before the final API response

This layer is where most screening robustness lives.

### Confidence and Risk

Each screening also produces:

- `confidence`
  - identity confidence
  - evidence strength
  - source quality
  - overall confidence
- `diagnostics`
  - thin-footprint and ambiguity hints
  - rerank and fallback metadata
  - audit log error visibility when audit persistence fails
- `aggregate_risk`
  - a top-level risk score, risk band, and explanation built from PEP, adverse, and confidence signals

## Output Shape

The main screening response contains:

- `pep`
- `adverse_media`
- `confidence`
- `diagnostics`
- `aggregate_risk`

Typical `pep` fields include:

- `name`
- `is_pep`
- `pep_level`
- `pep_association`
- `basis_for_pep_association`
- `organisation_or_party`
- `current_positions`
- `previous_positions`
- `reason`

Typical `adverse_media` fields include:

- `query`
- `total`
- `media`
- `weighted_score`
- `reason`
- `status`

## Local Development

### Prerequisites

- Docker Desktop
- a valid Exa API key
- Groq / LiteLLM model credentials configured in `.env`

### Setup

1. Copy `.env.example` to `.env`
2. Fill in real API credentials
3. Start services:

```bash
docker compose up --build
```

### Local URLs

- Backend API docs: [http://localhost:8001/docs](http://localhost:8001/docs)
- Frontend: [http://localhost:5173](http://localhost:5173)

### Docker Services

From [docker-compose.yml](./docker-compose.yml):

- `backend` - FastAPI app
- `worker` - Celery worker
- `frontend` - React app
- `db` - PostgreSQL
- `redis` - Redis

## Environment Notes

Important rules currently baked into the implementation:

- Groq is the default inference provider
- all model calls go through [backend/app/services/llm_provider.py](./backend/app/services/llm_provider.py)
- `litellm==1.83.0` is pinned exactly
- thin-footprint results are never auto-cleared
- audit logging is best-effort and must not fail the request

There is also an optional Exa structured-summary flag in config:

- `EXA_USE_STRUCTURED_SUMMARIES=true`

When enabled, Exa structured summaries are treated as **extra evidence hints**, not final truth.

## Testing

Run the main backend regression suite:

```bash
python -m pytest backend/tests/test_screening_service.py -q
```

Compile check:

```bash
python -m compileall backend
```

## Cost and Latency

The system has already been tuned to reduce unnecessary request cost:

- staged Exa retrieval instead of immediate full fan-out
- no extra variant retrieval when base queries already cover the same variant
- no LLM analysis on a side that retrieved no evidence
- compact evidence passed to the LLM
- identity reranking before downstream analysis to reduce wasted prompt budget on noisy matches

The detailed docs folders are intentionally ignored from git in the current setup, so the README should be treated as the stable project overview.

## Practical Caveats

- This is an intelligence enrichment tool, not a licensed AML/KYC database
- open-web evidence can be noisy, stale, duplicated, or misleading
- screening results should not be used as the sole basis for compliance decisions
- retrieval quality still matters a lot, especially on ambiguous names and thin-footprint subjects

## Current Strengths

- strong direct-PEP normalization for common Nigerian public-office patterns
- local-government role handling
- better resilience against same-surname and family-of-PEP confusion
- tighter adverse-media filtering than a raw search pipeline
- confidence and diagnostics for reviewer visibility
- aggregate-risk output for top-level triage
- audit-friendly final contracts

## Current Watchouts

- adverse recall still depends heavily on what Exa surfaces for a given name at that moment
- some local-government and biography-style pages can still require periodic normalization tightening
- provider-side LLM errors can still affect latency, even when final classification remains recoverable
- high-profile misspellings and low-footprint relatives can still be hard without stronger evidence

## Recommendation for Contributors

When making changes:

- prefer improving retrieval quality or deterministic validation before adding more model dependence
- avoid hardcoding around one individual when a general evidence rule will do
- verify both correctness and regression names after touching normalization logic
- treat latency and robustness as a pair, not as separate concerns
