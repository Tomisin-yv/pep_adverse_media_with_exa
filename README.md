# PEP and Adverse Media Screening

Production-oriented screening system for open-web PEP and adverse media intelligence.

This project screens a person or entity against:

- politically exposed person (PEP) indicators
- adverse media / negative news indicators
- identity and relationship clues from open-web evidence

It is built as a **hybrid system**:

- Exa for retrieval
- Groq via LiteLLM for compact structured extraction
- deterministic normalization for final classification and cleanup

The goal is not just to find articles, but to return a usable screening contract with stronger guardrails against false positives and false negatives.

## What the System Does

For each screening request, the system:

1. retrieves PEP evidence from Exa
2. retrieves adverse-media evidence from Exa
3. optionally expands retrieval when the first pass is too thin
4. runs compact LLM extraction for PEP and adverse media
5. normalizes, reconciles, and validates the final output deterministically
6. stores an audit record of the screening

The current design is intentionally not fully agentic. It relies on:

- high-signal retrieval
- compact model inference
- strong deterministic post-processing

This keeps the system easier to reason about, cheaper to run, and safer to review.

## Stack

- Backend: FastAPI, SQLAlchemy, PostgreSQL, Redis, Celery
- Frontend: React, TypeScript, Tailwind CSS, React Query
- Search: Exa
- LLM inference: Groq via LiteLLM, with provider switching through environment variables

## Repository Structure

- [backend](./backend) - API, workers, retrieval, LLM, normalization, tests
- [frontend](./frontend) - user interface

Key backend services:

- [backend/app/services/screening_service.py](./backend/app/services/screening_service.py) - top-level screening orchestration
- [backend/app/services/exa_service.py](./backend/app/services/exa_service.py) - Exa query building and retrieval
- [backend/app/services/llm_service.py](./backend/app/services/llm_service.py) - compact structured extraction prompts
- [backend/app/services/llm_provider.py](./backend/app/services/llm_provider.py) - LiteLLM provider access and fallback handling
- [backend/app/services/normalization_service.py](./backend/app/services/normalization_service.py) - deterministic cleanup, ranking, evidence validation, and final contract shaping
- [backend/app/services/audit_service.py](./backend/app/services/audit_service.py) - screening audit persistence

## Current Architecture Notes

### Retrieval

The system uses staged Exa retrieval:

- Wave 1: smaller high-signal query set
- Wave 2: broader recall only when the first wave looks thin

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

This keeps token usage and latency under better control.

### Deterministic Normalization

The normalizer is the final decision-making layer for:

- direct PEP vs PEP association
- office validation
- current vs previous position reconciliation
- relationship cleanup
- adverse-media filtering and rescoring
- biography field cleanup

This layer is where most screening robustness lives.

## Output Shape

The main screening response contains:

- `pep`
- `adverse_media`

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

The current cost note lives here:

- [doc/request_cost_and_token_usage.md](./doc/request_cost_and_token_usage.md)

That note is the best place to look for:

- Exa call counts
- LLM call counts
- token implications
- current optimization opportunities

## Documentation

Useful project docs:

- [doc/services_overview.md](./doc/services_overview.md)
- [doc/exa_vs_tavily_for_screening.md](./doc/exa_vs_tavily_for_screening.md)
- [doc/request_cost_and_token_usage.md](./doc/request_cost_and_token_usage.md)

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
- audit-friendly final contracts

## Current Watchouts

- adverse recall still depends heavily on what Exa surfaces for a given name at that moment
- some local-government and biography-style pages can still require periodic normalization tightening
- provider-side LLM errors can still affect latency, even when final classification remains recoverable

## Recommendation for Contributors

When making changes:

- prefer improving retrieval quality or deterministic validation before adding more model dependence
- avoid hardcoding around one individual when a general evidence rule will do
- verify both correctness and regression names after touching normalization logic
- treat latency and robustness as a pair, not as separate concerns
