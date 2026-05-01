# Request Cost and Token Usage

## Purpose

This note explains what one screening request currently costs in terms of:

- Exa API calls
- LLM calls
- approximate token usage
- the main latency and cost drivers

It reflects the **current staged retrieval design**, not the older always-fan-out design.

## High-Level Request Flow

A normal screening request goes through these layers:

1. PEP retrieval through Exa
2. Adverse-media retrieval through Exa
3. Optional name-variant expansion when the first pass is thin
4. LLM extraction for PEP
5. LLM extraction for adverse media
6. Deterministic normalization and reconciliation

Main orchestration:

- [backend/app/services/screening_service.py](../backend/app/services/screening_service.py)

Retrieval:

- [backend/app/services/exa_service.py](../backend/app/services/exa_service.py)

LLM analysis:

- [backend/app/services/llm_service.py](../backend/app/services/llm_service.py)
- [backend/app/services/llm_provider.py](../backend/app/services/llm_provider.py)

## Important Design Change

The system no longer fires the full Exa fan-out immediately on the happy path.

Both `search_pep()` and `search_adverse_media()` now use **staged retrieval**:

- **Wave 1**: a smaller, high-signal set of Exa searches
- **Wave 2**: only runs when Wave 1 still looks thin

This matters because the real base request is now materially cheaper than the older design.

## Exa Call Usage

## Base PEP Retrieval

`search_pep()` now uses:

- **Wave 1:** `4` Exa calls
  - `3` priority PEP queries
  - `1` geo-scoped professional-profile/news pass when country is provided
- **Wave 2:** up to `3` more Exa calls
  - the next `3` priority queries
  - only runs when Wave 1 evidence is still thin

So one PEP search phase now costs:

- **happy path:** `4` Exa calls
- **thin/ambiguous path:** up to `7` Exa calls

Raw result slots per PEP phase:

- `num_results=10` per Exa call by default
- **Wave 1 only:** up to `40`
- **Wave 1 + Wave 2:** up to `70`

## Base Adverse Retrieval

`search_adverse_media()` now uses:

- **Wave 1:** `6` Exa calls
  - `4` priority adverse queries
  - `1` credible-domain fraud/corruption pass
  - `1` credible-domain bare-name pass
- **Wave 2:** up to `5` more Exa calls
  - the next `4` adverse queries
  - `1` open-web asset-forfeiture / money-laundering themed pass
  - only runs when Wave 1 evidence is still thin

So one adverse search phase now costs:

- **happy path:** `6` Exa calls
- **thin/ambiguous path:** up to `11` Exa calls

Raw result slots per adverse phase:

- `num_results=10` per Exa call by default
- **Wave 1 only:** up to `60`
- **Wave 1 + Wave 2:** up to `110`

## Base Exa Total Per Request

Without any name-variant expansion:

- **best-case happy path:** `10` Exa calls
  - `4` PEP
  - `6` adverse
- **base request with both second waves fired:** `17` Exa calls
  - `7` PEP
  - `10`? No, `11` adverse

So the real base request envelope is:

- **10 to 18 Exa calls**

More precisely:

- PEP: `4–7`
- adverse: `6–11`
- combined: **`10–18`**

Raw result envelope before de-duplication:

- **happy path:** `100` raw result slots
- **full staged base path:** `180` raw result slots

## Conditional Exa Expansions

The request can still perform additional retrieval when the first pass looks too thin.

This is the part that most heavily drives Exa spend on harder names.

## 1. Variant Expansion

`_expand_variant_searches()` can run when the initial footprint is sparse.

It may trigger up to:

- `2` extra PEP search phases
- `2` extra adverse search phases

Important: each of those is **not one Exa call**. Each one is a full nested search phase with its own staged fan-out.

So the true added Exa cost is:

- **extra PEP:** `2 × (4–7)` = `8–14` Exa calls
- **extra adverse:** `2 × (6–11)` = `12–22` Exa calls

Total added Exa calls from this expansion:

- **`20–36` Exa calls**

Those nested searches use `num_results=6`, so the extra raw-result envelope is lower per call than the base path, but the call count still matters.

## 2. Adverse Expansion From PEP Identity

`_expand_adverse_from_pep_identity()` can run when adverse recall still looks weak after the main pass.

It may trigger up to:

- `3` extra adverse search phases

Again, each of those is a full adverse search phase:

- `3 × (6–11)` = **`18–33` extra Exa calls**

These also use `num_results=6`.

## Practical Exa Envelope

### Happy path

- **10 Exa calls**

### Base staged path with second waves

- **up to 18 Exa calls**

### Expanded hard-case path

If both variant expansion and identity-driven adverse expansion fire, Exa usage can become much larger:

- base request: `10–18`
- variant expansion: `20–36`
- identity-driven adverse expansion: `18–33`

Practical high end:

- **`48–87` Exa calls**

That is not the normal path, but it is the true architecture-level envelope now.

## Why this matters

The main Exa cost story is no longer just “how many calls in the base flow.”

The real cost driver is:

- how often the request falls into nested expansion phases

That is where both latency and rate-limit risk rise sharply.

## LLM Call Usage

## Normal Path

The orchestration can now make:

- `1` PEP LLM call
- `1` adverse LLM call

But there is now an important optimization:

- if ranked PEP results are empty, the PEP LLM call is skipped
- if ranked adverse results are empty, the adverse LLM call is skipped

So app-level LLM call count per request is now:

- **0 calls** if both sides are empty
- **1 call** if one side is empty
- **2 calls** on the normal path

## JSON Repair Retry

Both analysis functions still use structured JSON parsing with one repair attempt.

So each LLM analysis task can make:

1. one normal structured-output call
2. one repair call if the first response is malformed

So worst case at the app layer:

- PEP: up to `2` calls
- adverse: up to `2` calls

Total:

- **0–4 app-level LLM calls**

## Provider Fallback

`call_llm()` can still retry on fallback provider/model when the primary one rate-limits or fails.

So provider-level completion count can exceed app-level call count.

Theoretical worst case:

- **up to 8 provider completions**

That is still an upper bound, not the normal case.

## LLM Prompt Compaction

The LLM still does **not** see the full Exa result set.

## PEP Prompt Compaction

`_compact_pep_results()` keeps:

- up to **4 distinct results**
- up to **2600 characters** of compacted evidence

Each compacted item typically contains:

- title
- URL
- published date
- one highlight

## Adverse Prompt Compaction

`_compact_adverse_results()` keeps:

- up to **3 distinct results**
- up to **2000 characters** of compacted evidence

Each compacted item typically contains:

- title
- URL
- published date
- one highlight
- credibility flag
- search score

This remains the main reason LLM cost is more controlled than Exa call volume.

## Approximate Token Usage

We previously measured a representative live example using the real prompt-building path.

Example subject:

- `Bola Ahmed Tinubu`

Observed approximate prompt sizes:

### PEP LLM Prompt

- system prompt: about `44` tokens
- user prompt: about `995` tokens
- total input: about **`1,040` tokens**
- configured output cap: `1400`

### Adverse LLM Prompt

- system prompt: about `117` tokens
- user prompt: about `661` tokens
- total input: about **`780` tokens**
- configured output cap: `1200`

### Typical Combined LLM Input

When both LLM calls run:

- **~1,820 input tokens**

Configured combined output ceiling:

- **2,600 output tokens**

### Repair-Path Output Ceiling

If both repair calls fire:

- repair cap for PEP: `900`
- repair cap for adverse: `900`

Additional output ceiling:

- **1,800 output tokens**

Worst-case configured output envelope:

- **4,400 output tokens**

This is still a ceiling, not the average spend.

## Updated Summary Table

| Scenario | Exa Calls | Raw Result Slots Before Dedupe | LLM Calls | Approx Input Tokens | Configured Output Ceiling |
|---|---:|---:|---:|---:|---:|
| Happy-path base request | 10 | 100 | 0-2 | 0 to ~1,820 | 0 to 2,600 |
| Base request with second waves | 18 | 180 | 0-2 | 0 to ~1,820 | 0 to 2,600 |
| Base + variant expansion | 30-54 | lower per nested phase because `num_results=6` | 0-4 | similar prompt sizes | 0 to 4,400 |
| Base + adverse identity expansion | 28-51 | lower per nested phase because `num_results=6` | 0-4 | similar prompt sizes | 0 to 4,400 |
| Practical high end | 48-87 | large, highly case-dependent | 0-4 | similar prompt sizes | 0 to 4,400 |
| Provider-rate-limit worst case | same Exa envelope | same | 4 app-level / up to 8 provider completions | similar prompt sizes | same output caps spread across retries |

## What Costs the Most

## Exa

The biggest cost and latency driver is still Exa retrieval, especially:

- adverse search fan-out
- nested variant expansion
- nested identity-driven adverse expansion

Even after staged retrieval, Exa remains the dominant request-volume cost center.

## LLM

The LLM side is still comparatively controlled because:

- evidence is compacted aggressively
- one side can now be skipped entirely if retrieval is empty
- the normal path is still only two analyses max

So LLM cost matters, but it is still less explosive than retrieval expansion.

## Main Latency Drivers

From most important to least important:

1. Exa nested expansion phases
2. Exa base adverse retrieval
3. LLM provider latency / retries
4. JSON repair retries

One important note:

- PEP and adverse LLM analyses still run in parallel

So some LLM latency is hidden behind concurrency.

## Best Optimization Opportunities

## 1. Keep expansion disciplined

This is still the best place to optimize safely.

Why:

- expansions multiply Exa calls much faster than anything else
- they are the main source of rate-limit pressure
- they dominate hard-case latency

## 2. Keep staged retrieval

This is already a good optimization and should stay.

Why:

- it keeps the happy path much lighter
- it reduces burstiness
- it helps avoid Exa rate-limit issues on ordinary names

## 3. Avoid redundant variant work

The current `_variant_needs_separate_search(...)` guard is important and should remain.

Why:

- it prevents paying again for a variant already covered by the base query pack
- it reduces unnecessary nested Exa phases without weakening recall

## 4. Be conservative about more LLM trimming

The current LLM compaction is already doing meaningful work.

Further trimming is possible, but the risk of quality loss is higher than the likely savings unless real traffic data proves otherwise.

## Bottom-Line Recommendation

For planning purposes, use these mental models:

### Normal request

- **10 Exa calls**
- **0–2 LLM calls**
- **up to ~1.8k LLM input tokens** when both LLM analyses run

### Thin-footprint / harder request

- **18 Exa calls** before nested expansions
- **0–2 LLM calls**, or more at retry time

### Hard ambiguous request with expansions

- Exa usage can climb sharply because each “extra search” is really a nested search phase
- this is where the real cost and latency risk lives

So the best optimization target remains:

- **Exa retrieval discipline**, especially expansion behavior

not:

- aggressive LLM token trimming

because the current architecture is now much better on the happy path, but still retrieval-heavy on harder names.
