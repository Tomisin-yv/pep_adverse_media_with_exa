# Exa vs Tavily for PEP and Adverse-Media Screening

## Purpose of This Document

This document compares the current Exa-based implementation in this project with the alternative path we would likely have taken if we had built the screening system on Tavily instead.

The goal is not to defend a prior choice. The goal is to assess, as fairly as possible, which search and extraction stack is better suited to this specific use case:

- PEP identification
- PEP association detection
- adverse-media detection
- evidence-backed structured output
- low enough latency for interactive screening
- enough retrieval quality to reduce false positives and false negatives

This comparison is based on:
- the architecture already implemented in this repository
- the current official Exa documentation
- the current official Tavily documentation

It is written for technical and product stakeholders rather than for SDK implementers.

---

## Short Answer

For this specific use case, **Exa is the better primary fit today**, but not by an overwhelming margin.

That recommendation is based on the fact that this system is not a generic research assistant. It is a structured screening workflow where the hardest problems are:
- retrieving the right evidence for the right person
- reconciling common and formal name variants
- extracting useful page content without exploding token cost
- keeping the LLM grounded in a compact but high-signal evidence set

Exa currently fits those needs slightly better because it gives us:
- strong search plus content retrieval in one flow
- token-efficient highlight-oriented retrieval
- flexible search depth and latency-quality tradeoffs
- a retrieval style that has worked well for entity-centric screening once normalized properly

Tavily is still a serious option. In some respects it is simpler and more explicit. If we were building a broader agentic research assistant, or if we wanted a more modular search-plus-extract-plus-crawl pipeline out of the box, Tavily could be very attractive.

But for **PEP and adverse-media screening with structured contracts**, Exa has the edge.

---

## What We Built with Exa

The current system is built around an Exa-first retrieval model.

### In practice, that means:
- we generate multiple PEP and adverse-media query variants for a screened person
- we use Exa search to retrieve ranked results and page content
- we send a compact evidence slice to LiteLLM for structured extraction
- we keep a slightly broader ranked evidence slice for deterministic normalization
- we use normalization rules to correct drift in:
  - PEP classification
  - PEP association
  - previous positions
  - adverse-media severity
  - direct-vs-associated identity handling

### Exa is being used here for:
- public-web entity discovery
- clean page text retrieval
- highlight/snippet retrieval
- multi-variant evidence collection
- recency-aware news and profile retrieval

### What this enabled
Exa gave us a practical foundation for:
- common-name and formal-name reconciliation
- recovery of historical roles from biographies and news profiles
- adverse-media recall from investigative and news-style sources
- narrow prompt compaction without a separate extraction stage for most cases

In other words, Exa did not solve the screening problem by itself, but it gave us a retrieval substrate that supported the hybrid deterministic-plus-LLM architecture we ended up needing.

---

## What We Likely Would Have Built with Tavily

If this same system had been built on Tavily, the architecture would likely have been slightly different.

### Most likely Tavily design
Instead of leaning on a single primary search-and-contents flow, we probably would have used a more explicit two-step retrieval pattern:

1. Tavily Search for query fan-out and source discovery
2. Tavily Extract for selected URLs only
3. LLM analysis over the extracted pages
4. Deterministic normalization, similar to what we already have now

### Why that likely changes the architecture
Tavily's documentation emphasizes:
- AI-oriented web search
- raw content extraction
- explicit extract depth choices
- crawl/map/research primitives

That pushes the design toward a more explicit pipeline where we choose which URLs to fully extract after search rather than relying as heavily on search responses that already include the content shape we need.

### What would probably stay the same
Even with Tavily, most of the business logic we wrote would still be needed:
- deterministic PEP taxonomy
- adverse-media weighting
- direct PEP vs PEP association handling
- identity disambiguation
- current vs previous office recovery
- false-positive suppression

So this is important: **switching to Tavily would not eliminate the need for our normalization layer**. That layer exists because the screening problem itself is messy, not because Exa is imperfect.

---

## Comparison Criteria

To keep this fair, the comparison below is based on the requirements of this system rather than generic search-engine preferences.

We care about:
1. entity retrieval quality
2. content extraction quality
3. latency
4. token efficiency
5. name-variant handling
6. adverse-media recall
7. implementation complexity
8. operational flexibility
9. suitability for a compliance-style screening workflow

---

## 1. Entity Retrieval Quality

### Exa
Exa is built as an AI-oriented search engine and explicitly supports search plus content retrieval in one flow. Its documentation also emphasizes multiple search types with different latency-quality profiles and an embeddings-based search stack.

For this project, Exa performed well once we added deterministic ranking and normalization around it.

Where Exa helped most:
- retrieving official pages and profile-style content for office holders
- surfacing shorter and longer naming variants of the same person
- pulling enough context for us to recover previous positions and supporting biography details

Where Exa needed help:
- it still surfaced noise for politically prominent names
- it sometimes favored current-official pages too heavily, which hurt historical-role recall until we adjusted the evidence window
- adverse-media recall could still vary by exact naming form until we improved variant fusion

### Tavily
Tavily also positions itself as an AI-oriented search system. Its search product is built to return ranked, LLM-friendly results and its docs emphasize that it aggregates and processes content for AI use.

Tavily would likely be competitive here, especially for:
- straightforward query-based source discovery
- search flows where we later choose a few URLs for extraction
- research stacks that mix search, crawl, and extract more explicitly

### Assessment
On raw retrieval quality alone, this is close.

If we were building a general-purpose AI search assistant, I would call this nearly even.
For **entity-centric screening with lots of name-variant sensitivity**, Exa has shown a better fit in practice for this project.

**Edge: Exa**

---

## 2. Content Extraction Quality

### Exa
Exa provides a Contents API and can return page text, summaries, and highlights. Its docs explicitly recommend using search with contents for many web-search use cases. Exa also supports content retrieval directly in search flows.

In this project, that mattered because we often needed:
- page text
- compact content excerpts
- usable evidence without a second explicit extraction pass

### Tavily
Tavily has a dedicated Extract API and clearly exposes extraction depth options such as `basic` and `advanced`. Its docs also describe extraction from one or more URLs, including JavaScript-rendered pages and a two-step "search then extract" pattern.

This is a genuine strength.

If we wanted to be very deliberate about extracting only a handful of chosen pages after search, Tavily gives a clean model for that. In some teams, that may even be preferable because it is more explicit and easier to reason about operationally.

### Assessment
If the question is "which product has the cleaner explicit extraction story?" Tavily is very compelling.
If the question is "which one better supports our existing search-plus-compact-evidence pipeline with fewer moving parts?" Exa still fits better.

**Edge: Slight Exa advantage for this project's current architecture; Tavily advantage for explicit two-step extract workflows**

---

## 3. Latency

### Exa
Exa exposes multiple search types with different latency-quality tradeoffs, including faster and deeper modes. That is useful for this product because not every screening request needs the same retrieval depth.

In our implementation, we also reduced latency by:
- running PEP and adverse retrieval in parallel
- running both LLM analyses in parallel
- only expanding query variants when needed
- keeping the LLM evidence slice smaller than the deterministic evidence slice

Exa's ability to provide search plus content in one flow helps reduce orchestration overhead.

### Tavily
Tavily can be fast, but the moment we adopt the more deliberate two-step flow that Tavily itself often recommends for better accuracy, we introduce an extra decision point:
- search first
- then extract selected URLs

That can improve control and sometimes quality, but it usually adds orchestration and latency overhead relative to a one-flow search-and-contents setup.

### Assessment
For an interactive screening API where users are waiting on a response, Exa has the practical latency advantage in the architecture we actually built.

**Edge: Exa**

---

## 4. Token Efficiency

### Exa
This is one of Exa's strongest points for this use case.

Exa has been investing in compact highlights and token-efficient content usage. For a screening system where we care about:
- many repeated queries
- evidence compaction
- keeping LLM prompts small
- preserving enough signal for deterministic post-processing
that matters a lot.

### Tavily
Tavily also supports AI-ready content flows, but its model is somewhat more naturally aligned with ?search, then explicitly extract. That can be efficient if we extract only a small number of URLs, but it places more of the token-budget discipline on us.

### Assessment
Because this system is highly sensitive to prompt size, duplicated headlines, repetitive reporting, and retrieval noise, Exa's compact content model is a better fit.

**Edge: Exa**

---

## 5. Name-Variant Handling

### Exa
This turned out to be a decisive practical issue in the project.

Examples like:
- `Bola Tinubu`
- `Bola Ahmed Tinubu`
- shorter and fuller identity forms
showed that the search layer needs to support multi-variant evidence collection very well.

Exa worked well with the variant-building and deterministic fusion logic we implemented.

### Tavily
Tavily could also support variant-based search, but we would likely need to be more explicit in curating search results and extracted pages in a second stage to get the same level of consistency.

### Assessment
Both can support variant logic, but Exa has already proven a better fit in this repository's architecture.

**Edge: Exa**

---

## 6. Adverse-Media Recall

### Exa
Adverse-media recall has been one of the hardest parts of the product. Exa did not solve that automatically, but it gave us enough flexibility to improve it with:
- broader negative query vocabularies
- common-name/formal-name variant fusion
- better ranked-result inheritance
- deterministic adverse scoring and cleanup

### Tavily
Tavily could likely support a strong adverse-media pipeline too, especially in a search-then-extract workflow where we carefully choose the pages to fully process. That may even help in some cases by reducing noise before extraction.

### Assessment
This one is close, and I do not think it would be honest to say Exa is categorically superior here.

The main determinant is not the engine alone. It is the combination of:
- query design
- ranking
- extraction discipline
- normalization logic

Still, given what we have already built and tuned, Exa remains the more proven fit in this codebase.

**Edge: Slight Exa advantage in this implementation; conceptually close**

---

## 7. Implementation Complexity

### Exa
Exa let us build a relatively compact pipeline:
- search
- retrieve content/highlights
- rank
- analyze
- normalize

This reduced the need for a separate extraction orchestration stage for most flows.

### Tavily
A Tavily-based implementation would likely be a little more explicit and a little more modular, but also a little more complex in practice for this use case because we would probably end up managing:
- search selection
- extraction target selection
- extraction depth choices
- perhaps more branching between quick and deep paths

### Assessment
Tavily may look simpler at the API level in some places, but for this specific screening system I think it would result in a slightly more operationally complex pipeline.

**Edge: Exa**

---

## 8. Operational Flexibility

### Exa
Exa gives us:
- search
- contents
- similar-page discovery
- answer/research style capabilities
- latency-quality search modes

That gives room to grow without changing the core retrieval vendor immediately.

### Tavily
Tavily also offers strong operational primitives such as:
- search
- extract
- crawl
- map
- research

This is a meaningful strength.
If we were building a broader web-research platform or a more agentic discovery product, Tavily's explicit primitives might be more attractive.

### Assessment
This is one of the fairest places to say Tavily may actually be stronger for certain adjacent use cases.

For example, if the future product expands into:
- deeper site-wide research
- explicit crawling
- multi-page source harvesting
- more autonomous investigation workflows
Tavily becomes especially compelling.

**Edge: Tavily for broader research/crawl workflows; near-even for this screening product**

---

## 9. Suitability for Compliance-Style Screening

### Exa
Exa works well when the main need is:
- retrieve the right evidence quickly
- compact it efficiently
- feed a structured screening pipeline
- keep prompt size and latency manageable

That maps closely to what this application is doing.

### Tavily
Tavily would also work, but it feels slightly better aligned to a more explicit web-research stack than to a high-throughput contract-oriented screening workflow.

### Assessment
For the shape of this product, Exa feels more native to the workflow we actually need.

**Edge: Exa**

---

## Summary Table

| Dimension | Exa | Tavily | Better Fit Here |
|---|---|---|---|
| Entity retrieval quality | Strong for search + content in one flow | Strong, especially with explicit search-first pipelines | Exa |
| Content extraction | Strong integrated contents/highlights | Strong dedicated extract model | Slight Exa edge for this system |
| Latency | Better for the current one-flow architecture | Good, but two-step flows may cost latency | Exa |
| Token efficiency | Strong highlight-oriented fit | Good, but more discipline likely pushed to app layer | Exa |
| Name-variant handling | Proven fit in this repo | Feasible, likely more manual orchestration | Exa |
| Adverse-media recall | Good with query/normalization tuning | Potentially competitive | Slight Exa edge here |
| Implementation complexity | Lower in this architecture | Likely somewhat higher for this exact workflow | Exa |
| Broader crawl/research flexibility | Good | Very strong | Tavily |
| Compliance-style structured screening fit | Strong | Good | Exa |

---

## Recommendation

### Recommendation for this repository
**Stay with Exa as the primary retrieval layer.**

### Why
1. It aligns better with the architecture we already built and tuned.
2. It supports low-latency search-plus-content retrieval well.
3. It works well with the compact-evidence-plus-deterministic-normalization pattern that now drives most of the system quality.
4. It gives us strong enough search flexibility without forcing a larger orchestration rewrite.

### Why this is not a biased recommendation
This is not because Tavily is weak.
Tavily has real strengths, especially in:
- explicit extraction flows
- crawl/map/research workflows
- agentic or research-heavy use cases

If the product direction changes toward broader investigative research rather than fast structured screening, Tavily may become the better choice or a very strong secondary tool.

### The practical decision
For **PEP and adverse-media screening with structured contract output**, Exa is the better primary fit.
For **deeper web research or future crawl-heavy expansion**, Tavily is worth keeping on the shortlist.

---

## Migration View

If we ever decide to evaluate Tavily seriously, the right way to do it would not be a full rewrite first.

A better approach would be:
1. keep the normalization layer unchanged
2. add a retrieval abstraction for Exa vs Tavily
3. replay a benchmark set of real names across both providers
4. compare:
   - latency
   - direct PEP accuracy
   - PEP-association accuracy
   - previous-position recovery
   - adverse-media recall
   - source quality
   - token usage

That would turn the vendor decision from a theoretical discussion into a measurable one.

---

## Sources

Official sources used for this comparison:
- Exa Search docs: https://exa.ai/docs/reference/search
- Exa Contents docs: https://exa.ai/docs/reference/contents-api-guide
- Exa Python SDK docs: https://exa.ai/docs/sdks/python-sdk
- Exa search overview and latency/search-type guidance: https://exa.ai/docs/reference/search-api-guide
- Tavily Search docs: https://docs.tavily.com/api-reference/endpoint/search
- Tavily Extract docs: https://docs.tavily.com/documentation/api-reference/endpoint/extract
- Tavily extract tutorial: https://docs.tavily.com/examples/quick-tutorials/extract-api
- Tavily content extraction guidance: https://help.tavily.com/articles/3363168593-extracting-web-content-using-tavily
