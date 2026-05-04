"""LiteLLM provider wrapper used by screening prompts.
 
This module is the single integration point between the application and the
underlying LLM API (currently Groq via LiteLLM).  All LLM calls in the
screening pipeline route through :func:`call_llm`, which handles credential
configuration, the primary → fallback retry path, and error surfacing.
 
Public API
----------
    call_llm()           – Make a chat-completion call with automatic rate-limit retry.
    parse_json_response()– Parse raw model text into a Python dict or list.
 
Internal helpers
----------------
    _completion()              – Thin wrapper around ``litellm.completion``.
    _configure_provider_env()  – Inject/remove provider credentials from the environment.
"""
 
import json
import os
import time
from typing import Any
 
import litellm
 
from backend.app.config import settings
 
# Silence LiteLLM's verbose request/response logging in production.
# Set to True locally when debugging LLM call shapes.
litellm.set_verbose = False
 
# Model identifiers are read once at import time from application config.
# PRIMARY_MODEL is used for all calls; FALLBACK_MODEL is only tried on
# rate-limit errors from the primary.
PRIMARY_MODEL = settings.llm_primary_model
FALLBACK_MODEL = settings.llm_fallback_model
 
 
def _configure_provider_env() -> None:
    """Inject or remove provider API credentials from the process environment.
 
    LiteLLM reads provider credentials (e.g. ``GROQ_API_KEY``) from the
    environment at call time rather than from constructor arguments.  This
    helper ensures that only credentials for *configured* providers are present,
    so that LiteLLM does not attempt to authenticate with a placeholder key and
    produce a confusing auth error.
 
    Called immediately before every :func:`call_llm` invocation so that
    credential changes (e.g. during testing) are picked up without restart.
    """
    if not settings.is_placeholder_secret(settings.groq_api_key):
        # Real key present — expose it so LiteLLM can authenticate with Groq.
        os.environ["GROQ_API_KEY"] = settings.groq_api_key
    else:
        # Placeholder or empty — remove the env var entirely so LiteLLM fails
        # with a clear "key not configured" message rather than a 401 from Groq.
        os.environ.pop("GROQ_API_KEY", None)
 
 
def call_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 2000,
    temperature: float = 0.1,
    model: str | None = None,
) -> str:
    """Call the configured LiteLLM model with an automatic fallback path for rate limits.
 
    Retry strategy
    --------------
    On a ``RateLimitError`` from the primary model, the function sleeps for 4
    seconds and retries once on the fallback model with a reduced ``max_tokens``
    cap (900).  This covers transient Groq rate-limit bursts without requiring
    the caller to implement retry logic.
 
    All other exceptions (network errors, auth failures, malformed responses)
    are wrapped in a ``RuntimeError`` and re-raised immediately — no silent
    suppression.
 
    Args:
        system_prompt: The system-role prompt string.
        user_prompt:   The user-role prompt string containing the task and evidence.
        max_tokens:    Maximum tokens to generate (default 2000).
        temperature:   Sampling temperature; 0.0 for deterministic extraction,
                       slightly higher for creative tasks (default 0.1).
        model:         Optional model override; uses ``PRIMARY_MODEL`` when ``None``.
 
    Returns:
        The stripped text content of the first choice in the model response.
 
    Raises:
        RuntimeError: If the Groq API key is not configured.
        RuntimeError: If both the primary call and the rate-limit fallback fail.
    """
    model_to_use = model or PRIMARY_MODEL
    _configure_provider_env()
 
    # Guard: fail fast with a clear message rather than letting LiteLLM send
    # a request with a missing key and returning a confusing 401 error.
    if not os.environ.get("GROQ_API_KEY") and model_to_use.startswith("groq/"):
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Set a real key in .env before running live screenings."
        )
 
    try:
        response = _completion(model_to_use, system_prompt, user_prompt, max_tokens, temperature)
        return response.choices[0].message.content.strip()
 
    except litellm.exceptions.RateLimitError:
        # Brief sleep before the fallback attempt to let the rate-limit window
        # partially reset without burning the fallback model's quota immediately.
        time.sleep(4)
        response = _completion(
            FALLBACK_MODEL,
            system_prompt,
            user_prompt,
            min(max_tokens, 900),  # Reduced cap — fallback model is smaller
            temperature,
        )
        return response.choices[0].message.content.strip()
 
    except Exception as exc:
        raise RuntimeError(f"LLM call failed on both primary and fallback: {exc}") from exc
 
 
def _completion(
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
):
    """Send one chat-completion request through LiteLLM.
 
    This thin wrapper exists to keep :func:`call_llm` readable and to make it
    easy to mock the actual LiteLLM call in tests without patching the full
    ``call_llm`` function.
 
    Args:
        model:         LiteLLM model string (e.g. ``"groq/llama-3.3-70b-versatile"``).
        system_prompt: The system-role message content.
        user_prompt:   The user-role message content.
        max_tokens:    Maximum tokens to generate.
        temperature:   Sampling temperature.
 
    Returns:
        The raw LiteLLM ``ModelResponse`` object.
    """
    return litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
 
 
def parse_json_response(raw: Any) -> dict[str, Any] | list[Any]:
    """Parse raw model output into a Python dict or list, handling common LLM formatting artifacts.
 
    LLMs frequently wrap JSON in markdown code fences (```json ... ```) or
    include preamble/postamble text around the JSON object.  This function
    handles both cases with a two-stage parse strategy:
 
    Stage 1 — Strip markdown fences
        If the text starts with triple backticks, remove all lines that begin
        with backticks (the opening and closing fence lines) and attempt a
        clean ``json.loads`` parse on the remainder.
 
    Stage 2 — Brace/bracket extraction fallback
        If stage 1 fails, find the first ``{`` or ``[`` character and the last
        matching ``}`` or ``]`` and attempt to parse only that substring.  This
        handles cases where the model prefixed or suffixed its JSON with
        explanatory text.
 
    Args:
        raw: Raw string content from the LLM response.
 
    Returns:
        Parsed Python dict or list.
 
    Raises:
        json.JSONDecodeError: If no valid JSON object or array can be extracted
                              from the response text after both stages.
    """
    if isinstance(raw, (dict, list)):
        return raw

    text = str(raw or "").strip()
 
    # Stage 1: strip markdown code fences before attempting to parse.
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
 
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass  # Fall through to brace/bracket extraction
 
    # Stage 2: find the outermost JSON structure and parse only that substring.
    # Takes the earliest of { and [ that actually appears in the text.
    start = min(
        [index for index in (text.find("{"), text.find("[")) if index != -1],
        default=-1,
    )
    if start == -1:
        raise json.JSONDecodeError("No JSON object or array found", text, 0)
 
    opening = text[start]
    closing = "}" if opening == "{" else "]"
    end = text.rfind(closing)
 
    if end == -1 or end <= start:
        raise json.JSONDecodeError("Unmatched JSON bracket", text, start)
 
    return json.loads(text[start : end + 1])
