"""Application configuration via Pydantic Settings.

All runtime configuration is read from environment variables or a ``.env`` file
at startup.  Pydantic's ``BaseSettings`` handles type coercion, validation, and
the env-file loading transparently.

Usage
-----
    from backend.app.config import settings

    # settings is a module-level singleton cached by @lru_cache.
    # Access any setting as an attribute: settings.exa_api_key

Design notes
------------
- ``extra="ignore"`` means unknown env vars do not cause a validation error,
  so the ``.env`` file can contain deployment-specific variables that are not
  consumed by this application without breaking startup.
- ``@lru_cache`` on ``get_settings()`` ensures the ``.env`` file is read and
  parsed exactly once per process, even if ``get_settings()`` is called from
  multiple modules.
- ``is_placeholder_secret()`` centralises the placeholder-detection logic so
  the same check is used everywhere (guards, validators, and tests).
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings derived from environment variables or a .env file.

    Each field maps to one environment variable via the ``alias`` parameter.
    Default values are provided for every field so the application starts in a
    safe development state without a ``.env`` file; secrets default to empty
    strings and are detected as placeholders by :meth:`is_placeholder_secret`.

    Field groups
    ------------
    Secrets / credentials
        ``groq_api_key``, ``exa_api_key``, ``jwt_secret``

    Infrastructure URLs
        ``database_url``, ``redis_url``

    Application behaviour
        ``app_env``, ``api_v1_prefix``, ``llm_primary_model``,
        ``llm_fallback_model``, ``rate_limit_screenings_per_hour``,
        ``allowed_origins_raw``

    Feature flags
        ``exa_use_structured_summaries``
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Silently ignore env vars not declared here so deployment environments
        # can inject additional variables without breaking settings validation.
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # External API credentials
    # ------------------------------------------------------------------

    groq_api_key: str = Field("", alias="GROQ_API_KEY")
    """Groq API key for LLM calls via LiteLLM.  Empty string = not configured."""

    exa_api_key: str = Field("", alias="EXA_API_KEY")
    """Exa API key for web retrieval.  Empty string = not configured."""

    exa_use_structured_summaries: bool = Field(False, alias="EXA_USE_STRUCTURED_SUMMARIES")
    """When True, request Exa's structured summary field in search results (beta feature)."""

    # ------------------------------------------------------------------
    # Infrastructure connection strings
    # ------------------------------------------------------------------

    database_url: str = Field(
        "postgresql+asyncpg://postgres:postgres@localhost:5432/screening_db",
        alias="DATABASE_URL",
    )
    """Async SQLAlchemy connection URL for PostgreSQL."""

    redis_url: str = Field("redis://localhost:6379/0", alias="REDIS_URL")
    """Redis connection URL used by the rate-limiting service."""

    # ------------------------------------------------------------------
    # Security
    # ------------------------------------------------------------------

    jwt_secret: str = Field("change_me", alias="JWT_SECRET")
    """Secret key used to sign and verify JWT tokens.  Must be changed in production."""

    # ------------------------------------------------------------------
    # Application behaviour
    # ------------------------------------------------------------------

    app_env: str = Field("development", alias="APP_ENV")
    """Current environment name (e.g. "development", "staging", "production").
    Surfaced by the ``/health`` endpoint and used to gate environment-specific behaviour."""

    api_v1_prefix: str = Field("/api/v1", alias="API_V1_PREFIX")
    """URL prefix for all versioned API routes."""

    llm_primary_model: str = Field(
        "groq/llama-3.3-70b-versatile", alias="LLM_PRIMARY_MODEL"
    )
    """LiteLLM model string for the primary LLM.  Must be a valid LiteLLM model identifier."""

    llm_fallback_model: str = Field(
        "groq/llama-3.1-8b-instant", alias="LLM_FALLBACK_MODEL"
    )
    """LiteLLM model string used as a fallback when the primary hits a rate limit.
    Typically a smaller, faster model on the same provider."""

    rate_limit_screenings_per_hour: int = Field(60, alias="RATE_LIMIT_SCREENINGS_PER_HOUR")
    """Maximum number of screening requests a single user may make per hour.
    Enforced by the Redis-backed rate-limiting service."""

    allowed_origins_raw: str = Field(
        "http://localhost:5173,http://localhost:3000",
        alias="ALLOWED_ORIGINS",
    )
    """Comma-separated list of allowed CORS origins.
    Parsed into a Python list by the :attr:`allowed_origins` property."""

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @property
    def allowed_origins(self) -> list[str]:
        """Parse ``ALLOWED_ORIGINS`` into a deduplicated list of origin strings.

        Strips whitespace around each value and filters out empty strings so
        that trailing commas in the env var do not introduce blank entries.

        Returns:
            List of allowed CORS origin strings (e.g. ["http://localhost:5173"]).
        """
        return [
            origin.strip()
            for origin in self.allowed_origins_raw.split(",")
            if origin.strip()
        ]

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def is_placeholder_secret(value: str) -> bool:
        """Return ``True`` if a secret value is a known placeholder or empty.

        Used throughout the application as a pre-flight check before making
        API calls that would fail with a confusing auth error if the secret
        is still set to a template value from the ``.env.example`` file.

        Recognised placeholder values (case-insensitive):
            - ``""`` (empty string)
            - ``"change_me"``
            - ``"your_groq_api_key"``
            - ``"your_exa_api_key"``
            - ``"your_jwt_secret"``

        Args:
            value: The secret string to evaluate.

        Returns:
            ``True`` if the value is empty or a known placeholder.
        """
        normalized = (value or "").strip().lower()
        if not normalized:
            return True
        return normalized in {
            "change_me",
            "your_groq_api_key",
            "your_exa_api_key",
            "your_jwt_secret",
        }


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings singleton.

    The ``@lru_cache`` decorator ensures the ``.env`` file is read and the
    ``Settings`` object is constructed exactly once per process lifetime,
    regardless of how many modules call ``get_settings()``.

    Returns:
        The application :class:`Settings` instance.
    """
    return Settings()


# Module-level singleton — import this directly in other modules rather than
# calling ``get_settings()`` at every use site.
settings = get_settings()