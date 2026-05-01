"""FastAPI application entry-point for the PEP and Adverse Media Screening API.

This module creates and configures the FastAPI ``app`` instance used by the
ASGI server (e.g. Uvicorn).  It is intentionally thin — all business logic
lives in the service and API layers; this file only wires them together.

Responsibilities
----------------
- Define the application lifespan (database initialisation on startup).
- Configure CORS middleware from application settings.
- Mount the versioned API router.
- Expose a simple ``/health`` endpoint for load-balancer and monitoring probes.
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.router import api_router
from backend.app.config import settings
from backend.app.db import init_models


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Manage the lifecycle of the FastAPI application.

    Runs once on startup before the application begins accepting requests.
    Initialises database models with up to 10 retry attempts spaced 2 seconds
    apart to handle the race condition where the API container starts before the
    PostgreSQL container is fully ready (common in ``docker compose up``).

    If all 10 attempts fail, the last ``SQLAlchemyError`` is re-raised and the
    application process exits, preventing the server from accepting requests
    with an uninitialised database.

    The ``yield`` hands control back to FastAPI for the duration of the
    application's lifetime.  No teardown logic is currently needed.

    Args:
        _: The FastAPI application instance (unused; required by the protocol).

    Yields:
        Control to the FastAPI runtime after successful initialisation.

    Raises:
        SQLAlchemyError: If database initialisation fails after all retries.
    """
    last_error: Exception | None = None
    for _ in range(10):
        try:
            await init_models()
            last_error = None
            break  # Initialisation succeeded — stop retrying
        except SQLAlchemyError as exc:
            last_error = exc
            await asyncio.sleep(2)  # Wait before the next attempt

    if last_error is not None:
        # All retries exhausted — surface the error and abort startup.
        raise last_error

    yield  # Application is live; run until shutdown signal received


# ---------------------------------------------------------------------------
# Application instance
# ---------------------------------------------------------------------------

# FastAPI instance with OpenAPI metadata.
# ``lifespan`` is passed here so startup/shutdown hooks are managed by the
# modern context-manager protocol rather than the deprecated @app.on_event API.
app = FastAPI(
    title="PEP and Adverse Media Screening API",
    version="0.1.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

# CORS middleware: allows the configured frontend origins to call the API from
# a browser.  Origins are parsed from a comma-separated ``ALLOWED_ORIGINS``
# env var by ``settings.allowed_origins``.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,   # Required for cookie-based auth flows
    allow_methods=["*"],      # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],      # Allow all request headers
)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# Mount all versioned API routes under the configured prefix (default /api/v1).
app.include_router(api_router, prefix=settings.api_v1_prefix)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
async def healthcheck() -> dict[str, str]:
    """Basic health check endpoint for load-balancer and monitoring probes.

    Returns a JSON body with the current application status and environment
    name.  Intentionally does not check database or Redis connectivity — those
    are verified by dedicated readiness probes at the infrastructure layer.

    Returns:
        Dict with ``"status": "ok"`` and ``"environment": <APP_ENV value>``.
    """
    return {"status": "ok", "environment": settings.app_env}