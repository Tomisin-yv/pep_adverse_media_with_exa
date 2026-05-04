"""Async SQLAlchemy database engine, session factory, and model initialisation.

This module is the single integration point between the application and
PostgreSQL.  Everything related to the database connection is defined here so
that other modules only need to import ``get_db_session`` (for FastAPI
dependency injection) or ``Base`` (to declare new ORM models).

Module-level objects
--------------------
``engine``
    The async SQLAlchemy engine.  Created once at import time and shared
    across all requests in the same process.  ``future=True`` enables the
    SQLAlchemy 2.0-style query interface.

``AsyncSessionLocal``
    An async session factory bound to ``engine``.  ``expire_on_commit=False``
    prevents SQLAlchemy from expiring ORM attributes after a commit, which
    would cause ``MissingGreenlet`` errors when accessing attributes outside
    of an active session in async code.
"""

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from backend.app.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy declarative ORM models.

    All model classes in ``backend.app.models`` inherit from this class.
    ``init_models()`` uses ``Base.metadata`` to discover and create tables,
    so a model file must be imported before ``init_models()`` is called.
    """
    pass


# ---------------------------------------------------------------------------
# Engine and session factory
# ---------------------------------------------------------------------------

# Async engine — one per process, shared via the module-level singleton.
# ``future=True`` opts into the SQLAlchemy 2.0 execution style.
engine = create_async_engine(settings.database_url, future=True)

# Session factory — call ``AsyncSessionLocal()`` to get an ``AsyncSession``.
# ``expire_on_commit=False`` is required in async code: without it, accessing
# ORM attributes after ``session.commit()`` would trigger a lazy-load that
# raises ``MissingGreenlet`` because there is no active greenlet in async context.
AsyncSessionLocal = async_sessionmaker(
    engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------

async def get_db_session() -> AsyncSession:
    """Yield an async database session for use as a FastAPI route dependency.

    The session is created from the module-level ``AsyncSessionLocal`` factory
    and closed automatically when the request handler returns, including on
    exceptions (ensured by the ``async with`` context manager).

    Usage in a route::

        @router.get("/example")
        async def example(db: AsyncSession = Depends(get_db_session)):
            ...

    Yields:
        An open :class:`sqlalchemy.ext.asyncio.AsyncSession` instance.
    """
    async with AsyncSessionLocal() as session:
        yield session


# ---------------------------------------------------------------------------
# Database initialisation
# ---------------------------------------------------------------------------

async def init_models() -> None:
    """Create all database tables declared by ORM models if they do not already exist.

    Uses ``Base.metadata.create_all`` via ``engine.begin()`` (which provides an
    async transactional DDL connection).  The import of
    ``backend.app.models.screening`` is required here — without it, the model
    classes are never registered with ``Base.metadata`` and no tables are created.

    This function is called at application startup inside the ``lifespan``
    context manager in ``main.py``, with retry logic to handle the race
    condition where the API container starts before PostgreSQL is fully ready.

    Note:
        In production, schema migrations should be managed by Alembic rather
        than this function.  ``create_all`` is appropriate for development and
        test environments where schema drift is not a concern.
    """
    # Import the model module to register its tables with Base.metadata.
    # The noqa comment suppresses the F401 "imported but unused" linting warning
    # because the import's side effect (registration) is the entire purpose.
    import backend.app.models.screening  # noqa: F401

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)