"""Audit logging service for screening events.

Every call to :func:`run_full_screening` emits one audit record via
:func:`log_screening_event`, regardless of whether the LLM analysis succeeded
or failed.  This ensures a complete, tamper-evident log of every screening
attempt for compliance and forensic purposes.

The record is written to the ``screening_audit_logs`` table (as declared by
:class:`~backend.app.models.screening.ScreeningAuditLog`) and includes the full
normalised result payload plus a disclaimer note that the output is an
intelligence enrichment tool and not a licensed AML/KYC decision artifact.

Design notes
------------
- A new ``AsyncSessionLocal`` session is opened and closed per call rather than
  reusing a request-scoped session.  This isolates the audit write from the
  request lifecycle so that the audit record is committed even when the request
  itself is rolled back or errors.
- The ``notes`` field carries a static disclaimer that is stored alongside every
  record to prevent any downstream consumer from treating the result as a
  definitive compliance decision.
"""

from backend.app.db import AsyncSessionLocal
from backend.app.models.screening import ScreeningAuditLog


async def log_screening_event(result: dict) -> None:
    """Persist a structured audit record for one completed screening run.

    Opens a fresh database session, inserts a :class:`ScreeningAuditLog` row,
    and commits.  The session is always closed by the ``async with`` context
    manager, even if the commit raises.

    Expected keys in ``result``
    ---------------------------
    ``screening_id`` (str)
        UUID string uniquely identifying this screening run.
    ``entity_name`` (str)
        The name of the person that was screened.
    ``entity_type`` (str)
        Always ``"person"`` in the current implementation.
    ``aggregate_risk`` (str)
        The adverse media status string (e.g. ``"Potential High Risk"``) used
        as the top-level risk signal for the audit record.
    ``requested_by`` (str)
        Identifier of the user or service that triggered the screening.
    ``payload`` (dict)
        The full audit payload including normalised PEP and adverse media
        results, search metadata, LLM model used, and the disclaimer text.

    Args:
        result: Dict containing the fields listed above, as assembled by
                :func:`~backend.app.services.screening_service.run_full_screening`.

    Raises:
        sqlalchemy.exc.SQLAlchemyError: If the database write fails (e.g. due
            to a connection error or constraint violation).  The caller
            (``run_full_screening``) does not currently catch this, so a DB
            write failure will propagate as an unhandled exception.
    """
    async with AsyncSessionLocal() as session:
        session.add(
            ScreeningAuditLog(
                screening_id=result["screening_id"],
                entity_name=result["entity_name"],
                entity_type=result["entity_type"],
                aggregate_risk=result["aggregate_risk"],
                requested_by=result["requested_by"],
                payload=result["payload"],
                # Static disclaimer stored with every record to prevent
                # downstream consumers from misusing the output as a definitive
                # compliance decision artifact.
                notes=(
                    "Open-web intelligence result. "
                    "Not a licensed AML/KYC database decision artifact."
                ),
            )
        )
        await session.commit()