from fastapi import APIRouter, HTTPException, Request

from backend.app.schemas.screening import BatchScreeningRequest, ScreeningRequest
from backend.app.security import resolve_requester_id
from backend.app.services.rate_limit_service import enforce_screening_rate_limit
from backend.app.services.screening_service import run_full_screening
from backend.app.workers.batch_worker import queue_batch_screening

router = APIRouter(prefix="/screening", tags=["screening"])


@router.post("/screen")
async def screen_entity(request: Request, payload: ScreeningRequest):
    """
    Perform a live, synchronous screening of an entity for PEP and Adverse Media.
    """
    requester = resolve_requester_id(
        request.headers.get("authorization"),
        request.headers.get("x-user-id"),
    )
    await enforce_screening_rate_limit(requester)

    try:
        return await run_full_screening(
            query=payload.query,
            country=payload.country or "",
            start_date=payload.start_date.isoformat() if payload.start_date else None,
            end_date=payload.end_date.isoformat() if payload.end_date else None,
            requested_by=requester,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/batch")
async def batch_screen(payload: BatchScreeningRequest, request: Request):
    """
    Submit a list of entities for asynchronous background screening.
    Returns a job ID that can be polled for status.
    """
    requester = resolve_requester_id(
        request.headers.get("authorization"),
        request.headers.get("x-user-id", payload.requested_by),
    )
    await enforce_screening_rate_limit(requester)
    job = queue_batch_screening(payload.entities, requester)
    return {"job_id": job.id, "status": "queued", "entity_count": len(payload.entities)}
