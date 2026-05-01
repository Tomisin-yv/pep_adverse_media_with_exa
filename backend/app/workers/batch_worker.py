import asyncio

from backend.app.schemas.screening import ScreeningRequest
from backend.app.services.screening_service import run_full_screening
from backend.app.workers.celery_app import celery_app


@celery_app.task(name="batch_screening.run")
def run_batch_screening(entities: list[dict], requested_by: str) -> list[dict]:
    async def _runner() -> list[dict]:
        results = []
        for item in entities:
            payload = ScreeningRequest.model_validate(item)
            results.append(
                await run_full_screening(
                    query=payload.query,
                    country=payload.country or "",
                    start_date=payload.start_date.isoformat() if payload.start_date else None,
                    end_date=payload.end_date.isoformat() if payload.end_date else None,
                    requested_by=requested_by,
                )
            )
        return results

    return asyncio.run(_runner())


def queue_batch_screening(entities: list[ScreeningRequest], requested_by: str):
    serialized = [entity.model_dump() for entity in entities]
    return run_batch_screening.delay(serialized, requested_by)
