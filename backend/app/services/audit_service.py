from backend.app.db import AsyncSessionLocal
from backend.app.models.screening import ScreeningAuditLog


async def log_screening_event(result: dict) -> None:
    async with AsyncSessionLocal() as session:
        session.add(
            ScreeningAuditLog(
                screening_id=result["screening_id"],
                entity_name=result["entity_name"],
                entity_type=result["entity_type"],
                aggregate_risk=result["aggregate_risk"],
                requested_by=result["requested_by"],
                payload=result["payload"],
                notes="Open-web intelligence result. Not a licensed AML/KYC database decision artifact.",
            )
        )
        await session.commit()
