from datetime import date

from pydantic import BaseModel, Field


class ScreeningRequest(BaseModel):
    query: str = Field(..., min_length=2)
    country: str | None = None
    start_date: date | None = None
    end_date: date | None = None


class BatchScreeningRequest(BaseModel):
    entities: list[ScreeningRequest] = Field(default_factory=list)
    requested_by: str = "system"
