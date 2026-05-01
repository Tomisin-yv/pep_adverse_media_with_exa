from fastapi import APIRouter

from backend.app.api.routes.screening import router as screening_router

api_router = APIRouter()
api_router.include_router(screening_router)
