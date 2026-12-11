"""`/fit`에 마운트되는 하위 앱. Swagger도 `/fit/docs`로 따로 열린다."""
from __future__ import annotations

from fastapi import FastAPI

from server.core.config import settings
from server.fit.router import router

fit_app = FastAPI(
    title="VO-fit",
    description="새 가구, 들여도 될까? — 실시간 판정·제안 API",
    version="0.1.0",
    docs_url="/docs" if settings.api_docs_enabled else None,
    redoc_url=None,
    openapi_url="/openapi.json" if settings.api_docs_enabled else None,
)

fit_app.include_router(router)
