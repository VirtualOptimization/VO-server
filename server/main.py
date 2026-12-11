from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from server.api.v1.router import router as v1_router
from server.core.config import settings
from server.fit.app import fit_app


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 시작 시 실행
    print("VO-server starting up...")
    yield
    # 서버 종료 시 실행
    print("VO-server shutting down...")


app = FastAPI(
    title="VO-server",
    description="iOS LiDAR 기반 가구 배치 최적화 백엔드 서버",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.api_docs_enabled else None,
    redoc_url="/redoc" if settings.api_docs_enabled else None,
    openapi_url="/openapi.json" if settings.api_docs_enabled else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Idempotency-Key"],
)

app.include_router(v1_router, prefix="/api")

# 새 기획 API: 같은 주소, 별도 앱·별도 Swagger(/fit/docs)
app.mount("/fit", fit_app)


@app.get("/health")
async def health_check():
    return {"status": "ok"}
