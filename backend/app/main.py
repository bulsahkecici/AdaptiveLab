from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from adaptivelab.policies.base import MissingDependency
from app.api.routes import public, router, serving
from app.core.config import settings
from app.core.db import Base, SessionLocal, engine
from app.services import rollouts, runtime
from app.services.coordination import StateUnavailable


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.check_keys()
    Path("artifacts").mkdir(exist_ok=True)
    runtime.fit_pipeline()
    # Processes that start together would otherwise all try to create the same tables.
    with runtime.STATE.lock():
        Base.metadata.create_all(bind=engine)
        runtime.reset_memory()
        with SessionLocal() as db:
            runtime.restore_guardrails(db)
    yield


app = FastAPI(title="AdaptiveLab API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
for part in (public, serving, router):
    app.include_router(part, prefix="/api/v1")


@app.exception_handler(runtime.InvalidRequest)
@app.exception_handler(MissingDependency)
async def invalid_request(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(rollouts.Conflict)
async def conflict(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(StateUnavailable)
async def unavailable(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "AdaptiveLab", "docs": "/docs"}
