"""FastAPI application entry-point for ServicePulse AI V2."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from v2.backend.config import CORS_ORIGINS
from v2.backend.routers import analytics, customers, health
from v2.backend.services.customer_service import get_customer_store
from v2.backend.services.model_service import load_model_bundle
from v2.config import V2_ROOT

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm approved V2 model bundles and build customer intelligence index once at startup."""
    load_model_bundle()
    get_customer_store()
    yield


app = FastAPI(
    title="ServicePulse AI V2 API",
    description=(
        "Enterprise Automotive After-Sales Churn & Uplift Intelligence Platform (V2). "
        "All uplift, segmentation, and recovery figures are simulated on synthetic V2 data."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(customers.router)
app.include_router(analytics.router)

FRONTEND_DIST = V2_ROOT / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend-assets")


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str):
    """Serve built React SPA for root and client-side routes without shadowing API/docs."""
    if full_path.startswith("api/") or full_path in {"docs", "redoc", "openapi.json"}:
        raise HTTPException(status_code=404, detail="Not found")
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Frontend build not found")
