"""FastAPI server for NeuroRetrieve — Brain Tumor CE-MRI Retrieval & Rocchio RF."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from cbmir_engine import CBMIREngine

PROJECT_ROOT = BACKEND_DIR.parent.parent
FRONTEND_DIST = Path(os.environ.get("NEURORETRIEVE_FRONTEND_DIST") or (BACKEND_DIR.parent / "frontend" / "dist"))

engine: CBMIREngine | None = None


def get_engine() -> CBMIREngine:
    global engine
    if engine is None:
        engine = CBMIREngine(PROJECT_ROOT)
    return engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    eng = get_engine()
    eng.start_background_prewarm()
    yield


app = FastAPI(
    title="NeuroRetrieve CBMIR API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_static_cache_headers(request: Request, call_next):
    response: Response = await call_next(request)
    path = request.url.path
    if path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif path.startswith(("/api/thumbnails/", "/api/images/", "/api/charts/")):
        response.headers["Cache-Control"] = "public, max-age=86400"
    elif path == "/" or path == "/index.html":
        response.headers["Cache-Control"] = "no-cache"
    return response


class SearchSampleRequest(BaseModel):
    sample_idx: int = Field(..., ge=0)
    scenario: Literal["Original", "Augmentation", "Preprocess+Aug"] = "Augmentation"
    model: Literal["ResNet50", "EfficientNet-B0", "DenseNet121"] = "ResNet50"
    fold: int = Field(1, ge=1, le=5)
    top_k: int = Field(10, ge=1, le=20)


class RerankRequest(BaseModel):
    query_id: str
    relevant_ids: list[int] = Field(default_factory=list)
    non_relevant_ids: list[int] = Field(default_factory=list)
    alpha: float = Field(1.0, ge=0.0, le=3.0)
    beta: float = Field(1.0, ge=0.0, le=3.0)
    gamma: float = Field(0.25, ge=0.0, le=2.0)
    top_k: int = Field(10, ge=1, le=20)


@app.get("/api/health")
def api_health():
    return get_engine().get_health()


@app.get("/api/config")
def api_config():
    return get_engine().get_config()


@app.get("/api/samples")
def api_samples(fold: int = Query(1, ge=1, le=5)):
    try:
        return {"fold": fold, "samples": get_engine().get_samples(fold)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/search/sample")
def api_search_sample(req: SearchSampleRequest):
    try:
        return get_engine().search_sample(
            sample_idx=req.sample_idx,
            scenario=req.scenario,
            model_name=req.model,
            fold=req.fold,
            top_k=req.top_k,
        )
    except (ValueError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/search/upload")
async def api_search_upload(
    file: UploadFile = File(...),
    scenario: str = Form("Augmentation"),
    model: str = Form("ResNet50"),
    fold: int = Form(1),
    top_k: int = Form(10),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File yang diunggah kosong.")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Ukuran file melebihi batas 25 MB.")
    try:
        return get_engine().search_upload(
            filename=file.filename or "upload.png",
            file_bytes=raw,
            scenario=scenario,
            model_name=model,
            fold=fold,
            top_k=top_k,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Gagal memproses citra: {exc}") from exc


@app.post("/api/rerank")
def api_rerank(req: RerankRequest):
    try:
        return get_engine().rerank_rocchio(
            query_id=req.query_id,
            relevant_ids=req.relevant_ids,
            non_relevant_ids=req.non_relevant_ids,
            alpha=req.alpha,
            beta=req.beta,
            gamma=req.gamma,
            top_k=req.top_k,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/thumbnails/{idx}.webp")
def api_thumbnail(idx: int):
    try:
        path = get_engine().ensure_thumbnail_webp(idx)
        return FileResponse(path, media_type="image/webp")
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/images/{idx}.png")
def api_full_image(idx: int):
    try:
        path = get_engine().ensure_full_png(idx)
        return FileResponse(path, media_type="image/png")
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/analytics")
def api_analytics():
    return get_engine().get_analytics()


@app.get("/api/charts/{chart_id}")
def api_chart(chart_id: str):
    try:
        path = get_engine().get_chart_path(chart_id)
        return FileResponse(path, media_type="image/png")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        return JSONResponse({"detail": "Endpoint tidak ditemukan."}, status_code=404)

    if FRONTEND_DIST.exists():
        candidate = (FRONTEND_DIST / full_path).resolve()
        dist_root = FRONTEND_DIST.resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(dist_root)):
            return FileResponse(candidate)
        index_html = FRONTEND_DIST / "index.html"
        if index_html.exists():
            return FileResponse(index_html, media_type="text/html")

    return JSONResponse(
        {
            "message": "NeuroRetrieve API berjalan. Build frontend terlebih dahulu di dashboard/frontend (npm run build).",
            "docs": "/docs",
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
