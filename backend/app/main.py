"""FastAPI application for the image search engine."""

from __future__ import annotations

import mimetypes
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import settings
from .logger import get_logger
from .objectstore.local_store import IMAGE_EXTENSIONS
from .service.search import SearchService, clamp_top_k, decode_image, image_url

logger = get_logger(__name__)

service = SearchService(settings)


class TextSearchRequest(BaseModel):
    query: str
    top_k: int = settings.top_k_default


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Bootstrapping image index...")
    count = await run_in_threadpool(service.ensure_indexed)
    logger.info("Image index ready: %s images", count)
    yield
    logger.info("Shutting down")


app = FastAPI(title="Image Search Engine", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_extension(filename: str | None) -> None:
    if not filename:
        return
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image type")


@app.get("/api/health")
async def health() -> dict:
    images_indexed = await run_in_threadpool(lambda: service.images_indexed)
    return {
        "status": "ok",
        "images_indexed": int(images_indexed),
        "model": f"{settings.image_model_name} + {settings.text_model_name}",
    }


@app.get("/api/samples")
async def samples() -> dict:
    keys = await run_in_threadpool(service.sample_keys)
    return {"samples": [{"key": key, "url": image_url(key)} for key in keys]}


@app.get("/api/images/{key:path}")
async def get_image(key: str):
    path = await run_in_threadpool(service.get_image_path, key)
    if path is None:
        raise HTTPException(status_code=404, detail="Image not found")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)


@app.post("/api/search")
async def search_by_image(
    file: UploadFile = File(...),
    top_k: int = Form(settings.top_k_default),
) -> dict:
    _validate_extension(file.filename)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Invalid image file")
    try:
        image = decode_image(data)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image file") from None
    clamped_top_k = clamp_top_k(top_k, settings.top_k_default)
    results = await run_in_threadpool(service.search_image, image, clamped_top_k)
    return {"results": results, "top_k": clamped_top_k}


@app.post("/api/search/text")
async def search_by_text(payload: TextSearchRequest) -> dict:
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query must not be empty")
    clamped_top_k = clamp_top_k(payload.top_k, settings.top_k_default)
    results = await run_in_threadpool(service.search_text, query, clamped_top_k)
    return {"results": results, "top_k": clamped_top_k, "query": payload.query}


@app.post("/api/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> dict:
    uploads: list[tuple[str, bytes]] = []
    for upload in files:
        data = await upload.read()
        uploads.append((upload.filename or "upload", data))
    return await run_in_threadpool(service.ingest_files, uploads)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000)
