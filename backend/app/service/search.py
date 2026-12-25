"""Search service coordinating local object storage, Qdrant, and CLIP."""

from __future__ import annotations

import threading
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from ..config import Settings, settings
from ..encoder.embedding import Embedding
from ..logger import get_logger
from ..objectstore.local_store import LocalImageStore
from ..vectorstore.qdrant_store import QdrantStore

logger = get_logger(__name__)

MAX_TOP_K = 24
MIN_TOP_K = 1
INDEX_BATCH_SIZE = 16
MAX_SAMPLES = 8


def clamp_top_k(value: int, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(MIN_TOP_K, min(parsed, MAX_TOP_K))


def image_url(key: str) -> str:
    return f"/api/images/{quote(key, safe='')}"


def decode_image(data: bytes) -> Image.Image:
    """Validate and decode image bytes into an RGB PIL image."""
    try:
        with Image.open(BytesIO(data)) as img:
            img.load()
            return img.convert("RGB")
    except Exception as exc:
        raise ValueError("Invalid image data") from exc


class SearchService:
    def __init__(self, app_settings: Settings | None = None) -> None:
        self.settings = app_settings or settings
        self.store = LocalImageStore(self.settings.data_dir)
        self.vector_store = QdrantStore(self.settings)
        self._lock = threading.RLock()
        self._initialized = False

    @property
    def images_indexed(self) -> int:
        return self.vector_store.count

    def ensure_indexed(self) -> int:
        with self._lock:
            self._ensure_ready_locked()
            return self.vector_store.count

    def sample_keys(self, limit: int = MAX_SAMPLES) -> list[str]:
        with self._lock:
            self._ensure_initialized_locked()
            keys = self.store.list_keys()
            return keys[: max(0, min(limit, MAX_SAMPLES))]

    def get_image_path(self, key: str) -> Path | None:
        path = self.store.get_path(key)
        if path is None or not path.is_file():
            return None
        return path

    def search_image(self, image: Image.Image, top_k: int = 6) -> list[dict]:
        top_k = clamp_top_k(top_k, self.settings.top_k_default)
        with self._lock:
            self._ensure_ready_locked()
            vector = Embedding.encode_image(image)
            matches = self.vector_store.search(vector, top_k)
            return self._format_results(matches)

    def search_text(self, query: str, top_k: int = 6) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        top_k = clamp_top_k(top_k, self.settings.top_k_default)
        with self._lock:
            self._ensure_ready_locked()
            vector = Embedding.encode_text(query)
            matches = self.vector_store.search(vector, top_k)
            return self._format_results(matches)

    def ingest_files(self, files: list[tuple[str, bytes]]) -> dict:
        with self._lock:
            self._ensure_ready_locked()
            saved_keys: list[str] = []
            results: list[dict] = []
            for filename, data in files:
                try:
                    decode_image(data)
                except ValueError:
                    logger.warning("Skipping invalid image upload: %s", filename)
                    continue
                key = self.store.save_upload(filename, data)
                saved_keys.append(key)
                results.append({"key": key, "url": image_url(key)})
            if saved_keys:
                self._index_keys_locked(saved_keys)
                self.vector_store.persist()
            return {
                "ingested": len(saved_keys),
                "images_indexed": self.vector_store.count,
                "results": results,
            }

    def _ensure_initialized_locked(self) -> None:
        if not self._initialized:
            self.store.seed_from_dir(self.settings.sample_dir)
            self.vector_store.load()
            self._initialized = True

    def _ensure_ready_locked(self) -> None:
        self._ensure_initialized_locked()
        self._index_pending_locked()

    def _index_pending_locked(self) -> int:
        pending = [key for key in self.store.list_keys() if not self.vector_store.has(key)]
        if not pending:
            return 0
        added = self._index_keys_locked(pending)
        if added:
            self.vector_store.persist()
        return added

    def _index_keys_locked(self, keys: list[str]) -> int:
        added = 0
        for start in range(0, len(keys), INDEX_BATCH_SIZE):
            batch_keys = keys[start : start + INDEX_BATCH_SIZE]
            batch_images: list[Image.Image] = []
            valid_keys: list[str] = []
            for key in batch_keys:
                path = self.store.get_path(key)
                if path is None or not path.is_file():
                    continue
                try:
                    with Image.open(path) as img:
                        rgb = img.convert("RGB")
                    batch_images.append(rgb)
                    valid_keys.append(key)
                except Exception:
                    logger.warning("Skipping unreadable image file: %s", key)
            if not batch_images:
                continue
            embeddings = Embedding.encode_image(batch_images)
            added += self.vector_store.add(valid_keys, embeddings)
        return added

    @staticmethod
    def _format_results(matches: list[tuple[str, float]]) -> list[dict]:
        return [
            {"key": key, "url": image_url(key), "score": round(float(score), 4)}
            for key, score in matches
        ]
