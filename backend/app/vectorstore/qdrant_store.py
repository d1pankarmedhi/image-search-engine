"""Qdrant-backed cosine similarity vector store for image embeddings."""

from __future__ import annotations

import threading
import time
import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from ..config import Settings
from ..logger import get_logger

logger = get_logger(__name__)

VECTOR_SIZE = 512
SCROLL_LIMIT = 256
CONNECT_TIMEOUT_SECONDS = 30.0
CONNECT_RETRY_DELAY_SECONDS = 1.0
MAX_CONNECT_RETRY_DELAY_SECONDS = 5.0


def point_id(key: str) -> str:
    """Deterministic Qdrant point id so upserting the same key is idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _normalize(vector: np.ndarray) -> list[float]:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm > 0.0:
        array = array / norm
    return array.tolist()


class QdrantStore:
    """Cosine similarity store backed by a Qdrant server or embedded local instance."""

    def __init__(self, settings: Settings) -> None:
        self.url = settings.qdrant_url
        self.api_key = settings.qdrant_api_key or None
        self.collection = settings.qdrant_collection
        self.local_path = settings.qdrant_local_path
        self._lock = threading.RLock()
        self._client: QdrantClient | None = None

    @property
    def count(self) -> int:
        with self._lock:
            if self._client is None:
                return 0
            result = self._client.count(
                collection_name=self.collection,
                exact=True,
            )
            return int(result.count)

    @property
    def keys(self) -> list[str]:
        with self._lock:
            if self._client is None:
                return []
            keys: list[str] = []
            offset = None
            while True:
                points, offset = self._client.scroll(
                    collection_name=self.collection,
                    limit=SCROLL_LIMIT,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    key = payload.get("key")
                    if isinstance(key, str):
                        keys.append(key)
                if offset is None:
                    break
            return keys

    def has(self, key: str) -> bool:
        with self._lock:
            if self._client is None:
                return False
            points = self._client.retrieve(
                collection_name=self.collection,
                ids=[point_id(key)],
                with_payload=False,
                with_vectors=False,
            )
            return bool(points)

    def load(self) -> None:
        with self._lock:
            if self._client is not None:
                return
            if self.local_path:
                client = QdrantClient(path=self.local_path)
                logger.info(
                    "Using embedded Qdrant store at %s (collection=%s)",
                    self.local_path,
                    self.collection,
                )
            else:
                client = self._connect_remote()
            self._ensure_collection(client)
            self._client = client

    def _connect_remote(self) -> QdrantClient:
        deadline = time.monotonic() + CONNECT_TIMEOUT_SECONDS
        delay = CONNECT_RETRY_DELAY_SECONDS
        last_error: Exception | None = None
        attempt = 0
        while True:
            attempt += 1
            client = QdrantClient(
                url=self.url,
                api_key=self.api_key,
                timeout=10.0,
            )
            try:
                client.get_collections()
                logger.info("Connected to Qdrant at %s", self.url)
                return client
            except Exception as exc:
                last_error = exc
                client.close()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                sleep_for = min(delay, remaining)
                logger.warning(
                    "Qdrant at %s not ready (attempt %s): %s; retrying in %.1fs",
                    self.url,
                    attempt,
                    exc,
                    sleep_for,
                )
                time.sleep(sleep_for)
                delay = min(delay * 2, MAX_CONNECT_RETRY_DELAY_SECONDS)
        message = (
            f"Unable to reach Qdrant at {self.url} after "
            f"{CONNECT_TIMEOUT_SECONDS:.0f}s: {last_error}"
        )
        logger.error(message)
        raise RuntimeError(message) from last_error

    def _ensure_collection(self, client: QdrantClient) -> None:
        if client.collection_exists(self.collection):
            return
        try:
            client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection %s", self.collection)
        except Exception:
            # Another process may have created it concurrently.
            if not client.collection_exists(self.collection):
                raise

    def add(self, keys: list[str], embeddings: np.ndarray) -> int:
        if not keys:
            return 0
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("embeddings must be a non-empty 2D array")
        if len(keys) != vectors.shape[0]:
            raise ValueError("number of keys must match number of embeddings")
        if vectors.shape[1] != VECTOR_SIZE:
            raise ValueError(
                f"embedding dimension {vectors.shape[1]} does not match "
                f"collection dimension {VECTOR_SIZE}"
            )
        points = [
            PointStruct(
                id=point_id(key),
                vector=_normalize(vectors[index]),
                payload={"key": key},
            )
            for index, key in enumerate(keys)
        ]
        with self._lock:
            if self._client is None:
                raise RuntimeError("QdrantStore.load() must be called before add()")
            self._client.upsert(
                collection_name=self.collection,
                points=points,
                wait=True,
            )
            return len(keys)

    def search(self, vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != VECTOR_SIZE:
            raise ValueError(
                f"query dimension {query.shape[0]} does not match "
                f"collection dimension {VECTOR_SIZE}"
            )
        normalized = _normalize(query)
        with self._lock:
            if self._client is None:
                return []
            if hasattr(self._client, "query_points"):
                response = self._client.query_points(
                    collection_name=self.collection,
                    query=normalized,
                    limit=int(top_k),
                    with_payload=True,
                )
                points = response.points
            else:
                points = self._client.search(
                    collection_name=self.collection,
                    query_vector=normalized,
                    limit=int(top_k),
                    with_payload=True,
                )
            results: list[tuple[str, float]] = []
            for point in points:
                payload = point.payload or {}
                key = payload.get("key")
                if isinstance(key, str):
                    results.append((key, float(point.score)))
            return results

    def persist(self) -> None:
        """No-op: Qdrant persists writes on upsert (embedded mode flushes on close)."""
        return None
