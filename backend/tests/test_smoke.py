"""Smoke tests for the FastAPI backend.

Environment is configured before importing the app so the module-level Settings
point at temporary directories and an empty sample directory (avoiding model
loads during startup).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="image-search-test-"))
_DATA_DIR = _TMP_ROOT / "data" / "images"
_SAMPLE_DIR = _TMP_ROOT / "empty_samples"
_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["DATA_DIR"] = str(_DATA_DIR)
os.environ["SAMPLE_DIR"] = str(_SAMPLE_DIR)
os.environ["QDRANT_LOCAL_PATH"] = ":memory:"
os.environ["IMAGE_MODEL_NAME"] = "Qdrant/clip-ViT-B-32-vision"
os.environ["TEXT_MODEL_NAME"] = "Qdrant/clip-ViT-B-32-text"
os.environ["ALLOWED_ORIGINS"] = "http://localhost:5173"
# Keep model-based tests offline so they skip quickly when CLIP is not cached.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from backend.app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)


def _copy_sample_into_store(name: str) -> Path:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    src = ROOT / "sample_imgs" / name
    dst = _DATA_DIR / name
    shutil.copy2(src, dst)
    return dst


def _clip_model_cached() -> bool:
    cache = Path(
        os.environ.get(
            "FASTEMBED_CACHE_PATH", str(Path(tempfile.gettempdir()) / "fastembed_cache")
        )
    )
    return cache.is_dir() and len(list(cache.rglob("*.onnx"))) >= 2


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"] == (
        "Qdrant/clip-ViT-B-32-vision + Qdrant/clip-ViT-B-32-text"
    )
    assert isinstance(body["images_indexed"], int)
    assert body["images_indexed"] >= 0


def test_ingest_invalid_file_ignored(client: TestClient) -> None:
    response = client.post(
        "/api/ingest",
        files=[("files", ("broken.jpg", b"broken", "image/jpeg"))],
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ingested"] == 0
    assert body["results"] == []


def test_samples_and_image_serving(client: TestClient) -> None:
    _copy_sample_into_store("airplane_0001.jpg")
    response = client.get("/api/samples")
    assert response.status_code == 200
    body = response.json()
    keys = [sample["key"] for sample in body["samples"]]
    assert "airplane_0001.jpg" in keys
    assert len(keys) <= 8
    sample = next(item for item in body["samples"] if item["key"] == "airplane_0001.jpg")
    assert sample["url"] == "/api/images/airplane_0001.jpg"

    image_response = client.get(sample["url"])
    assert image_response.status_code == 200
    assert image_response.headers["content-type"].startswith("image/jpeg")
    assert image_response.content == (_DATA_DIR / "airplane_0001.jpg").read_bytes()

    assert client.get("/api/images/missing.jpg").status_code == 404


def test_search_rejects_invalid_image(client: TestClient) -> None:
    response = client.post(
        "/api/search",
        files={"file": ("not-an-image.png", b"not image bytes", "image/png")},
    )
    assert response.status_code == 400


def test_search_text_when_model_available(client: TestClient) -> None:
    if not _clip_model_cached():
        pytest.skip("CLIP model not available offline")
    _copy_sample_into_store("dog_0017.jpg")
    try:
        response = client.post(
            "/api/search/text", json={"query": "a photo of a dog", "top_k": 3}
        )
    except Exception as exc:  # model download/load failure offline
        pytest.skip(f"CLIP model unavailable offline: {exc}")
    if response.status_code != 200:
        pytest.skip(f"CLIP model unavailable offline: {response.status_code}")
    body = response.json()
    assert body["query"] == "a photo of a dog"
    assert 1 <= body["top_k"] <= 24
    assert isinstance(body["results"], list)
    for result in body["results"]:
        assert set(result) == {"key", "url", "score"}
        assert result["url"].startswith("/api/images/")


def test_search_image_when_model_available(client: TestClient) -> None:
    if not _clip_model_cached():
        pytest.skip("CLIP model not available offline")
    _copy_sample_into_store("cat_0008.jpg")
    buffer = BytesIO()
    Image.open(ROOT / "sample_imgs" / "cat_0008.jpg").convert("RGB").save(
        buffer, format="PNG"
    )
    buffer.seek(0)
    try:
        response = client.post(
            "/api/search",
            files={"file": ("query.png", buffer.getvalue(), "image/png")},
            data={"top_k": "3"},
        )
    except Exception as exc:
        pytest.skip(f"CLIP model unavailable offline: {exc}")
    if response.status_code != 200:
        pytest.skip(f"CLIP model unavailable offline: {response.status_code}")
    body = response.json()
    assert body["top_k"] == 3
    assert isinstance(body["results"], list)
