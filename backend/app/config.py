"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _parse_origins(raw: str) -> list[str]:
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:5173"]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    index_dir: Path
    sample_dir: Path
    image_model_name: str = "Qdrant/clip-ViT-B-32-vision"
    text_model_name: str = "Qdrant/clip-ViT-B-32-text"
    top_k_default: int = 6
    allowed_origins: list[str] = field(default_factory=lambda: ["http://localhost:5173"])
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "image_search"
    qdrant_local_path: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        top_k_raw = os.getenv("TOP_K_DEFAULT", "6")
        try:
            top_k_default = int(top_k_raw)
        except ValueError:
            top_k_default = 6
        top_k_default = max(1, min(top_k_default, 24))
        return cls(
            data_dir=Path(os.getenv("DATA_DIR", "/app/data/images")),
            index_dir=Path(os.getenv("INDEX_DIR", "/app/data/index")),
            sample_dir=Path(os.getenv("SAMPLE_DIR", "/app/sample_imgs")),
            image_model_name=os.getenv("IMAGE_MODEL_NAME", "Qdrant/clip-ViT-B-32-vision"),
            text_model_name=os.getenv("TEXT_MODEL_NAME", "Qdrant/clip-ViT-B-32-text"),
            top_k_default=top_k_default,
            allowed_origins=_parse_origins(
                os.getenv("ALLOWED_ORIGINS", "http://localhost:5173")
            ),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "image_search"),
            qdrant_local_path=os.getenv("QDRANT_LOCAL_PATH", ""),
        )


settings = Settings.from_env()
