"""FastEmbed CLIP encoder with lazy-loaded ONNX model singletons."""

from __future__ import annotations

import threading

import numpy as np
from PIL import Image

from ..config import settings


class Embedding:
    """Encode images and text into L2-normalized float32 vectors with fastembed."""

    _lock = threading.Lock()
    _image_model = None
    _text_model = None

    @classmethod
    def _load_image(cls):
        if cls._image_model is not None:
            return cls._image_model
        with cls._lock:
            if cls._image_model is None:
                from fastembed import ImageEmbedding

                cls._image_model = ImageEmbedding(model_name=settings.image_model_name)
        return cls._image_model

    @classmethod
    def _load_text(cls):
        if cls._text_model is not None:
            return cls._text_model
        with cls._lock:
            if cls._text_model is None:
                from fastembed import TextEmbedding

                cls._text_model = TextEmbedding(model_name=settings.text_model_name)
        return cls._text_model

    @staticmethod
    def _normalize(vectors) -> np.ndarray:
        array = np.asarray(list(vectors), dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return array / norms

    @classmethod
    def encode_image(cls, image: Image.Image | list[Image.Image]) -> np.ndarray:
        """Return a (dim,) vector for a single image or (n, dim) for a list."""
        single = isinstance(image, Image.Image)
        images = [image] if single else list(image)
        if not images:
            raise ValueError("at least one image is required")
        rgb_images = [img.convert("RGB") if img.mode != "RGB" else img for img in images]
        model = cls._load_image()
        vectors = cls._normalize(model.embed(rgb_images))
        return vectors[0] if single else vectors

    @classmethod
    def encode_text(cls, text: str | list[str]) -> np.ndarray:
        """Return a (dim,) vector for a single text or (n, dim) for a list."""
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        if not texts:
            raise ValueError("at least one text is required")
        model = cls._load_text()
        vectors = cls._normalize(model.embed(texts))
        return vectors[0] if single else vectors
