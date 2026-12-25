"""CLIP embedding encoder with lazy-loaded model singletons."""

from __future__ import annotations

import threading

import numpy as np
import torch
from PIL import Image

from ..config import settings


class Embedding:
    """Encode images and text into L2-normalized float32 vectors with CLIP."""

    _lock = threading.Lock()
    _model = None
    _processor = None
    _tokenizer = None
    _device: str | None = None

    @classmethod
    def _load(cls):
        if cls._model is not None:
            return cls._model, cls._processor, cls._tokenizer, cls._device
        with cls._lock:
            if cls._model is None:
                from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = CLIPModel.from_pretrained(settings.model_name)
                processor = CLIPProcessor.from_pretrained(settings.model_name)
                tokenizer = CLIPTokenizer.from_pretrained(settings.model_name)
                model.to(device)
                model.eval()
                cls._model = model
                cls._processor = processor
                cls._tokenizer = tokenizer
                cls._device = device
        return cls._model, cls._processor, cls._tokenizer, cls._device

    @staticmethod
    def _features_tensor(outputs):
        if isinstance(outputs, torch.Tensor):
            return outputs
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            value = getattr(outputs, attr, None)
            if isinstance(value, torch.Tensor):
                return value
        if isinstance(outputs, (tuple, list)) and outputs:
            first = outputs[0]
            if isinstance(first, torch.Tensor):
                return first
        raise TypeError(f"Unsupported CLIP feature output type: {type(outputs)!r}")

    @classmethod
    def _normalize(cls, features: torch.Tensor) -> np.ndarray:
        normalized = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
        return normalized.detach().cpu().numpy().astype(np.float32)

    @classmethod
    @torch.no_grad()
    def encode_image(cls, image: Image.Image | list[Image.Image]) -> np.ndarray:
        """Return a (dim,) vector for a single image or (n, dim) for a list."""
        single = isinstance(image, Image.Image)
        images = [image] if single else list(image)
        if not images:
            raise ValueError("at least one image is required")
        rgb_images = [img.convert("RGB") if img.mode != "RGB" else img for img in images]
        model, processor, _, device = cls._load()
        pixel_values = processor(images=rgb_images, return_tensors="pt")[
            "pixel_values"
        ].to(device)
        outputs = model.get_image_features(pixel_values=pixel_values)
        vectors = cls._normalize(cls._features_tensor(outputs))
        return vectors[0] if single else vectors

    @classmethod
    @torch.no_grad()
    def encode_text(cls, text: str | list[str]) -> np.ndarray:
        """Return a (dim,) vector for a single text or (n, dim) for a list."""
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        if not texts:
            raise ValueError("at least one text is required")
        model, _, tokenizer, device = cls._load()
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        outputs = model.get_text_features(**inputs)
        vectors = cls._normalize(cls._features_tensor(outputs))
        return vectors[0] if single else vectors
