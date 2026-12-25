"""Local filesystem image store with flat, sanitized keys."""

from __future__ import annotations

import os
import re
import shutil
import uuid
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_SUFFIX = re.compile(r"^\.[a-z0-9]{1,10}$")


def _sanitize_stem(filename: str) -> str:
    name = Path(filename or "").name
    stem = Path(name).stem
    stem = _SAFE_STEM.sub("_", stem)
    stem = re.sub(r"\.{2,}", ".", stem).strip("._")
    return stem or "image"


def _sanitize_suffix(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if _SAFE_SUFFIX.match(suffix) else ""


class LocalImageStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def save_upload(self, filename: str, data: bytes) -> str:
        """Save bytes under a safe, unique, flat key and return the key."""
        self._ensure_root()
        stem = _sanitize_stem(filename)
        suffix = _sanitize_suffix(filename)
        key = f"{stem}{suffix}"
        if not self._is_key_safe(key) or (self.root / key).exists():
            key = f"{stem}_{uuid.uuid4().hex[:12]}{suffix}"
        target = self.root / key
        target.write_bytes(data)
        return key

    def get_path(self, key: str) -> Path | None:
        """Resolve a flat key to a path inside the store; None if unsafe."""
        if not self._is_key_safe(key):
            return None
        root = self.root.resolve()
        candidate = (self.root / key).resolve()
        if candidate.parent != root:
            return None
        return candidate

    def list_keys(self) -> list[str]:
        if not self.root.is_dir():
            return []
        keys = []
        for entry in sorted(self.root.iterdir(), key=lambda p: p.name):
            if entry.is_file() and not entry.name.startswith("."):
                keys.append(entry.name)
        return keys

    def seed_from_dir(self, sample_dir: Path) -> list[str]:
        """Copy sample images into an empty store, preserving filenames."""
        sample_dir = Path(sample_dir)
        if not sample_dir.is_dir():
            return []
        if sample_dir.resolve() == self.root.resolve():
            return []
        if self.list_keys():
            return []
        self._ensure_root()
        copied: list[str] = []
        for entry in sorted(sample_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            key = entry.name
            if not self._is_key_safe(key):
                continue
            target = self.root / key
            if target.exists():
                continue
            shutil.copy2(entry, target)
            copied.append(key)
        return copied

    @staticmethod
    def _is_key_safe(key: str) -> bool:
        if not key or key in {".", ".."}:
            return False
        if "/" in key or "\\" in key or "\x00" in key:
            return False
        if os.path.basename(key) != key:
            return False
        if key.startswith(".") or ".." in key:
            return False
        return True
