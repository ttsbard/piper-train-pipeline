"""Адаптеры TTS-моделей для генерации синтетических датасетов."""
from __future__ import annotations

from .voxcpm import VoxCPMGenerator, get_generator, resolve_model_path, seed_for_id

__all__ = ["VoxCPMGenerator", "get_generator", "resolve_model_path", "seed_for_id"]
