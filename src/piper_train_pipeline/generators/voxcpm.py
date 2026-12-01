"""Адаптер VoxCPM для этапа generate датасета.

Тяжёлые зависимости (voxcpm, torch, numpy, soundfile, scipy) импортируются лениво,
только внутри методов, — модуль безопасно импортировать из любого окружения
(например, из валидатора без numpy). Модель ищется в GENERATOR_MODEL_PATH,
иначе MODELS_DIR/generator/voxcpm2; сетевые загрузки не выполняются
(local_files_only=True), модели скачивает scripts/02_download_models.py.

Запуск этапа generate выполняется в окружении генератора самой обёрткой,
поэтому внутренней смены интерпретатора здесь нет.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
from pathlib import Path

from ..common import PipelineError
from ..settings import Settings

__all__ = ["seed_for_id", "resolve_model_path", "VoxCPMGenerator", "get_generator"]

DEFAULT_MODEL_SUBPATH = ("generator", "voxcpm2")


def seed_for_id(sample_id: str, base_seed: int = 42) -> int:
    """Детерминированный seed сэмпла из его стабильного id и базового seed."""
    digest = hashlib.sha256(f"{int(base_seed)}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 31 - 1)


def resolve_model_path(model_path=None, settings: Settings | None = None) -> Path:
    """Явный путь → GENERATOR_MODEL_PATH → MODELS_DIR/generator/voxcpm2."""
    if model_path:
        return Path(model_path)
    raw = os.environ.get("GENERATOR_MODEL_PATH", "")
    if not raw and settings is not None:
        raw = settings.get("GENERATOR_MODEL_PATH", "") or ""
    if raw:
        return Path(raw) if settings is None else settings.path("GENERATOR_MODEL_PATH")
    settings = settings or Settings()
    return settings.path("MODELS_DIR", "models").joinpath(*DEFAULT_MODEL_SUBPATH)


def _to_int16(audio):
    import numpy as np

    audio = np.asarray(audio).reshape(-1)
    if audio.dtype.kind == "i":
        return np.clip(audio.astype(np.int64), -32768, 32767).astype(np.int16)
    data = audio.astype(np.float64)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1.0:
        data = data / peak  # модель вышла за [-1, 1]: мягкое масштабирование вместо жёсткого клипа
    data = np.clip(data, -1.0, 1.0)
    return np.round(data * 32767.0).astype(np.int16)


class VoxCPMGenerator:
    """Обёртка модели: ленивая однократная загрузка, PCM16 на целевой частоте.

    generate() — публичный контракт этапа: text, prompt_wav_path, prompt_text,
    normalize, cfg_value, inference_timesteps; результат пишется в out_path.
    """

    def __init__(self, model_path=None, settings: Settings | None = None):
        self._settings = settings
        self._model_path = Path(model_path) if model_path else None
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise PipelineError(
                f"Не установлен пакет voxcpm (этот этап нужно запускать в окружении генератора): {exc}") from exc
        path = self._model_path or resolve_model_path(settings=self._settings)
        if not path.is_dir() or not (path / "config.json").is_file():
            raise PipelineError(
                f"Нет локальной модели генератора: {path}. "
                "Запустите python scripts/02_download_models.py --for generate "
                "или задайте GENERATOR_MODEL_PATH.")
        try:
            self._model = VoxCPM.from_pretrained(
                str(path), local_files_only=True, load_denoiser=False, optimize=False)
        except Exception as exc:
            raise PipelineError(f"Не удалось загрузить VoxCPM из {path}: {exc}") from exc
        return self._model

    @staticmethod
    def _apply_seed(seed: int) -> None:
        random.seed(seed)
        try:
            import numpy as np

            np.random.seed(seed % (2 ** 32))
        except ImportError:
            pass
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    def generate(self, *, text: str, prompt_wav_path, prompt_text: str, out_path,
                 sample_rate: int = 22050, cfg_value: float = 2.0,
                 inference_timesteps: int = 10, normalize: bool = False,
                 seed: int = 0) -> str:
        import soundfile as sf
        from scipy.signal import resample_poly

        model = self._ensure_model()
        self._apply_seed(int(seed))
        try:
            out = model.generate(
                text=text,
                prompt_wav_path=str(prompt_wav_path),
                prompt_text=prompt_text,
                normalize=bool(normalize),
                cfg_value=float(cfg_value),
                inference_timesteps=int(inference_timesteps),
            )
        except Exception as exc:
            raise PipelineError(f"VoxCPM: ошибка синтеза «{text[:40]}…»: {exc}") from exc
        if isinstance(out, tuple):
            raw, src_rate = out[0], int(out[1])
        else:
            raw, src_rate = out, int(model.tts_model.sample_rate)
        src_rate = src_rate or int(sample_rate)
        if src_rate != int(sample_rate):
            import numpy as np

            g = math.gcd(src_rate, int(sample_rate))
            raw = resample_poly(
                np.asarray(raw).reshape(-1).astype(np.float64),
                int(sample_rate) // g, src_rate // g)
        audio = _to_int16(raw)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, int(sample_rate), subtype="PCM_16")
        return str(out_path)


_GENERATOR: VoxCPMGenerator | None = None


def get_generator(settings: Settings | None = None, model_path=None) -> VoxCPMGenerator:
    """Синглтон на процесс: модель грузится один раз (лениво, при первом generate)."""
    global _GENERATOR
    if _GENERATOR is None:
        _GENERATOR = VoxCPMGenerator(settings=settings, model_path=model_path)
    return _GENERATOR
