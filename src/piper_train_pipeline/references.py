"""Convert reference audio using an explicitly configured FFmpeg executable."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import uuid
import wave
from pathlib import Path

from .common import PipelineError
from .settings import Settings
from .timing_integration import timed_cli, update_current


def ffmpeg_path(settings: Settings) -> Path:
    configured = settings.get("FFMPEG_PATH")
    if configured:
        path = settings.resolve(configured)
        if not path.is_file():
            raise PipelineError(f"FFMPEG_PATH не найден: {path}. Укажите путь к ffmpeg.exe/ffmpeg.")
        return path
    found = shutil.which("ffmpeg")
    if not found:
        raise PipelineError("FFmpeg не найден. Установите его и задайте FFMPEG_PATH в .env либо добавьте в PATH.")
    return Path(found)


def convert(source: Path, target: Path, executable: Path, *, sample_rate=24000, force=False) -> float:
    source, target = source.resolve(), target.resolve()
    if not source.is_file():
        raise PipelineError(f"Нет исходной записи: {source}")
    if source == target:
        raise PipelineError("Исходный и выходной файл должны отличаться.")
    if target.exists() and not force:
        raise PipelineError(f"Файл уже существует: {target}. Для замены укажите --force.")
    if sample_rate <= 0:
        raise PipelineError("sample-rate должен быть положительным.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}-{uuid.uuid4().hex}.tmp.wav")
    try:
        result = subprocess.run([str(executable), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                                 "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar",
                                 str(sample_rate), "-c:a", "pcm_s16le", str(temporary)],
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode:
            raise PipelineError(f"FFmpeg завершился с кодом {result.returncode}: {result.stderr.strip()}")
        with wave.open(str(temporary), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, sample_rate) or not audio.getnframes():
                raise PipelineError("FFmpeg не создал непустой mono PCM16 WAV нужной частоты.")
            duration = audio.getnframes() / sample_rate
        if force:
            os.replace(temporary, target)
        else:
            # Exclusive creation also protects against a concurrent conversion.
            try:
                with target.open("xb") as output, temporary.open("rb") as incoming:
                    shutil.copyfileobj(incoming, output)
            except FileExistsError:
                raise PipelineError(f"Выходной файл уже появился: {target}")
        return duration
    finally:
        temporary.unlink(missing_ok=True)


@timed_cli("reference_convert")
def main():
    parser = argparse.ArgumentParser(description="Конвертация MP3/другого аудио в референс WAV mono PCM16")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="По умолчанию рядом с исходником с расширением .wav")
    parser.add_argument("--sample-rate", type=int, default=24000, help="Частота референса, по умолчанию 24000")
    parser.add_argument("--force", action="store_true", help="Явно заменить существующий выходной WAV")
    parser.add_argument("--voice", help="Необязательный voice_id для учёта времени; без него общие расходы проекта")
    args = parser.parse_args()
    settings = Settings()
    source = settings.resolve(args.input)
    target = settings.resolve(args.output) if args.output else source.with_suffix(".wav")
    duration = convert(source, target, ffmpeg_path(settings), sample_rate=args.sample_rate, force=args.force)
    update_current(completed_items=1, audio_seconds=duration)
    print(f"Готово: {target}\n{duration:.3f} с, mono PCM16, {args.sample_rate} Гц. Исходник сохранён.")


