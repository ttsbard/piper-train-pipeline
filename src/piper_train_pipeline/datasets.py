"""Этапы датасета: подготовка (default|import|generate) и валидация.

Канонический датасет:
    <dataset>/metadata.csv  — строки «id|text» без заголовка, id без «.wav»
    <dataset>/wavs/<id>.wav — PCM16, моно
    <dataset>/manifest.json — манифест (schema_version=1, status: partial|prepared|ready)
    <dataset>/splits/*.txt  — train/val/test (после успешной валидации)
    <dataset>/reports/validation.json — отчёт валидации

Публичные функции для родительского пайплайна: read_metadata, dataset_fingerprint,
validate_dataset, import_dataset, generate_dataset; точки входа CLI — main_prepare,
main_validate (парсят argv сами, обёртка scripts/03|04 вызывает _entry.main).
"""
from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import wave
from pathlib import Path

from .common import (
    PipelineError,
    load_config,
    read_json,
    safe_id,
    sha256,
    utc_now,
    write_json,
)
from .generators.voxcpm import get_generator, resolve_model_path, seed_for_id
from .settings import Settings
from .timing_integration import timed_cli, update_current, increment_current

__all__ = [
    "DEFAULT_DATASET",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_SEED",
    "DEFAULT_VAL_RATIO",
    "DEFAULT_TEST_RATIO",
    "PipelineError",
    "read_metadata",
    "parse_metadata_text",
    "canonical_metadata_text",
    "dataset_fingerprint",
    "dir_fingerprint",
    "import_dataset",
    "generate_dataset",
    "load_voice_config",
    "validate_voice_config",
    "load_corpus",
    "compute_split",
    "validate_dataset",
    "main_prepare",
    "main_validate",
]

METADATA_NAME = "metadata.csv"
WAVS_DIR = "wavs"
MANIFEST_NAME = "manifest.json"
REPORTS_DIR = "reports"
SPLITS_DIR = "splits"
VALIDATION_REPORT = "validation.json"
SPLIT_FILES = ("train.txt", "val.txt", "test.txt")

MANIFEST_SCHEMA_VERSION = 1
STATUS_PREPARING = "preparing"   # копирование/import ещё идёт
STATUS_PARTIAL = "partial"       # generate: не все задуманные файлы готовы
STATUS_PREPARED = "prepared"     # все файлы датасета на месте
STATUS_READY = "ready"           # валидация пройдена

DEFAULT_DATASET = "my_voice-ru-v1"
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_SEED = 42
DEFAULT_VAL_RATIO = 0.1
DEFAULT_TEST_RATIO = 0.1
DEFAULT_CFG_VALUE = 2.0
DEFAULT_TIMESTEPS = 10
REFERENCE_STRATEGIES = ("first", "round_robin")

MIN_UNIQUE_TEXTS = 3
CLIP_SEVERE_RATIO = 0.05  # доля сэмплов на полной амплитуде, начиная с которой это ошибка

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")


# ---------------------------------------------------------------- утилиты

def _resolve_rel(base: Path, value) -> Path:
    """Относительное значение — от base, абсолютное — как есть."""
    path = Path(str(value))
    return path if path.is_absolute() else base / path


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _strip_wav_ext(name: str) -> str:
    name = name.strip()
    if name.lower().endswith(".wav"):
        name = name[:-4]
    return name


def _read_manifest(manifest_path: Path) -> dict | None:
    if not manifest_path.is_file():
        return None
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError) as exc:
        raise PipelineError(f"Манифест не читается: {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise PipelineError(f"Манифест не объект: {manifest_path}")
    return manifest


# ------------------------------------------------------------- метаданные

def _split_fields(line: str) -> tuple[str | None, str | None]:
    """«id|text[|normalized]» или «id,text» → (raw_id, text)."""
    if "|" in line:
        parts = line.split("|", 2)
        return parts[0].strip(), parts[1].strip() if len(parts) > 1 else None
    row = next(csv.reader([line]), None)
    if row and len(row) >= 2:
        return row[0].strip(), row[1].strip()
    return None, None


def _iter_rows(text: str, source: str, errors: list[str]):
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        raw, value = _split_fields(line)
        if not raw:
            errors.append(f"{source}:{lineno}: пропущен идентификатор: {line.strip()[:60]!r}")
            continue
        if not value:
            errors.append(f"{source}:{lineno}: пустой текст у «{raw}»")
            continue
        yield lineno, raw, value


def parse_metadata_text(text: str, *, source: str = METADATA_NAME) -> tuple[list, list]:
    """→ (entries [(id, text)], errors [str]); канонический формат «id|text» без заголовка."""
    entries: list[tuple[str, str]] = []
    errors: list[str] = []
    seen: dict[str, int] = {}
    for lineno, raw, value in _iter_rows(text, source, errors):
        if not SAFE_ID_RE.match(raw):
            errors.append(f"{source}:{lineno}: недопустимый идентификатор «{raw}»")
            continue
        try:
            ident = safe_id(raw)
        except PipelineError as exc:
            errors.append(f"{source}:{lineno}: {exc}")
            continue
        if ident in seen:
            errors.append(f"{source}:{lineno}: дубликат идентификатора «{ident}» (впервые строка {seen[ident]})")
            continue
        seen[ident] = lineno
        entries.append((ident, value))
    return entries, errors


def canonical_metadata_text(entries) -> str:
    """Канонический metadata.csv: «id|text» построчно, без заголовка, utf-8."""
    return "".join(f"{ident}|{text}\n" for ident, text in entries)


def read_metadata(path) -> list[tuple[str, str]]:
    """Строгий разбор канонического metadata.csv каталога датасета → [(id, text)]."""
    path = Path(path)
    meta = path / METADATA_NAME
    if not meta.is_file():
        raise PipelineError(f"Не найден {meta}")
    entries, errors = parse_metadata_text(meta.read_text(encoding="utf-8-sig"), source=str(meta))
    if errors:
        head = "; ".join(errors[:5])
        raise PipelineError(head + (f" (всего ошибок: {len(errors)})" if len(errors) > 5 else ""))
    return entries


# ------------------------------------------------------------- отпечатки

def _combine_hashes(pairs) -> str:
    digest = hashlib.sha256()
    for name, value in pairs:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def dir_fingerprint(path) -> str:
    """Отпечаток содержимого каталога: все файлы, относительные имена + SHA256."""
    path = Path(path)
    pairs = []
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        pairs.append((item.relative_to(path).as_posix(), sha256(item)))
    return _combine_hashes(pairs)


def dataset_fingerprint(path) -> str:
    """Отпечаток датасета: текст метаданных + содержимое каждого WAV."""
    path = Path(path)
    meta = path / METADATA_NAME
    pairs = [(METADATA_NAME, sha256(meta) if meta.is_file() else "missing")]
    wavs = path / WAVS_DIR
    if wavs.is_dir():
        for item in sorted(wavs.iterdir()):
            if item.is_file() and item.suffix.lower() == ".wav":
                pairs.append((f"{WAVS_DIR}/{item.name}", sha256(item)))
    return _combine_hashes(pairs)


# ---------------------------------------------------------------- import

def _find_source_metadata(source: Path) -> Path:
    if source.is_file():
        return source
    for name in (METADATA_NAME, "metadata.list", "metadata.tsv", "metadata.txt"):
        candidate = source / name
        if candidate.is_file():
            return candidate
    raise PipelineError(f"Не найден файл метаданных в источнике: {source} (ожидался metadata.csv)")


def _load_source_entries(meta_path: Path) -> list[tuple[str, str, str]]:
    """→ [(id, text, исходное имя поля)]; id получается из имени без «.wav»."""
    errors: list[str] = []
    entries: list[tuple[str, str, str]] = []
    seen: dict[str, int] = {}
    text = meta_path.read_text(encoding="utf-8-sig")
    for lineno, raw, value in _iter_rows(text, str(meta_path), errors):
        ident = _strip_wav_ext(raw)
        if not SAFE_ID_RE.match(ident):
            errors.append(f"{meta_path}:{lineno}: недопустимый идентификатор «{raw}»")
            continue
        try:
            ident = safe_id(ident)
        except PipelineError as exc:
            errors.append(f"{meta_path}:{lineno}: {exc}")
            continue
        if ident in seen:
            errors.append(f"{meta_path}:{lineno}: дубликат идентификатора «{ident}» (впервые строка {seen[ident]})")
            continue
        seen[ident] = lineno
        entries.append((ident, value, raw))
    if errors:
        head = "\n".join(errors[:10])
        tail = f"\n… всего ошибок: {len(errors)}" if len(errors) > 10 else ""
        raise PipelineError(f"Ошибки в метаданных источника:\n{head}{tail}")
    return entries


def _find_source_wav(src_wavs: Path, ident: str, raw: str) -> Path:
    candidates = []
    if raw:
        name = raw if raw.lower().endswith(".wav") else f"{raw}.wav"
        candidates.append(src_wavs / name)
    candidates.append(src_wavs / f"{ident}.wav")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _new_manifest(dataset_id: str, voice_id, source: str, fingerprint: str, stage: str,
                  sample_rate: int = DEFAULT_SAMPLE_RATE) -> dict:
    now = utc_now()
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "voice_id": voice_id,
        "status": STATUS_PREPARING,
        "source": source,
        "source_fingerprint": fingerprint,
        "sample_rate": sample_rate,
        "files": 0,
        "stage": stage,
        "created_utc": now,
        "updated_utc": now,
    }


def _check_collision(existing: dict | None, dataset_dir: Path, dataset_id: str,
                     voice_id, fingerprint: str) -> None:
    if dataset_dir.exists() and any(dataset_dir.iterdir()) and existing is None:
        raise PipelineError(
            f"Каталог датасета не пуст, но манифеста нет: {dataset_dir}. "
            "Удалите каталог или укажите другой --dataset.")
    if existing is None:
        return
    if existing.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise PipelineError(
            f"Неподдерживаемая schema_version манифеста: {existing.get('schema_version')} в {dataset_dir}")
    if existing.get("dataset_id") != dataset_id or (voice_id or None) != (existing.get("voice_id") or None):
        raise PipelineError(
            f"Манифест {dataset_dir} принадлежит другому датасету/голосу: "
            f"{existing.get('dataset_id')}/{existing.get('voice_id')}")
    if existing.get("source_fingerprint") != fingerprint:
        raise PipelineError(
            f"Источник изменился с момента подготовки {dataset_dir} "
            "(source_fingerprint не совпадает). Удалите каталог датасета для повторной подготовки.")


def import_dataset(source, dataset_dir, *, dataset_id: str, voice_id=None,
                   stage: str = "import") -> dict:
    """Копия источника в канонический датасет; источник не изменяется.

    Идемпотентный перезапуск по манифесту: готовый датасет не пересобирается,
    прерванное копирование докопировывается, изменившийся источник — отказ.
    """
    source = Path(source)
    dataset_dir = Path(dataset_dir)
    if not source.exists():
        raise PipelineError(f"Источник не найден: {source}")
    if dataset_dir.exists() and dataset_dir.resolve() == source.resolve():
        raise PipelineError("Каталог назначения совпадает с источником: " + str(source))

    meta_path = _find_source_metadata(source)
    base = source.parent if source.is_file() else source
    src_wavs = base / WAVS_DIR if (base / WAVS_DIR).is_dir() else base

    entries = _load_source_entries(meta_path)

    missing = [raw or ident for ident, _, raw in entries
               if not _find_source_wav(src_wavs, ident, raw).is_file()]
    if missing:
        head = ", ".join(missing[:10])
        tail = f" … (всего {len(missing)})" if len(missing) > 10 else ""
        raise PipelineError(f"В источнике отсутствуют WAV: {head}{tail}")

    fingerprint = dir_fingerprint(base)
    manifest_path = dataset_dir / MANIFEST_NAME
    existing = _read_manifest(manifest_path)
    _check_collision(existing, dataset_dir, dataset_id, voice_id, fingerprint)

    wavs_dir = dataset_dir / WAVS_DIR
    wavs_dir.mkdir(parents=True, exist_ok=True)

    if existing is None:
        manifest = _new_manifest(dataset_id, voice_id, str(source), fingerprint, stage)
        src_manifest = base / MANIFEST_NAME
        if src_manifest.is_file():
            try:
                license_note = read_json(src_manifest).get("license")
                if license_note:
                    manifest["source_license"] = license_note
            except (PipelineError, ValueError):
                pass
        write_json(manifest_path, manifest)
    else:
        manifest = existing
        manifest["updated_utc"] = utc_now()

    # Быстрый идемпотентный путь: всё уже скопировано.
    if manifest.get("status") in (STATUS_PREPARED, STATUS_READY):
        if manifest.get("files") == len(entries) and \
                all((wavs_dir / f"{ident}.wav").is_file() and
                    sha256(wavs_dir / f"{ident}.wav") == sha256(_find_source_wav(src_wavs, ident, raw))
                    for ident, _, raw in entries) and (dataset_dir / METADATA_NAME).is_file() and \
                (dataset_dir / METADATA_NAME).read_text(encoding="utf-8") == canonical_metadata_text([(ident, text) for ident, text, _raw in entries]):
            write_json(manifest_path, manifest)
            return manifest

    copied = 0
    for ident, _, raw in entries:
        dst = wavs_dir / f"{ident}.wav"
        src = _find_source_wav(src_wavs, ident, raw)
        if dst.is_file() and sha256(dst) == sha256(src):
            continue
        shutil.copyfile(src, dst)
        copied += 1

    _atomic_write_text(dataset_dir / METADATA_NAME, canonical_metadata_text([(ident, text) for ident, text, _raw in entries]))
    manifest["status"] = STATUS_PREPARED
    manifest["files"] = len(entries)
    manifest["sample_rate"] = DEFAULT_SAMPLE_RATE
    manifest["updated_utc"] = utc_now()
    write_json(manifest_path, manifest)
    if copied:
        print(f"Скопировано файлов: {copied}")
    update_current(completed_items=copied, skipped_items=len(entries) - copied)
    return manifest


# ------------------------------------------------------------ generate

def load_voice_config(voice_dir) -> dict:
    voice_dir = Path(voice_dir)
    cfg_path = voice_dir / "voice.yaml"
    if not cfg_path.is_file():
        raise PipelineError(f"Не найден файл голоса: {cfg_path}")
    cfg = load_config(cfg_path)
    if not isinstance(cfg, dict):
        raise PipelineError(f"Некорректный формат {cfg_path}: ожидался объект")
    return cfg


def validate_voice_config(cfg: dict, voice_dir) -> tuple[list, str]:
    """Проверка конфига голоса → ([(audio_path, prompt_text)], strategy).

    Пути references относительны каталога голоса; отсутствие файлов — понятная ошибка.
    """
    voice_dir = Path(voice_dir)
    voice_id = cfg.get("voice_id")
    if not voice_id or not isinstance(voice_id, str):
        raise PipelineError(f"В конфигурации голоса {voice_dir} не задан voice_id")
    refs = cfg.get("references")
    if not isinstance(refs, list) or not refs:
        raise PipelineError(f"Голос «{voice_id}»: references должен быть непустым списком")
    strategy = cfg.get("reference_strategy", "first")
    if strategy not in REFERENCE_STRATEGIES:
        raise PipelineError(
            f"Голос «{voice_id}»: недопустимая reference_strategy «{strategy}» "
            f"(допустимо: {', '.join(REFERENCE_STRATEGIES)})")
    resolved: list[tuple[Path, str]] = []
    missing: list[str] = []
    for i, ref in enumerate(refs):
        if not isinstance(ref, dict) or not ref.get("audio") or not ref.get("text_file"):
            raise PipelineError(
                f"Голос «{voice_id}»: references[{i}] должен содержать audio и text_file")
        audio = _resolve_rel(voice_dir, ref["audio"])
        text_file = _resolve_rel(voice_dir, ref["text_file"])
        if not audio.is_file():
            missing.append(f"references[{i}].audio: {audio}")
        elif not text_file.is_file():
            missing.append(f"references[{i}].text_file: {text_file}")
        else:
            resolved.append((audio, text_file.read_text(encoding="utf-8-sig").strip()))
    if missing:
        raise PipelineError(
            f"Голос «{voice_id}»: не найдены файлы референсов (каталог голоса: {voice_dir}):\n"
            + "\n".join(missing))
    return resolved, strategy


def load_corpus(corpus_value, root=None) -> tuple[list, list]:
    """Корпус фраз → ([(id, text)], warnings). «.csv» — id,text, иначе строка-фраза.

    Относительный путь корпуса — от root (корня репозитория). Явно заданный
    старый путь «resources/texts/...» без файла падает обратно к
    «resources/corpora/ru/<имя файла>», если он там есть.
    """
    base = Path(root) if root else Path.cwd()
    corpus_path = _resolve_rel(base, corpus_value)
    if not corpus_path.is_file() and \
            str(corpus_value).replace("\\", "/").startswith("resources/texts/"):
        candidate = base / "resources" / "corpora" / "ru" / Path(corpus_value).name
        if candidate.is_file():
            corpus_path = candidate
    if not corpus_path.is_file():
        raise PipelineError(f"Не найден корпус: {corpus_path}")
    text = corpus_path.read_text(encoding="utf-8-sig")
    entries: list[tuple[str, str]] = []
    warnings: list[str] = []
    if corpus_path.suffix.lower() == ".csv":
        seen_ids: dict[str, int] = {}
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            row = next(csv.reader([line]), [])
            if [cell.strip().lower() for cell in row[:2]] == ["id", "text"]:
                continue  # заголовок
            if len(row) < 2 or not row[0].strip() or not row[1].strip():
                raise PipelineError(f"{corpus_path}:{lineno}: ожидалась строка «id,text»")
            try:
                ident = safe_id(row[0].strip())
            except PipelineError as exc:
                raise PipelineError(f"{corpus_path}:{lineno}: {exc}") from exc
            if ident in seen_ids:
                raise PipelineError(
                    f"{corpus_path}:{lineno}: дубликат id «{ident}» (впервые строка {seen_ids[ident]})")
            seen_ids[ident] = lineno
            entries.append((ident, row[1].strip()))
    else:
        seen_texts: dict[str, int] = {}
        for lineno, line in enumerate(text.splitlines(), 1):
            phrase = line.strip()
            if not phrase:
                continue
            if phrase in seen_texts:
                warnings.append(f"{corpus_path}:{lineno}: повтор фразы пропущен (впервые строка {seen_texts[phrase]})")
                continue
            seen_texts[phrase] = lineno
            ident = "t" + hashlib.sha256(phrase.encode("utf-8")).hexdigest()[:12]
            entries.append((ident, phrase))
    if not entries:
        raise PipelineError(f"Корпус пуст: {corpus_path}")
    return entries, warnings


def _generation_fingerprint(*, entries, refs, strategy, voice_id, gen, sample_rate,
                            base_seed, model_src, corpus_value) -> str:
    """Отпечаток входов генерации: корпус, референсы с транскриптами, настройки, модель."""
    payload = {
        "voice_id": voice_id,
        "reference_strategy": strategy,
        "references": [{"audio_sha256": sha256(audio), "prompt_text": prompt_text}
                       for audio, prompt_text in refs],
        "corpus": str(corpus_value),
        "entries": [[ident, text] for ident, text in entries],
        "seed": base_seed,
        "sample_rate": sample_rate,
        "generation": gen,
        "model": str(model_src),
        "model_files": {item.name: sha256(item) for item in sorted(Path(model_src).glob("*"))
                        if item.is_file() and item.suffix in (".json", ".safetensors", ".pth", ".pt", ".py")},
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _pick_reference(refs, strategy: str, index: int):
    if strategy == "round_robin":
        return refs[index % len(refs)]
    return refs[0]


def _write_generation_state(manifest: dict, dataset_dir: Path, done_entries, errors) -> None:
    """Метаданные (в порядке корпуса) + манифест; статус partial до полной готовности."""
    _atomic_write_text(dataset_dir / METADATA_NAME, canonical_metadata_text(done_entries))
    complete = not errors and manifest.get("expected_files") == len(done_entries)
    manifest["files"] = len(done_entries)
    manifest["errors"] = errors
    manifest["status"] = STATUS_PREPARED if complete else STATUS_PARTIAL
    manifest["updated_utc"] = utc_now()
    write_json(dataset_dir / MANIFEST_NAME, manifest)


def generate_dataset(dataset_dir, voice_dir, *, adapter=None, model_path=None,
                     root=None, settings=None, dataset_id=None) -> dict:
    """Генерация датасета голосом; идемпотентный доконс по манифесту и хэшам файлов.

    Изменившиеся входы (generation_fingerprint) — отказ. Ошибки отдельных сэмплов
    сохраняют частичный результат; готовность подтверждается только полностью.
    """
    dataset_dir = Path(dataset_dir)
    voice_dir = Path(voice_dir)
    cfg = load_voice_config(voice_dir)
    refs, strategy = validate_voice_config(cfg, voice_dir)
    voice_id = cfg.get("voice_id")
    corpus_value = cfg.get("corpus")
    if not corpus_value:
        raise PipelineError(f"Голос «{voice_id}»: не задан corpus")
    entries, corpus_warnings = load_corpus(corpus_value, root=root)
    dataset_id = dataset_id or dataset_dir.name
    sample_rate = int(cfg.get("sample_rate", DEFAULT_SAMPLE_RATE))
    base_seed = int(cfg.get("seed", DEFAULT_SEED))
    gen_cfg = cfg.get("generation") or {}
    gen = {
        "cfg_value": float(gen_cfg.get("cfg_value", DEFAULT_CFG_VALUE)),
        "inference_timesteps": int(gen_cfg.get("inference_timesteps", DEFAULT_TIMESTEPS)),
        "normalize": bool(gen_cfg.get("normalize", False)),
    }

    model_src = resolve_model_path(model_path=model_path, settings=settings)
    fingerprint = _generation_fingerprint(
        entries=entries, refs=refs, strategy=strategy, voice_id=voice_id, gen=gen,
        sample_rate=sample_rate, base_seed=base_seed, model_src=model_src,
        corpus_value=corpus_value)
    if adapter is None:
        adapter = get_generator(settings=settings, model_path=model_src)

    manifest_path = dataset_dir / MANIFEST_NAME
    existing = _read_manifest(manifest_path)
    if existing is not None:
        if existing.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise PipelineError(
                f"Неподдерживаемая schema_version манифеста: {existing.get('schema_version')} в {dataset_dir}")
        if existing.get("dataset_id") != dataset_id or existing.get("voice_id") != voice_id:
            raise PipelineError(
                f"Манифест {dataset_dir} принадлежит другому датасету/голосу: "
                f"{existing.get('dataset_id')}/{existing.get('voice_id')}")
        if existing.get("generation_fingerprint") != fingerprint:
            raise PipelineError(
                f"Входные данные генерации изменились с прошлого запуска ({dataset_dir}): "
                "generation_fingerprint не совпадает (корпус, референсы, настройки или модель). "
                "Верните изменения или удалите каталог датасета.")
        manifest = existing
        manifest.setdefault("samples", {})
        manifest["errors"] = []
        manifest["warnings"] = corpus_warnings
    else:
        if dataset_dir.exists() and any(dataset_dir.iterdir()):
            raise PipelineError(
                f"Каталог датасета не пуст, но манифеста нет: {dataset_dir}. "
                "Удалите каталог или укажите другой --dataset.")
        manifest = _new_manifest(dataset_id, voice_id, f"generate:{voice_id}",
                                 fingerprint, "generate", sample_rate=sample_rate)
        manifest.update({
            "generation_fingerprint": fingerprint,
            "generation": gen,
            "reference_strategy": strategy,
            "expected_files": len(entries),
            "samples": {},
            "errors": [],
            "warnings": corpus_warnings,
            "status": STATUS_PARTIAL,
        })
        write_json(manifest_path, manifest)

    samples = manifest["samples"]
    errors: list[dict] = []
    done_entries: list[tuple[str, str]] = []
    for index, (ident, text) in enumerate(entries):
        out_path = dataset_dir / WAVS_DIR / f"{ident}.wav"
        record = samples.get(ident)
        if record and record.get("status") == "done" and out_path.is_file() \
                and sha256(out_path) == record.get("sha256"):
            done_entries.append((ident, text))  # проверенный готовый файл — пропускаем
            increment_current(skipped_items=1)
            continue
        ref_audio, ref_text = _pick_reference(refs, strategy, index)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            adapter.generate(
                text=text,
                prompt_wav_path=str(ref_audio),
                prompt_text=ref_text,
                out_path=out_path,
                sample_rate=sample_rate,
                cfg_value=gen["cfg_value"],
                inference_timesteps=gen["inference_timesteps"],
                normalize=gen["normalize"],
                seed=seed_for_id(ident, base_seed),
            )
            samples[ident] = {"status": "done", "sha256": sha256(out_path)}
            done_entries.append((ident, text))
            increment_current(completed_items=1)
            try:
                with wave.open(str(out_path), "rb") as audio:
                    seconds = audio.getnframes() / audio.getframerate()
                increment_current(audio_seconds=seconds)
            except (OSError, wave.Error, EOFError, ZeroDivisionError):
                pass  # QC reports bad audio separately; telemetry never changes generation.
        except Exception as exc:
            out_path.unlink(missing_ok=True)
            samples.pop(ident, None)
            errors.append({"id": ident, "error": str(exc)})
            increment_current(failed_items=1)
        _write_generation_state(manifest, dataset_dir, done_entries, errors)
    # Финальная фиксация: пропущенные (проверенные готовые) сэмплы состояние не пишут,
    # поэтому после цикла статус должен быть пересчитан ещё раз.
    _write_generation_state(manifest, dataset_dir, done_entries, errors)
    return manifest


# ------------------------------------------------------------- валидация

def _wav_stats(path: Path, expected_rate: int):
    """→ (problem|None, duration_sec, clipped_ratio, silent); только stdlib wave/array."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getcomptype() != "NONE":
                return "сжатый WAV не поддерживается (нужен PCM16)", 0.0, 0.0, False
            channels, sampwidth, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            nframes = w.getnframes()
            if sampwidth != 2:
                return f"разрядность {sampwidth * 8} бит вместо 16 (нужен PCM16)", 0.0, 0.0, False
            if channels != 1:
                return f"каналов {channels} вместо 1 (нужен моно)", 0.0, 0.0, False
            if rate <= 0:
                return f"некорректная частота: {rate}", 0.0, 0.0, False
            if rate != expected_rate:
                return f"частота {rate} Гц вместо {expected_rate} Гц", 0.0, 0.0, False
            if nframes <= 0:
                return "нет сэмплов (нулевая длительность)", 0.0, 0.0, False
            max_abs = 0
            clipped = 0
            total = 0
            while True:
                chunk = w.readframes(8192)
                if not chunk:
                    break
                buf = array.array("h")
                buf.frombytes(chunk)
                if sys.byteorder == "big":
                    buf.byteswap()
                if buf:
                    max_abs = max(max_abs, max(buf), -min(buf))
                    clipped += buf.count(32767) + buf.count(-32768)
                    total += len(buf)
            duration = nframes / rate
            if total != nframes:
                return "WAV обрезан: данные короче заявленного числа сэмплов", 0.0, 0.0, False
            if not math.isfinite(duration) or duration <= 0:
                return f"некорректная длительность: {duration}", 0.0, 0.0, False
            return None, duration, (clipped / total if total else 0.0), max_abs == 0
    except (wave.Error, EOFError, struct.error, OSError, ValueError) as exc:
        return f"не читается: {exc}", 0.0, 0.0, False


def compute_split(entries, seed: int = DEFAULT_SEED,
                  val_ratio: float = DEFAULT_VAL_RATIO,
                  test_ratio: float = DEFAULT_TEST_RATIO) -> dict:
    """Стабильное групповое разбиение: одинаковые тексты не разрываются между выборками.

    Группы перемешиваются seeded-генератором; квоты val/test ≥ 1 при ненулевых долях,
    поэтому при ≥ 3 уникальных фразах все три выборки непусты.
    """
    groups: dict[str, list[str]] = {}
    for ident, text in entries:
        groups.setdefault(text, []).append(ident)
    texts = sorted(groups)
    random.Random(seed).shuffle(texts)
    total = len(entries)
    quotas: list[tuple[str, int]] = []
    if test_ratio > 0:
        quotas.append(("test", max(1, round(total * test_ratio))))
    if val_ratio > 0:
        quotas.append(("val", max(1, round(total * val_ratio))))
    quotas.sort(key=lambda item: (-item[1], item[0]))
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    active = ["train"] + (["val"] if val_ratio > 0 else []) + (["test"] if test_ratio > 0 else [])
    for index, text in enumerate(texts):
        target = "train"
        empty = [name for name in active if not splits[name]]
        if len(texts) - index == len(empty):
            splits[empty[0]].extend(sorted(groups[text]))
            continue
        for name, quota in quotas:
            if len(splits[name]) < quota:
                target = name
                break
        splits[target].extend(sorted(groups[text]))
    return {name: sorted(ids) for name, ids in splits.items()}


def _split_conflicts(dataset_dir: Path, planned: dict) -> list[str]:
    """Существующие splits/*.txt не перезаписываются молча: отличие — ошибка."""
    conflicts = []
    splits_dir = dataset_dir / SPLITS_DIR
    for name in SPLIT_FILES:
        split_name = name.split(".")[0]
        split_file = splits_dir / name
        if not split_file.is_file():
            continue
        existing = sorted(line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip())
        if existing != planned[split_name]:
            conflicts.append(
                f"Существующие разбиения {split_file} отличаются от вычисленных "
                f"(изменились seed/доли или состав датасета). Удалите каталог {splits_dir} для переразбиения.")
    return conflicts


def _write_splits(dataset_dir: Path, planned: dict) -> None:
    for name in SPLIT_FILES:
        split_name = name.split(".")[0]
        text = "".join(f"{ident}\n" for ident in planned[split_name])
        _atomic_write_text(dataset_dir / SPLITS_DIR / name, text)


def validate_dataset(path, sample_rate: int = DEFAULT_SAMPLE_RATE, seed: int = DEFAULT_SEED,
                     val_ratio: float = DEFAULT_VAL_RATIO,
                     test_ratio: float = DEFAULT_TEST_RATIO) -> dict:
    """Валидация датасета → отчёт {valid, dataset_fingerprint, errors, warnings, statistics}.

    При валидности пишет splits/train|val|test.txt (стабильные, seeded, идентичность
    seed/долей проверяется по существующим файлам) и отмечает манифест как ready.
    """
    path = Path(path)
    if not path.is_dir():
        raise PipelineError(f"Каталог датасета не найден: {path}")
    errors: list[str] = []
    warnings: list[str] = []

    manifest_path = path / MANIFEST_NAME
    current_manifest = _read_manifest(manifest_path) if manifest_path.exists() else None
    if current_manifest and current_manifest.get("status") in (STATUS_PARTIAL, STATUS_PREPARING):
        errors.append("Подготовка датасета ещё не завершена. Продолжите 03_prepare_dataset.py перед валидацией.")

    entries: list[tuple[str, str]] = []
    meta = path / METADATA_NAME
    if not meta.is_file():
        errors.append(f"Не найден {meta}")
    else:
        entries, parse_errors = parse_metadata_text(
            meta.read_text(encoding="utf-8-sig"), source=METADATA_NAME)
        errors.extend(parse_errors)

    # Имена файлов и соответствие метаданным.
    present: dict[str, Path] = {}
    wavs_dir = path / WAVS_DIR
    if wavs_dir.is_dir():
        for item in sorted(wavs_dir.iterdir()):
            if not item.is_file() or item.suffix.lower() != ".wav":
                continue
            stem = item.stem
            if not SAFE_ID_RE.match(stem):
                errors.append(f"Недопустимое имя файла в {WAVS_DIR}/: {item.name}")
                continue
            present[stem] = item
    id_set = {ident for ident, _ in entries}
    for ident, _ in entries:
        if ident not in present:
            errors.append(f"Отсутствует WAV для «{ident}»: {WAVS_DIR}/{ident}.wav")
    for stem in present:
        if stem not in id_set:
            errors.append(f"WAV без записи в метаданных: {WAVS_DIR}/{stem}.wav")

    # Аудио: PCM16, моно, частота, ненулевые сэмплы, конечная длительность, клиппинг.
    durations: list[float] = []
    severe_clipped = 0
    mild_clipped = 0
    for ident, _ in entries:
        wav_file = present.get(ident)
        if wav_file is None:
            continue
        problem, duration, clip_ratio, silent = _wav_stats(wav_file, sample_rate)
        if problem:
            errors.append(f"{WAVS_DIR}/{ident}.wav: {problem}")
            continue
        durations.append(duration)
        if clip_ratio >= CLIP_SEVERE_RATIO:
            severe_clipped += 1
            errors.append(
                f"{WAVS_DIR}/{ident}.wav: сильный клиппинг ({clip_ratio:.1%} сэмплов на полной амплитуде)")
        elif clip_ratio > 0:
            mild_clipped += 1
            warnings.append(f"{WAVS_DIR}/{ident}.wav: клиппинг {clip_ratio:.2%} сэмплов")
        if silent:
            warnings.append(f"{WAVS_DIR}/{ident}.wav: тишина (все сэмплы нулевые)")

    groups: dict[str, list[str]] = {}
    for ident, text in entries:
        groups.setdefault(text, []).append(ident)
    unique_texts = len(groups)

    if not entries:
        errors.append("Метаданные пусты")
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        errors.append(
            f"Недопустимые доли разбиения: val={val_ratio}, test={test_ratio} (нужно 0 ≤ и сумма < 1)")
    if (val_ratio > 0 or test_ratio > 0) and unique_texts < MIN_UNIQUE_TEXTS:
        errors.append(
            f"Недостаточно уникальных фраз для непустых выборок: {unique_texts} < {MIN_UNIQUE_TEXTS}")

    # Разбиение только для валидного датасета; иначе оно не записывается вовсе.
    planned: dict | None = None
    if not errors:
        planned = compute_split(entries, seed=seed, val_ratio=val_ratio, test_ratio=test_ratio)
        errors.extend(_split_conflicts(path, planned))
        if errors:
            planned = None  # конфликт: существующие разбиения не перезаписываем
        else:
            _write_splits(path, planned)

    statistics = {
        "files": len(entries),
        "checked_wavs": len(durations),
        "duration_seconds": {
            "total": round(sum(durations), 3),
            "min": round(min(durations), 3),
            "max": round(max(durations), 3),
        } if durations else None,
        "unique_texts": unique_texts,
        "text_groups": len(groups),
        "clipped_files": severe_clipped + mild_clipped,
        "clipped_severe_files": severe_clipped,
        "sample_rate": sample_rate,
        "splits": ({name.split(".")[0]: len(planned[name.split(".")[0]]) for name in SPLIT_FILES}
                   if planned else None),
    }
    report = {
        "valid": not errors,
        "dataset_fingerprint": dataset_fingerprint(path),
        "errors": errors,
        "warnings": warnings,
        "statistics": statistics,
        "split": {
            "seed": seed,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "method": "seeded_group_shuffle",
        },
        "checked_utc": utc_now(),
    }
    write_json(path / REPORTS_DIR / VALIDATION_REPORT, report)
    update_current(dataset_fingerprint=report["dataset_fingerprint"],
                   completed_items=len(durations), failed_items=len(errors))

    # Манифест помечается ready только при полной валидности.
    manifest_path = path / MANIFEST_NAME
    if report["valid"] and manifest_path.is_file():
        manifest = _read_manifest(manifest_path)
        if manifest and manifest.get("schema_version") == MANIFEST_SCHEMA_VERSION \
                and manifest.get("status") != STATUS_READY:
            manifest["status"] = STATUS_READY
            manifest["updated_utc"] = utc_now()
            write_json(manifest_path, manifest)
    return report


# -------------------------------------------------------------------- CLI

@timed_cli("prepare")
def main_prepare(argv=None) -> int:
    """CLI подготовки датасета: --source default|import|generate (можно опустить)."""
    parser = argparse.ArgumentParser(
        prog="03_prepare_dataset", description="Подготовка датасета: default | import | generate")
    parser.add_argument("--source", default=None, choices=("default", "import", "generate"),
                        help="default — готовый датасет из configs/datasets/default.yaml; "
                             "import — копия чужого датасета из --input; generate — синтез голосом --voice. "
                             "Без --source: задан --voice → generate, задан --input → import.")
    parser.add_argument("--dataset", default=None,
                        help="выходной каталог; для generate по умолчанию <voice>-ru-v1, для готовых данных DEFAULT_DATASET")
    parser.add_argument("--voice", default=None, help="имя голоса (каталог в VOICES_DIR)")
    parser.add_argument("--input", default=None,
                        help="источник для --source import: каталог датасета или metadata-файл")
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        source = args.source
        if source is None:
            if args.voice:
                source = "generate"
            elif args.input:
                source = "import"
            else:
                raise PipelineError(
                    "Не указан --source: передайте --voice (генерация датасета голосом) "
                    "или --input (импорт готового датасета), либо задайте --source явно.")
        dataset_name = args.dataset or settings.get("DEFAULT_DATASET", DEFAULT_DATASET)
        if source == "default":
            cfg_path = settings.root / "configs" / "datasets" / "default.yaml"
            if not cfg_path.is_file():
                raise PipelineError(f"Не найден {cfg_path}")
            cfg = load_config(cfg_path)
            source_value = cfg.get("source")
            if not source_value:
                raise PipelineError(f"В {cfg_path} не задан source")
            dataset_name = args.dataset or cfg.get("dataset_id") or dataset_name
            dataset_dir = settings.dataset(dataset_name)
            source_path = _resolve_rel(settings.root, source_value)
            voice_id = args.voice or cfg.get("voice_id")
            print(f"Источник: {source_path}")
            manifest = import_dataset(source_path, dataset_dir, dataset_id=dataset_name,
                                      voice_id=voice_id, stage="default")
        elif source == "import":
            if not args.input:
                raise PipelineError("Для --source import требуется --input (каталог датасета или metadata-файл)")
            dataset_dir = settings.dataset(dataset_name)
            manifest = import_dataset(_resolve_rel(settings.root, args.input), dataset_dir,
                                      dataset_id=dataset_name, voice_id=args.voice, stage="import")
        else:
            if not args.voice:
                raise PipelineError("Для --source generate требуется --voice (каталог в VOICES_DIR)")
            dataset_name = args.dataset or f"{args.voice}-ru-v1"
            dataset_dir = settings.dataset(dataset_name)
            voice_dir = _resolve_rel(settings.path("VOICES_DIR", "voices"), args.voice)
            print(f"Голос: {voice_dir}")
            validate_voice_config(load_voice_config(voice_dir), voice_dir)
            from .models import generator_path
            model_path = generator_path(settings, download=settings.boolean("AUTO_DOWNLOAD_MODELS", True))
            manifest = generate_dataset(dataset_dir, voice_dir, root=settings.root,
                                        settings=settings, dataset_id=dataset_name, model_path=model_path)
    except PipelineError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(f"Датасет: {dataset_dir}")
    print(f"Статус: {manifest.get('status')}; файлов: {manifest.get('files')}")
    for item in manifest.get("errors") or []:
        message = item.get("error") if isinstance(item, dict) else str(item)
        ident = item.get("id", "?") if isinstance(item, dict) else "?"
        print(f"  ошибка [{ident}]: {message}", file=sys.stderr)
    if manifest.get("errors"):
        print("Не все задуманные файлы готовы; датасет не помечен как prepared.", file=sys.stderr)
        return 1
    if manifest.get("status") not in (STATUS_PREPARED, STATUS_READY):
        return 1
    return 0


@timed_cli("validate")
def main_validate(argv=None) -> int:
    """CLI валидации: --dataset (обязателен), --sample-rate, --seed, --val-ratio, --test-ratio."""
    parser = argparse.ArgumentParser(
        prog="04_validate_dataset", description="Валидация датасета и стабильное разбиение train/val/test")
    parser.add_argument("--dataset", required=True, help="имя или путь каталога датасета")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        dataset_dir = settings.dataset(args.dataset)
        report = validate_dataset(dataset_dir, sample_rate=args.sample_rate, seed=args.seed,
                                  val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    except PipelineError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(f"Датасет: {dataset_dir}")
    print(f"Валидность: {report['valid']}; fingerprint: {report['dataset_fingerprint'][:12]}…")
    for message in report["errors"][:10]:
        print(f"  ошибка: {message}", file=sys.stderr)
    if len(report["errors"]) > 10:
        print(f"  … всего ошибок: {len(report['errors'])}", file=sys.stderr)
    for message in report["warnings"][:10]:
        print(f"  предупреждение: {message}")
    report_path = dataset_dir / REPORTS_DIR / VALIDATION_REPORT
    print(f"Отчёт: {report_path}")
    if report["valid"]:
        print(f"Разбиения: {dataset_dir / SPLITS_DIR}")
        return 0
    print("Датасет невалиден; разбиения не записаны/не изменены, манифест не помечен ready.", file=sys.stderr)
    return 1
