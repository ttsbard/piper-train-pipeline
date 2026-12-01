"""Тесты этапов датасета: import/default, generate (fake-адаптер) и валидация.

Общие модули (piper_train_pipeline.common / .settings) создаёт родительский агент;
пока их нет, устанавливаются заглушки, точно следующие контракту. Когда реальные
модули появятся, тесты автоматически переключаются на них.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
REPO = SRC.parent


# ------------------------------------------------ заглушки общих модулей

def _real_module(name: str):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _install_stub_common() -> None:
    mod = types.ModuleType("piper_train_pipeline.common")

    class PipelineError(Exception):
        pass

    def read_json(path):
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def write_json(path, value) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp, path)

    def sha256(path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def utc_now() -> str:
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat()

    def safe_id(value) -> str:
        text = str(value)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}", text):
            raise PipelineError(f"Недопустимый идентификатор: {text!r}")
        return text

    def load_config(path):
        text = Path(path).read_text(encoding="utf-8-sig")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            import yaml

            return yaml.safe_load(text)

    mod.PipelineError = PipelineError
    mod.read_json = read_json
    mod.write_json = write_json
    mod.sha256 = sha256
    mod.utc_now = utc_now
    mod.safe_id = safe_id
    mod.load_config = load_config
    sys.modules["piper_train_pipeline.common"] = mod


def _install_stub_settings() -> None:
    mod = types.ModuleType("piper_train_pipeline.settings")

    class Settings:
        def __init__(self, root=None, env_file=None):
            self.root = Path(root).resolve() if root else REPO
            self.env_file = env_file

        def get(self, key, default=None):
            value = os.environ.get(key)
            return default if value in (None, "") else value

        def path(self, key, default=""):
            value = Path(str(self.get(key, default)))
            return value if value.is_absolute() else self.root / value

        def boolean(self, key, default=False):
            value = str(self.get(key, "")).strip().lower()
            if not value:
                return default
            return value in ("1", "true", "yes", "on")

        def python(self, generator=False):
            return Path(sys.executable)

        def dataset(self, value):
            path = Path(str(value))
            if path.is_absolute():
                return path
            if path.parent != Path("."):
                return self.root / path
            return self.path("DATASETS_DIR", "datasets") / path

    mod.Settings = Settings
    sys.modules["piper_train_pipeline.settings"] = mod


if _real_module("piper_train_pipeline.common") is None:
    _install_stub_common()
if _real_module("piper_train_pipeline.settings") is None:
    _install_stub_settings()

from piper_train_pipeline import datasets  # noqa: E402
from piper_train_pipeline.common import PipelineError  # noqa: E402
from piper_train_pipeline.generators.voxcpm import resolve_model_path, seed_for_id  # noqa: E402


# ---------------------------------------------------------------- helpers

def write_wav(path, *, rate=22050, seconds=0.05, amp=2000, channels=1, sampwidth=2,
              clip_fraction=0.0, silence=False, frames_count=None):
    """Валидный WAV средствами stdlib; параметры порчи — для негативных тестов."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = frames_count if frames_count is not None else max(1, int(rate * seconds))
    clip_count = int(count * clip_fraction)
    values = []
    for i in range(count):
        if silence:
            value = 0
        elif i < clip_count:
            value = 32767
        else:
            value = int(amp * math.sin(2.0 * math.pi * 440.0 * i / rate))
        values.append(max(-32768, min(32767, value)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(rate)
        if sampwidth == 2:
            handle.writeframes(struct.pack("<%dh" % (len(values) * channels),
                                           *[v for _ in range(channels) for v in values]))
        else:
            handle.writeframes(bytes((v + 128) & 0xFF for _ in range(channels) for v in values))


TEXTS = [
    "Первый образец текста для проверки.",
    "Второй образец текста для проверки.",
    "Третий образец текста для проверки.",
    "Четвёртый образец текста для проверки.",
    "Пятый образец текста для проверки.",
    "Шестой образец текста для проверки.",
]


def make_dataset(root: Path, items, *, lines=None, wav_common=None):
    """Канонический датасет <root>/ds; items: {id: (text, wav_kwargs|None)}."""
    ds = root / "ds"
    (ds / "wavs").mkdir(parents=True, exist_ok=True)
    for ident, (text, kwargs) in items.items():
        options = dict(wav_common or {})
        options.update(kwargs or {})
        write_wav(ds / "wavs" / f"{ident}.wav", **options)
    if lines is None:
        lines = [f"{ident}|{text}" for ident, (text, _) in items.items()]
    (ds / "metadata.csv").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return ds


def simple_items(count=6, texts=None):
    texts = texts or TEXTS[:count]
    return {f"a{i + 1}": (text, None) for i, text in enumerate(texts)}


def make_source(root: Path, items, *, lines=None, flat=False, wavs=True):
    """Источник для import; по умолчанию pipe-формат с .wav и третьим полем."""
    src = root / "source"
    (src / "wavs").mkdir(parents=True, exist_ok=True)
    wav_dir = src if flat else src / "wavs"
    for ident, (text, kwargs) in items.items():
        write_wav(wav_dir / f"{ident}.wav", **(kwargs or {}))
    if lines is None:
        lines = [f"{ident}.wav|{text}|норм {ident}" for ident, (text, _) in items.items()]
    (src / "metadata.csv").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return src


def make_voice(root: Path, *, refs=2, strategy="round_robin", with_files=True,
               phrases=None, corpus_name="corpus.txt"):
    voice_dir = root / "voices" / "v1"
    voice_dir.mkdir(parents=True, exist_ok=True)
    config_refs = []
    for i in range(1, refs + 1):
        audio = f"references/ref_{i:02d}.wav"
        text_file = f"references/ref_{i:02d}.txt"
        if with_files:
            write_wav(voice_dir / audio, seconds=0.03)
            (voice_dir / text_file).write_text(f"Референс номер {i}.", encoding="utf-8")
        config_refs.append({"audio": audio, "text_file": text_file})
    phrases = phrases if phrases is not None else [
        "Первая фраза корпуса для синтеза.",
        "Вторая фраза корпуса для синтеза.",
        "Третья фраза корпуса для синтеза.",
    ]
    (root / corpus_name).write_text("".join(p + "\n" for p in phrases), encoding="utf-8")
    cfg = {
        "voice_id": "v1",
        "language": "ru",
        "sample_rate": 22050,
        "seed": 42,
        "corpus": corpus_name,
        "reference_strategy": strategy,
        "references": config_refs,
        "generation": {"cfg_value": 2.0, "inference_timesteps": 10, "normalize": False},
    }
    (voice_dir / "voice.yaml").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return voice_dir, root / corpus_name


class FakeAdapter:
    """Подменный адаптер generate: пишет валидный WAV, протоколирует вызовы."""

    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = set(fail_on)

    def generate(self, *, text, prompt_wav_path, prompt_text, out_path,
                 sample_rate=22050, cfg_value=2.0, inference_timesteps=10,
                 normalize=False, seed=0):
        ident = Path(out_path).stem
        self.calls.append((ident, Path(prompt_wav_path).name, text, seed))
        if len(self.calls) in self.fail_on:
            raise RuntimeError("сбой синтеза")
        write_wav(out_path, amp=1200 + int(seed) % 400)


def corpus_id(phrase: str) -> str:
    return "t" + hashlib.sha256(phrase.encode("utf-8")).hexdigest()[:12]


def read_split(ds: Path, name: str) -> list[str]:
    text = (ds / "splits" / name).read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line]


# ----------------------------------------------------------------- import

class TestImport(unittest.TestCase):
    def test_canonicalizes_pipe_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(3))
            ds = root / "ds"
            manifest = datasets.import_dataset(src, ds, dataset_id="ds", voice_id="marina")
            self.assertEqual((ds / "metadata.csv").read_text(encoding="utf-8"),
                             "".join(f"{ident}|{text}\n" for ident, (text, _) in simple_items(3).items()))
            self.assertTrue((ds / "wavs" / "a1.wav").is_file())
            self.assertTrue((ds / "wavs" / "a3.wav").is_file())
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["status"], "prepared")
            self.assertEqual(manifest["files"], 3)
            self.assertEqual(manifest["voice_id"], "marina")
            self.assertEqual(manifest["sample_rate"], 22050)
            self.assertTrue(manifest["source_fingerprint"])
            self.assertEqual(manifest["dataset_id"], "ds")

    def test_imports_csv_and_flat_layout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            items = simple_items(2)
            src = root / "source"
            src.mkdir()
            for ident, (_, kwargs) in items.items():
                write_wav(src / f"{ident}.wav", **(kwargs or {}))
            (src / "metadata.csv").write_text("a1,Первый образец текста для проверки.\n"
                                              "a2,Второй образец текста для проверки.\n", encoding="utf-8")
            manifest = datasets.import_dataset(src, root / "ds", dataset_id="ds")
            self.assertEqual(manifest["files"], 2)
            self.assertEqual((root / "ds" / "metadata.csv").read_text(encoding="utf-8").splitlines(),
                             ["a1|Первый образец текста для проверки.",
                              "a2|Второй образец текста для проверки."])

    def test_missing_source_wav_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(2))
            (src / "wavs" / "a2.wav").unlink()
            with self.assertRaises(PipelineError) as ctx:
                datasets.import_dataset(src, root / "ds", dataset_id="ds")
            self.assertIn("a2", str(ctx.exception))

    def test_duplicate_ids_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(2),
                              lines=["a1.wav|Первый|норм", "a1.wav|Второй|норм2"])
            with self.assertRaises(PipelineError) as ctx:
                datasets.import_dataset(src, root / "ds", dataset_id="ds")
            self.assertIn("дубликат", str(ctx.exception))

    def test_unsafe_id_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(2),
                              lines=["../evil.wav|Опасный путь|норм", "a1.wav|Первый|норм"])
            with self.assertRaises(PipelineError) as ctx:
                datasets.import_dataset(src, root / "ds", dataset_id="ds")
            self.assertIn("недопустимый", str(ctx.exception).lower())

    def test_idempotent_restart_repairs_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(3))
            ds = root / "ds"
            datasets.import_dataset(src, ds, dataset_id="ds")
            self.assertEqual(datasets.import_dataset(src, ds, dataset_id="ds")["status"], "prepared")
            (ds / "wavs" / "a2.wav").unlink()
            manifest = datasets.import_dataset(src, ds, dataset_id="ds")
            self.assertEqual(manifest["status"], "prepared")
            self.assertTrue((ds / "wavs" / "a2.wav").is_file())

    def test_collision_on_changed_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(2))
            ds = root / "ds"
            datasets.import_dataset(src, ds, dataset_id="ds")
            with open(src / "wavs" / "a1.wav", "ab") as handle:
                handle.write(b"x")
            with self.assertRaises(PipelineError) as ctx:
                datasets.import_dataset(src, ds, dataset_id="ds")
            self.assertIn("fingerprint", str(ctx.exception))

    def test_collision_on_other_voice_and_foreign_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(2))
            ds = root / "ds"
            datasets.import_dataset(src, ds, dataset_id="ds", voice_id="marina")
            with self.assertRaises(PipelineError):
                datasets.import_dataset(src, ds, dataset_id="ds", voice_id="irina")
            other = root / "other"
            other.mkdir()
            (other / "stray.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(PipelineError):
                datasets.import_dataset(src, other, dataset_id="ds")

    def test_source_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(2))
            before = datasets.dir_fingerprint(src)
            datasets.import_dataset(src, root / "ds", dataset_id="ds")
            self.assertEqual(datasets.dir_fingerprint(src), before)
            self.assertFalse((src / "manifest.json").exists())


# ------------------------------------------------------------- валидация

class TestValidation(unittest.TestCase):
    def test_valid_dataset_marks_ready_and_writes_splits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            manifest = datasets.import_dataset(
                make_source(root, simple_items(6)), ds, dataset_id="ds")
            self.assertEqual(manifest["status"], "prepared")
            report = datasets.validate_dataset(ds)
            self.assertTrue(report["valid"])
            self.assertEqual(report["errors"], [])
            self.assertEqual(report["statistics"]["files"], 6)
            self.assertEqual(report["statistics"]["splits"]["val"], 1)
            ids = [ident for ident, _ in datasets.read_metadata(ds)]
            merged = read_split(ds, "train.txt") + read_split(ds, "val.txt") + read_split(ds, "test.txt")
            self.assertEqual(sorted(merged), sorted(ids))
            self.assertEqual(len(set(merged)), len(merged))
            written = json.loads((ds / "reports" / "validation.json").read_text(encoding="utf-8"))
            self.assertEqual(written["dataset_fingerprint"], report["dataset_fingerprint"])
            with open(ds / "manifest.json", encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["status"], "ready")

    def test_fingerprint_stable_and_tamper_sensitive(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3))
            first = datasets.dataset_fingerprint(ds)
            self.assertEqual(first, datasets.dataset_fingerprint(ds))
            write_wav(ds / "wavs" / "a2.wav", amp=1111)
            self.assertNotEqual(first, datasets.dataset_fingerprint(ds))

    def test_missing_wav_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3))
            (ds / "wavs" / "a2.wav").unlink()
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])
            self.assertTrue(any("a2" in message for message in report["errors"]))
            self.assertFalse((ds / "splits" / "train.txt").exists())

    def test_bad_wavs_invalid(self):
        variants = {
            "rate": {"rate": 16000},
            "stereo": {"channels": 2},
            "8bit": {"sampwidth": 1},
            "zero_frames": {"frames_count": 0},
            "corrupt": None,
        }
        for name, kwargs in variants.items():
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    ds = make_dataset(root, simple_items(3))
                    target = ds / "wavs" / "a2.wav"
                    if kwargs is None:
                        target.write_bytes(b"RIFFgarbage")
                    else:
                        write_wav(target, **kwargs)
                    report = datasets.validate_dataset(ds)
                    self.assertFalse(report["valid"])
                    self.assertTrue(report["errors"], f"нет ошибок для {name}")

    def test_silent_wav_is_warning_not_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3), wav_common={"silence": True})
            report = datasets.validate_dataset(ds)
            self.assertTrue(report["valid"])
            self.assertEqual(len([m for m in report["warnings"] if "тишина" in m]), 3)

    def test_extra_wav_without_entry_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3))
            write_wav(ds / "wavs" / "zzz.wav")
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])
            self.assertTrue(any("zzz" in message for message in report["errors"]))

    def test_duplicate_ids_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3),
                              lines=["a1|Первый образец текста для проверки.",
                                     "a1|Второй образец текста для проверки.",
                                     "a3|Третий образец текста для проверки."])
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])
            self.assertTrue(any("дубликат" in message for message in report["errors"]))

    def test_empty_text_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3),
                              lines=["a1|", "a2|Второй образец текста для проверки.",
                                     "a3|Третий образец текста для проверки."])
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])

    def test_unsafe_name_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3),
                              lines=["a1|Первый образец текста для проверки.",
                                     "../evil|Опасный|норм",
                                     "a3|Третий образец текста для проверки."])
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])
            self.assertTrue(any("недопустим" in message.lower() for message in report["errors"]))

    def test_clipping_severe_error_mild_warning(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3),
                              wav_common={"clip_fraction": 1.0})
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])
            self.assertTrue(any("клиппинг" in message for message in report["errors"]))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(3),
                              wav_common={"clip_fraction": 0.01})
            report = datasets.validate_dataset(ds)
            self.assertTrue(report["valid"])
            self.assertTrue(any("клиппинг" in message for message in report["warnings"]))
            self.assertEqual(report["statistics"]["clipped_severe_files"], 0)

    def test_few_unique_texts_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(4, texts=TEXTS[:2] + TEXTS[:2]))
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])
            self.assertTrue(any("уникальн" in message for message in report["errors"]))

    def test_read_metadata_strict(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(2))
            self.assertEqual(datasets.read_metadata(ds),
                             [(ident, text) for ident, (text, _) in simple_items(2).items()])
            (ds / "metadata.csv").write_text("a1|Первый\na1|Второй\n", encoding="utf-8")
            with self.assertRaises(PipelineError):
                datasets.read_metadata(ds)


# --------------------------------------------------------------- разбиение

class TestSplits(unittest.TestCase):
    def test_stable_across_runs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(6))
            datasets.validate_dataset(ds)
            first = {name: (ds / "splits" / name).read_bytes() for name in datasets.SPLIT_FILES}
            datasets.validate_dataset(ds)
            for name, blob in first.items():
                self.assertEqual((ds / "splits" / name).read_bytes(), blob)

    def test_conflict_not_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = make_dataset(root, simple_items(6))
            self.assertTrue(datasets.validate_dataset(ds)["valid"])
            train = ds / "splits" / "train.txt"
            train.write_text(train.read_text(encoding="utf-8") + "bogus99\n", encoding="utf-8")
            report = datasets.validate_dataset(ds)
            self.assertFalse(report["valid"])
            self.assertTrue(any("отличаются" in message for message in report["errors"]))
            self.assertIn("bogus99", train.read_text(encoding="utf-8"))
            import shutil

            shutil.rmtree(ds / "splits")
            self.assertTrue(datasets.validate_dataset(ds)["valid"])

    def test_duplicate_texts_stay_grouped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            items = simple_items(6, texts=[TEXTS[0], TEXTS[0], TEXTS[1], TEXTS[2], TEXTS[3], TEXTS[4]])
            ds = make_dataset(root, items)
            report = datasets.validate_dataset(ds)
            self.assertTrue(report["valid"])
            self.assertEqual(report["statistics"]["text_groups"], 5)
            places = {}
            for name in ("train.txt", "val.txt", "test.txt"):
                for ident in read_split(ds, name):
                    places[ident] = name
            self.assertEqual(places["a1"], places["a2"])

    def test_ratios_and_disjointness(self):
        entries = [(f"n{i:02d}", f"Фраза номер {i} для разбиения.") for i in range(20)]
        planned = datasets.compute_split(entries, seed=42, val_ratio=0.1, test_ratio=0.1)
        merged = planned["train"] + planned["val"] + planned["test"]
        self.assertEqual(sorted(merged), sorted(ident for ident, _ in entries))
        self.assertEqual(len(set(merged)), len(merged))
        self.assertGreaterEqual(len(planned["val"]), 1)
        self.assertGreaterEqual(len(planned["test"]), 1)
        other = datasets.compute_split(entries, seed=7, val_ratio=0.1, test_ratio=0.1)
        self.assertNotEqual(planned, other)


# --------------------------------------------------------------- generate

class TestGeneration(unittest.TestCase):
    def test_generate_creates_prepared_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, corpus = make_voice(root)
            fake = FakeAdapter()
            ds = root / "gen1"
            manifest = datasets.generate_dataset(ds, voice_dir, root=root, adapter=fake, dataset_id="gen1")
            phrases = [line for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
            ids = [corpus_id(phrase) for phrase in phrases]
            self.assertEqual(manifest["status"], "prepared")
            self.assertEqual(manifest["files"], 3)
            self.assertEqual(manifest["expected_files"], 3)
            self.assertEqual(sorted(Path(p).stem for p in (ds / "wavs").glob("*.wav")), sorted(ids))
            self.assertEqual((ds / "metadata.csv").read_text(encoding="utf-8"),
                             "".join(f"{ident}|{phrase}\n" for ident, phrase in zip(ids, phrases)))
            self.assertTrue(manifest["generation_fingerprint"])
            self.assertEqual(fake.calls[0][1], "ref_01.wav")
            self.assertEqual(fake.calls[1][1], "ref_02.wav")
            self.assertEqual(fake.calls[2][1], "ref_01.wav")
            seeds = {call[0]: call[3] for call in fake.calls}
            self.assertEqual(seeds[ids[0]], seed_for_id(ids[0], 42))
            from piper_train_pipeline.common import sha256

            self.assertEqual(manifest["samples"][ids[0]]["sha256"],
                             sha256(ds / "wavs" / f"{ids[0]}.wav"))

    def test_resume_skips_verified_done(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, _ = make_voice(root)
            ds = root / "gen1"
            datasets.generate_dataset(ds, voice_dir, root=root, adapter=FakeAdapter(), dataset_id="gen1")
            fake = FakeAdapter()
            manifest = datasets.generate_dataset(ds, voice_dir, root=root, adapter=fake, dataset_id="gen1")
            self.assertEqual(fake.calls, [])
            self.assertEqual(manifest["status"], "prepared")

    def test_resume_regenerates_only_tampered(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, corpus = make_voice(root)
            ds = root / "gen1"
            datasets.generate_dataset(ds, voice_dir, root=root, adapter=FakeAdapter(), dataset_id="gen1")
            phrase = "Первая фраза корпуса для синтеза."
            ident = corpus_id(phrase)
            write_wav(ds / "wavs" / f"{ident}.wav", amp=999)
            fake = FakeAdapter()
            manifest = datasets.generate_dataset(ds, voice_dir, root=root, adapter=fake, dataset_id="gen1")
            self.assertEqual([call[0] for call in fake.calls], [ident])
            self.assertEqual(manifest["status"], "prepared")
            self.assertEqual(manifest["files"], 3)

    def test_failure_keeps_partial_then_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, corpus = make_voice(root)
            ds = root / "gen1"
            manifest = datasets.generate_dataset(ds, voice_dir, root=root,
                                                 adapter=FakeAdapter(fail_on={2}), dataset_id="gen1")
            self.assertEqual(manifest["status"], "partial")
            self.assertEqual(manifest["files"], 2)
            self.assertEqual(len(manifest["errors"]), 1)
            self.assertEqual(len((ds / "metadata.csv").read_text(encoding="utf-8").splitlines()), 2)
            fake = FakeAdapter()
            manifest = datasets.generate_dataset(ds, voice_dir, root=root, adapter=fake, dataset_id="gen1")
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(manifest["status"], "prepared")
            self.assertEqual(manifest["files"], 3)
            self.assertEqual(manifest["errors"], [])

    def test_changed_input_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, corpus = make_voice(root)
            ds = root / "gen1"
            datasets.generate_dataset(ds, voice_dir, root=root, adapter=FakeAdapter(), dataset_id="gen1")
            corpus.write_text("Изменённая первая фраза корпуса.\n"
                              "Вторая фраза корпуса для синтеза.\n"
                              "Третья фраза корпуса для синтеза.\n", encoding="utf-8")
            with self.assertRaises(PipelineError) as ctx:
                datasets.generate_dataset(ds, voice_dir, root=root, adapter=FakeAdapter(), dataset_id="gen1")
            self.assertIn("generation_fingerprint", str(ctx.exception))
            (voice_dir / "references" / "ref_01.txt").write_text("Другой референс.", encoding="utf-8")
            with self.assertRaises(PipelineError):
                datasets.generate_dataset(ds, voice_dir, root=root, adapter=FakeAdapter(), dataset_id="gen1")

    def test_missing_reference_files_friendly_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, _ = make_voice(root, with_files=False)
            with self.assertRaises(PipelineError) as ctx:
                datasets.generate_dataset(root / "gen1", voice_dir, root=root,
                                          adapter=FakeAdapter(), dataset_id="gen1")
            message = str(ctx.exception)
            self.assertIn("ref_01.wav", message)
            self.assertIn("v1", message)

    def test_bad_strategy_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, _ = make_voice(root, strategy="random")
            with self.assertRaises(PipelineError) as ctx:
                datasets.generate_dataset(root / "gen1", voice_dir, root=root,
                                          adapter=FakeAdapter(), dataset_id="gen1")
            self.assertIn("reference_strategy", str(ctx.exception))

    def test_first_strategy_uses_first_reference(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, _ = make_voice(root, strategy="first")
            fake = FakeAdapter()
            datasets.generate_dataset(root / "gen1", voice_dir, root=root, adapter=fake, dataset_id="gen1")
            self.assertTrue(all(call[1] == "ref_01.wav" for call in fake.calls))

    def test_then_validates_to_ready(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir, _ = make_voice(root)
            ds = root / "gen1"
            datasets.generate_dataset(ds, voice_dir, root=root, adapter=FakeAdapter(), dataset_id="gen1")
            report = datasets.validate_dataset(ds)
            self.assertTrue(report["valid"])
            with open(ds / "manifest.json", encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["status"], "ready")


# ------------------------------------------------------------- helpers CLI

class TestHelpersAndCLI(unittest.TestCase):
    def test_seed_for_id_deterministic(self):
        self.assertEqual(seed_for_id("x", 42), seed_for_id("x", 42))
        self.assertNotEqual(seed_for_id("x", 42), seed_for_id("y", 42))
        self.assertNotEqual(seed_for_id("x", 42), seed_for_id("x", 43))
        self.assertTrue(0 <= seed_for_id("x", 42) < 2 ** 31 - 1)

    def test_resolve_model_path(self):
        with mock.patch.dict(os.environ, {"GENERATOR_MODEL_PATH": "X:/models/m"}):
            self.assertEqual(resolve_model_path(), Path("X:/models/m"))
        env = {k: v for k, v in os.environ.items() if k != "GENERATOR_MODEL_PATH"}
        with mock.patch.dict(os.environ, env, clear=True):
            path = resolve_model_path()
        self.assertEqual(path.parts[-2:], ("generator", "voxcpm2"))

    def test_cli_import_and_validate_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_source(root, simple_items(6))
            ds = root / "ds"
            self.assertEqual(datasets.main_prepare(
                ["--source", "import", "--input", str(src), "--dataset", str(ds)]), 0)
            self.assertEqual(datasets.main_validate(["--dataset", str(ds)]), 0)
            self.assertTrue((ds / "reports" / "validation.json").is_file())
            self.assertTrue((ds / "splits" / "test.txt").is_file())
            (ds / "wavs" / "a1.wav").unlink()
            self.assertEqual(datasets.main_validate(["--dataset", str(ds)]), 1)

    def test_cli_import_requires_input(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(datasets.main_prepare(
                ["--source", "import", "--dataset", str(Path(td) / "ds")]), 1)

    def test_cli_generate_requires_voice(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(datasets.main_prepare(
                ["--source", "generate", "--dataset", str(Path(td) / "ds")]), 1)

    def test_cli_default_mode_with_parent_resource(self):
        # Родительский готовый датасет resources/default-ru-v1 (351 WAV) целиком.
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "ds"
            code = datasets.main_prepare(["--source", "default", "--dataset", str(ds)])
            self.assertEqual(code, 0)
            with open(ds / "manifest.json", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual(manifest["files"], 351)
            self.assertEqual(manifest["voice_id"], "marina")
            self.assertEqual(manifest["status"], "prepared")
            self.assertEqual(datasets.main_validate(["--dataset", str(ds)]), 0)
            self.assertEqual(sum(len(read_split(ds, name)) for name in datasets.SPLIT_FILES), 351)

    def test_scripts_reference_entry(self):
        prepare = (REPO / "scripts" / "03_prepare_dataset.py").read_text(encoding="utf-8")
        validate = (REPO / "scripts" / "04_validate_dataset.py").read_text(encoding="utf-8")
        self.assertIn('main("prepare")', prepare)
        self.assertIn('main("validate")', validate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
