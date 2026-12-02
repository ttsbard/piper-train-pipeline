"""Тесты фундамента окружения (этапы F1/F1a): настройки/.env, common, bootstrap, doctor, _entry.

Все проверки выполняются на временных корнях репозитория; реальные venv не
создаются и пакеты не устанавливаются (subprocess подменяется заглушками).

Запуск из корня репозитория:
    python -m unittest tests.test_environment -v
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _extra not in sys.path:
        sys.path.insert(0, _extra)

from piper_train_pipeline import bootstrap, common, doctor  # noqa: E402
from piper_train_pipeline import settings as settings_mod  # noqa: E402
from piper_train_pipeline.settings import Settings  # noqa: E402

import _entry  # noqa: E402

IS_NT = os.name == "nt"
VENV_PYTHON_REL = Path("Scripts") / "python.exe" if IS_NT else Path("bin") / "python"


def venv_python_of(venv_dir: Path) -> Path:
    return venv_dir / VENV_PYTHON_REL


def make_fake_venv(root: Path, name: str = ".venv", with_python: bool = True):
    """Макет venv: pyvenv.cfg + (опционально) пустой файл интерпретатора."""
    venv_dir = root / name
    python = venv_python_of(venv_dir)
    python.parent.mkdir(parents=True, exist_ok=True)
    (venv_dir / "pyvenv.cfg").write_text("home = somewhere\n", encoding="utf-8")
    if with_python:
        python.write_text("", encoding="utf-8")
    return venv_dir, python


def write_requirements(root: Path, profile: str = "core") -> Path:
    reqs_dir = root / "requirements"
    reqs_dir.mkdir(parents=True, exist_ok=True)
    reqs = reqs_dir / f"{profile}.txt"
    reqs.write_text("# тестовый файл зависимостей\n", encoding="utf-8")
    return reqs


def completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return mock.Mock(returncode=returncode, stdout=stdout, stderr=stderr)


def yaml_available() -> bool:
    try:
        import yaml  # noqa: F401
    except ImportError:
        return False
    return True


class TempRootTestCase(unittest.TestCase):
    """Базовый класс: временный корень «репозитория» на каждый тест."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()


class SettingsTest(TempRootTestCase):
    def write_env(self, text: str) -> Path:
        env_file = self.root / ".env"
        env_file.write_text(text, encoding="utf-8")
        return env_file

    def test_dotenv_parsing_quotes_comments(self) -> None:
        self.write_env(
            "# комментарий целиком\n"
            "\n"
            'VENV_PATH="outer venv"          # встроенный комментарий\n'
            "DATASETS_DIR='data sets'\n"
            "GENERATOR_VENV_PATH=\n"
            "AUTO_DOWNLOAD_MODELS=true\n"
            "OFFLINE=false\n"
            "NOTE=\"решётка # внутри кавычек\"\n"
        )
        s = Settings(root=self.root)
        self.assertEqual(s.get("VENV_PATH"), "outer venv")
        self.assertEqual(s.get("DATASETS_DIR"), "data sets")
        self.assertEqual(s.get("NOTE"), "решётка # внутри кавычек")
        self.assertIsNone(s.get("GENERATOR_VENV_PATH"))  # пусто = не задано
        self.assertIsNone(s.get("NO_SUCH_KEY"))
        self.assertEqual(s.get("NO_SUCH_KEY", "x"), "x")
        self.assertTrue(s.boolean("AUTO_DOWNLOAD_MODELS"))
        self.assertFalse(s.boolean("OFFLINE"))
        self.assertEqual(s.venv_dir(), self.root / "outer venv")
        self.assertEqual(s.python(), venv_python_of(self.root / "outer venv"))

    def test_generator_venv_defaults_to_main(self) -> None:
        self.write_env('VENV_PATH="main venv"\nGENERATOR_VENV_PATH=\n')
        s = Settings(root=self.root)
        self.assertEqual(s.venv_dir(generator=True), s.venv_dir())
        self.assertEqual(s.python(generator=True), s.python())
        self.write_env('VENV_PATH="main venv"\nGENERATOR_VENV_PATH="gen venv"\n')
        s = Settings(root=self.root)
        self.assertEqual(s.venv_dir(generator=True), self.root / "gen venv")
        self.assertNotEqual(s.python(generator=True), s.python())

    def test_process_env_overrides_dotenv(self) -> None:
        self.write_env("VENV_PATH=dotenv-venv\nGENERATOR_VENV_PATH=gen-venv\n")
        s = Settings(root=self.root)
        self.assertEqual(s.get("VENV_PATH"), "dotenv-venv")
        with mock.patch.dict(os.environ, {"VENV_PATH": "env-venv"}):
            s2 = Settings(root=self.root)
            self.assertEqual(s2.get("VENV_PATH"), "env-venv")
            self.assertEqual(s2.venv_dir(), self.root / "env-venv")
        with mock.patch.dict(os.environ, {"GENERATOR_VENV_PATH": ""}):
            # пустая переменная процесса не перекрывает непустое значение .env
            s3 = Settings(root=self.root)
            self.assertEqual(s3.venv_dir(generator=True), self.root / "dotenv-venv")

    def test_path_resolution_relative_absolute_default(self) -> None:
        absolute = self.root / "abs data"
        absolute.mkdir()
        self.write_env("DATASETS_DIR=./data sets\n" f"MODELS_DIR={absolute}\n" "EXPORTS_DIR=\n")
        s = Settings(root=self.root)
        self.assertEqual(s.path("DATASETS_DIR"), self.root / "data sets")
        self.assertEqual(s.path("MODELS_DIR"), absolute)
        self.assertEqual(s.path("EXPORTS_DIR", "exports"), self.root / "exports")  # пусто → default
        self.assertEqual(s.path("RUNS_DIR", "runs"), self.root / "runs")  # нет ключа → default
        self.assertIsNone(s.path("RUNS_DIR"))
        self.assertEqual(s.path("NO_KEY", absolute), absolute)
        self.assertEqual(s.path("NO_KEY", Path("rel")), self.root / "rel")

    def test_boolean_values(self) -> None:
        self.write_env("A=1\nB=true\nC=YES\nD=on\nE=0\nF=false\nG=no\nH=off\nI=maybe\n")
        s = Settings(root=self.root)
        for key in ("A", "B", "C", "D"):
            self.assertTrue(s.boolean(key), key)
        for key in ("E", "F", "G", "H", "I"):
            self.assertFalse(s.boolean(key), key)
        self.assertTrue(s.boolean("MISSING", True))
        self.assertFalse(s.boolean("MISSING"))

    def test_dataset_id_and_explicit_path(self) -> None:
        s = Settings(root=self.root)
        self.assertEqual(s.dataset("default-ru-v1"), self.root / "datasets" / "default-ru-v1")
        self.write_env("DATASETS_DIR=corpus\n")
        s = Settings(root=self.root)
        self.assertEqual(s.dataset("alice"), self.root / "corpus" / "alice")
        self.assertEqual(s.dataset("sub/dir"), self.root / "sub" / "dir")  # явный путь от корня
        absolute = self.root / "elsewhere"
        self.assertEqual(s.dataset(str(absolute)), absolute)  # абсолютный путь — как есть
        with self.assertRaises(common.PipelineError):
            s.dataset("")
        with self.assertRaises(common.PipelineError):
            s.dataset("..")

    def test_bad_env_line_raises(self) -> None:
        self.write_env("строка без знака равенства\n")
        with self.assertRaises(common.PipelineError):
            Settings(root=self.root)


class CommonTest(TempRootTestCase):
    def test_safe_id(self) -> None:
        for good in ("a", "A9", "default-ru-v1", "v_1.2", "x.-_9", "123"):
            self.assertEqual(common.safe_id(good), good)
        for bad in ("", ".", "..", "-x", ".x", "a b", "a/b", "данные"):
            with self.assertRaises(common.PipelineError, msg=bad):
                common.safe_id(bad)

    def test_json_roundtrip_atomic(self) -> None:
        target = self.root / "nested" / "data.json"
        payload = {"имя": "привет", "n": [1, 2, 3], "ok": True}
        common.write_json(target, payload)
        self.assertEqual(common.read_json(target), payload)
        self.assertIn("привет", target.read_text(encoding="utf-8"))  # ensure_ascii=False
        self.assertEqual([p.name for p in target.parent.iterdir()], ["data.json"])  # без .tmp
        common.write_json(target, {"v": 2})  # перезапись существующего файла
        self.assertEqual(common.read_json(target), {"v": 2})

    def test_read_json_errors(self) -> None:
        bad = self.root / "bad.json"
        bad.write_text("{нет", encoding="utf-8")
        with self.assertRaises(common.PipelineError):
            common.read_json(bad)
        with self.assertRaises(FileNotFoundError):
            common.read_json(self.root / "missing.json")

    def test_sha256(self) -> None:
        small = self.root / "small.bin"
        small.write_bytes(b"hello world")
        self.assertEqual(common.sha256(small), hashlib.sha256(b"hello world").hexdigest())
        big_data = b"x" * (2 * 1024 * 1024 + 7)  # больше одной порции чтения
        big = self.root / "big.bin"
        big.write_bytes(big_data)
        self.assertEqual(common.sha256(big), hashlib.sha256(big_data).hexdigest())

    def test_utc_now_iso_utc(self) -> None:
        parsed = datetime.fromisoformat(common.utc_now())
        self.assertIsNotNone(parsed.tzinfo)
        self.assertEqual(parsed.utcoffset(), timedelta(0))

    def test_load_config_json_and_yaml(self) -> None:
        json_conf = self.root / "conf.json"
        json_conf.write_text('{"a": 1, "b": "текст"}', encoding="utf-8")
        self.assertEqual(common.load_config(json_conf), {"a": 1, "b": "текст"})
        json_in_yaml = self.root / "conf.yaml"  # JSON — валидный YAML
        json_in_yaml.write_text('{"a": 1}', encoding="utf-8")
        self.assertEqual(common.load_config(json_in_yaml), {"a": 1})
        empty = self.root / "empty.yaml"
        empty.write_text("", encoding="utf-8")
        self.assertEqual(common.load_config(empty), {})
        broken = self.root / "broken.yaml"
        broken.write_text("a: [1, 2\n", encoding="utf-8")
        with self.assertRaises(common.PipelineError):
            common.load_config(broken)

    @unittest.skipUnless(yaml_available(), "PyYAML не установлен")
    def test_load_config_yaml(self) -> None:
        conf = self.root / "voice.yaml"
        conf.write_text("language: ru\nrefs:\n  - ref_01.wav\n", encoding="utf-8")
        self.assertEqual(common.load_config(conf), {"language": "ru", "refs": ["ref_01.wav"]})


class RunCliTest(unittest.TestCase):
    def test_success_passthrough(self) -> None:
        self.assertEqual(common.run_cli(lambda: 42), 42)

    def _expect_exit(self, func, code: int) -> str:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            common.run_cli(func)
        self.assertEqual(ctx.exception.code, code)
        return stderr.getvalue()

    def test_pipeline_error_exit_1(self) -> None:
        def boom() -> None:
            raise common.PipelineError("что-то не так")

        err = self._expect_exit(boom, 1)
        self.assertIn("Ошибка", err)
        self.assertIn("что-то не так", err)

    def test_value_error_exit_1(self) -> None:
        def boom() -> None:
            raise ValueError("плохое значение")

        self._expect_exit(boom, 1)

    def test_file_not_found_exit_1(self) -> None:
        def boom() -> None:
            raise FileNotFoundError("нет файла")

        self._expect_exit(boom, 1)

    def test_keyboard_interrupt_exit_130(self) -> None:
        def stop() -> None:
            raise KeyboardInterrupt

        err = self._expect_exit(stop, 130)
        self.assertIn("Прервано", err)


class BootstrapTest(TempRootTestCase):
    """Поведение setup: dry-run, отказы, переиспользование; установка — только заглушкой."""

    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.object(bootstrap, "Settings", lambda: Settings(root=self.root))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_main(self, argv, patch_run: bool = False):
        stdout = io.StringIO()
        if patch_run:
            with mock.patch.object(bootstrap.subprocess, "run") as fake_run:
                with contextlib.redirect_stdout(stdout):
                    code = bootstrap.main(argv)
            return code, stdout.getvalue(), fake_run
        with contextlib.redirect_stdout(stdout):
            code = bootstrap.main(argv)
        return code, stdout.getvalue(), None

    def test_dry_run_plans_and_creates_nothing(self) -> None:
        write_requirements(self.root, "core")
        venv_dir = self.root / "план venv"  # пробелы в пути
        code, out, fake = self.run_main(["--dry-run", "--venv", str(venv_dir)], patch_run=True)
        self.assertEqual(code, 0)
        self.assertFalse(venv_dir.exists())  # ничего не создано
        fake.assert_not_called()  # и ничего не запущено
        self.assertIn("-m venv", out)
        self.assertIn("-m pip install", out)
        self.assertIn(str(venv_dir), out)
        self.assertIn(str(self.root / "requirements" / "core.txt"), out)

    def test_dry_run_requires_requirements_file(self) -> None:
        venv_dir = self.root / "some-venv"
        with self.assertRaises(common.PipelineError) as ctx:
            self.run_main(["--dry-run", "--venv", str(venv_dir)])
        self.assertIn("requirements", str(ctx.exception))
        self.assertFalse(venv_dir.exists())

    def test_rejects_foreign_directory(self) -> None:
        foreign = self.root / "не venv"
        foreign.mkdir()
        (foreign / "important.txt").write_text("не трогать", encoding="utf-8")
        write_requirements(self.root)
        with self.assertRaises(common.PipelineError) as ctx:
            self.run_main(["--venv", str(foreign)], patch_run=True)
        self.assertIn("не является venv", str(ctx.exception))
        self.assertEqual((foreign / "important.txt").read_text(encoding="utf-8"), "не трогать")
        self.assertFalse((foreign / "pyvenv.cfg").exists())

    def test_rejects_broken_venv(self) -> None:
        venv_dir, python = make_fake_venv(self.root)
        python.unlink()  # pyvenv.cfg есть, интерпретатора нет
        with self.assertRaises(common.PipelineError) as ctx:
            self.run_main(["--venv", str(venv_dir)], patch_run=True)
        self.assertIn("интерпретатора нет", str(ctx.exception))
        self.assertTrue((venv_dir / "pyvenv.cfg").exists())  # каталог не тронут

    def test_reuses_existing_venv_without_install(self) -> None:
        venv_dir, _ = make_fake_venv(self.root)
        write_requirements(self.root)
        with mock.patch.object(bootstrap, "_compatibility", return_value=[]):
            code, out, fake = self.run_main(["--venv", str(venv_dir)], patch_run=True)
        self.assertEqual(code, 0)
        fake.assert_not_called()  # существующее окружение не трогаем
        self.assertIn("переиспользуем", out)
        self.assertIn("--install", out)  # подсказка про обновление

    def test_reuse_requires_compatibility_manifest(self) -> None:
        venv_dir, _ = make_fake_venv(self.root)
        with self.assertRaises(common.PipelineError):
            self.run_main(["--venv", str(venv_dir)], patch_run=True)

    def test_incompatible_existing_venv_is_not_modified(self) -> None:
        venv_dir, _ = make_fake_venv(self.root)
        write_requirements(self.root)
        with mock.patch.object(bootstrap, "_compatibility", return_value=["missing torch"]), mock.patch.object(bootstrap.subprocess, "run") as runner:
            with self.assertRaises(common.PipelineError):
                self.run_main(["--venv", str(venv_dir)])
            runner.assert_not_called()

    def test_install_flag_updates_existing(self) -> None:
        venv_dir, python = make_fake_venv(self.root)
        reqs = write_requirements(self.root)
        patcher = mock.patch.object(bootstrap.subprocess, "run", return_value=completed(0))
        with patcher as fake_run, contextlib.redirect_stdout(io.StringIO()):
            code = bootstrap.main(["--venv", str(venv_dir), "--install"])
        self.assertEqual(code, 0)
        self.assertEqual(fake_run.call_count, 1)
        cmd = fake_run.call_args[0][0]
        self.assertEqual(cmd, [str(python), "-m", "pip", "install", "-r", str(reqs), "--upgrade"])

    @staticmethod
    def _fake_create_then_pip():
        """Заглушка subprocess: команда -m venv «создаёт» файл интерпретатора."""

        def fake_run(cmd, **kwargs):
            if cmd[1:3] == ["-m", "venv"]:
                python = venv_python_of(Path(cmd[3]))
                python.parent.mkdir(parents=True, exist_ok=True)
                python.write_text("", encoding="utf-8")
            return completed(0)

        return fake_run

    def test_creates_missing_venv_then_installs(self) -> None:
        venv_dir = self.root / "fresh venv"
        reqs = write_requirements(self.root)
        expected_python = venv_python_of(venv_dir)
        patcher = mock.patch.object(
            bootstrap.subprocess, "run", side_effect=self._fake_create_then_pip()
        )
        with patcher as fake_run, contextlib.redirect_stdout(io.StringIO()):
            code = bootstrap.main(["--venv", str(venv_dir)])
        self.assertEqual(code, 0)
        self.assertEqual(fake_run.call_count, 2)
        create_cmd = fake_run.call_args_list[0][0][0]
        self.assertEqual(create_cmd, [sys.executable, "-m", "venv", str(venv_dir)])
        pip_cmd = fake_run.call_args_list[1][0][0]
        self.assertEqual(pip_cmd, [str(expected_python), "-m", "pip", "install", "-r", str(reqs)])

    def test_python_flag_selects_base_interpreter(self) -> None:
        venv_dir = self.root / "another venv"
        write_requirements(self.root)
        custom = self.root / "custom python" / ("python.exe" if IS_NT else "python")
        custom.parent.mkdir(parents=True)
        custom.write_text("", encoding="utf-8")
        patcher = mock.patch.object(
            bootstrap.subprocess, "run", side_effect=self._fake_create_then_pip()
        )
        with patcher as fake_run, contextlib.redirect_stdout(io.StringIO()):
            code = bootstrap.main(["--venv", str(venv_dir), "--python", str(custom)])
        self.assertEqual(code, 0)
        create_cmd = fake_run.call_args_list[0][0][0]
        self.assertEqual(create_cmd[0], str(custom))
        self.assertEqual(create_cmd[1:3], ["-m", "venv"])

    def test_missing_python_flag_is_error(self) -> None:
        venv_dir = self.root / "v"
        write_requirements(self.root)
        with self.assertRaises(common.PipelineError) as ctx:
            self.run_main(
                ["--venv", str(venv_dir), "--python", str(self.root / "нет такого")],
                patch_run=True,
            )
        self.assertIn("не найден", str(ctx.exception))

    def test_profile_uses_matching_requirements(self) -> None:
        write_requirements(self.root, "train")
        venv_dir = self.root / "venv-t"
        with self.assertRaises(common.PipelineError) as ctx:
            self.run_main(["--profile", "generator", "--venv", str(venv_dir), "--dry-run"])
        self.assertIn("generator.txt", str(ctx.exception))
        code, out, _ = self.run_main(
            ["--profile", "train", "--venv", str(venv_dir), "--dry-run"], patch_run=True
        )
        self.assertEqual(code, 0)
        self.assertIn("train.txt", out)

    def test_generator_profile_venv_choice(self) -> None:
        write_requirements(self.root, "generator")
        # по умолчанию генератор ставится в основное окружение
        code, out, _ = self.run_main(["--profile", "generator", "--dry-run"], patch_run=True)
        self.assertEqual(code, 0)
        self.assertIn(str(self.root / ".venv"), out)
        # явный GENERATOR_VENV_PATH переключает каталог
        (self.root / ".env").write_text('GENERATOR_VENV_PATH="gen venv"\n', encoding="utf-8")
        code, out, _ = self.run_main(["--profile", "generator", "--dry-run"], patch_run=True)
        self.assertEqual(code, 0)
        self.assertIn(str(self.root / "gen venv"), out)

    def test_install_failure_raises_friendly_error(self) -> None:
        venv_dir, _ = make_fake_venv(self.root)
        write_requirements(self.root)
        patcher = mock.patch.object(bootstrap.subprocess, "run", return_value=completed(3))
        with patcher, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(common.PipelineError) as ctx:
                bootstrap.main(["--venv", str(venv_dir), "--install"])
        self.assertIn("Установка зависимостей завершилась", str(ctx.exception))

    def test_all_dry_run_copies_env_and_runs_both_profiles(self) -> None:
        write_requirements(self.root)
        (self.root / "requirements" / "train.txt").write_text("PyYAML==6.0\n", encoding="utf-8")
        (self.root / "requirements" / "generator.txt").write_text("PyYAML==6.0\n", encoding="utf-8")
        (self.root / "configs").mkdir(exist_ok=True)
        (self.root / "configs" / "models.lock.json").write_text('{"schema_version":1,"models":{}}', encoding="utf-8")
        (self.root / ".env.example").write_text("VENV_PATH=./.venv\nGENERATOR_VENV_PATH=./.venv-generator\n", encoding="utf-8")
        with mock.patch("piper_train_pipeline.models.main", return_value=0) as fake_models:
            code, out, _ = self.run_main(["--all", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn(".env.example", out)
        self.assertIn("Настройка окружения: train", out)
        self.assertIn("Настройка окружения: generator", out)
        fake_models.assert_called_once_with(["--for", "all", "--dry-run"])

    def test_detect_windows_cuda_tag_parses_standard_and_umd_headers(self) -> None:
        with mock.patch.object(bootstrap, "_find_nvidia_smi", return_value="nvidia-smi"):
            with mock.patch.object(
                bootstrap.subprocess,
                "run",
                return_value=completed(0, stdout="| NVIDIA-SMI 610.88 | CUDA UMD Version: 13.3 |"),
            ):
                self.assertEqual(bootstrap._detect_windows_cuda_tag(), "cu128")
            with mock.patch.object(
                bootstrap.subprocess,
                "run",
                return_value=completed(0, stdout="| NVIDIA-SMI 560.94 | CUDA Version: 12.6 |"),
            ):
                self.assertEqual(bootstrap._detect_windows_cuda_tag(), "cu126")
            with mock.patch.object(
                bootstrap.subprocess,
                "run",
                return_value=completed(0, stdout="| NVIDIA-SMI 525.60 | CUDA Version: 12.0 |"),
            ), contextlib.redirect_stderr(io.StringIO()):
                self.assertIsNone(bootstrap._detect_windows_cuda_tag())
        with mock.patch.object(bootstrap, "_find_nvidia_smi", return_value=None):
            self.assertIsNone(bootstrap._detect_windows_cuda_tag())

    def test_windows_auto_cuda_plans_pytorch_index_for_torch_and_torchaudio(self) -> None:
        (self.root / "requirements").mkdir(exist_ok=True)
        (self.root / "requirements" / "generator.txt").write_text(
            "torch==2.11.0\ntorchaudio==2.11.0\nsoundfile==0.14.0\n",
            encoding="utf-8",
        )
        with mock.patch.object(bootstrap.os, "name", "nt"), mock.patch.object(
            bootstrap, "_detect_windows_cuda_tag", return_value="cu128"
        ):
            code, out, _ = self.run_main(["--profile", "generator", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("https://download.pytorch.org/whl/cu128", out)
        self.assertIn("torch==2.11.0+cu128", out)
        self.assertIn("torchaudio==2.11.0+cu128", out)

    def test_cuda_cpu_flag_skips_windows_gpu_probe(self) -> None:
        (self.root / "requirements").mkdir(exist_ok=True)
        (self.root / "requirements" / "train.txt").write_text("torch==2.11.0\n", encoding="utf-8")
        with mock.patch.object(bootstrap, "_detect_windows_cuda_tag") as probe:
            code, out, _ = self.run_main(["--profile", "train", "--cuda", "cpu", "--dry-run"])
        self.assertEqual(code, 0)
        probe.assert_not_called()
        self.assertIn("https://download.pytorch.org/whl/cpu", out)
        self.assertIn("torch==2.11.0+cpu", out)

    def test_compatibility_flags_cpu_torch_when_cuda_expected(self) -> None:
        reqs = self.root / "requirements" / "train.txt"
        reqs.parent.mkdir(parents=True, exist_ok=True)
        reqs.write_text("torch==2.11.0\n", encoding="utf-8")
        fake_probe = json.dumps(
            {
                "python": [3, 11],
                "versions": {"torch": "2.11.0"},
                "torch_cuda": None,
                "torch_ver_full": "2.11.0+cpu",
            }
        )
        with mock.patch.object(bootstrap.subprocess, "run", return_value=completed(0, stdout=fake_probe)):
            problems = bootstrap._compatibility(Path("fake-py"), reqs, "train", torch_backend="cu128")
        self.assertEqual(len(problems), 1)
        self.assertIn("CPU-сборка", problems[0])
        self.assertIn("cu128", problems[0])

        cuda_probe = json.dumps(
            {
                "python": [3, 11],
                "versions": {"torch": "2.11.0+cu128"},
                "torch_cuda": "12.8",
                "torch_ver_full": "2.11.0+cu128",
            }
        )
        with mock.patch.object(bootstrap.subprocess, "run", return_value=completed(0, stdout=cuda_probe)):
            self.assertEqual(
                bootstrap._compatibility(Path("fake-py"), reqs, "train", torch_backend="cu128"),
                [],
            )


class DoctorTest(TempRootTestCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.object(doctor, "Settings", lambda: Settings(root=self.root))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_main(self, argv, fake_run=None):
        stdout = io.StringIO()
        if fake_run is None:
            with contextlib.redirect_stdout(stdout):
                code = doctor.main(argv)
        else:
            with mock.patch.object(doctor.subprocess, "run", side_effect=fake_run):
                with contextlib.redirect_stdout(stdout):
                    code = doctor.main(argv)
        return code, stdout.getvalue()

    @staticmethod
    def _fake_interpreter(modules_status=None, gpu=None, version="Python 3.12.4 (fake)"):
        def fake_run(cmd, **kwargs):
            args = cmd[1:]
            if args == ["-V"]:
                return completed(0, stdout=version)
            if len(args) >= 2 and args[0] == "-c" and "importlib.import_module" in args[1]:
                names = json.loads(args[2])
                status = {name: True for name in names}
                if modules_status is not None:
                    status = dict(modules_status)
                return completed(0, stdout=json.dumps(status))
            if len(args) >= 2 and args[0] == "-c" and "torch" in args[1]:
                if gpu is None:
                    return completed(1, stderr="torch boom")
                return completed(0, stdout=json.dumps(gpu))
            raise AssertionError(f"неожиданный вызов: {cmd}")

        return fake_run

    def test_missing_interpreter_reports_and_exits_1(self) -> None:
        code, out = self.run_main(["--stage", "core"])
        self.assertEqual(code, 1)
        self.assertIn(str(settings_mod.venv_python(self.root / ".venv")), out)
        self.assertIn("00_setup", out)
        self.assertEqual(list(self.root.iterdir()), [])  # doctor ничего не создаёт

    def test_broken_interpreter_reports_and_exits_1(self) -> None:
        make_fake_venv(self.root)  # python — пустой файл, запускается с ошибкой
        code, out = self.run_main(["--stage", "core"])
        self.assertEqual(code, 1)
        self.assertIn("не запускается", out)

    def test_ok_stage_core(self) -> None:
        make_fake_venv(self.root)
        code, out = self.run_main(["--stage", "core"], fake_run=self._fake_interpreter())
        self.assertEqual(code, 0)
        self.assertIn("готово", out)
        self.assertIn("yaml", out)

    def test_missing_imports_exit_2(self) -> None:
        make_fake_venv(self.root)
        fake = self._fake_interpreter(modules_status={"yaml": False})
        code, out = self.run_main(["--stage", "core"], fake_run=fake)
        self.assertEqual(code, 2)
        self.assertIn("отсутствует", out)
        self.assertIn("--install", out)

    def test_train_reports_gpu(self) -> None:
        make_fake_venv(self.root)
        gpu = {"torch": "2.4", "cuda_available": True, "device_count": 1, "device_name": "Test GPU"}
        code, out = self.run_main(["--stage", "train"], fake_run=self._fake_interpreter(gpu=gpu))
        self.assertEqual(code, 0)
        self.assertIn("Test GPU", out)

    def test_train_without_torch_skips_gpu(self) -> None:
        make_fake_venv(self.root)
        modules = {"yaml": True, "torch": False, "lightning": True, "tensorboard": True}
        code, out = self.run_main(
            ["--stage", "train"], fake_run=self._fake_interpreter(modules_status=modules)
        )
        self.assertEqual(code, 2)
        self.assertNotIn("GPU (torch)", out)
        self.assertIn("torch", out)  # назван в списке отсутствующих

    def test_paths_and_models_report(self) -> None:
        make_fake_venv(self.root)
        (self.root / "datasets").mkdir()
        (self.root / ".env").write_text(
            "DATASETS_DIR=datasets\nPIPER_BASE_CHECKPOINT=models/base.ckpt\n", encoding="utf-8"
        )
        code, out = self.run_main(["--stage", "core"], fake_run=self._fake_interpreter())
        self.assertEqual(code, 0)  # пути/модели — информационный отчёт, код не портят
        self.assertIn("DATASETS_DIR", out)
        self.assertIn(str(self.root / "models" / "base.ckpt"), out)
        self.assertIn("не заменяется", out)  # явный путь, файла нет — отмечено


class EntryTest(TempRootTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.real_settings = settings_mod.Settings
        patcher = mock.patch.object(
            settings_mod, "Settings",
            lambda root=None, env_file=None: self.real_settings(root=self.root),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def install_fake_stage(self, result: int = 0):
        """Подменить карту стадий на фиктивный модуль — тест не зависит от хода других задач."""
        module = types.ModuleType("fake_stage_mod")
        calls: list = []

        def fake_main():
            calls.append(list(sys.argv[1:]))
            return result

        module.main = fake_main
        sys.modules["fake_stage_mod"] = module
        self.addCleanup(sys.modules.pop, "fake_stage_mod", None)
        patcher = mock.patch.dict(_entry.STAGES, {"TT": ("fake_stage_mod", "main")})
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls

    def run_entry(self, stage: str, argv: list):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["wrapper.py", *argv]):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    _entry.main(stage)
                    code = 0
                except SystemExit as exit_exc:
                    code = exit_exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_stage_aliases_cover_wrapper_names(self) -> None:
        import re
        for wrapper in (Path(__file__).resolve().parents[1] / "scripts").glob("[0-9][0-9]_*.py"):
            match = re.search(r'main\("([^"]+)"\)', wrapper.read_text(encoding="utf-8"))
            self.assertIsNotNone(match, wrapper.name)
            selected = _entry.STAGE_ALIASES.get(match[1], match[1])
            self.assertIn(selected, _entry.STAGES, wrapper.name)

    def test_alias_routes_like_number(self) -> None:
        calls = self.install_fake_stage(result=0)
        patcher = mock.patch.dict(_entry.STAGE_ALIASES, {"alias-t": "TT"})
        patcher.start()
        self.addCleanup(patcher.stop)
        with mock.patch.dict(os.environ, {_entry.INNER_ENV: "1"}):
            code, _, _ = self.run_entry("alias-t", [])
        self.assertEqual(code, 0)  # имя стадии дошло до того же модуля
        self.assertEqual(calls, [[]])

    def test_needs_venv_matrix(self) -> None:
        self.assertFalse(_entry._needs_venv("00", []))
        self.assertFalse(_entry._needs_venv("01", []))
        self.assertFalse(_entry._needs_venv("10", []))
        self.assertFalse(_entry._needs_venv("convert-reference", []))
        self.assertTrue(_entry._needs_venv("05", []))
        self.assertFalse(_entry._needs_venv("05", ["--help"]))
        self.assertFalse(_entry._needs_venv("05", ["-h"]))
        self.assertFalse(_entry._needs_venv("07", ["--dry-run"]))
        self.assertTrue(_entry._needs_venv("09", ["--jobs", "2"]))

    def test_generator_python_only_for_source_generate(self) -> None:
        self.assertTrue(_entry._wants_generator("03", ["--source", "generate"]))
        self.assertTrue(_entry._wants_generator("03", ["--source=generate"]))
        self.assertTrue(_entry._wants_generator("03", ["--voice", "my_voice"]))
        self.assertFalse(_entry._wants_generator("03", ["--input", "data"]))
        self.assertFalse(_entry._wants_generator("03", ["--source", "default"]))
        self.assertFalse(_entry._wants_generator("03", []))
        self.assertFalse(_entry._wants_generator("05", ["--source", "generate"]))

    def test_unknown_stage(self) -> None:
        code, _, err = self.run_entry("42", [])
        self.assertEqual(code, 2)
        self.assertIn("Неизвестная стадия", err)
        self.assertIn("09", err)

    def test_missing_venv_explains_setup(self) -> None:
        calls = self.install_fake_stage()
        code, _, err = self.run_entry("TT", [])
        self.assertEqual(code, 1)
        self.assertIn("00_setup", err)
        self.assertEqual(calls, [])  # стадия не выполнялась

    def test_help_and_dry_run_skip_venv(self) -> None:
        calls = self.install_fake_stage()
        with mock.patch.object(_entry.subprocess, "run") as fake_run:
            code, _, _ = self.run_entry("TT", ["--help"])
            self.assertEqual(code, 0)
            self.assertEqual(calls, [["--help"]])  # стадия выполнена без перенаправления
            fake_run.assert_not_called()
            code, _, _ = self.run_entry("TT", ["--dry-run"])
            self.assertEqual(code, 0)
            fake_run.assert_not_called()
            self.assertEqual(calls, [["--help"], ["--dry-run"]])

    def test_inner_guard_skips_venv_redirect(self) -> None:
        calls = self.install_fake_stage(result=7)
        with mock.patch.dict(os.environ, {_entry.INNER_ENV: "1"}):
            code, out, _ = self.run_entry("TT", [])
        self.assertEqual(code, 7)  # код стадии передан в exit без подпроцесса
        self.assertEqual(calls, [[]])
        self.assertNotIn("Перенаправляю", out)

    def test_relaunch_uses_selected_python_and_guard(self) -> None:
        calls = self.install_fake_stage()
        _, python = make_fake_venv(self.root)
        patcher = mock.patch.object(_entry.subprocess, "run", return_value=completed(5))
        with patcher as fake_run:
            code, out, _ = self.run_entry("TT", ["--dataset", "x"])
        self.assertEqual(code, 5)  # код выхода подпроцесса передан дальше
        self.assertEqual(calls, [])  # в родителе стадия не выполнялась
        fake_run.assert_called_once()
        args, kwargs = fake_run.call_args
        cmd = args[0]
        self.assertEqual(cmd[0], str(python))
        self.assertTrue(str(cmd[1]).endswith("wrapper.py"))
        self.assertEqual(cmd[2:], ["--dataset", "x"])
        self.assertEqual(kwargs["env"][_entry.INNER_ENV], "1")  # страж от повторного перенаправления
        self.assertIn("Перенаправляю", out)


if __name__ == "__main__":
    unittest.main()
